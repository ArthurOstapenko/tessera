//! Recorded Metal dispatch graphs with pre-resolved buffers.

use crate::Error;
use crate::launch::{Bound, KernelArgs};
use crate::metal::context::Allocs;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLComputePipelineState, MTLSize};
use std::ops::Range;
use std::ptr::NonNull;
use std::sync::Arc;

pub(super) type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;
pub(super) type Pipe = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type CompEnc = ProtocolObject<dyn MTLComputeCommandEncoder>;

/// Threadgroup grid for one recorded Metal dispatch.
pub(super) enum Grid {
    Direct(MTLSize),
    Indirect(Buf, usize),
}

pub(super) fn mtl_size((x, y, z): (u32, u32, u32)) -> MTLSize {
    MTLSize {
        width: x as usize,
        height: y as usize,
        depth: z as usize,
    }
}
fn dispatch_grid(enc: &CompEnc, shared: u32, grid: Result<MTLSize, (&Buf, usize)>, block: MTLSize) {
    if shared > 0 {
        unsafe { enc.setThreadgroupMemoryLength_atIndex(shared as usize, 0) };
    }
    match grid {
        Ok(size) => enc.dispatchThreadgroups_threadsPerThreadgroup(size, block),
        Err((buf, off)) => unsafe {
            enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                buf, off, block,
            );
        },
    }
}
/// Binds arguments and dispatches a direct or indirect launch.
pub(super) fn encode_eager(
    enc: &CompEnc,
    allocs: &Allocs,
    grid: Result<(u32, u32, u32), u64>,
    block: (u32, u32, u32),
    shared: u32,
    args: &KernelArgs,
) -> Result<(), Error> {
    let grid = match grid {
        Ok(g) => Ok(mtl_size(g)),
        Err(ptr) => Err(allocs.find_indirect(ptr)?),
    };
    for (index, arg) in args.bound().enumerate() {
        match arg {
            Bound::Pointer(0) => unsafe { enc.setBuffer_offset_atIndex(None, 0, index) },
            Bound::Pointer(ptr) => {
                let (buf, at) = allocs.find(ptr)?;
                unsafe { enc.setBuffer_offset_atIndex(Some(buf), at, index) };
            }
            Bound::Bytes(b) => unsafe {
                enc.setBytes_length_atIndex(NonNull::from(b).cast(), b.len(), index);
            },
        }
    }
    dispatch_grid(enc, shared, grid, mtl_size(block));
    Ok(())
}
/// One recorded command inside a Metal graph.
pub(super) enum Op {
    Concurrent(bool),
    Barrier,
    Dispatch {
        pipeline: Pipe,
        grid: Grid,
        block: MTLSize,
        shared: u32,
        bufs: Range<u32>,
        bytes: Range<u32>,
    },
}
/// Immutable recorded Metal launches shared with command buffers.
#[derive(Default)]
pub(super) struct GraphData {
    pub(super) owner: u64,
    pub(super) initial_concurrent: bool,
    pub(super) last_dispatch: Option<usize>,
    pub(super) ops: Vec<Op>,
    pub(super) bufs: Vec<(Option<Buf>, usize, u16)>,
    pub(super) host_bufs: Vec<Buf>,
    pub(super) bytes: Vec<u8>,
    pub(super) byte_args: Vec<(u32, u16, u16)>,
}
// SAFETY: Metal buffers and pipelines are immutable and thread-safe.
unsafe impl Send for GraphData {}
unsafe impl Sync for GraphData {}
impl GraphData {
    /// Encodes one recorded dispatch onto `enc`, updating `last_pipe`.
    pub(super) fn encode_dispatch(&self, enc: &CompEnc, last_pipe: &mut usize, op: &Op) {
        let Op::Dispatch {
            pipeline,
            grid,
            block,
            shared,
            bufs,
            bytes,
        } = op
        else {
            return;
        };
        let pid = (&**pipeline as *const _) as usize;
        if *last_pipe != pid {
            enc.setComputePipelineState(pipeline);
            *last_pipe = pid;
        }
        for (buf, off, idx) in &self.bufs[bufs.start as usize..bufs.end as usize] {
            unsafe { enc.setBuffer_offset_atIndex(buf.as_deref(), *off, *idx as usize) };
        }
        for &(start, len, idx) in &self.byte_args[bytes.start as usize..bytes.end as usize] {
            let s = &self.bytes[start as usize..start as usize + len as usize];
            unsafe { enc.setBytes_length_atIndex(NonNull::from(s).cast(), s.len(), idx as usize) };
        }
        let grid = match grid {
            Grid::Direct(size) => Ok(*size),
            Grid::Indirect(buf, off) => Err((buf, *off)),
        };
        dispatch_grid(enc, *shared, grid, *block);
    }
}
/// A captured sequence of Metal dispatches ready for replay.
#[derive(Clone)]
pub struct Graph(pub(super) Arc<GraphData>);
/// Resources held alive until unretained command buffers finish.
#[allow(
    dead_code,
    reason = "holds Metal resources alive until unretained command buffers complete"
)]
pub(super) enum KeptRef {
    Graph(Arc<GraphData>),
    Buf(Buf),
}
/// In-progress Metal graph capture on one thread.
pub(super) struct Recording {
    data: GraphData,
    concurrent: bool,
}
impl Recording {
    pub(super) fn new(owner: u64, initial_concurrent: bool) -> Self {
        Self {
            data: GraphData {
                owner,
                initial_concurrent,
                ..GraphData::default()
            },
            concurrent: initial_concurrent,
        }
    }
    pub(super) fn owner(&self) -> u64 {
        self.data.owner
    }
    pub(super) fn set_concurrent(&mut self, on: bool) {
        if self.concurrent != on {
            if !on {
                self.barrier();
            }
            self.concurrent = on;
            self.data.ops.push(Op::Concurrent(on));
        }
    }
    pub(super) fn barrier(&mut self) {
        if self.concurrent && !matches!(self.data.ops.last(), Some(Op::Barrier)) {
            self.data.ops.push(Op::Barrier);
        }
    }
    pub(super) fn dispatch(
        &mut self,
        pipeline: Pipe,
        grid: Grid,
        block: MTLSize,
        shared: u32,
        args: &KernelArgs,
        mut resolve: impl FnMut(u64) -> Result<(Option<Buf>, usize), Error>,
    ) -> Result<(), Error> {
        let saved = (
            self.data.bufs.len(),
            self.data.bytes.len(),
            self.data.byte_args.len(),
        );
        let u32_of =
            |n| u32::try_from(n).map_err(|_| Error::Metal("graph binding overflow".into()));
        let u16_of = |n| u16::try_from(n).map_err(|_| Error::Metal("graph arg overflow".into()));
        let res = (|| -> Result<(Range<u32>, Range<u32>), Error> {
            let (b0, y0) = (u32_of(saved.0)?, u32_of(saved.2)?);
            for (index, arg) in args.bound().enumerate() {
                let idx = u16_of(index)?;
                match arg {
                    Bound::Pointer(ptr) => {
                        let (buf, off) = resolve(ptr)?;
                        self.data.bufs.push((buf, off, idx));
                    }
                    Bound::Bytes(slice) => {
                        let (start, len) = (u32_of(self.data.bytes.len())?, u16_of(slice.len())?);
                        self.data.bytes.extend_from_slice(slice);
                        self.data.byte_args.push((start, len, idx));
                    }
                }
            }
            Ok((
                b0..u32_of(self.data.bufs.len())?,
                y0..u32_of(self.data.byte_args.len())?,
            ))
        })();
        let (bufs, bytes) = match res {
            Ok(ranges) => ranges,
            Err(e) => {
                self.data.bufs.truncate(saved.0);
                self.data.bytes.truncate(saved.1);
                self.data.byte_args.truncate(saved.2);
                return Err(e);
            }
        };
        self.data.last_dispatch = Some(self.data.ops.len());
        self.data.ops.push(Op::Dispatch {
            pipeline,
            grid,
            block,
            shared,
            bufs,
            bytes,
        });
        Ok(())
    }
    pub(super) fn finish(mut self, host_bufs: Vec<Buf>) -> Graph {
        self.data.host_bufs = host_bufs;
        Graph(Arc::new(self.data))
    }
}
