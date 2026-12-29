use crate::numa::{intersect_cpus, parse_list, parse_node, pci_bdf};

#[test]
fn parses_numa_sysfs() {
    assert_eq!(pci_bdf("00000000:C1:00.0").as_deref(), Some("0000:c1:00.0"));
    assert_eq!(pci_bdf("0000:01:00.1\n").as_deref(), Some("0000:01:00.1"));
    assert_eq!(
        pci_bdf("00010000:02:00.0").as_deref(),
        Some("10000:02:00.0")
    );
    assert_eq!(pci_bdf("bad"), None);

    assert_eq!(parse_node("-1\n"), None);
    assert_eq!(parse_node("2\n"), Some(2));
    assert_eq!(parse_list("0-3,8,10-11\n"), vec![0, 1, 2, 3, 8, 10, 11]);
    assert_eq!(parse_list("0\n"), vec![0]);

    let all = vec![0, 1, 2, 3, 4, 5, 6, 7];
    assert_eq!(intersect_cpus(&all, &[2, 3]), Some(vec![2, 3]));
    assert_eq!(intersect_cpus(&[2, 3], &[2, 3]), None);
    assert_eq!(intersect_cpus(&[0, 1], &[2, 3]), None);
}

#[test]
fn sync_skips_overlap() {
    use crate::api::{Api, Call, Context, Handle, Kind};
    use crate::device::{COPY_LANE, Caches, Device, IpcHandle, OVERLAP_LANE};
    use crate::{Error, Limits, Platform, backend::Backend};
    use std::ffi::{CStr, c_int, c_void};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::{cell::Cell, sync::Mutex, thread::LocalKey};
    #[derive(Default)]
    struct Own(AtomicBool, Mutex<Vec<Vec<usize>>>);
    #[derive(Default)]
    struct Mock(AtomicUsize, Mutex<Vec<usize>>, AtomicUsize);
    macro_rules! stubs {
        ($(fn $n:ident($($a:tt)*) $(-> $r:ty)? = $b:expr;)*) => { $(fn $n($($a)*) $(-> $r)? { $b })* };
        (u $(fn $n:ident($($a:tt)*) -> $r:ty;)*) => { $(fn $n($($a)*) -> $r { unimplemented!() })* };
    }
    impl Api for Mock {
        type Own = Own;
        const BACKEND: Backend = Backend::Cuda;
        stubs! {
            fn capturing() -> &'static LocalKey<Cell<Handle>> = { thread_local! { static C: Cell<Handle> = const { Cell::new(std::ptr::null_mut()) }; } &C };
            fn active_lane() -> &'static LocalKey<Cell<u8>> = { thread_local! { static L: Cell<u8> = const { Cell::new(0) }; } &L };
            fn wait(&self, s: Handle) -> Result<(), Error> = { let a = s as usize; self.1.lock().unwrap().push(a); (a == 0 || self.2.load(Ordering::Acquire) != a).then_some(()).ok_or_else(|| Error::Cuda("wait".into())) };
            fn error(m: String) -> Error = Error::Cuda(m); fn describe(_: &Context<Self>) -> Platform = Platform::assumed(Limits::assumed());
            fn check(&self, _: c_int, _: &str) -> Result<(), Error> = Ok(()); fn set_current(&self, _: &Own, _: c_int) -> Result<(), Error> = Ok(());
            fn stream(&self) -> Result<Handle, Error> = Ok(((self.0.fetch_add(1, Ordering::AcqRel) + 1) * 0x100) as Handle);
            fn has_retired_pins(&self, o: &Own) -> bool = o.0.load(Ordering::Acquire); fn drain_pins(&self, o: &Own, l: &[usize]) = o.1.lock().unwrap().push(l.to_vec());
            fn sync_event(&self) -> Result<Handle, Error> = Ok(0x900 as Handle); fn record_event(&self, _: Handle, _: Handle) -> Result<(), Error> = Ok(());
            fn wait_event(&self, _: Handle, _: Handle) -> Result<(), Error> = Ok(()); fn destroy(&self, _: Kind, _: Handle) = ();
            fn free(&self, _: u64) = (); fn host_free(&self, _: u64) = (); fn unregister(&self, _: *mut c_void) = (); fn ipc_close(&self, _: u64) = (); fn global(&self, _: Handle, _: &CStr) -> Option<u64> = None;
        }
        stubs! { u
            fn open() -> Result<Context<Self>, Error>; fn caches() -> &'static Caches<Context<Self>>; fn begin_capture(&self, _: Handle) -> Result<(), Error>; fn end_capture(&self, _: Handle, _: &mut Handle) -> Result<(), Error>;
            fn instantiate(&self, _: Handle) -> Result<Handle, Error>; fn replay(&self, _: Handle, _: Handle) -> Result<(), Error>; fn load(&self, _: &[u8]) -> Result<Handle, Error>; fn function(&self, _: Handle, _: &CStr) -> Result<Handle, Error>;
            fn launch(&self, _: &Call) -> Result<(), Error>; fn alloc(&self, _: usize) -> Result<u64, Error>; fn free_memory(&self) -> Result<u64, Error>; fn host_alloc(&self, _: usize) -> Result<(u64, u64), Error>;
            fn register(&self, _: *mut c_void, _: usize) -> Result<u64, Error>; fn ipc_export(&self, _: u64) -> Result<IpcHandle, Error>; fn ipc_open(&self, _: IpcHandle) -> Result<u64, Error>; fn occupancy(&self, _: Handle, _: u32, _: u32) -> Result<u32, Error>;
            fn upload(&self, _: u64, _: &[u8]) -> Result<(), Error>; fn download(&self, _: u64, _: &mut [u8]) -> Result<(), Error>; fn copy_d2d(&self, _: u64, _: u64, _: usize, _: Handle) -> Result<(), Error>; fn zero(&self, _: u64, _: usize) -> Result<(), Error>;
            fn event(&self) -> Result<Handle, Error>; fn elapsed(&self, _: Handle, _: Handle) -> Result<f32, Error>; fn compile_image(_: &Context<Self>, _: &str, _: &str, _: &[&str], _: bool) -> Result<(Vec<u8>, bool), Error>;
        }
    }
    let api: &'static Mock = Box::leak(Box::new(Mock::default()));
    let ctx = Context::made(api, Own::default(), 0, "mock".into(), None);
    let tk = || (ctx.finished_ticket(), ctx.finished_work_ticket());
    assert_eq!((COPY_LANE, OVERLAP_LANE), (2, 4));
    ctx.lanes().unwrap().record(OVERLAP_LANE, 0).unwrap();
    let t1 = ctx.note_queued();
    ctx.own().0.store(true, Ordering::Release);
    ctx.finish_work().unwrap();
    assert_eq!(
        std::mem::take(&mut *api.1.lock().unwrap()),
        [0, 0x100, 0x200, 0x300]
    );
    assert!(ctx.own().1.lock().unwrap().is_empty() && tk() == (0, t1));
    let t2 = ctx.note_queued();
    api.2.store(0x300, Ordering::Release);
    assert!(ctx.finish_work().is_err() && ctx.drain_failures() == 1 && tk() == (0, t1));
    api.2.store(0, Ordering::Release);
    api.1.lock().unwrap().clear();
    ctx.finish().unwrap();
    assert_eq!(*api.1.lock().unwrap(), [0, 0x100, 0x200, 0x300, 0x400]);
    assert_eq!(*ctx.own().1.lock().unwrap(), [[0x100, 0x200, 0x300, 0x400]]);
    assert_eq!(tk(), (t2, t2));
}
