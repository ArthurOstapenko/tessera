//! Fused CUDA AdaLN pre-norm modulation and post-norm gated residual rules.

use tessera_cuda_linear::mxfp8_prefill as pf;
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_linear::io::{cuda_needs, mxfp8_weight, tile_weight};
use tessera_linear::{MatmulBase, MmDims, check_mm_base_with, match_mm_site};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, writable};
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Term,
    Tree, load_key, sites,
};

const SRC: &str = include_str!("kernel.cu");
const THREADS: usize = 256;
const VEC: usize = 4;
const SMEM_BYTES: usize = 36;

tessera_device::device_module!(
    adaln_source = Cuda("adaln_norm.kernel", SRC, tessera_cuda_nvfp4::NV4_UTIL)
);

const F_X_BF16: u32 = 1 << 0;
const F_B_BF16: u32 = 1 << 1;
const F_WPOST_BF16: u32 = 1 << 2;
const F_G_BF16: u32 = 1 << 3;
const F_WPRE_BF16: u32 = 1 << 4;
const F_S_BF16: u32 = 1 << 5;
const F_OUT_BF16: u32 = 1 << 6;
const F_SUM_BF16: u32 = 1 << 7;
const F_GATE_TANH: u32 = 1 << 8;
const F_SCALE_TANH: u32 = 1 << 9;
const F_SAVE_SUM: u32 = 1 << 10;
const F_FUSED: u32 = 1 << 11;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Mode {
    Pre,
    Post,
    Fused,
}

fn is_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "bf16" => Some(true),
        "f32" => Some(false),
        _ => None,
    }
}

fn form_of(bf16: bool) -> &'static dyn Stored {
    if bf16 { BF16_FORM } else { F32_FORM }
}

fn bytes_of(bf16: bool) -> usize {
    if bf16 { 2 } else { 4 }
}

/// Fused CUDA AdaLN pre-norm, post-norm, or combined step kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kname(),
    sizes = [self.rows, self.width],
    work = self.rows * self.width,
    accepts = self.accepts_at(input, form),
    emits = form.name() == form_of(self.out_bf16).name(),
    emits_at = self.emits_slot(output, form),
    needs = cuda_needs(SMEM_BYTES),
    order = Order::PerConfig,
    source = self.source_of(),
    launches = self.build_launches(step),
    load = self.load_of(),
    load_key = load_key((
        self.mode,
        self.rows,
        self.width,
        self.gate_off4,
        self.scale_off4,
        self.eps_post.to_bits(),
        self.eps_pre.to_bits(),
        self.flags(),
    )),
    unproven,
    pdl,
)]
struct AdalnNorm {
    mode: Mode,
    rows: usize,
    width: usize,
    gate_off4: u32,
    scale_off4: u32,
    eps_post: f32,
    eps_pre: f32,
    x_bf16: bool,
    b_bf16: bool,
    wpost_bf16: bool,
    g_bf16: bool,
    wpre_bf16: bool,
    s_bf16: bool,
    out_bf16: bool,
    sum_bf16: bool,
    gate_tanh: bool,
    scale_tanh: bool,
    save_sum: bool,
}

impl AdalnNorm {
    fn kname(&self) -> &'static str {
        match self.mode {
            Mode::Pre => "cuda_adaln_pre",
            Mode::Post => "cuda_adaln_post",
            Mode::Fused if self.save_sum => "cuda_adaln_fused_save",
            Mode::Fused => "cuda_adaln_fused",
        }
    }

    fn flags(&self) -> u32 {
        crate::pack_flags(&[
            (self.x_bf16, F_X_BF16),
            (self.b_bf16, F_B_BF16),
            (self.wpost_bf16, F_WPOST_BF16),
            (self.g_bf16, F_G_BF16),
            (self.wpre_bf16, F_WPRE_BF16),
            (self.s_bf16, F_S_BF16),
            (self.out_bf16, F_OUT_BF16),
            (self.sum_bf16, F_SUM_BF16),
            (self.gate_tanh, F_GATE_TANH),
            (self.scale_tanh, F_SCALE_TANH),
            (self.save_sum, F_SAVE_SUM),
        ])
    }

    fn fast_bf16_fused(&self) -> bool {
        self.mode == Mode::Fused
            && self.width.is_multiple_of(8)
            && self.width <= THREADS * 24
            && self.gate_off4.is_multiple_of(2)
            && self.scale_off4.is_multiple_of(2)
            && self.x_bf16
            && self.b_bf16
            && self.wpost_bf16
            && self.wpre_bf16
            && self.out_bf16
            && (!self.save_sum || self.sum_bf16)
    }

    fn source_of(&self) -> Source {
        let entry = match self.mode {
            Mode::Pre => "cuda_adaln_pre_k",
            Mode::Post => "cuda_adaln_post_k",
            Mode::Fused if self.fast_bf16_fused() => "cuda_adaln_fused_bf16_k",
            Mode::Fused => "cuda_adaln_fused_k",
        };
        Source::cuda(adaln_source(), entry)
    }

    fn accepts_at(&self, input: usize, form: &dyn Stored) -> bool {
        let want = match (self.mode, input) {
            (Mode::Pre, 0) => self.x_bf16,
            (Mode::Pre, 1) => self.wpre_bf16,
            (Mode::Pre, 2) => self.s_bf16,
            (Mode::Post, 0) => self.x_bf16,
            (Mode::Post, 1) => self.b_bf16,
            (Mode::Post, 2) => self.wpost_bf16,
            (Mode::Post, 3) => self.g_bf16,
            (Mode::Fused, 0) => self.x_bf16,
            (Mode::Fused, 1) => self.b_bf16,
            (Mode::Fused, 2) => self.wpost_bf16,
            (Mode::Fused, 3) => self.g_bf16,
            (Mode::Fused, 4) => self.wpre_bf16,
            (Mode::Fused, 5) => self.s_bf16,
            _ => return false,
        };
        form.name() == form_of(want).name()
    }

    fn emits_slot(&self, output: usize, form: &dyn Stored) -> bool {
        match output {
            0 => form.name() == form_of(self.out_bf16).name(),
            1 if self.mode == Mode::Fused && self.save_sum => {
                form.name() == form_of(self.sum_bf16).name()
            }
            _ => false,
        }
    }

    fn build_launches(&self, step: &Step) -> Vec<Launch> {
        let flags = self.flags();
        let shape = Shape::Grid {
            across: self.rows,
            down: 1,
            threads: THREADS,
        };
        let args = match self.mode {
            Mode::Pre => vec![
                step.read(0),
                step.read(1),
                step.read(2),
                step.out(),
                Arg::count(self.rows),
                Arg::count(self.width),
                Arg::value(&self.scale_off4),
                Arg::value(&self.eps_pre),
                Arg::value(&flags),
            ],
            Mode::Post => vec![
                step.read(0),
                step.read(1),
                step.read(2),
                step.read(3),
                step.out(),
                Arg::count(self.rows),
                Arg::count(self.width),
                Arg::value(&self.gate_off4),
                Arg::value(&self.eps_post),
                Arg::value(&flags),
            ],
            Mode::Fused => {
                let g_off = if self.fast_bf16_fused() {
                    self.gate_off4 / 2
                } else {
                    self.gate_off4
                };
                let s_off = if self.fast_bf16_fused() {
                    self.scale_off4 / 2
                } else {
                    self.scale_off4
                };
                vec![
                    step.read(0),
                    step.read(1),
                    step.read(2),
                    step.read(3),
                    step.read(4),
                    step.read(5),
                    step.out(),
                    if self.save_sum {
                        step.out_at(1)
                    } else {
                        step.out()
                    },
                    Arg::count(self.rows),
                    Arg::count(self.width),
                    Arg::value(&g_off),
                    Arg::value(&s_off),
                    Arg::value(&self.eps_post),
                    Arg::value(&self.eps_pre),
                    Arg::value(&flags),
                ]
            }
        };
        vec![Launch { args, shape }]
    }

    fn load_of(&self) -> Option<Load> {
        let elems = self.rows * self.width;
        let mut reads = Vec::with_capacity(6);
        reads.push((elems * bytes_of(self.x_bf16)) as f64);
        match self.mode {
            Mode::Pre => {
                reads.push((self.width * bytes_of(self.wpre_bf16)) as f64);
                reads.push((self.width * bytes_of(self.s_bf16)) as f64);
            }
            Mode::Post => {
                reads.push((elems * bytes_of(self.b_bf16)) as f64);
                reads.push((self.width * bytes_of(self.wpost_bf16)) as f64);
                reads.push((self.width * bytes_of(self.g_bf16)) as f64);
            }
            Mode::Fused => {
                reads.push((elems * bytes_of(self.b_bf16)) as f64);
                reads.push((self.width * bytes_of(self.wpost_bf16)) as f64);
                reads.push((self.width * bytes_of(self.g_bf16)) as f64);
                reads.push((self.width * bytes_of(self.wpre_bf16)) as f64);
                reads.push((self.width * bytes_of(self.s_bf16)) as f64);
            }
        }
        let mut written = (elems * bytes_of(self.out_bf16)) as f64;
        if self.mode == Mode::Fused && self.save_sum {
            written += (elems * bytes_of(self.sum_bf16)) as f64;
        }
        let cached = self.width <= THREADS * VEC * 5;
        let trips = if cached {
            1.0
        } else {
            (self.width / VEC).div_ceil(THREADS) as f64
        };
        Some(Load {
            threads: self.rows * THREADS,
            group: THREADS,
            trips,
            trip: Ops::default(),
            reads,
            written,
            flight: (bytes_of(self.x_bf16) * VEC * 4) as f64,
            group_bytes: SMEM_BYTES as f64,
        })
    }
}

struct VecMod {
    src: T,
    off4: u32,
    tanh: bool,
    bf16: bool,
}

fn peel_vec(tree: &Tree, v: T, width: usize) -> Option<VecMod> {
    if tree.elements(v) != width {
        return None;
    }
    let mut cur = v;
    let mut tanh = false;
    if !tree.root(cur) && tree.node(cur).term == Term::Stage(Stage::Act(Act::Tanh)) {
        let raw = *tree.node(cur).args.first()?;
        if tree.elements(raw) == width {
            cur = raw;
            tanh = true;
        }
    }
    while !tree.root(cur) && matches!(tree.node(cur).term, Term::Op(Op::View(View::Reshape(_)))) {
        cur = tree.node(cur).args[0];
    }
    let mut off4 = 0u32;
    if !tree.root(cur)
        && let Term::Op(Op::View(View::Slice { axis, start, len })) = &tree.node(cur).term
    {
        let mut src = tree.node(cur).args[0];
        let sh = &tree.node(src).shape;
        if (*axis as usize) + 1 == sh.len()
            && let Some(st) = tree.eval(start).and_then(|x| usize::try_from(x).ok())
            && let Some(ln) = tree.eval(len).and_then(|x| usize::try_from(x).ok())
            && ln == width
            && st.is_multiple_of(VEC)
            && st + width <= *sh.last().unwrap_or(&0)
        {
            while !tree.root(src)
                && matches!(tree.node(src).term, Term::Op(Op::View(View::Reshape(_))))
            {
                src = tree.node(src).args[0];
            }
            if is_bf16(tree.node(src).form).is_some() {
                cur = src;
                off4 = (st / VEC) as u32;
            }
        }
    }
    let bf16 = is_bf16(tree.node(cur).form)?;
    Some(VecMod {
        src: cur,
        off4,
        tanh,
        bf16,
    })
}

fn match_rms_norm(tree: &Tree, t: T, len: usize, width: usize) -> Option<(T, T, f32)> {
    let site: sites::Stage = tree.site(t)?;
    let (eps, weighted) = site.rms()?;
    if !weighted || site.len != len || site.width != width {
        return None;
    }
    let (w, wlen) = site.operand?;
    if wlen != width {
        return None;
    }
    Some((site.x, w, eps))
}

struct PreNorm {
    x: T,
    norm_node: T,
    w_pre: T,
    eps: f32,
    scale: VecMod,
    rows: usize,
    width: usize,
}

fn match_pre_norm(tree: &Tree, at: T) -> Option<PreNorm> {
    let n = tree.node(at);
    if n.term != Term::Stage(Stage::Add) {
        return None;
    }
    let [a, b] = n.args.as_slice() else {
        return None;
    };
    let len = tree.elements(at);
    let width = *n.shape.last()?;
    if width == 0 || !width.is_multiple_of(VEC) || len == 0 || !len.is_multiple_of(width) {
        return None;
    }
    for &(norm_node, mul_node) in &[(*a, *b), (*b, *a)] {
        if tree.root(mul_node) || tree.node(mul_node).term != Term::Stage(Stage::Mul) {
            continue;
        }
        let [u, v] = tree.node(mul_node).args.as_slice() else {
            continue;
        };
        let scale_t = if *u == norm_node && tree.elements(*v) == width {
            *v
        } else if *v == norm_node && tree.elements(*u) == width {
            *u
        } else {
            continue;
        };
        if tree.outputs.iter().any(|(o, _)| *o == norm_node)
            || !tree
                .readers_of(norm_node)
                .into_iter()
                .all(|id| id == at || id == mul_node)
        {
            continue;
        }
        let Some((x, w_pre, eps)) = match_rms_norm(tree, norm_node, len, width) else {
            continue;
        };
        let Some(scale) = peel_vec(tree, scale_t, width) else {
            continue;
        };
        return Some(PreNorm {
            x,
            norm_node,
            w_pre,
            eps,
            scale,
            rows: len / width,
            width,
        });
    }
    None
}

struct PostAdd {
    x: T,
    branch: T,
    w_post: T,
    eps: f32,
    gate: VecMod,
    rows: usize,
    width: usize,
}

fn match_post_add(tree: &Tree, at: T) -> Option<PostAdd> {
    let n = tree.node(at);
    if n.term != Term::Stage(Stage::Add) {
        return None;
    }
    let [a, b] = n.args.as_slice() else {
        return None;
    };
    let len = tree.elements(at);
    let width = *n.shape.last()?;
    if width == 0 || !width.is_multiple_of(VEC) || len == 0 || !len.is_multiple_of(width) {
        return None;
    }
    if tree.elements(*a) != len || tree.elements(*b) != len {
        return None;
    }
    for &(x, mul_node) in &[(*a, *b), (*b, *a)] {
        if tree.root(mul_node) || tree.node(mul_node).term != Term::Stage(Stage::Mul) {
            continue;
        }
        let [u, v] = tree.node(mul_node).args.as_slice() else {
            continue;
        };
        for &(norm_node, gate_t) in &[(*u, *v), (*v, *u)] {
            if tree.elements(norm_node) != len || tree.elements(gate_t) != width {
                continue;
            }
            if tree.root(norm_node) {
                continue;
            }
            let Some((branch, w_post, eps)) = match_rms_norm(tree, norm_node, len, width) else {
                continue;
            };
            let Some(gate) = peel_vec(tree, gate_t, width) else {
                continue;
            };
            return Some(PostAdd {
                x,
                branch,
                w_post,
                eps,
                gate,
                rows: len / width,
                width,
            });
        }
    }
    None
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if !opted_in(tree) {
        return None;
    }
    if let Some(pre) = match_pre_norm(tree, at) {
        let len = pre.rows * pre.width;
        let out_bf16 = is_bf16(writable(tree.node(at).form))?;
        let wpre_bf16 = is_bf16(tree.node(pre.w_pre).form)?;
        if let Some(post) = match_post_add(tree, pre.x)
            && post.rows == pre.rows
            && post.width == pre.width
        {
            let x_bf16 = is_bf16(tree.node(post.x).form)?;
            let b_bf16 = is_bf16(tree.node(post.branch).form)?;
            let wpost_bf16 = is_bf16(tree.node(post.w_post).form)?;
            let save_sum = tree.root(pre.x)
                || tree.outputs.iter().any(|(o, _)| *o == pre.x)
                || tree
                    .readers_of(pre.x)
                    .into_iter()
                    .any(|u| u != pre.norm_node);
            let sum_bf16 = if save_sum {
                is_bf16(writable(tree.node(pre.x).form))?
            } else {
                false
            };
            let kernel = AdalnNorm {
                mode: Mode::Fused,
                rows: pre.rows,
                width: pre.width,
                gate_off4: post.gate.off4,
                scale_off4: pre.scale.off4,
                eps_post: post.eps,
                eps_pre: pre.eps,
                x_bf16,
                b_bf16,
                wpost_bf16,
                g_bf16: post.gate.bf16,
                wpre_bf16,
                s_bf16: pre.scale.bf16,
                out_bf16,
                sum_bf16,
                gate_tanh: post.gate.tanh,
                scale_tanh: pre.scale.tanh,
                save_sum,
            };
            let reads = [
                post.x,
                post.branch,
                post.w_post,
                post.gate.src,
                pre.w_pre,
                pre.scale.src,
            ];
            let mut draft = Draft::new(kernel, reads, len);
            if save_sum {
                draft = draft.also(pre.x, len);
            }
            return Some(vec![draft]);
        }
        let x_bf16 = is_bf16(tree.node(pre.x).form)?;
        let kernel = AdalnNorm {
            mode: Mode::Pre,
            rows: pre.rows,
            width: pre.width,
            gate_off4: 0,
            scale_off4: pre.scale.off4,
            eps_post: 0.0,
            eps_pre: pre.eps,
            x_bf16,
            b_bf16: false,
            wpost_bf16: false,
            g_bf16: false,
            wpre_bf16,
            s_bf16: pre.scale.bf16,
            out_bf16,
            sum_bf16: false,
            gate_tanh: false,
            scale_tanh: pre.scale.tanh,
            save_sum: false,
        };
        return Some(vec![Draft::new(
            kernel,
            [pre.x, pre.w_pre, pre.scale.src],
            len,
        )]);
    }
    let post = match_post_add(tree, at)?;
    let len = post.rows * post.width;
    let x_bf16 = is_bf16(tree.node(post.x).form)?;
    let b_bf16 = is_bf16(tree.node(post.branch).form)?;
    let wpost_bf16 = is_bf16(tree.node(post.w_post).form)?;
    let out_bf16 = is_bf16(writable(tree.node(at).form))?;
    let kernel = AdalnNorm {
        mode: Mode::Post,
        rows: post.rows,
        width: post.width,
        gate_off4: post.gate.off4,
        scale_off4: 0,
        eps_post: post.eps,
        eps_pre: 0.0,
        x_bf16,
        b_bf16,
        wpost_bf16,
        g_bf16: post.gate.bf16,
        wpre_bf16: false,
        s_bf16: false,
        out_bf16,
        sum_bf16: false,
        gate_tanh: post.gate.tanh,
        scale_tanh: false,
        save_sum: false,
    };
    Some(vec![Draft::new(
        kernel,
        [post.x, post.branch, post.w_post, post.gate.src],
        len,
    )])
}

opt_in!("cuda_adaln");

cuda_rule!("cuda_adaln_norm", propose);

/// Fused AdaLN writing MXFP8 `xpre` or NVFP4 tiles directly.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = match (self.nvfp4, self.fused, self.save_sum) {
        (false, true, true) => "cuda_adaln_mxfp8_prep_save",
        (false, true, false) => "cuda_adaln_mxfp8_prep_fused",
        (false, false, _) => "cuda_adaln_mxfp8_prep_pre",
        (true, true, true) => "cuda_adaln_nvfp4_prep_save",
        (true, true, false) => "cuda_adaln_nvfp4_prep_fused",
        (true, false, _) => "cuda_adaln_nvfp4_prep_pre",
    },
    sizes = [self.rows, self.width],
    work = self.rows * self.width,
    accepts = self.accepts_at(input, form),
    emits = form.name() == "f32",
    emits_at = self.emits_slot(output, form),
    needs = Needs {
        mxfp8_tile: true,
        ..needs(Backend::Cuda, SMEM_BYTES, THREADS)
    },
    order = Order::PerConfig,
    source = self.source_of(),
    launches = self.build_launches(step),
    load = self.load_of(),
    load_key = load_key((
        self.rows,
        self.width,
        self.gate_off8,
        self.scale_off8,
        self.eps_post.to_bits(),
        self.eps_pre.to_bits(),
        self.flags(),
        (self.nvfp4, self.search),
    )),
    unproven,
    pdl,
)]
struct AdalnMxfp8Prep {
    nvfp4: bool,
    /// NVFP4 only: search block scales for least squared error.
    search: bool,
    fused: bool,
    rows: usize,
    width: usize,
    gate_off8: u32,
    scale_off8: u32,
    eps_post: f32,
    eps_pre: f32,
    g_bf16: bool,
    s_bf16: bool,
    gate_tanh: bool,
    scale_tanh: bool,
    save_sum: bool,
}

impl AdalnMxfp8Prep {
    fn source_of(&self) -> Source {
        let text = adaln_source();
        match self.nvfp4 {
            true => {
                let defs = [("NV4_SEARCH", usize::from(self.search))];
                tessera_device::cuda_source_with(text, "cuda_adaln_nvfp4_prep_k", defs)
            }
            false => Source::cuda(text, "cuda_adaln_mxfp8_prep_k"),
        }
    }

    fn out_len(&self) -> usize {
        match self.nvfp4 {
            true => tessera_cuda_nvfp4::quant_len(self.rows, self.width),
            false => pf::pre_len(self.rows, self.width),
        }
    }

    fn flags(&self) -> u32 {
        crate::pack_flags(&[
            (self.g_bf16, F_G_BF16),
            (self.s_bf16, F_S_BF16),
            (self.gate_tanh, F_GATE_TANH),
            (self.scale_tanh, F_SCALE_TANH),
            (self.save_sum, F_SAVE_SUM),
            (self.fused, F_FUSED),
        ])
    }

    fn accepts_at(&self, input: usize, form: &dyn Stored) -> bool {
        let want_bf16 = match (self.fused, input) {
            (false, 0 | 1) => true,
            (false, 2) => self.s_bf16,
            (true, 0..=2 | 4) => true,
            (true, 3) => self.g_bf16,
            (true, 5) => self.s_bf16,
            _ => return false,
        };
        form.name() == form_of(want_bf16).name()
    }

    fn emits_slot(&self, output: usize, form: &dyn Stored) -> bool {
        match output {
            0 => form.name() == "f32",
            1 if self.fused && self.save_sum => form.name() == "bf16",
            _ => false,
        }
    }

    fn build_launches(&self, step: &Step) -> Vec<Launch> {
        let flags = self.flags();
        let m_pad = self.rows.next_multiple_of(128);
        let shape = Shape::Grid {
            across: m_pad,
            down: 1,
            threads: THREADS,
        };
        let (branch, w_post, gate, w_pre, scale, sum_out) = if self.fused {
            (
                step.read(1),
                step.read(2),
                step.read(3),
                step.read(4),
                step.read(5),
                if self.save_sum {
                    step.out_at(1)
                } else {
                    step.out()
                },
            )
        } else {
            (
                step.read(0),
                step.read(0),
                step.read(0),
                step.read(1),
                step.read(2),
                step.out(),
            )
        };
        let args = vec![
            step.read(0),
            branch,
            w_post,
            gate,
            w_pre,
            scale,
            step.out(),
            sum_out,
            Arg::count(self.rows),
            Arg::count(self.width),
            Arg::value(&self.gate_off8),
            Arg::value(&self.scale_off8),
            Arg::value(&self.eps_post),
            Arg::value(&self.eps_pre),
            Arg::value(&flags),
        ];
        vec![Launch { args, shape }]
    }

    fn load_of(&self) -> Option<Load> {
        let elems = self.rows * self.width;
        let mut reads = vec![(elems * 2) as f64];
        if self.fused {
            reads.push((elems * 2) as f64);
            reads.push((self.width * 2) as f64);
            reads.push((self.width * bytes_of(self.g_bf16)) as f64);
        }
        reads.push((self.width * 2) as f64);
        reads.push((self.width * bytes_of(self.s_bf16)) as f64);
        let mut written = (4 * self.out_len()) as f64;
        if self.fused && self.save_sum {
            written += (elems * 2) as f64;
        }
        Some(Load {
            threads: self.rows.next_multiple_of(128) * THREADS,
            group: THREADS,
            trips: 1.0,
            trip: Ops::default(),
            reads,
            written,
            flight: 256.0,
            group_bytes: SMEM_BYTES as f64,
        })
    }
}

pub(crate) fn match_adaln_prep_draft(
    tree: &Tree,
    at: T,
    x: T,
    m: usize,
    k: usize,
    readers: &[T],
) -> Option<Draft> {
    match_adaln_prep(tree, at, (x, m, k), readers, false)
}

/// The fused AdaLN quantizer for `x`, MXFP8 or `nvfp4`.
fn match_adaln_prep(
    tree: &Tree,
    at: T,
    (x, m, k): (T, usize, usize),
    readers: &[T],
    nvfp4: bool,
) -> Option<Draft> {
    // NVFP4 holds each row in registers: two groups per thread.
    if !k.is_multiple_of(128) || (nvfp4 && k > THREADS * 16 * 2) {
        return None;
    }
    if tree.outputs.iter().any(|(o, _)| *o == x)
        || !tree.readers_of(x).into_iter().all(|r| readers.contains(&r))
    {
        return None;
    }
    let pre = match_pre_norm(tree, x)?;
    if pre.rows != m || pre.width != k || !pre.scale.off4.is_multiple_of(2) {
        return None;
    }
    if is_bf16(tree.node(pre.w_pre).form) != Some(true) {
        return None;
    }
    let pre_out = match nvfp4 {
        true => tessera_cuda_nvfp4::quant_len(m, k),
        false => pf::pre_len(m, k),
    };
    if let Some(post) = match_post_add(tree, pre.x)
        && post.rows == m
        && post.width == k
        && post.gate.off4.is_multiple_of(2)
        && is_bf16(tree.node(post.x).form) == Some(true)
        && is_bf16(tree.node(post.branch).form) == Some(true)
        && is_bf16(tree.node(post.w_post).form) == Some(true)
        && tree
            .readers_of(pre.x)
            .into_iter()
            .all(|u| u == pre.norm_node || u.0 > at.0)
    {
        let save_sum = tree.root(pre.x)
            || tree.outputs.iter().any(|(o, _)| *o == pre.x)
            || tree
                .readers_of(pre.x)
                .into_iter()
                .any(|u| u != pre.norm_node);
        if !save_sum || is_bf16(writable(tree.node(pre.x).form)) == Some(true) {
            let kernel = AdalnMxfp8Prep {
                nvfp4,
                search: nvfp4 && tessera_cuda_nvfp4::search_at(tree, m),
                fused: true,
                rows: m,
                width: k,
                gate_off8: post.gate.off4 / 2,
                scale_off8: pre.scale.off4 / 2,
                eps_post: post.eps,
                eps_pre: pre.eps,
                g_bf16: post.gate.bf16,
                s_bf16: pre.scale.bf16,
                gate_tanh: post.gate.tanh,
                scale_tanh: pre.scale.tanh,
                save_sum,
            };
            let reads = [
                Read::Node(post.x),
                Read::Node(post.branch),
                Read::Node(post.w_post),
                Read::Node(post.gate.src),
                Read::Node(pre.w_pre),
                Read::Node(pre.scale.src),
            ];
            let mut draft = Draft::new(kernel, reads, pre_out);
            if save_sum {
                draft = draft.also(pre.x, m * k);
            }
            return Some(draft);
        }
    }
    if is_bf16(tree.node(pre.x).form) != Some(true) {
        return None;
    }
    let kernel = AdalnMxfp8Prep {
        nvfp4,
        search: nvfp4 && tessera_cuda_nvfp4::search_at(tree, m),
        fused: false,
        rows: m,
        width: k,
        gate_off8: 0,
        scale_off8: pre.scale.off4 / 2,
        eps_post: 0.0,
        eps_pre: pre.eps,
        g_bf16: false,
        s_bf16: pre.scale.bf16,
        gate_tanh: false,
        scale_tanh: pre.scale.tanh,
        save_sum: false,
    };
    Some(Draft::new(
        kernel,
        [
            Read::Node(pre.x),
            Read::Node(pre.w_pre),
            Read::Node(pre.scale.src),
        ],
        pre_out,
    ))
}

struct AdalnMmSite {
    mat: T,
    b: MatmulBase,
}

impl MmDims for AdalnMmSite {
    fn dims(&self) -> (usize, usize) {
        (self.b.m, self.b.n)
    }
}

fn pick_adaln_mm(tree: &Tree, mat: T) -> Option<AdalnMmSite> {
    if tree.compute_at(mat) != Compute::Bf16 {
        return None;
    }
    let b = check_mm_base_with(tree, mat, true, false)?.ok()?;
    if b.x_mx8
        || !(mxfp8_weight(b.form) || tile_weight(b.form))
        || b.n < 16
        || !b.k.is_multiple_of(128)
    {
        return None;
    }
    Some(AdalnMmSite { mat, b })
}

fn propose_adaln_mm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if !opted_in(tree) {
        return None;
    }
    let (site, epi) = match_mm_site(tree, at, pick_adaln_mm)?;
    let b = &site.b;
    if !pf::epi_supported(tree, at, site.mat, &epi) {
        return None;
    }
    let prep = match_adaln_prep_draft(tree, at, b.x, b.m, b.k, &[site.mat])?;
    let knobs = pf::prefill_knobs(tree, b.m);
    if b.m < knobs.min_rows_128 {
        return None;
    }
    let mut drafts = vec![prep];
    crate::push_mxfp8_mm_drafts(tree, &mut drafts, 0, b, &epi, &knobs)?;
    Some(drafts)
}

cuda_rule!("cuda_adaln_mxfp8_mm", propose_adaln_mm);

/// The fused AdaLN quantizer, then the NVFP4 launches of `site`.
fn adaln_nvfp4(tree: &Tree, at: T, site: Option<tessera_cuda_nvfp4::Site>) -> Option<Vec<Draft>> {
    if !opted_in(tree) {
        return None;
    }
    let s = site?;
    let prep = match_adaln_prep(tree, at, (s.x, s.m, s.k), &s.readers, true)?;
    Some(s.with(prep))
}

fn propose_nvfp4_mm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    adaln_nvfp4(tree, at, tessera_cuda_nvfp4::plain_site(tree, at))
}

fn propose_nvfp4_dual(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    adaln_nvfp4(tree, at, tessera_cuda_nvfp4::dual_site(tree, at))
}

cuda_rule!("cuda_adaln_nvfp4_mm", propose_nvfp4_mm);
cuda_rule!("cuda_adaln_nvfp4_dual", propose_nvfp4_dual);
