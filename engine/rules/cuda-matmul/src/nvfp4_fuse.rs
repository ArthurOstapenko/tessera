//! Fused elementwise (GLU, PNA, RMSNorm) and NVFP4/BF16 tiled pack.

use super::nvfp4::PackMode;
use tessera_cuda_linear::check_grid;
use tessera_device::{Backend, needs};
use tessera_graph::{Act, Order, Stage};
use tessera_linear::io::x_accepts;
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Step, T, Term, ToArg, Tree,
    load_key, sites,
};

const NV4_FUSE_SRC: &str = include_str!("nvfp4_fuse.cu");
const FUSE_REG_MAX_K: usize = 8192;
const LOCAL: &[(&str, &str)] = &[("nvfp4_common.cuh", super::nvfp4::NVFP4_COMMON_CUH)];

tessera_device::device_module!(
    nv4_fuse_cuda,
    nv4_fuse_source_with = Cuda("nvfp4_fuse.kernel", NV4_FUSE_SRC, LOCAL)
);

fn is_io_form(f: &'static dyn Stored) -> bool {
    matches!(f.name(), "f32" | "bf16")
}

fn is_bf16(f: &'static dyn Stored) -> bool {
    f.name() == "bf16"
}

fn is_output(tree: &Tree, t: T) -> bool {
    tree.outputs.iter().any(|(o, _)| *o == t)
}

fn pick_mode<V>(mode: PackMode, tiled: V, dyn_tiled: V, bf16: V) -> V {
    match mode {
        PackMode::Tiled => tiled,
        PackMode::DynTiled => dyn_tiled,
        PackMode::Bf16Tiled => bf16,
        _ => unreachable!(),
    }
}

fn pack_needs(mode: PackMode, smem: usize) -> Needs {
    match mode {
        PackMode::Tiled | PackMode::DynTiled => Needs {
            mxfp8_tile: true,
            ..needs(Backend::Cuda, smem, 256)
        },
        PackMode::Bf16Tiled => Needs {
            bf16_tile: true,
            ..needs(Backend::Cuda, smem, 256)
        },
        _ => unreachable!(),
    }
}

struct RmsInput {
    src: T,
    gain: T,
    direct: T,
    gain_bf16: bool,
    eps: f32,
    plus_one: bool,
}

fn match_plus_one_rms(tree: &Tree, at: T, width: usize) -> Option<RmsInput> {
    let add = tree.node(at);
    if add.term != Term::Stage(Stage::Add) || add.args.len() != 2 {
        return None;
    }
    let pairs = [(add.args[0], add.args[1]), (add.args[1], add.args[0])];
    for (rms_id, mul_id) in pairs {
        if is_output(tree, rms_id) || is_output(tree, mul_id) || tree.root(mul_id) {
            continue;
        }
        let rms_node = tree.node(rms_id);
        let Term::Stage(Stage::Rms { eps }) = rms_node.term else {
            continue;
        };
        if rms_node.args.len() != 1 || rms_node.shape != add.shape {
            continue;
        }
        let src = rms_node.args[0];
        if tree.node(src).shape != add.shape {
            continue;
        }
        let mul_node = tree.node(mul_id);
        if mul_node.term != Term::Stage(Stage::Mul) || mul_node.args.len() != 2 {
            continue;
        }
        let [m0, m1] = [mul_node.args[0], mul_node.args[1]];
        let gain = if m0 == rms_id {
            m1
        } else if m1 == rms_id {
            m0
        } else {
            continue;
        };
        let gain_form = plain(tree.node(gain).form);
        if tree.elements(gain) != width || !is_io_form(gain_form) {
            continue;
        }
        if tree
            .readers_of(rms_id)
            .iter()
            .any(|&u| u != at && u != mul_id)
        {
            continue;
        }
        return Some(RmsInput {
            src,
            gain,
            direct: rms_id,
            gain_bf16: is_bf16(gain_form),
            eps,
            plus_one: true,
        });
    }
    None
}

fn find_rms_input(tree: &Tree, at: T, width: usize) -> Option<RmsInput> {
    if let Some(hit) = match_plus_one_rms(tree, at, width) {
        return Some(hit);
    }
    let stage: sites::Stage = tree.site(at)?;
    let (eps, true) = stage.rms()? else {
        return None;
    };
    let (gain, _) = stage.operand?;
    let gain_form = plain(tree.node(gain).form);
    if stage.width != width
        || tree.elements(gain) != width
        || tree.node(stage.x).shape != tree.node(at).shape
        || !is_io_form(gain_form)
    {
        return None;
    }
    Some(RmsInput {
        src: stage.x,
        gain,
        direct: at,
        gain_bf16: is_bf16(gain_form),
        eps,
        plus_one: false,
    })
}

fn match_glu(tree: &Tree, x_t: T, m: usize, k: usize) -> Option<(T, T, bool)> {
    let node = tree.node(x_t);
    if node.term != Term::Stage(Stage::Mul) || node.args.len() != 2 {
        return None;
    }
    let [a, b] = [node.args[0], node.args[1]];
    for (act_t, val) in [(a, b), (b, a)] {
        if is_output(tree, act_t) || tree.root(act_t) {
            continue;
        }
        let an = tree.node(act_t);
        let sigmoid = match an.term {
            Term::Stage(Stage::Act(Act::Silu)) => false,
            Term::Stage(Stage::Act(Act::Sigmoid)) => true,
            _ => continue,
        };
        let [gate] = an.args.as_slice() else {
            continue;
        };
        if tree.node(*gate).shape != node.shape || tree.node(val).shape != node.shape {
            continue;
        }
        if tree.elements(*gate) != m * k || tree.elements(val) != m * k {
            continue;
        }
        let fg = plain(tree.node(*gate).form);
        let fv = plain(tree.node(val).form);
        if is_io_form(fg) && is_io_form(fv) {
            return Some((*gate, val, sigmoid));
        }
    }
    None
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kname(),
    sizes = [self.m, self.k],
    work = self.m as f64 * self.k as f64 * 4.0,
    guess = GUESS * 0.08,
    order = Order::PerConfig,
    needs = pack_needs(self.mode, self.smem()),
    accepts = (input == 0 && x_accepts(self.gate_bf16, form)) || (input == 1 && x_accepts(self.val_bf16, form)),
    emits = x_accepts(false, form),
    source = nv4_fuse_source_with(self.entry(), self.defs()),
    launches = self.make_launches(step),
    shape = self.grid(),
    load = Some(self.traffic()),
    load_key = load_key((self.m, self.k, self.words, self.mode, self.gate_bf16, self.val_bf16, self.sigmoid)),
)]
struct Nv4PackGlu {
    m: usize,
    k: usize,
    words: usize,
    mode: PackMode,
    scale: Option<f32>,
    gate_bf16: bool,
    val_bf16: bool,
    sigmoid: bool,
}

impl Nv4PackGlu {
    fn kname(&self) -> &'static str {
        pick_mode(
            self.mode,
            "cuda_nvfp4_pack_glu_tiled",
            "cuda_nvfp4_pack_glu_dyn",
            "cuda_nvfp4_pack_glu_bf16",
        )
    }

    fn entry(&self) -> &'static str {
        pick_mode(
            self.mode,
            "tessera_nvfp4_pack_glu_tiled",
            "tessera_nvfp4_pack_glu_dyn",
            "tessera_nvfp4_pack_glu_bf16",
        )
    }

    fn defs(&self) -> Vec<(&'static str, usize)> {
        let mut d = vec![("NV4F_KIND", pick_mode(self.mode, 1, 2, 3))];
        if self.mode == PackMode::DynTiled {
            let trips = self.k.div_ceil(128).div_ceil(8).max(1);
            d.push(("NV4F_TRIPS", trips));
        }
        d
    }

    fn smem(&self) -> usize {
        if self.mode == PackMode::DynTiled {
            32
        } else {
            0
        }
    }

    fn grid(&self) -> Shape {
        match self.mode {
            PackMode::Tiled => {
                let ns = self.k.div_ceil(128);
                let m_pad = self.m.div_ceil(256) * 256;
                Shape::grid(((m_pad * ns).div_ceil(8), 1), 256)
            }
            PackMode::DynTiled => {
                let m_pad = self.m.div_ceil(256) * 256;
                Shape::grid((m_pad, 1), 256)
            }
            PackMode::Bf16Tiled => {
                let nc = self.k / 64;
                let m_pad = self.m.div_ceil(128) * 128;
                Shape::grid(((m_pad * nc * 8).div_ceil(256), 1), 256)
            }
            _ => unreachable!(),
        }
    }

    fn make_launches(&self, step: &Step) -> Vec<Launch> {
        let flags = usize::from(self.gate_bf16)
            | (usize::from(self.val_bf16) << 1)
            | (usize::from(self.sigmoid) << 2);
        let mut launch = Launch::plain(step, &[self.m, self.k, flags], self.grid());
        if let Some(s) = self.scale {
            launch.args.push(Arg::value(&s));
        }
        vec![launch]
    }

    fn traffic(&self) -> Load {
        let eg = if self.gate_bf16 { 2 } else { 4 };
        let ev = if self.val_bf16 { 2 } else { 4 };
        let ctas = match self.grid() {
            Shape::Grid { across, down, .. } => across * down,
            _ => 1,
        };
        let trip = Ops {
            float: 16.0,
            special: 4.0,
            loads: 2.0,
            stores: 1.0,
            fresh: 1.0,
            width: 12.0,
            ..Ops::default()
        };
        Load {
            group: 256,
            threads: ctas * 256,
            group_bytes: self.smem() as f64,
            trips: 1.0,
            trip,
            reads: vec![(self.m * self.k * eg) as f64, (self.m * self.k * ev) as f64],
            written: (self.words * 4) as f64,
            flight: (4 * (eg + ev)) as f64,
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kname(),
    sizes = [self.m, self.k],
    work = self.m as f64 * self.k as f64 * if self.has_post { 9.0 } else { 5.0 },
    guess = GUESS * 0.08,
    order = Order::PerConfig,
    needs = pack_needs(self.mode, self.smem()),
    accepts = self.accepts_input(input, form),
    emits = x_accepts(false, form),
    emits_at = self.emits_output(output, form),
    source = nv4_fuse_source_with(self.entry(), self.defs()),
    launches = self.make_launches(step),
    shape = self.grid(),
    load = Some(self.traffic()),
    load_key = load_key((
        self.m,
        self.k,
        self.words,
        self.mode,
        self.has_post,
        self.post_p1,
        self.next_p1,
        self.write_resid,
        self.bf_mask,
    )),
)]
struct Nv4PackNorm {
    m: usize,
    k: usize,
    words: usize,
    mode: PackMode,
    has_post: bool,
    post_p1: bool,
    next_p1: bool,
    write_resid: bool,
    // bit0=branch/x, bit1=post_w, bit2=resid, bit3=next_w, bit4=out_resid
    bf_mask: u32,
    post_eps: f32,
    next_eps: f32,
    scale: Option<f32>,
}

impl Nv4PackNorm {
    fn kname(&self) -> &'static str {
        if self.has_post {
            pick_mode(
                self.mode,
                "cuda_nvfp4_pack_pna_tiled",
                "cuda_nvfp4_pack_pna_dyn",
                "cuda_nvfp4_pack_pna_bf16",
            )
        } else {
            pick_mode(
                self.mode,
                "cuda_nvfp4_pack_rms_tiled",
                "cuda_nvfp4_pack_rms_dyn",
                "cuda_nvfp4_pack_rms_bf16",
            )
        }
    }

    fn entry(&self) -> &'static str {
        pick_mode(
            self.mode,
            "tessera_nvfp4_pack_pna_tiled",
            "tessera_nvfp4_pack_pna_dyn",
            "tessera_nvfp4_pack_pna_bf16",
        )
    }

    fn accepts_input(&self, input: usize, form: &dyn Stored) -> bool {
        if self.has_post {
            input < 4 && x_accepts((self.bf_mask & (1u32 << input)) != 0, form)
        } else {
            match input {
                0 => x_accepts((self.bf_mask & 1u32) != 0, form),
                1 => x_accepts((self.bf_mask & 8u32) != 0, form),
                _ => false,
            }
        }
    }

    fn emits_output(&self, output: usize, form: &dyn Stored) -> bool {
        match output {
            0 => x_accepts(false, form),
            1 if self.write_resid => x_accepts((self.bf_mask & 16u32) != 0, form),
            _ => true,
        }
    }

    fn defs(&self) -> Vec<(&'static str, usize)> {
        let kind = pick_mode(self.mode, 4, 5, 6);
        let trips = self.k.div_ceil(128).div_ceil(8).max(1);
        let flags = usize::from(self.post_p1)
            | (usize::from(self.next_p1) << 1)
            | (usize::from(self.write_resid) << 2);
        vec![
            ("NV4F_KIND", kind),
            ("NV4F_TRIPS", trips),
            ("NV4F_HAS_POST", usize::from(self.has_post)),
            ("NV4F_FLAGS", flags),
            ("NV4F_BF_MASK", self.bf_mask as usize),
        ]
    }

    fn smem(&self) -> usize {
        32 * (1 + usize::from(self.has_post) + usize::from(self.mode == PackMode::DynTiled))
    }

    fn grid(&self) -> Shape {
        let m_pad = match self.mode {
            PackMode::Bf16Tiled => self.m.div_ceil(128) * 128,
            PackMode::Tiled | PackMode::DynTiled => self.m.div_ceil(256) * 256,
            _ => unreachable!(),
        };
        Shape::grid((m_pad, 1), 256)
    }

    fn make_launches(&self, step: &Step) -> Vec<Launch> {
        let mut args = if self.has_post {
            vec![
                step.read(0),
                step.read(1),
                step.read(2),
                step.read(3),
                step.out_at(0),
                if self.write_resid {
                    step.out_at(1)
                } else {
                    step.out_at(0)
                },
            ]
        } else {
            vec![
                step.read(0),
                step.read(0),
                step.read(0),
                step.read(1),
                step.out_at(0),
                step.out_at(0),
            ]
        };
        args.extend([
            self.m.arg(),
            self.k.arg(),
            self.post_eps.arg(),
            self.next_eps.arg(),
        ]);
        if let Some(s) = self.scale {
            args.push(Arg::value(&s));
        }
        vec![Launch {
            args,
            shape: self.grid(),
        }]
    }

    fn traffic(&self) -> Load {
        let elem = |bit: u32| {
            if (self.bf_mask & (1u32 << bit)) != 0 {
                2
            } else {
                4
            }
        };
        let len = self.m * self.k;
        let reads = if self.has_post {
            vec![
                (len * elem(0)) as f64,
                (self.k * elem(1)) as f64,
                (len * elem(2)) as f64,
                (self.k * elem(3)) as f64,
            ]
        } else {
            vec![(len * elem(0)) as f64, (self.k * elem(3)) as f64]
        };
        let written = (self.words * 4 + if self.write_resid { len * elem(4) } else { 0 }) as f64;
        let trips = self.k.div_ceil(128) as f64 / 8.0;
        let trip = Ops {
            float: trips * if self.has_post { 36.0 } else { 20.0 },
            int: trips * 8.0,
            special: if self.has_post { 2.0 } else { 1.0 },
            loads: trips * if self.has_post { 4.0 } else { 2.0 },
            stores: trips * (1.0 + f64::from(u8::from(self.write_resid))),
            fresh: 0.75,
            width: 12.0,
            shared: if self.has_post { 4.0 } else { 2.0 },
            ..Ops::default()
        };
        Load {
            group: 256,
            threads: self.m * 256,
            group_bytes: self.smem() as f64,
            trips: 1.0,
            trip,
            reads,
            written,
            flight: (4 * (elem(0) + if self.has_post { elem(2) } else { 0 })) as f64,
        }
    }
}

/// Builds a fused pack draft absorbing GLU, PNA, or RMSNorm.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_fused_pack(
    tree: &Tree,
    at: T,
    x_t: T,
    m: usize,
    k: usize,
    mode: PackMode,
    words: usize,
    scale: Option<f32>,
) -> Option<Draft> {
    if !matches!(
        mode,
        PackMode::Tiled | PackMode::DynTiled | PackMode::Bf16Tiled
    ) {
        return None;
    }
    if m == 0 || !k.is_multiple_of(64) || is_output(tree, x_t) || tree.elements(x_t) != m * k {
        return None;
    }

    // 1) GLU: val * act(gate) -> Pack
    if let Some((gate, val, sigmoid)) = match_glu(tree, x_t, m, k)
        && (mode != PackMode::DynTiled || k <= FUSE_REG_MAX_K)
    {
        let kernel = Nv4PackGlu {
            m,
            k,
            words,
            mode,
            scale,
            gate_bf16: is_bf16(plain(tree.node(gate).form)),
            val_bf16: is_bf16(plain(tree.node(val).form)),
            sigmoid,
        };
        check_grid(kernel.grid())?;
        return Some(Draft::new(kernel, [gate, val], words));
    }

    // 2) post_norm_add_norm -> Pack (or 3) plain rms_norm -> Pack)
    if k > FUSE_REG_MAX_K {
        return None;
    }
    let next_ns = find_rms_input(tree, x_t, k)?;
    let add_at = next_ns.src;
    let direct = next_ns.direct;
    let no_early_add_use = !((add_at.0 + 1)..at.0)
        .map(T)
        .any(|u| u != direct && tree.node(u).args.contains(&add_at));
    if no_early_add_use
        && tree.node(add_at).term == Term::Stage(Stage::Add)
        && tree.node(add_at).args.len() == 2
        && tree.node(add_at).shape == tree.node(x_t).shape
    {
        let [a, b] = [tree.node(add_at).args[0], tree.node(add_at).args[1]];
        if a != b
            && tree.node(a).shape == tree.node(add_at).shape
            && tree.node(b).shape == tree.node(add_at).shape
            && let Some((resid, post_ns)) = [(a, b), (b, a)].into_iter().find_map(|(r, p)| {
                if is_output(tree, p) || tree.root(p) {
                    return None;
                }
                let ps = find_rms_input(tree, p, k)?;
                Some((r, ps))
            })
        {
            let fb = plain(tree.node(post_ns.src).form);
            let fr = plain(tree.node(resid).form);
            let fout = writable(tree.node(add_at).form);
            if [fb, fr, fout].into_iter().all(is_io_form) {
                let keep_resid =
                    is_output(tree, add_at) || tree.readers_of(add_at).iter().any(|&u| u != direct);
                let bf_mask = u32::from(is_bf16(fb))
                    | (u32::from(post_ns.gain_bf16) << 1)
                    | (u32::from(is_bf16(fr)) << 2)
                    | (u32::from(next_ns.gain_bf16) << 3)
                    | (u32::from(is_bf16(fout)) << 4);
                let kernel = Nv4PackNorm {
                    m,
                    k,
                    words,
                    mode,
                    has_post: true,
                    post_p1: post_ns.plus_one,
                    next_p1: next_ns.plus_one,
                    write_resid: keep_resid,
                    bf_mask,
                    post_eps: post_ns.eps,
                    next_eps: next_ns.eps,
                    scale,
                };
                check_grid(kernel.grid())?;
                let mut draft = Draft::new(
                    kernel,
                    [post_ns.src, post_ns.gain, resid, next_ns.gain],
                    words,
                );
                if keep_resid {
                    draft = draft.also(add_at, m * k);
                }
                return Some(draft);
            }
        }
    }

    // 3) Plain rms_norm -> Pack
    let fx = plain(tree.node(next_ns.src).form);
    if !is_io_form(fx) {
        return None;
    }
    let bf_mask = u32::from(is_bf16(fx)) | (u32::from(next_ns.gain_bf16) << 3);
    let kernel = Nv4PackNorm {
        m,
        k,
        words,
        mode,
        has_post: false,
        post_p1: false,
        next_p1: next_ns.plus_one,
        write_resid: false,
        bf_mask,
        post_eps: 0.0,
        next_eps: next_ns.eps,
        scale,
    };
    check_grid(kernel.grid())?;
    Some(Draft::new(kernel, [next_ns.src, next_ns.gain], words))
}
