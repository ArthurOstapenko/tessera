use super::cuda::cuda_plat;
use super::dense::fixed_meta;
use tessera_graph::{DimExpr, DimName, DimName::Rows, Graph, Op, View};
use tessera_lower::form::named;
use tessera_lower::{Compute, Device, Pins, Plan, Shape, Step, lower};
fn sub(e: &mut DimExpr, v: u64) {
    match e {
        DimExpr::Dim(Rows) => *e = DimExpr::Const(v),
        DimExpr::Mul(a, b) | DimExpr::Add(a, b) => (sub(a, v), sub(b, v)).0,
        _ => {}
    }
}
pub fn pair(mut g: Graph, l: u64, d: &[(DimName, u64)], dev: &Device, k: &str) -> [Plan; 2] {
    for n in &mut g.nodes {
        n.ty.shape.0.iter_mut().for_each(|e| sub(e, l));
        match &mut n.op {
            Op::View(View::Reshape(s)) => s.0.iter_mut().for_each(|e| sub(e, l)),
            Op::View(View::Expand { to, .. }) => sub(to, l),
            _ => {}
        }
    }
    for p in g.entries.iter_mut().flat_map(|e| &mut e.inputs) {
        p.ty.shape.0.iter_mut().for_each(|x| sub(x, l));
    }
    let c = &dev.platform.arch;
    let t = if c.is_empty() { "" } else { ",chip=" };
    [d.last().unwrap().1, l].map(|v| {
        let mut x = dev.clone();
        x.knobs.parse(&format!("{k},rows={v}..{v}{t}{c}")).unwrap();
        lower(&g, 0, d, &x).unwrap()
    })
}
pub fn step<'a>(p: &'a Plan, n: &str) -> &'a Step {
    p.steps.iter().find(|s| s.rule == n).unwrap()
}
pub fn off(g: Graph, l: u64, r: u64, d: &Device, k: &str, n: &str) {
    let [a, b] = pair(g, l, &[(Rows, r)], d, k);
    let r0 = k.split(':').next().unwrap();
    let h = |s: &Step| (n.is_empty() && s.rule == r0) || s.kernel.name() == n;
    assert!(!a.steps.iter().any(h) && b.steps.iter().any(h));
}
pub fn gt(g: Graph, d: &Device, k: &str, w: [usize; 2]) {
    let r = k.split(':').next().unwrap();
    let p = pair(g, 2, &[(Rows, 16)], d, k);
    assert_eq!(p.map(|p| step(&p, r).kernel.needs().group_threads), w);
}
pub fn dev_with(arch: &str, bw: f64, pin: &str, rule: &str, spec: &str, c: Compute) -> Device {
    let mut d = Device::default()
        .on(cuda_plat(arch, 48, bw, 99 * 1024))
        .pinned(Pins::all(named(pin).unwrap()))
        .with_compute(c);
    if !rule.is_empty() {
        d = d.favoring(rule);
    }
    for part in spec.split(';').filter(|s| !s.is_empty()) {
        d.knobs.parse(part).unwrap();
    }
    d
}
pub fn dev(arch: &str, bw: f64, pin: &str, rule: &str, spec: &str) -> Device {
    dev_with(arch, bw, pin, rule, spec, Compute::Exact)
}
pub struct Case<'a>(pub &'a Graph, pub &'a str, pub &'a str, pub &'a str);
impl Case<'_> {
    pub fn info_c(
        &self,
        sz: &[(DimName, u64)],
        arch: &str,
        sp: &str,
        c: Compute,
    ) -> (Option<u64>, Shape, String) {
        let p = lower(self.0, 0, sz, &dev_with(arch, 273e9, self.1, self.2, sp, c)).unwrap();
        let s = p.steps.iter().find(|s| s.kernel.name() == self.3).unwrap();
        let meta = fixed_meta(s).1.to_owned();
        (s.kernel.load_key(), s.launches()[0].shape, meta)
    }
    pub fn check_c(
        &self,
        h: &[(DimName, u64)],
        m: &[(DimName, u64)],
        cs: [&str; 2],
        sp: &str,
        sub: &str,
        c: Compute,
    ) -> Shape {
        let (b, t) = (self.info_c(h, cs[0], "", c), self.info_c(h, cs[0], sp, c));
        assert_ne!(b.0, t.0);
        assert!(sub.is_empty() || t.2.contains(sub));
        assert_eq!(self.info_c(h, cs[1], "", c), self.info_c(h, cs[1], sp, c));
        assert_eq!(self.info_c(m, cs[0], "", c), self.info_c(m, cs[0], sp, c));
        t.1
    }
    pub fn check(
        &self,
        h: &[(DimName, u64)],
        m: &[(DimName, u64)],
        cs: [&str; 2],
        sp: &str,
        sub: &str,
    ) -> Shape {
        self.check_c(h, m, cs, sp, sub, Compute::Exact)
    }
}
