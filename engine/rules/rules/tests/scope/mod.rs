#![allow(dead_code)]
use tessera_graph::{DimExpr, DimName, DimName::Rows, Graph, Op, View};
use tessera_lower::{Device, Plan, Step, lower};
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
