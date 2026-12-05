//! The pick check and the parity check of one case.

use crate::testing::case::{Case, Want};
use tessera_graph::DimName::Rows;
use tessera_graph::Graph;
use tessera_interp::{Tensor, run};
use tessera_lower::{Device, Plan, Settings, Source, lower};
use tessera_run::open;
use tessera_testkit::{Noise, fill, max_abs_diff, weights};

/// Lowers on the case's mock. Returns the rule that won.
pub fn pick(case: &Case, g: &Graph) -> Result<Option<&'static str>, String> {
    let plan = plan_for(case, g, &case.mock()?)?;
    match &case.want {
        Want::Pick { kernel, entry } => match find(&plan, kernel, entry) {
            Some(rule) => Ok(Some(rule)),
            None => Err(format!("wants {kernel} {entry}, {}", listing(&plan))),
        },
        Want::Decline(prefix) => {
            for step in &plan.steps {
                if let Source::Fixed { entry, .. } = step.kernel.source()
                    && entry.starts_with(prefix.as_str())
                {
                    return Err(format!("{prefix}* must be absent, {}", listing(&plan)));
                }
            }
            Ok(None)
        }
    }
}

/// Parity on each matching run. Returns the run count.
pub fn parity(case: &Case, g: &Graph, runs: &[Settings]) -> Result<usize, String> {
    let Want::Pick { kernel, entry } = &case.want else {
        return match case.tol {
            Some(_) => Err("a decline must not have a tol".into()),
            None => Ok(0),
        };
    };
    let tol = case.tol.ok_or("a pick needs a tol")?;
    let mut done = 0;
    let mut feeds: Option<Feeds> = None;
    for settings in runs {
        if settings.backend.name() != case.backend() {
            continue;
        }
        let dev = case.tune(Device::guess(settings))?;
        let plan = plan_for(case, g, &dev)?;
        if find(&plan, kernel, entry).is_none() {
            return Err(format!("live wants {kernel} {entry}, {}", listing(&plan)));
        }
        if feeds.is_none() {
            feeds = Some(feed(case, g)?);
        }
        let Feeds { ws, inputs, want } = feeds.as_ref().expect("feeds set above");
        let mut exe = open(plan, settings).map_err(|e| format!("open: {e}"))?;
        for (i, w) in ws.iter().enumerate() {
            exe.load(i as u32, w.view())
                .map_err(|e| format!("load: {e}"))?;
        }
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = exe.run(&views).map_err(|e| format!("run: {e}"))?;
        if got.len() != want.len() {
            return Err(format!("{} outputs, want {}", got.len(), want.len()));
        }
        for (i, (g_out, w_out)) in got.iter().zip(want).enumerate() {
            let diff = max_abs_diff(floats(g_out)?, floats(w_out)?);
            if diff.is_nan() || diff >= tol {
                return Err(format!("output {i} off by {diff:e}, tol {tol:e}"));
            }
        }
        done += 1;
    }
    Ok(done)
}

fn plan_for(case: &Case, g: &Graph, dev: &Device) -> Result<Plan, String> {
    lower(g, 0, &[(Rows, case.rows)], dev).map_err(|e| format!("lower: {e}"))
}

/// The rule of the step with `kernel` and `entry`.
fn find(plan: &Plan, kernel: &str, entry: &str) -> Option<&'static str> {
    for step in &plan.steps {
        if step.kernel.name() != kernel {
            continue;
        }
        if let Source::Fixed { entry: e, .. } = step.kernel.source()
            && e == entry
        {
            return Some(step.rule);
        }
    }
    None
}

/// Each step as `kernel entry`, for failure text.
fn listing(plan: &Plan) -> String {
    let mut parts = Vec::new();
    for step in &plan.steps {
        let entry = match step.kernel.source() {
            Source::Fixed { entry, .. } => entry,
            _ => "-",
        };
        parts.push(format!("{} {entry}", step.kernel.name()));
    }
    format!("plan has [{}]", parts.join(", "))
}

/// Weights, inputs and the interpreter's outputs.
struct Feeds {
    ws: Vec<Tensor>,
    inputs: Vec<Tensor>,
    want: Vec<Tensor>,
}

/// Feeds drawn from a seed of the case name.
fn feed(case: &Case, g: &Graph) -> Result<Feeds, String> {
    let mut noise = Noise(seed(&case.name));
    let ws = weights(g, &mut noise);
    let sizes = [(Rows, case.rows)];
    let mut inputs = Vec::new();
    for port in &g.entries[0].inputs {
        inputs.push(fill(g, &port.ty, &sizes, &mut noise).ok_or("an unsized input")?);
    }
    let want = run(g, &ws, 0, &inputs).map_err(|e| format!("interp: {e}"))?;
    Ok(Feeds { ws, inputs, want })
}

fn floats(t: &Tensor) -> Result<&[f32], String> {
    t.floats().map_err(|e| format!("output: {e}"))
}

/// FNV-1a over the case name.
fn seed(name: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in name.bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    h
}
