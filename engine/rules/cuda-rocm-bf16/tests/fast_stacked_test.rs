//! Live CUDA parity of fast_stacked over int8 group forms.
use tessera_cuda_rocm_bf16 as _;
use tessera_graph::DType::F32;
use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Compute, Device, Pins, lower};
use tessera_rule_cases::cases;
use tessera_rule_cases::testing::cuda::{cuda_runner, pack_wt as packed_weight};
use tessera_rule_cases::testing::dense::{parity, same};
use tessera_rule_cases::testing::scope::Case;
use tessera_rule_cases::testing::stacked::stacked_graph;
use tessera_testkit::{Noise, graphs};
#[test]
fn fast_stacked_int8_parity() {
    let Some((set, _)) = cuda_runner() else {
        return;
    };
    let mut rng = Noise(0x1864_57AC);
    for fname in ["int8_g16", "q8_0", "int8_g64", "int8_g128"] {
        let form = tessera_lower::form::named(fname).unwrap();
        for (sw, rows, bf16) in cases![
            (true, 1u64, true); (true, 64, false); (true, 64, true); (false, 1, false);
            (false, 8, true); (false, 64, true)
        ] {
            let b = [4, 32][usize::from((rows, bf16, fname) == (64, true, "int8_g64"))];
            let (n, k) = if sw { (512, 192) } else { (256, 512) };
            let g = stacked_graph((b, n, k, k, 0, sw, false, !sw, F32));
            let io = if bf16 { BF16_FORM } else { F32_FORM };
            let dev = Device::guess(&set)
                .pinned(Pins::all(form).activations(io))
                .with_compute(Compute::Bf16);
            let p = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            let rules: Vec<&str> = p.steps.iter().map(|s| s.rule).collect();
            let hit = rules.contains(&"fast_stacked");
            assert!(hit, "{fname} sw={sw} r={rows} rules={rules:?}");
            let (wr, wc) = if sw { (k, n) } else { (n, k) };
            let w = packed_weight(form, vec![(b * wr) as usize, wc as usize], &mut rng);
            let x = same(vec![b as usize, rows as usize, k as usize], 0.5, &mut rng);
            let (cos, _) = parity(&set, p, &g, &[w], &[x], bf16);
            assert!(cos > 0.9999, "{fname} sw={sw} r={rows} bf16={bf16}: {cos}");
        }
    }
}
#[test]
fn fast_stacked_scope() {
    let g = graphs::blocks(&[Dim::bounded(Rows, 64)], [16, 128, 512]);
    let cs = ["sm_120", "sm_121"];
    for (nm, blk) in [
        ("fast_stacked_wide", "ST_WIDE_BLK"),
        ("fast_stacked_lanes", "ST_TC_BLK"),
    ] {
        let c = Case(&g, "bf16", "fast_stacked", nm);
        let sp = format!("{nm}:min_blocks=2,rows=8..8,chip=sm_120");
        let (r8, r4) = ([(Rows, 8)], [(Rows, 4)]);
        c.check(&r8, &r4, cs, &sp, &format!("#define {blk} 2"));
        let t64 = format!("{nm}:tiled64_min_rows=8,rows=16..16,chip=sm_120");
        c.check(&[(Rows, 16)], &[(Rows, 12)], cs, &t64, "");
    }
}
