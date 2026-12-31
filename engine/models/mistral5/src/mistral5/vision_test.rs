use super::vision::{MERGED, VisionConfig, vision_program};
use super::{Config, Moe, program, stepper, stepper_host_embed};
use tessera_graph::{Parts, PathSeg, Role, verify};
use tessera_graph_passes::{MoeShard, shard_mode};
use tessera_interp::{Store, Tensor as T, run, run_kept, run_parts};
use tessera_lower::{Device, Pins, Platform, form::BF16_FORM, lower};
use tessera_models_core::keys::{Keys, Offered};
use tessera_rules as _;
use tessera_testkit::{Noise, max_abs_diff, weights};
use tessera_trace::Linear;

const NANO_JSON: &str = r#"{"dim":3072,"norm_eps":1e-5,"vision_encoder":{"hidden_size":2048,"num_channels":3,"image_size":1540,"max_image_size":1540,"patch_size":14,"rope_theta":10000.0,"intermediate_size":6144,"num_hidden_layers":30,"num_attention_heads":16,"mm_projector_id":"patch_merge","spatial_merge_size":2,"add_pre_mm_projector_layer_norm":true,"adapter_bias":false,"projector_gelu_tanh_approximate":true,"image_token_id":10,"image_break_token_id":12,"image_end_token_id":13}}"#;

fn wshape(g: &tessera_graph::Graph, path: &str) -> Vec<u64> {
    let w = g.weights.iter().find(|w| PathSeg::dotted(&w.path) == path);
    let sh = &w.unwrap().ty.shape.0;
    sh.iter()
        .map(|d| d.value(&g.dims, &|_| None).unwrap())
        .collect()
}

#[test]
fn vision_and_multimodal() {
    let parse = |j: &str, m| {
        let off = [Offered::parse("p", j).unwrap()];
        let mut k = Keys::new(&off);
        let c = VisionConfig::read(&mut k, m);
        (k.finish().unwrap(), c).1
    };
    assert!(parse(r#"{"dim":3072}"#, 0).is_none());
    let nano = parse(NANO_JSON, 0).unwrap();
    let fvec = |t: &T| t.floats().unwrap().to_vec();
    let (g, fg) = (
        vision_program::<Linear>(&nano),
        vision_program::<Linear>(&parse(&NANO_JSON.replace("3072", "5632"), 1024).unwrap()),
    );
    assert!(verify(&g).is_ok() && verify(&fg).is_ok());
    assert_eq!(
        (nano.max_merged, g.weights.len(), fg.weights.len()),
        (3025, 276, 276)
    );
    assert_eq!(
        (wshape(&g, "patch_conv"), wshape(&g, "patch_merger")),
        (vec![2048, 588], vec![2048, 8192])
    );
    assert_eq!(
        (wshape(&g, "adapter_in"), wshape(&fg, "adapter_in")),
        (vec![3072, 2048], vec![5632, 2048])
    );
    let vg = vision_program::<Linear>(&VisionConfig::small());
    let p = Platform::preset("cuda", "sm_121").unwrap();
    let dev = Device::default().on(p).pinned(Pins::all(BF16_FORM));
    for d in [&Device::default(), &dev] {
        assert!(!lower(&vg, 0, &[(MERGED, 4)], d).unwrap().steps.is_empty());
    }

    let mut vc = Config::mistral5_small();
    (vc.multimodal, vc.tree_verify, vc.stack.ffn) = (true, true, 512);
    let mut tc = vc.clone();
    (tc.multimodal, tc.tree_verify) = (false, false);
    let (ft, fv) = (program::<Moe>(&tc), program::<Moe>(&vc));
    let (sv, sp) = (stepper::<Moe>(&vc), stepper_host_embed::<Moe>(&vc));
    for gr in [&fv, &sv, &sp] {
        assert!(verify(gr).is_ok() && gr.entries[0].inputs.iter().any(|p| p.role == Role::Visual));
    }
    let (dw, hid) = (weights(&ft, &mut Noise(23)), vc.stack.hidden as usize);
    let (tk, ps) = (vec![3u32, 10, 10, 7], vec![0u32, 1, 2, 3]);
    let t0 = [
        T::u32(vec![1, 4], tk.clone()),
        T::u32(vec![1, 4], ps.clone()),
    ];
    let t_out = fvec(&run(&ft, &dw, 0, &t0).unwrap()[0]);
    let pass = [
        t0[0].clone(),
        t0[1].clone(),
        T::f32(vec![1, 4, hid], vec![0.0; 4 * hid]),
        T::f32(vec![1, 4, 1], vec![1.0; 4]),
    ];
    assert_eq!(
        max_abs_diff(
            &t_out,
            run(&fv, &dw, 0, &pass).unwrap()[0].floats().unwrap()
        ),
        0.0
    );
    let mut vd = vec![0.0f32; 4 * hid];
    for (i, v) in vd[hid..3 * hid].iter_mut().enumerate() {
        *v = if i % 2 == 0 { 0.8 } else { -0.6 };
    }
    let vm = vec![1.0f32, 0.0, 0.0, 1.0];
    let fin = [
        t0[0].clone(),
        t0[1].clone(),
        T::f32(vec![1, 4, hid], vd.clone()),
        T::f32(vec![1, 4, 1], vm.clone()),
    ];
    let f_out = fvec(&run(&fv, &dw, 0, &fin).unwrap()[0]);
    let (mut s0, mut s1) = (Store::default(), Store::default());
    let s_in = [
        T::u32(vec![4], tk.clone()),
        T::u32(vec![4], ps),
        T::u32(vec![4], vec![0; 4]),
        T::f32(vec![4, hid], vd),
        T::f32(vec![4, 1], vm),
    ];
    let s_out = fvec(&run_kept(&sv, &dw, &mut s0, 0, &s_in).unwrap()[1]);
    let emb = dw[0].floats().unwrap();
    let ple: Vec<f32> = tk
        .iter()
        .flat_map(|&i| &emb[i as usize * hid..][..hid])
        .copied()
        .collect();
    let h_in = [
        s_in[0].clone(),
        s_in[1].clone(),
        s_in[2].clone(),
        T::f32(vec![4, hid], ple),
        s_in[3].clone(),
        s_in[4].clone(),
    ];
    let h_out = fvec(&run_kept(&sp, &dw[1..], &mut s1, 0, &h_in).unwrap()[1]);
    assert!(max_abs_diff(&t_out, &f_out) > 1e-3 && max_abs_diff(&f_out, &s_out) < 1e-4);
    assert_eq!(max_abs_diff(&s_out, &h_out), 0.0);
    let sh = shard_mode(&fv, &Parts::even(2), &|_, _, _, _| true, MoeShard::Tp).unwrap();
    let tp = run_parts(&sh.graph, &dw, 0, &fin, &Parts::even(2)).unwrap();
    assert!(max_abs_diff(tp[0].floats().unwrap(), &f_out) < 1e-4);
}
