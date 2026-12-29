use std::collections::HashMap;
use std::path::PathBuf;

use super::{
    BankMeta, DFL_RUNTIME_INPUTS, DflSlot, HeadOutput, HeadSlot, PLE_ROW_BYTES, PleCache,
    VER_HEAD_INPUTS, classify_head, decode_head, f32_to_bf16, finish_reason, plan_dfl_inputs,
    plan_ver_head,
};
use tessera_gpukit::ax8860::IoSpec;

fn spec(name: &str, bytes: u64, shape: &[i32]) -> IoSpec {
    IoSpec {
        name: name.to_string(),
        bytes,
        shape: shape.to_vec(),
    }
}

fn bank(bytes: u64) -> BankMeta {
    BankMeta {
        path: PathBuf::from("banks.bin"),
        offset: 0,
        bytes,
    }
}

#[test]
fn ple_cache_eviction() {
    let mut cache = PleCache::new(2);
    let mut loads = 0usize;
    let fill = |rid: u64, dst: &mut [u8; PLE_ROW_BYTES], count: &mut usize| -> Result<(), ()> {
        *count += 1;
        dst.fill(0);
        // Scale 1.0 in f16 and value rid in lane 0.
        dst[0] = 0x00;
        dst[1] = 0x3c;
        dst[2] = rid as u8;
        Ok(())
    };

    let r1 = *cache
        .get_or_load(1, |id, b| fill(id, b, &mut loads))
        .unwrap();
    assert_eq!(&r1[0..2], &f32_to_bf16(1.0));
    let _ = cache
        .get_or_load(2, |id, b| fill(id, b, &mut loads))
        .unwrap();
    // Touch row 1 again so clock sweeps row 2 first.
    let r1_hit = *cache
        .get_or_load(1, |id, b| fill(id, b, &mut loads))
        .unwrap();
    assert_eq!(r1_hit, r1);
    assert_eq!(
        (cache.hits(), cache.misses(), cache.len(), loads),
        (1, 2, 2, 2)
    );

    let _ = cache
        .get_or_load(3, |id, b| fill(id, b, &mut loads))
        .unwrap();
    assert_eq!(cache.len(), 2);
    let _ = cache
        .get_or_load(1, |id, b| fill(id, b, &mut loads))
        .unwrap();
    assert_eq!((cache.hits(), loads), (2, 3));
    let _ = cache
        .get_or_load(2, |id, b| fill(id, b, &mut loads))
        .unwrap();
    assert_eq!(loads, 4);

    let mut disabled = PleCache::new(0);
    let r5 = *disabled
        .get_or_load(5, |id, b| fill(id, b, &mut loads))
        .unwrap();
    assert_eq!(&r5[0..2], &f32_to_bf16(5.0));
    assert!(disabled.is_empty());
}

#[test]
fn ver_head_binding() {
    let specs: Vec<IoSpec> = VER_HEAD_INPUTS
        .iter()
        .enumerate()
        .map(|(i, n)| spec(n, (i as u64 + 1) * 128, &[]))
        .collect();
    let mut banks = HashMap::new();
    for (i, n) in VER_HEAD_INPUTS.iter().enumerate().take(9).skip(2) {
        banks.insert((*n).to_string(), bank((i as u64 + 1) * 128));
    }
    let shared = HashMap::new();
    let mut pack = HashMap::new();

    // Missing screening banks must fail loudly with exact names.
    let err = plan_ver_head(&specs, &shared, &pack, &banks, 4096).unwrap_err();
    for name in &VER_HEAD_INPUTS[9..] {
        assert!(err.contains(name), "missing {name} in error: {err}");
    }

    // Wrong size on a screening bank must fail loudly.
    for (i, n) in VER_HEAD_INPUTS.iter().enumerate().skip(9) {
        pack.insert((*n).to_string(), bank((i as u64 + 1) * 128));
    }
    pack.get_mut("w_scr").unwrap().bytes = 64;
    let sz_err = plan_ver_head(&specs, &shared, &pack, &banks, 4096).unwrap_err();
    assert!(sz_err.contains("w_scr"));

    // Exact match succeeds for all 15 slots.
    pack.get_mut("w_scr").unwrap().bytes = 12 * 128;
    let plan = plan_ver_head(&specs, &shared, &pack, &banks, 4096).unwrap();
    assert_eq!(plan.len(), 15);
    assert_eq!(plan[0], HeadSlot::LoopOut);
    assert_eq!(plan[1], HeadSlot::Scratch(256));
    assert!(matches!(plan[9], HeadSlot::Bank { ref name, .. } if name == "b_proj"));
}

#[test]
fn dfl_and_head_decode() {
    let mut specs: Vec<IoSpec> = (0..DFL_RUNTIME_INPUTS)
        .map(|i| spec(&format!("rt_{i}"), 256, &[]))
        .collect();
    specs.push(spec("b_proj", 512, &[]));
    specs.push(spec("perm_table", 1024, &[]));

    let mut dfl_pack = HashMap::new();
    dfl_pack.insert("b_proj".to_string(), bank(512));
    let empty = HashMap::new();
    let mut shared = HashMap::new();
    let err = plan_dfl_inputs(
        &specs,
        DFL_RUNTIME_INPUTS,
        &dfl_pack,
        &empty,
        &shared,
        &empty,
    )
    .unwrap_err();
    assert!(err.contains("perm_table"));

    shared.insert("perm_table".to_string(), (0x1000, 1024));
    let plan = plan_dfl_inputs(
        &specs,
        DFL_RUNTIME_INPUTS,
        &dfl_pack,
        &empty,
        &shared,
        &empty,
    )
    .unwrap();
    assert_eq!(plan[0], DflSlot::Runtime(256));
    assert_eq!(plan[10], DflSlot::Shared(0x1000));

    let id_spec = spec("tok_ids", 32, &[8]);
    let kind = classify_head(&id_spec, true, 248_320).unwrap();
    assert_eq!(kind, HeadOutput::TokenIds { count: 8, width: 4 });
    let mut raw = Vec::new();
    for id in [10i32, 20, 30, 40, 50, 60, 70, 80] {
        raw.extend_from_slice(&id.to_le_bytes());
    }
    assert_eq!(
        decode_head(kind, &raw).unwrap(),
        vec![10, 20, 30, 40, 50, 60, 70, 80]
    );

    let bf16_spec = spec("logits", 2 * 4 * 2, &[2, 4]);
    let bf16_kind = classify_head(&bf16_spec, true, 4).unwrap();
    assert_eq!(bf16_kind, HeadOutput::LogitsBf16 { rows: 2, vocab: 4 });
    let mut bf16_raw = Vec::new();
    for v in [0.1f32, 3.5, 1.0, -2.0, -5.0, -1.0, 2.0, 9.0] {
        bf16_raw.extend_from_slice(&f32_to_bf16(v));
    }
    assert_eq!(decode_head(bf16_kind, &bf16_raw).unwrap(), vec![1, 3]);
    assert_eq!(finish_reason(true), "stop");
    assert_eq!(finish_reason(false), "length");
}
