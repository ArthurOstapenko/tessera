//! Unit tests for fast merge exactness and parallel compaction parity.

use crate::bounded_compact::{HeadPool, dot_f32, merge_head_loaded};
use crate::bounded_io_test::{
    CAP, fill_frame, fixture, lcg_vec, rope, runner, same, small_cfg, states,
};
use crate::bounded_kv::BoundedKvMode;
use tessera_graph::{Pairs, Role};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load};
use tessera_testkit::max_abs_diff;

#[test]
fn merge_head_exact() {
    let (m_sz, h, d) = (128usize, 64usize, 64usize);
    for (r_nbr, gate) in [(4usize, None), (8usize, Some(0.15f32))] {
        let mut cfg = small_cfg(BoundedKvMode::Merge);
        (cfg.merged, cfg.slack, cfg.r_nbr, cfg.weight_penalty) = (m_sz, h, r_nbr, 0.05);
        cfg.cos_norm_gate = gate;
        let mut fast = HeadPool::new(m_sz, d, d);
        (fast.keys, fast.vals) = (lcg_vec(1, m_sz * d), lcg_vec(2, m_sz * d));
        fast.pos_true = (0..m_sz).map(|i| (64 + i) as f32).collect();
        let (mut rk, mut rv) = (fast.keys.clone(), fast.vals.clone());
        let (mut rw, mut rp) = (fast.weight.clone(), fast.pos_true.clone());
        for round in 0..3usize {
            let bk = lcg_vec(10 + round as u64 * 2, h * d);
            let bv = lcg_vec(11 + round as u64 * 2, h * d);
            let pos0 = 64 + m_sz + round * h;
            fast.keys.truncate(m_sz * d);
            fast.keys.extend_from_slice(&bk);
            fast.vals.truncate(m_sz * d);
            fast.vals.extend_from_slice(&bv);
            merge_head_loaded(&mut fast, pos0, &cfg);
            let mut n = m_sz + h;
            let (mut k, mut v) = ([rk.as_slice(), &bk].concat(), [rv.as_slice(), &bv].concat());
            let (mut w, mut p) = (rw.clone(), rp.clone());
            w.resize(n, 1.0);
            p.extend((0..h).map(|r| (pos0 + r) as f32));
            while n > m_sz {
                let nrm = |s: &[f32]| dot_f32(s, s).sqrt();
                let norms: Vec<f32> = (0..n).map(|i| nrm(&k[i * d..(i + 1) * d])).collect();
                let mut unit = vec![0.0f32; n * d];
                for i in 0..n {
                    if norms[i] > 1e-12 {
                        let inv = norms[i].recip();
                        for t in 0..d {
                            unit[i * d + t] = k[i * d + t] * inv;
                        }
                    }
                }
                let mut cands = Vec::new();
                for i in 0..n {
                    for j in (i + 1)..(i + 1 + r_nbr).min(n) {
                        let cos = dot_f32(&unit[i * d..(i + 1) * d], &unit[j * d..(j + 1) * d]);
                        let sc = cos - cfg.weight_penalty * (w[i] + w[j]).ln();
                        cands.push((sc, cos, i as u32, j as u32));
                    }
                }
                cands.sort_unstable_by(|a, b| {
                    b.0.total_cmp(&a.0).then(a.2.cmp(&b.2)).then(a.3.cmp(&b.3))
                });
                let (mut used, mut rem, need, mut merged) =
                    (vec![false; n], vec![false; n], n - m_sz, 0);
                for &(_, cos_ij, iu, ju) in &cands {
                    let (i, j) = (iu as usize, ju as usize);
                    if merged == need || used[i] || used[j] {
                        continue;
                    }
                    (used[i], used[j], rem[j], merged) = (true, true, true, merged + 1);
                    let w_sum = w[i] + w[j];
                    let (wi, wj) = (w[i] / w_sum, w[j] / w_sum);
                    for t in 0..d {
                        k[i * d + t] = wi * k[i * d + t] + wj * k[j * d + t];
                        v[i * d + t] = wi * v[i * d + t] + wj * v[j * d + t];
                    }
                    if gate.is_some_and(|gt| cos_ij >= gt) {
                        let cur = dot_f32(&k[i * d..(i + 1) * d], &k[i * d..(i + 1) * d]).sqrt();
                        if cur > 1e-12 {
                            let s = (wi * norms[i] + wj * norms[j]) / cur;
                            k[i * d..(i + 1) * d].iter_mut().for_each(|x| *x *= s);
                        }
                    }
                    (p[i], w[i]) = (wi * p[i] + wj * p[j], w_sum);
                }
                let mut ord: Vec<usize> = (0..n).filter(|&i| !rem[i]).collect();
                ord.sort_unstable_by(|&a, &b| p[a].total_cmp(&p[b]).then(a.cmp(&b)));
                let take = |s: &[f32]| -> Vec<f32> {
                    ord.iter()
                        .flat_map(|&i| &s[i * d..(i + 1) * d])
                        .copied()
                        .collect()
                };
                (k, v) = (take(&k), take(&v));
                w = ord.iter().map(|&i| w[i]).collect();
                p = ord.iter().map(|&i| p[i]).collect();
                n = ord.len();
            }
            (rk, rv, rw, rp) = (k, v, w, p);
            assert!(max_abs_diff(&fast.keys, &rk) < 1e-5 && max_abs_diff(&fast.vals, &rv) < 1e-5);
            assert_eq!((&fast.weight, &fast.pos_true), (&rw, &rp));
        }
    }
}

#[test]
fn parallel_serial_exact() {
    let specs = [
        (Some(rope((0, 16, 8), 1e4, Pairs::Halves)), false),
        (Some(rope((0, 8, 4), 1e7, Pairs::Halves)), false),
        (Some(rope((0, 16, 4), 1e6, Pairs::Halves)), false),
        (Some(rope((0, 16, 8), 5e5, Pairs::Adjacent)), false),
        (Some(rope((8, 8, 4), 1e7, Pairs::Halves)), true),
        (None, true),
    ];
    type Case = (BoundedKvMode, &'static dyn Load, bool, f32, Option<f32>);
    let cases: [Case; 5] = [
        (BoundedKvMode::Streaming, F32_FORM, true, 0.0, None),
        (BoundedKvMode::Streaming, FP8_FORM, false, 0.0, None),
        (BoundedKvMode::Merge, F32_FORM, true, 0.0, None),
        (BoundedKvMode::Merge, BF16_FORM, false, 0.05, Some(0.2)),
        (BoundedKvMode::Merge, FP8_FORM, false, 0.0, None),
    ];
    for (mode, form, mapped, wp, gate) in cases {
        let (plan, mut bplan) = fixture(mode, form, (CAP, 4, 16), &specs);
        (bplan.config.weight_penalty, bplan.config.cos_norm_gate) = (wp, gate);
        let (mut r_ser, mut r_par) = (runner(&plan, mapped).0, runner(&plan, mapped).0);
        let (mut s_ser, mut s_par) = states(bplan);
        for round in 0..2usize {
            fill_frame([&mut s_ser, &mut s_par], round);
            s_ser.compact_slot_with(r_ser.as_mut(), 0, 1).unwrap();
            s_par.compact_slot(r_par.as_mut(), 0).unwrap();
            same(r_ser.as_ref(), r_par.as_ref(), &s_ser, &s_par);
        }
        if mode == BoundedKvMode::Merge && mapped && wp == 0.0 {
            let mut zcfg = s_ser.plan.config;
            zcfg.bias_scale = -0.1;
            assert!(zcfg.validate().is_err());
            (zcfg.bias_scale, s_ser.plan.config.bias_scale) = (0.0, 0.0);
            assert!(zcfg.validate().is_ok());
            s_ser.slots[0].t_frame = CAP;
            s_ser.compact_slot_with(r_ser.as_mut(), 0, 1).unwrap();
            let sb = s_ser.feed_port(Role::SlotBias, 1, 1, None).unwrap();
            assert!(sb.floats().unwrap().iter().all(|&v| v == 0.0));
            let mut rz = runner(&plan, true).0;
            let mut sz = crate::bounded_compact::BoundedState::new(s_ser.plan.clone(), 1);
            for scale in [0.0f32, 1.0] {
                (sz.plan.config.bias_scale, sz.slots[0].t_frame) = (scale, CAP);
                sz.compact_slot_with(rz.as_mut(), 0, 1).unwrap();
                assert!(sz.feed_port(Role::SlotBias, 1, 1, None).is_err());
            }
            sz.reset_slot(0);
        }
    }
}

#[test]
fn nvme_pool_exact() {
    let dir = tessera_testkit::scratch(&format!("bkv_pool_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let specs = [
        (Some(rope((0, 16, 8), 1e4, Pairs::Halves)), false),
        (Some(rope((8, 8, 4), 1e4, Pairs::Halves)), true),
        (None, true),
    ];
    let (plan, bplan) = fixture(BoundedKvMode::Merge, F32_FORM, (CAP, 1, 16), &specs);
    let (mut r_mem, mut r_nvme) = (runner(&plan, true).0, runner(&plan, true).0);
    let (mut s_mem, mut s_nvme) = states(bplan);
    s_nvme.set_pool_dir(dir.clone()).unwrap();
    for round in 0..3usize {
        fill_frame([&mut s_mem, &mut s_nvme], round);
        s_mem.compact_slot_with(r_mem.as_mut(), 0, 1).unwrap();
        s_nvme.compact_slot_with(r_nvme.as_mut(), 0, 1).unwrap();
        same(r_mem.as_ref(), r_nvme.as_ref(), &s_mem, &s_nvme);
    }
    assert!(dir.join("slot_0.pool").exists());
    s_nvme.reset_slot(0);
    assert!(!dir.join("slot_0.pool").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(target_os = "linux")]
#[test]
fn nvme_pool_writes() {
    use crate::bounded_pool::save_slot_pools;
    let syscw = || {
        let io = std::fs::read_to_string("/proc/thread-self/io").unwrap();
        let count = io.lines().find_map(|l| l.strip_prefix("syscw: "));
        count.unwrap().parse::<u64>().unwrap()
    };
    let path = tessera_testkit::scratch(&format!("bkv_writes_{}.pool", std::process::id()));
    let before = syscw();
    save_slot_pools(&path, &[vec![HeadPool::new(64, 16, 16)]]).unwrap();
    let writes = syscw() - before;
    let _ = std::fs::remove_file(&path);
    // At most one write per field, 11 fields here.
    assert!(writes <= 11, "{writes} write calls");
}

#[test]
fn bias_dirty_epoch() {
    use crate::bounded_bias::BiasUpload;
    use crate::bounded_compact::BoundedState;
    use tessera_lower::Slot;

    let specs = [(Some(rope((0, 16, 8), 1e4, Pairs::Halves)), false)];
    let (mut plan, mut bplan) = fixture(BoundedKvMode::Merge, F32_FORM, (CAP, 2, 16), &specs);
    for (i, (_, s)) in plan.kept.iter_mut().enumerate() {
        (plan.kept_info[i].slots, s.len) = (2, s.len * 2);
        plan.buffers[s.buffer as usize] *= 2;
    }
    let (mut r, mut st) = (runner(&plan, true).0, BoundedState::new(bplan.clone(), 2));
    let stride = CAP * bplan.total_bias_heads * 4;
    let is = |s: &BoundedState, ep, d: [bool; 2]| s.bias_epoch() == ep && s.dirty_bias() == d;
    assert!(is(&st, 1, [true, true]) && st.has_slot_bias(2) && !st.has_slot_bias(1));
    // Zero-slot reset and rewind skip epoch bumps.
    st.clear_dirty_bias();
    st.reset_slot(0);
    assert!(st.rewind(1, 16) && is(&st, 1, [false, false]));
    // Compacting slot 0 dirties slot 0 only and matches feed_port.
    (st.slots[0].t_frame, st.slots[0].t_true) = (CAP, CAP);
    st.compact_slot_with(r.as_mut(), 0, 1).unwrap();
    let e1 = st.bias_epoch();
    assert!(e1 > 1 && st.dirty_bias() == [true, false]);
    assert!(st.slot_bias_bytes()[..stride].iter().any(|&b| b != 0));
    assert!(st.slot_bias_bytes()[stride..].iter().all(|&b| b == 0));
    let fed = st.feed_port(Role::SlotBias, 2, 1, None).unwrap();
    assert_eq!(fed.bytes(), st.slot_bias_bytes());
    // Non-zero reset and rewind bump once. Repeat stays clean.
    st.clear_dirty_bias();
    st.reset_slot(0);
    let e2 = st.bias_epoch();
    assert!(e2 > e1 && st.dirty_bias() == [true, false]);
    assert!(st.slot_bias_bytes()[..stride].iter().all(|&b| b == 0));
    st.clear_dirty_bias();
    st.reset_slot(0);
    assert!(is(&st, e2, [false, false]));
    (st.slots[1].t_frame, st.slots[1].t_true) = (CAP, CAP);
    st.compact_slot_with(r.as_mut(), 1, 1).unwrap();
    let e3 = st.bias_epoch();
    assert!(e3 > e2 && st.dirty_bias() == [false, true]);
    st.clear_dirty_bias();
    assert!(st.rewind(1, 16) && st.bias_epoch() > e3 && st.dirty_bias() == [false, true]);
    let e4 = st.bias_epoch();
    st.clear_dirty_bias();
    assert!(st.rewind(1, 8) && is(&st, e4, [false, false]));
    // Streaming mode leaves slot bias empty at epoch 0.
    bplan.config.mode = BoundedKvMode::Streaming;
    let mut s_st = BoundedState::new(bplan, 2);
    assert!(!s_st.has_slot_bias(2) && s_st.bias_epoch() == 0 && s_st.dirty_bias().is_empty());
    let up = BiasUpload {
        plan_id: 7,
        held_gen: 1,
        slots: vec![(0, Slot::floats(0, 1))],
        epoch: 1,
    };
    s_st.set_bias_upload(Some(up));
    s_st.invalidate_bias_upload();
    assert!(s_st.bias_upload().is_none());
}
