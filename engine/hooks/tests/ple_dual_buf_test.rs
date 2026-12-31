use tessera_engine_hooks::ple::{PleStore, Row, ple_table_in};
use tessera_testkit::Scratch;

#[test]
fn dual_buf_interleaved() {
    let dir = Scratch::new("ple-dualbuf");
    let (_, mut cfg) = ple_table_in(&dir);
    (cfg.stop_at_eos, cfg.cache_rows) = (false, 256);
    let mut base = PleStore::open(cfg.clone()).unwrap();
    let mut opt = PleStore::open(cfg).unwrap();
    let row = |slot, token, position| Row {
        slot,
        token,
        position,
    };
    let fill_r =
        |s: &mut PleStore, rows: &[Row], n| s.fill(rows, n).unwrap().floats().unwrap().to_vec();
    let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    let sp = |s, p0, n| {
        (p0..p0 + n)
            .map(|p| row(s, (s * 7 + p * 3 + 1) % 15, p))
            .collect::<Vec<_>>()
    };
    let eq = |o: &mut PleStore, b: &mut PleStore, rows: &[Row]| {
        assert_eq!(
            bits(fill_r(o, rows, rows.len())),
            bits(fill_r(b, rows, rows.len()))
        );
    };
    let hint = |s: &mut PleStore, rows| {
        s.set_hint(rows);
        s.start_hint(|n| n);
    };
    for rows in [sp(0, 0, 4), sp(1, 0, 4)] {
        eq(&mut opt, &mut base, &rows);
    }
    let (p1, p3, dec3, p4) = (sp(1, 4, 4), sp(1, 12, 4), sp(0, 10, 3), sp(1, 4, 4));
    opt.set_hint_discard(p1.clone());
    opt.start_hint(|n| n);
    for dec in [sp(0, 4, 3), sp(0, 7, 3)] {
        opt.warm_rows_owned(&dec, None);
        assert_eq!(opt.buf_rows(), [None, Some(4)]);
        eq(&mut opt, &mut base, &dec);
    }
    eq(&mut opt, &mut base, &p1);
    assert_eq!((opt.table_stats(0).1, opt.buf_rows()), (0, [None, None]));
    eq(&mut opt, &mut base, &sp(1, 8, 4));
    opt.set_rank_shard(0, 2);
    base.set_rank_shard(0, 2);
    hint(&mut opt, p3.clone());
    opt.prefetch_head_shard(dec3.clone(), 0, 2);
    assert_eq!(opt.buf_rows(), [Some(3), Some(4)]);
    let g = bits(opt.fill_head_shard(&dec3, 3, 0, 2).unwrap());
    let w = bits(base.fill_head_shard(&dec3, 3, 0, 2).unwrap());
    assert_eq!((g, opt.buf_rows()), (w, [None, Some(4)]));
    eq(&mut opt, &mut base, &p3);
    hint(&mut opt, p4.clone());
    assert_eq!(opt.buf_rows(), [None, Some(4)]);
    opt.seed(1, &[9, 8, 7, 6]);
    base.seed(1, &[9, 8, 7, 6]);
    eq(&mut opt, &mut base, &p4);
    hint(&mut opt, sp(1, 8, 4));
}
