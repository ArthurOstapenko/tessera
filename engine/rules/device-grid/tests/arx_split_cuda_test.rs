//! Split-phase, mixed-dtype, and weight-null AR/RS+Add CUDA parity tests.
#![cfg(feature = "cuda")]
mod common;
use common::*;
use tessera_device_grid::arx;
use tessera_engine_comm::ArxLink;
use tessera_gpukit::cuda::Context;
use tessera_gpukit::device::Device;
type K = <Context as Device>::Kernel;
type B3<'a> = [&'a [B]; 3];
type K3<'a> = [&'a K; 3];
type Io2 = ([B; 2], [B; 2], [B; 2], [B; 2], [B; 2], [B; 2]);
fn dp(b: &B) -> u64 {
    b.device_ptr()
}
fn srcs() -> (String, String) {
    (
        flatten_arx("arx_split.cu", arx::split_source()),
        flatten_arx("arx.cu", arx::source().0),
    )
}
fn k(ctx: &Context, t: &str, p: &str, s: &str) -> K {
    ctx.compile(t, &format!("tessera_arx_{p}_{s}")).unwrap()
}
fn k3(ctx: &Context, sp: &str, mn: &str, op: &str, suf: &str) -> [K; 3] {
    [
        k(ctx, sp, &format!("{op}_send"), suf),
        k(ctx, sp, &format!("{op}_wait"), suf),
        k(ctx, mn, op, suf),
    ]
}
fn io2(ctx: &Context, v0: &[f32], v1: &[f32], fb: usize, bb: usize) -> Io2 {
    (
        [upload_f32(ctx, v0), upload_f32(ctx, v1)],
        [upload_f32_as_bf16(ctx, v0), upload_f32_as_bf16(ctx, v1)],
        alloc_n(ctx, fb),
        alloc_n(ctx, fb),
        alloc_n(ctx, bb),
        alloc_n(ctx, bb),
    )
}
fn pack_w(ws: &[u32]) -> [u64; 4] {
    let mut p = [0u64; 4];
    for (r, &w) in ws.iter().enumerate() {
        p[r / 2] |= u64::from(w) << ((r % 2) * 32);
    }
    p
}
fn zero2(a: &[B], b: &[B]) {
    a.iter().chain(b).for_each(|x| x.zero().unwrap());
}
fn bf_r(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(x))
}
fn gr_suite(ctx: &Context, ar: &[RankArena], sp_t: &str, mn_t: &str, n2: usize, sl: u32) {
    let rh: [_; 4] = std::array::from_fn(|r| {
        mk_bf(n2, |i| {
            (r + 1) as f32 * 0.25 + ((i % 73) as f32 - 36.0) * 0.0625
        })
    });
    let (ri, rs, rm) = (
        up_bf(ctx, &rh),
        alloc_n::<4>(ctx, n2 * 8),
        alloc_n::<4>(ctx, n2 * 8),
    );
    let (rio, h4) = ([&ri[..], &rs[..], &rm[..]], R(ctx, ar));
    for (suf, tol) in [("bf16io_bf16", 0.0f32), ("bf16io_fp8", 0.25)] {
        let (ks, kw) = (k(ctx, sp_t, "gr_send", suf), k(ctx, sp_t, "gr_wait", suf));
        for (n, mpfx, mp, ln, gr) in [
            (2048usize, "gr1", 0u32, sl, 2u32),
            (2048, "gr1", 0, 1, 2),
            (n2, "gr", 65_536, 1, 4),
        ] {
            let km = k(ctx, mn_t, mpfx, suf);
            h4.gr(rio, [&ks, &kw, &km], (n, mp, ln, gr, true, tol), |_, i| {
                bf16_to_f32(rh[i / n][i % n])
            });
        }
    }
    h4.fp4(sp_t, mn_t, "gr", rio, (n2, 65_536, 1.5), |_, i| {
        bf16_to_f32(rh[i / n2][i % n2])
    });
}

struct R<'a>(&'a Context, &'a [RankArena]);
impl R<'_> {
    fn gr(
        &self,
        io: B3<'_>,
        ks: K3<'_>,
        cfg: (usize, u32, u32, u32, bool, f32),
        w: impl Fn(usize, usize) -> f32,
    ) {
        let ((n, mp, ln, gr, bf, tol), [inp, sp, mn]) = (cfg, io);
        let (nr, eb, to) = (
            self.1.len(),
            if bf { 2 } else { 4 },
            (5.0 * self.0.ticks()) as u64,
        );
        zero2(sp, mn);
        run_ranks(self.0, nr, &|r| {
            let (fp, sp_p, mn_p) = (dp(&inp[r]), dp(&sp[r]), dp(&mn[r]));
            let mut sa = self.1[r].send_args(fp, n);
            launch256(self.0, ks[0], gr, sa.u32(mp).u32(ln));
            let mut wa = self.1[r].args(true);
            wa.u64(fp).u64(sp_p);
            push_u32s(&mut wa, &[n as u32, n as u32, mp, r as u32, nr as u32, ln]);
            launch256(self.0, ks[1], gr, wa.u64(to));
            let step = if mp == 0 { n } else { mp as usize };
            for off in (0..n).step_by(step) {
                let (cn, ob) = ((n - off).min(step) as u32, (off * eb) as u64);
                let mut ma = self.1[r].args(true);
                ma.u64(fp + ob).u64(mn_p + ob);
                push_u32s(&mut ma, &[n as u32, cn, r as u32, nr as u32, ln]);
                launch256(self.0, ks[2], gr, ma.u64(to));
            }
        });
        verify_pair(self.1, bf, sp, mn, n * nr, tol, w);
    }
    fn rs(
        &self,
        io: B3<'_>,
        ks: K3<'_>,
        cfg: (usize, u32, u32),
        spc: (bool, f32),
        w: impl Fn(usize, usize) -> f32,
    ) {
        let ((bf, tol), (nr, (len, mp, gr), to), [inp, sp, mn]) =
            (spc, (self.1.len(), cfg, (5.0 * self.0.ticks()) as u64), io);
        zero2(sp, mn);
        run_ranks(self.0, nr, &|r| {
            let (fp, sp_p, mn_p) = (dp(&inp[r]), dp(&sp[r]), dp(&mn[r]));
            let mut sa = self.1[r].args(false);
            sa.u64(fp).u64(sp_p);
            push_u32s(&mut sa, &[len as u32, mp, r as u32, nr as u32]);
            launch256(self.0, ks[0], gr, &mut sa);
            for (kn, dst) in [(ks[1], sp_p), (ks[2], mn_p)] {
                let mut a = self.1[r].args(true);
                a.u64(fp).u64(dst);
                push_u32s(&mut a, &[len as u32, mp, r as u32, nr as u32, 1]);
                launch256(self.0, kn, gr, a.u64(to));
            }
        });
        verify_pair(self.1, bf, sp, mn, len, tol, w);
    }
    fn fp4(
        &self,
        sp: &str,
        mn: &str,
        op: &str,
        io: B3<'_>,
        cfg: (usize, u32, f32),
        w: impl Fn(usize, usize) -> f32,
    ) {
        for m in [1u8, 2u8, 4u8] {
            let sf = format!("#define ARX_FP4_WIRE {m}\n{sp}");
            let mf = format!("#define ARX_FP4_WIRE {m}\n{mn}");
            let ks = k3(self.0, &sf, &mf, op, "bf16io_fp8");
            let kr = [&ks[0], &ks[1], &ks[2]];
            if op == "gr" {
                self.gr(io, kr, (cfg.0, cfg.1, 1, 4, true, cfg.2), &w);
            } else {
                self.rs(io, kr, (cfg.0, cfg.1, 4), (true, cfg.2), &w);
            }
        }
    }
    fn ag(&self, ks: [&K; 3], bf: bool, cfg: (u32, u32, u32, u32), ws: &[u32]) {
        let (nr, (rows, step, ln, gr), to) = (self.1.len(), cfg, (5.0 * self.0.ticks()) as u64);
        let cols: usize = ws.iter().map(|&w| w as usize).sum();
        let (tot, eb, pk) = (rows as usize * cols, if bf { 2 } else { 4 }, pack_w(ws));
        let val = |r: usize, i: usize| {
            let x = (r + 1) as f32 * if bf { 1.0 } else { 2.0 };
            let d = if bf {
                ((i % 53) as f32 - 26.0) * 0.0625
            } else {
                ((i % 47) as f32 - 23.0) * 0.125
            };
            if bf { bf_r(x + d) } else { x + d }
        };
        let host: Vec<_> = (0..nr)
            .map(|r| mk_f32(rows as usize * ws[r] as usize, |i| val(r, i)))
            .collect();
        let in_b: Vec<_> = host
            .iter()
            .map(|h| {
                if bf {
                    upload_f32_as_bf16(self.0, h)
                } else {
                    upload_f32(self.0, h)
                }
            })
            .collect();
        let mk = || {
            (0..nr)
                .map(|_| B::alloc(self.0, tot * eb).unwrap())
                .collect::<Vec<_>>()
        };
        let (sp, mn) = (mk(), mk());
        zero2(&sp, &mn);
        run_ranks(self.0, nr, &|r| {
            let (fp, sp_p, mn_p, tl) = (
                dp(&in_b[r]),
                dp(&sp[r]),
                dp(&mn[r]),
                [r as u32, nr as u32, ln],
            );
            let fin = |a: &mut tessera_gpukit::launch::KernelArgs, kn: &K, wait: bool| {
                push_u64s(a, &pk);
                push_u32s(a, &tl);
                if wait {
                    a.u64(to);
                }
                launch256(self.0, kn, gr, a);
            };
            let mut sa = self.1[r].args(false);
            sa.u64(fp).u32(rows).u32(step);
            fin(&mut sa, ks[0], false);
            let mut wa = self.1[r].args(true);
            wa.u64(fp).u64(sp_p).u32(rows).u32(step);
            fin(&mut wa, ks[1], true);
            for r0 in (0..rows as usize).step_by(step as usize) {
                let mut ma = self.1[r].args(true);
                ma.u64(fp + (r0 * ws[r] as usize * eb) as u64)
                    .u64(mn_p + (r0 * cols * eb) as u64)
                    .u32((rows as usize - r0).min(step as usize) as u32);
                fin(&mut ma, ks[2], true);
            }
        });
        verify_pair(self.1, bf, &sp, &mn, tot, 0.0, |_, idx| {
            let (row, mut c) = (idx / cols, idx % cols);
            for (o, &w) in ws.iter().enumerate() {
                if c < w as usize {
                    return host[o][row * w as usize + c];
                }
                c -= w as usize;
            }
            unreachable!()
        });
    }
}

#[test]
fn arx_split_parity() {
    with_gpu(|ctx| {
        let (sp_t, mn_t) = srcs();
        let [ks1, kw1, kwn] =
            ["one_send", "one_wait", "one_wait_norm"].map(|p| k(ctx, &sp_t, p, "bf16io_bf16"));
        let [kn, k_an, k_rb, k_rn, k_ta, k_tr] = [
            ("one_norm", "bf16io_bf16"),
            ("one_norm", "f32"),
            ("rs_norm", "bf16io_bf16"),
            ("rs_norm", "f32"),
            ("two_norm", "bf16io_fp8"),
            ("two", "bf16io_fp8"),
        ]
        .map(|(p, s)| k(ctx, &mn_t, p, s));
        let (g, to, sl) = (
            open_loopback2(ctx),
            (5.0 * ctx.ticks()) as u64,
            1 | LANES_SINGLE_BIT,
        );
        let na = |r: usize, ps: [u64; 5], us: [u32; 5]| {
            let mut a = g.arenas[r].args(true);
            push_u64s(&mut a, &ps);
            push_u32s(&mut a, &[us[0], us[1], us[2], us[3], r as u32, 2, us[4]]);
            a.u64(to);
            a
        };
        let (rows, w, n) = (4usize, 3584usize, 4 * 3584);
        let vs = [
            mk_bf(n, |i| ((i % 31) as f32 - 14.0) * 0.05),
            mk_bf(n, |i| ((i % 17) as f32 - 8.0) * 0.07),
        ];
        let res = mk_bf(n, |i| ((i % 19) as f32 - 9.0) * 0.03);
        let wt = mk_bf(w, |i| 0.5 + (i % 13) as f32 * 0.08);
        let want = mk_bf(n, |i| bf16_to_f32(vs[0][i]) + bf16_to_f32(vs[1][i]));
        let ib = up_bf(ctx, &vs);
        let (rb, wb) = (upload_bf16(ctx, &res), upload_bf16(ctx, &wt));
        let (ob, sb) = (alloc_n::<2>(ctx, n * 2), alloc_n::<2>(ctx, n * 2));
        let off = 2 * ArxLink::SEND_BYTES;
        for (r, v) in vs.iter().enumerate() {
            let d = (g.arenas[r].h[0] as *mut u8).wrapping_add(off);
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, d, n * 2) };
        }
        for &(dir, ln, sg) in &[(false, sl, 4u32), (true, 1, 1), (true, 1, 1), (true, 1, 1)] {
            ob.iter().for_each(|b| b.zero().unwrap());
            run_ranks(ctx, 2, &|r| {
                let ar = &g.arenas[r];
                let p = if dir {
                    ar.d[0] + off as u64
                } else {
                    dp(&ib[r])
                };
                launch256(ctx, &ks1, sg, ar.send_args(p, n).u32(ln));
                let mut wa = ar.args(true);
                wa.u64(p).u64(dp(&ob[r]));
                push_u32s(&mut wa, &[n as u32, r as u32, 2, ln]);
                launch256(ctx, &kw1, 4, wa.u64(to));
            });
            ob.iter()
                .for_each(|b| assert_eq!(download_bf16(b, n), want));
        }
        let mut gn = Vec::new();
        for sp in [true, false] {
            zero2(&ob, &sb);
            run_ranks(ctx, 2, &|r| {
                let p = dp(&ib[r]);
                if sp {
                    launch256(ctx, &ks1, 4, g.arenas[r].send_args(p, n).u32(sl));
                }
                let ps = [p, dp(&rb), dp(&wb), dp(&ob[r]), dp(&sb[r])];
                let us = [rows as u32, w as u32, 1e-6f32.to_bits(), 1, sl];
                let kf = if sp { &kwn } else { &kn };
                launch256(ctx, kf, rows as u32, &mut na(r, ps, us));
            });
            gn.push([0, 1].map(|r| (download_bf16(&ob[r], n), download_bf16(&sb[r], n))));
        }
        assert_eq!(gn[0], gn[1]);
        let (mr, mw, mn) = (128usize, 4096usize, 128 * 4096);
        let f0 = mk_f32(mn, |i| ((i % 29) as f32 - 14.0) * 0.04);
        let f1 = mk_f32(mn, |i| ((i % 23) as f32 - 11.0) * 0.05);
        let mres = mk_f32(mn, |i| ((i % 19) as f32 - 9.0) * 0.03);
        let mb = up_bf(ctx, &[to_bf(&f0), to_bf(&f1)]);
        let mf = [upload_f32(ctx, &f0), upload_f32(ctx, &f1)];
        let mrb = upload_f32(ctx, &mres);
        let mwb = upload_bf16(ctx, &mk_bf(mw, |i| 0.5 + (i % 13) as f32 * 0.06));
        let (mo, ms) = (alloc_n::<2>(ctx, mn * 2), alloc_n::<2>(ctx, mn * 4));
        let kbf = ["one_norm", "two_norm"].map(|p| k(ctx, &mn_t, p, "bf16io_fp8"));
        let kf = ["one_norm", "two_norm"].map(|p| k(ctx, &mn_t, p, "fp8"));
        for (ks, b, nf, ip) in [
            (&kbf, &mb, 0b10101u32, true),
            (&kf, &mf, 0b110101u32, false),
        ] {
            let mut mx = Vec::new();
            for (ti, kn) in ks.iter().enumerate() {
                zero2(&mo, &ms);
                let out = if ip && ti == 1 { b } else { &mo };
                run_ranks(ctx, 2, &|r| {
                    let ps = [dp(&b[r]), dp(&mrb), dp(&mwb), dp(&out[r]), dp(&ms[r])];
                    let us = [mr as u32, mw as u32, 1e-6f32.to_bits(), nf, 1];
                    launch256(ctx, kn, 4, &mut na(r, ps, us));
                });
                mx.push((download_bf16(&out[0], mn), download_f32(&ms[0], mn)));
            }
            assert!(mx[0].1[0].abs() > 0.1);
            for i in (0..mn).step_by(97) {
                let d = (bf16_to_f32(mx[0].0[i]) - bf16_to_f32(mx[1].0[i])).abs();
                assert!(d <= 0.16 && (mx[0].1[i] - mx[1].1[i]).abs() <= 0.08);
            }
        }
        let (ar_r, ar_w, ar_n) = (4u32, 64u32, 256usize);
        let r0 = mk_f32(512, |i| 1.0 + (i % 5) as f32 * 0.25);
        let r1 = mk_f32(512, |i| 0.005859375 + (i % 7) as f32 * 0.015625);
        let (r0b, r1b, ares) = (to_bf(&r0), to_bf(&r1), vec![f32_to_bf16(-1.0); ar_n]);
        let rbf = up_bf(ctx, &[r0b.clone(), r1b.clone()]);
        let rf = [upload_f32(ctx, &r0), upload_f32(ctx, &r1)];
        let (ao, arb) = (alloc_n::<2>(ctx, ar_n * 2), upload_bf16(ctx, &ares));
        let ip2 = || up_bf(ctx, &[ares.clone(), ares.clone()]);
        let (aip, rip) = (ip2(), ip2());
        let w0 = |nar: bool, o: usize| {
            mk_bf(ar_n, |i| {
                let (a, b) = if nar {
                    (r0[o + i], r1[o + i])
                } else {
                    (bf16_to_f32(r0b[o + i]), bf16_to_f32(r1b[o + i]))
                };
                bf_r(a + b) + bf16_to_f32(ares[i])
            })
        };
        for (kn, b, ip, out, nf, sp, nar, rs) in [
            (&kn, &rbf, false, &ao, 0u32, false, false, false),
            (&kwn, &rbf, false, &ao, 0, true, false, false),
            (&kn, &rbf, true, &aip, 0, false, false, false),
            (&k_an, &rf, false, &ao, 0x36, false, true, false),
            (&k_rb, &rbf, false, &ao, 0, false, false, true),
            (&k_rb, &rbf, true, &rip, 0, false, false, true),
            (&k_rn, &rf, false, &ao, 0x36, false, true, true),
        ] {
            run_ranks(ctx, 2, &|r| {
                let rp = if ip { dp(&out[r]) } else { dp(&arb) };
                if sp {
                    launch256(ctx, &ks1, 2, g.arenas[r].send_args(dp(&b[r]), ar_n).u32(sl));
                }
                let ps = [dp(&b[r]), rp, 0, dp(&out[r]), 0];
                let us = [ar_r, ar_w, 0, nf, if sp { sl } else { 1 }];
                launch256(ctx, kn, 2, &mut na(r, ps, us));
            });
            for (r, o) in out.iter().enumerate() {
                let wv = w0(nar, if rs { r * ar_n } else { 0 });
                assert_eq!(download_bf16(o, ar_n), wv);
            }
        }
        let (tn, tr) = (2048usize, mk_bf(2048, |i| ((i % 19) as f32 - 9.0) * 0.03));
        let tv0 = mk_bf(tn, |i| ((i % 29) as f32 - 14.0) * 0.05);
        let tv1 = mk_bf(tn, |i| ((i % 23) as f32 - 11.0) * 0.04);
        let (ti, trb) = (up_bf(ctx, &[tv0, tv1]), upload_bf16(ctx, &tr));
        let (tob, tref) = (alloc_n::<2>(ctx, tn * 2), alloc_n::<2>(ctx, tn * 2));
        run_ranks(ctx, 2, &|r| {
            let ps = [dp(&ti[r]), dp(&trb), 0, dp(&tob[r]), 0];
            launch256(ctx, &k_ta, 2, &mut na(r, ps, [2, 1024, 0, 0, 1]));
            let mut b = g.arenas[r].args(true);
            b.u64(dp(&ti[r])).u64(dp(&tref[r]));
            push_u32s(&mut b, &[tn as u32, r as u32, 2, 1]);
            launch256(ctx, &k_tr, 2, b.u64(to));
        });
        let (gtw, rar) = (download_bf16(&tob[0], tn), download_bf16(&tref[0], tn));
        assert!((0..tn).all(|i| gtw[i] == f32_to_bf16(bf16_to_f32(rar[i]) + bf16_to_f32(tr[i]))));
        assert_no_gpu_err(&g.arenas);
    });
}

#[test]
fn arx_split_gr_parity() {
    with_gpu(|ctx| {
        let ((sp_t, mn_t), g, sl, n2) = (
            srcs(),
            open_loopback2(ctx),
            1 | LANES_SINGLE_BIT,
            131_072usize,
        );
        let v0 = mk_f32(n2, |i| ((i % 97) as f32 - 48.0) * 0.0625);
        let v1 = mk_f32(n2, |i| ((i % 89) as f32 - 44.0) * 0.03125);
        let (fi, bi, fs, fm, bs, bm) = io2(ctx, &v0, &v1, n2 * 8, n2 * 4);
        let (bio, fio, h) = (
            [&bi[..], &bs[..], &bm[..]],
            [&fi[..], &fs[..], &fm[..]],
            R(ctx, &g.arenas),
        );
        let mp4 = [131_072u32, 65_536, 49_152, 32_768];
        let modes = [
            (2048usize, "gr1", 2u32, &[0u32][..], &[sl, 1][..]),
            (n2, "gr", 4, &mp4, &[1]),
        ];
        for (bf, suf) in [
            (false, "f32"),
            (true, "bf16io_f32"),
            (true, "bf16io_bf16"),
            (true, "bf16io_fp8"),
        ] {
            let (ks, kw) = (k(ctx, &sp_t, "gr_send", suf), k(ctx, &sp_t, "gr_wait", suf));
            let (io, tol) = (
                if bf { bio } else { fio },
                if suf.ends_with("fp8") { 0.25 } else { 0.0 },
            );
            for (n, mpfx, gr, mps, lns) in modes {
                let km = k(ctx, &mn_t, mpfx, suf);
                let w = |_: usize, i: usize| {
                    let x = if i < n { v0[i] } else { v1[i - n] };
                    if bf { bf_r(x) } else { x }
                };
                for (&mp, &ln) in mps.iter().flat_map(|m| lns.iter().map(move |l| (m, l))) {
                    h.gr(io, [&ks, &kw, &km], (n, mp, ln, gr, bf, tol), w);
                }
            }
        }
        h.fp4(&sp_t, &mn_t, "gr", bio, (n2, 65_536, 1.5), |_, i| {
            bf_r(if i < n2 { v0[i] } else { v1[i - n2] })
        });
        drop(g);
        let g4 = open_ring4_loopback(ctx);
        gr_suite(ctx, &g4.arenas, &sp_t, &mn_t, n2, sl);
    });
}

#[test]
fn arx_split_rs_parity() {
    with_gpu(|ctx| {
        let ((sp_t, mn_t), g, np) = (srcs(), open_loopback2(ctx), 524_288usize);
        let v0 = mk_f32(np * 2, |i| ((i % 83) as f32 - 41.0) * 0.03125);
        let v1 = mk_f32(np * 2, |i| ((i % 79) as f32 - 39.0) * 0.0625);
        let (fi, bi, fs, fm, bs, bm) = io2(ctx, &v0, &v1, np * 4, np * 2);
        let (bio, fio, h) = (
            [&bi[..], &bs[..], &bm[..]],
            [&fi[..], &fs[..], &fm[..]],
            R(ctx, &g.arenas),
        );
        let cfgs = [
            (2048, 2048, 2),
            (262_144, 262_144, 4),
            (262_144, 65_536, 4),
            (np, 262_144, 4),
        ];
        for (bf, suf, tol) in [
            (false, "f32", 0.0f32),
            (false, "bf16", 0.0625),
            (false, "fp8", 0.5),
            (true, "bf16io_f32", 0.0),
            (true, "bf16io_bf16", 0.0),
            (true, "bf16io_fp8", 0.5),
        ] {
            let [ks, kw, km] = k3(ctx, &sp_t, &mn_t, "rs", suf);
            let io = if bf { bio } else { fio };
            for cfg in cfgs {
                let w = |r: usize, i: usize| {
                    let (a, b) = (v0[r * cfg.0 + i], v1[r * cfg.0 + i]);
                    if bf { bf_r(a) + bf_r(b) } else { a + b }
                };
                h.rs(io, [&ks, &kw, &km], cfg, (bf, tol), w);
            }
        }
        h.fp4(&sp_t, &mn_t, "rs", bio, (np, 262_144, 2.0), |r, i| {
            bf_r(v0[r * np + i]) + bf_r(v1[r * np + i])
        });
        drop(g);
        let (sp_r, mn_r) = (
            format!("#define ARX_RING_RS 1\n{sp_t}"),
            format!("#define ARX_RING_RS 1\n{mn_t}"),
        );
        let g4 = open_ring4_loopback(ctx);
        let rh: [_; 4] = std::array::from_fn(|r| {
            mk_bf(np * 4, |i| {
                (r + 1) as f32 * 0.25 + ((i % 19) as f32 - 9.0) * 0.0625
            })
        });
        let (ri, rs, rm) = (
            up_bf(ctx, &rh),
            alloc_n::<4>(ctx, np * 2),
            alloc_n::<4>(ctx, np * 2),
        );
        let (rio, h4) = ([&ri[..], &rs[..], &rm[..]], R(ctx, &g4.arenas));
        for (suf, tol) in [("bf16io_bf16", 0.0625f32), ("bf16io_fp8", 0.5)] {
            let [ks, kw, km] = k3(ctx, &sp_r, &mn_r, "rs", suf);
            for cfg in [
                (2048, 2048, 2),
                (262_144, 262_144, 4),
                (262_144, 131_072, 4),
                (np, 262_144, 4),
            ] {
                h4.rs(rio, [&ks, &kw, &km], cfg, (true, tol), |r, i| {
                    (0..4).map(|s| bf16_to_f32(rh[s][r * cfg.0 + i])).sum()
                });
            }
        }
        h4.fp4(&sp_r, &mn_r, "rs", rio, (np, 262_144, 3.0), |r, i| {
            (0..4).map(|s| bf16_to_f32(rh[s][r * np + i])).sum()
        });
    });
}

#[test]
fn arx_split_ag_parity() {
    with_gpu(|ctx| {
        let (sp_t, mn_t) = srcs();
        let c = |t: &str, name: &str| ctx.compile(t, name).unwrap();
        let kf = ["ag_send", "ag_wait"].map(|n| c(&sp_t, &format!("tessera_arx_{n}")));
        let kb = ["ag_send", "ag_wait"].map(|n| c(&sp_t, &format!("tessera_arx_{n}_bf16io")));
        let (kfm, kbm) = (
            c(&mn_t, "tessera_arx_allgather_uneven"),
            c(&mn_t, "tessera_arx_allgather_uneven_bf16io"),
        );
        let (g, sl) = (open_loopback2(ctx), 1 | LANES_SINGLE_BIT);
        let h = R(ctx, &g.arenas);
        for &(bf, cfg, ws) in &[
            (false, (8, 8, sl, 1), [13u32, 19]),
            (true, (16, 16, sl, 2), [64, 128]),
            (true, (16, 16, 1, 2), [64, 128]),
            (true, (256, 256, 1, 4), [1024, 1024]),
            (true, (256, 64, 1, 4), [1024, 1536]),
            (true, (320, 160, 1, 4), [1024, 1536]),
            (false, (128, 32, 1, 4), [1024, 1024]),
        ] {
            let ks = if bf {
                [&kb[0], &kb[1], &kbm]
            } else {
                [&kf[0], &kf[1], &kfm]
            };
            h.ag(ks, bf, cfg, &ws);
        }
        drop(g);
        let g4 = open_ring4_loopback(ctx);
        let h4 = R(ctx, &g4.arenas);
        for &(cfg, ws) in &[
            ((32, 16, 1 | LANES_RING_BIT, 4), [48u32, 64, 80, 96]),
            ((256, 128, 1, 4), [2048, 2048, 2048, 2048]),
            ((16, 16, sl, 2), [64, 64, 64, 64]),
        ] {
            h4.ag([&kb[0], &kb[1], &kbm], true, cfg, &ws);
        }
    });
}
