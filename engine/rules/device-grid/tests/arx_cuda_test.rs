//! Communicating two-rank CUDA parity tests for ARX collective kernels.
#![cfg(feature = "cuda")]
mod common;
use common::*;
use tessera_device_grid::arx;
use tessera_engine_comm::ArxLink;
use tessera_gpukit::device::Device;
use tessera_mem::Backing;

#[test]
fn arx_cuda_parity() {
    with_gpu(|ctx| {
        let text = flatten_arx("arx.cu", arx::source().0);
        let c = |s: &str| ctx.compile(&text, &format!("tessera_arx_{s}")).unwrap();
        let [
            k_one,
            k_two,
            k_rs,
            k_rs8,
            k_norm,
            k_ag,
            k_agb,
            k_agu,
            k_agub,
        ] = [
            "one_bf16io_bf16",
            "two_bf16io_bf16",
            "rs_bf16io_bf16",
            "rs_bf16io_fp8",
            "one_norm_bf16io_bf16",
            "allgather",
            "allgather_bf16io",
            "allgather_uneven",
            "allgather_uneven_bf16io",
        ]
        .map(c);
        let (g, to, sl) = (
            open_loopback2(ctx),
            (5.0 * ctx.ticks()) as u64,
            1 | LANES_SINGLE_BIT,
        );
        let ar = &g.arenas;
        let pt = |b: &[B; 2]| [b[0].device_ptr(), b[1].device_ptr()];
        let run2 = |k: &_, src: [u64; 2], dst: [u64; 2], xs: &[u32], gr: u32, ln: u32| {
            run_ranks(ctx, 2, &|r| {
                let mut a = ar[r].args(true);
                a.u64(src[r]).u64(dst[r]);
                push_u32s(&mut a, xs);
                push_u32s(&mut a, &[r as u32, 2, ln]);
                launch256(ctx, k, gr, a.u64(to));
            });
            assert_no_gpu_err(ar);
        };
        for (k, n, gr, ln, dir) in [
            (&k_one, 64usize, 1u32, sl, None),
            (&k_one, 256, 1, 1, None),
            (&k_two, 2048, 2, 1, None),
            (&k_one, 7168, 1, 1, Some(0usize)),
            (&k_one, 4 * 7168, 4, 1, Some(1)),
            (&k_one, 7168, 2, 1, Some(2)),
        ] {
            let vs = [
                mk_bf(n, |i| (i % 31) as f32 * 0.25 + 1.0),
                mk_bf(n, |i| 0.5 - (i % 17) as f32 * 0.125),
            ];
            let ib = dir.is_none().then(|| up_bf(ctx, &vs));
            let off = dir.map(|s| 2 * ArxLink::SEND_BYTES + s * ArxLink::DIRECT_SLOT_BYTES);
            if let Some(o) = off {
                for (r, v) in vs.iter().enumerate() {
                    let dst = (ar[r].h[0] as *mut u8).wrapping_add(o);
                    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, dst, n * 2) };
                }
            }
            let sp = match off {
                Some(o) => [ar[0].d[0] + o as u64, ar[1].d[0] + o as u64],
                None => pt(ib.as_ref().unwrap()),
            };
            let ob = alloc_n::<2>(ctx, n * 2);
            run2(k, sp, pt(&ob), &[n as u32], gr, ln);
            check_bf16(ar, &ob, n, 1, 0.0, |_, i| {
                bf16_to_f32(vs[0][i]) + bf16_to_f32(vs[1][i])
            });
        }
        for (k, part, mp, gr, tol) in [
            (&k_rs, 128usize, 64u32, 2u32, 0.0f32),
            (&k_rs, 589_824, 196_608, 4, 0.0),
            (&k_rs8, 884_736, 294_912, 4, 0.25),
        ] {
            let vs = [
                mk_bf(part * 2, |i| (i % 29) as f32 * 0.125 - 1.5),
                mk_bf(part * 2, |i| 0.75 + (i % 19) as f32 * 0.0625),
            ];
            let (ib, ob) = (up_bf(ctx, &vs), alloc_n::<2>(ctx, part * 2));
            run2(k, pt(&ib), pt(&ob), &[part as u32, mp], gr, 1);
            check_bf16(ar, &ob, part, 1, tol, |r, i| {
                bf16_to_f32(vs[0][r * part + i]) + bf16_to_f32(vs[1][r * part + i])
            });
        }
        for w in [64usize, 8256usize] {
            let mut prev: Option<Vec<u16>> = None;
            let vs = [vec![f32_to_bf16(1.0); w], vec![f32_to_bf16(0.005859375); w]];
            let (ib, rb) = (
                up_bf(ctx, &vs),
                upload_bf16(ctx, &vec![f32_to_bf16(-1.0); w]),
            );
            let (wb, ob, sb) = (
                upload_bf16(ctx, &vec![f32_to_bf16(1.0); w]),
                alloc_n::<2>(ctx, w * 2),
                alloc_n::<2>(ctx, w * 2),
            );
            let eps = 1e-6f32;
            let sv = bf16_to_f32(f32_to_bf16(bf16_to_f32(vs[0][0]) + bf16_to_f32(vs[1][0]))) - 1.0;
            let (wo, ws) = (
                bf16_to_f32(f32_to_bf16(sv / (sv * sv + eps).sqrt())),
                f32_to_bf16(sv),
            );
            for sv_on in [false, true] {
                run_ranks(ctx, 2, &|r| {
                    let mut a = ar[r].args(true);
                    let s = if sv_on { sb[r].device_ptr() } else { 0 };
                    let ps = [
                        ib[r].device_ptr(),
                        rb.device_ptr(),
                        wb.device_ptr(),
                        ob[r].device_ptr(),
                        s,
                    ];
                    push_u64s(&mut a, &ps);
                    push_u32s(&mut a, &[1, w as u32, eps.to_bits(), 1, r as u32, 2, 1]);
                    launch256(ctx, &k_norm, 1, a.u64(to));
                });
                assert_no_gpu_err(ar);
                for r in 0..2 {
                    let got = download_bf16(&ob[r], w);
                    for i in [0, w / 2, w - 1] {
                        assert!((bf16_to_f32(got[i]) - wo).abs() <= 1e-2);
                    }
                    if r == 0 {
                        if let Some(ref p) = prev {
                            assert_eq!(got, *p);
                        } else {
                            prev = Some(got);
                        }
                    }
                    if sv_on {
                        let gs = download_bf16(&sb[r], w);
                        assert!(gs[0] == ws && gs[w - 1] == ws);
                    }
                }
            }
        }
        for (k, rows, w, (gr, elem, ln, al, unev)) in [
            (&k_ag, 2, [64, 64], (1, 4, 1, false, false)),
            (&k_ag, 4, [20_480, 20_480], (4, 4, 1, false, false)),
            (&k_ag, 4, [20_480, 20_480], (4, 4, 1, true, false)),
            (&k_agb, 2, [64, 64], (1, 2, 1, false, false)),
            (&k_agb, 4, [40_960, 40_960], (4, 2, 1, false, false)),
            (&k_agu, 3, [13, 19], (1, 4, sl, false, true)),
            (&k_agu, 4, [27_296, 27_312], (4, 4, 1, true, true)),
            (&k_agub, 1, [27_296, 27_312], (1, 2, sl, false, true)),
            (&k_agub, 8, [27_296, 27_312], (4, 2, 1, false, true)),
        ] {
            let b0: Vec<u8> = (0..rows * w[0] * elem)
                .map(|i| (i * 31 + 7) as u8)
                .collect();
            let b1: Vec<u8> = (0..rows * w[1] * elem)
                .map(|i| (i * 17 + 3) as u8)
                .collect();
            let (ib, tot) = (
                [upload_bytes(ctx, &b0), upload_bytes(ctx, &b1)],
                rows * (w[0] + w[1]) * elem,
            );
            let mut ob = alloc_n::<2>(ctx, tot);
            if al {
                ob[0].upload(0, &b0).unwrap();
                ob[1].upload(0, &b1).unwrap();
            }
            let p01 = (w[0] as u64) | ((w[1] as u64) << 32);
            run_ranks(ctx, 2, &|r| {
                let mut a = ar[r].args(true);
                let sp = if al {
                    ob[r].device_ptr()
                } else {
                    ib[r].device_ptr()
                };
                a.u64(sp).u64(ob[r].device_ptr()).u32(rows as u32);
                if unev {
                    push_u64s(&mut a, &[p01, 0, 0, 0]);
                } else {
                    a.u32(w[0] as u32);
                }
                push_u32s(&mut a, &[r as u32, 2, ln]);
                launch256(ctx, k, gr, a.u64(to));
            });
            assert_no_gpu_err(ar);
            let (r0, r1, sb) = (w[0] * elem, w[1] * elem, (w[0] + w[1]) * elem);
            let mut raw = vec![0u8; tot];
            for b in &ob {
                b.download(0, &mut raw).unwrap();
                for row in 0..rows {
                    assert_eq!(&raw[row * sb..row * sb + r0], &b0[row * r0..(row + 1) * r0]);
                    assert_eq!(
                        &raw[row * sb + r0..(row + 1) * sb],
                        &b1[row * r1..(row + 1) * r1]
                    );
                }
            }
        }
        // FP4/RFP4 gather_rows (BF16/F32, disjoint/aliased), RS, and two-shot AR.
        let cos = |a: &[f32], b: &[f32]| {
            let d =
                |u: &[f32], v: &[f32]| u.iter().zip(v).fold(0.0, |s, (x, y)| s + (*x * *y) as f64);
            (d(a, b) / (d(a, a) * d(b, b)).sqrt().max(1e-12)) as f32
        };
        let p = 524_288usize;
        let f32s = |v: &[u16]| v.iter().map(|&b| bf16_to_f32(b)).collect::<Vec<_>>();
        let vs = [0usize, 1].map(|r| {
            mk_bf(p * 2, |i| {
                let nz = f32::from(u8::from(r > 0 || !(i >> 4).is_multiple_of(17)));
                nz * ((((i * (7 + 4 * r)) % 31) as f32 - 15.0) * 0.125) + r as f32 * 0.25
            })
        });
        let (f0, f1) = (f32s(&vs[0]), f32s(&vs[1]));
        let gr_w: Vec<f32> = f0[..p].iter().chain(&f1[..p]).copied().collect();
        let sum_w: Vec<f32> = f0.iter().zip(&f1).map(|(a, b)| a + b).collect();
        let ib = up_bf(ctx, &vs);
        let if32 = [upload_f32(ctx, &f0[..p]), upload_f32(ctx, &f1[..p])];
        let mut ob = alloc_n::<2>(ctx, p * 8);
        for mode in [1u8, 2u8, 4u8] {
            let src = format!("#define ARX_FP4_WIRE {mode}\n{text}");
            let [kg, kgf, kr, kt] = ["gr_bf16io", "gr", "rs_bf16io", "two_bf16io"]
                .map(|n| ctx.compile(&src, &format!("tessera_arx_{n}_fp8")).unwrap());
            for al in [false, true] {
                if al {
                    for r in 0..2 {
                        let raw: Vec<u8> =
                            vs[r][..p].iter().flat_map(|x| x.to_le_bytes()).collect();
                        ob[r].upload(0, &raw).unwrap();
                    }
                }
                let (sp, gr) = if al { (pt(&ob), 1) } else { (pt(&ib), 4) };
                run2(&kg, sp, pt(&ob), &[p as u32; 2], gr, 1);
                let (g0, g1) = (download_bf16(&ob[0], p * 2), download_bf16(&ob[1], p * 2));
                assert!(g0 == g1 && cos(&f32s(&g0), &gr_w) > 0.99);
            }
            run2(&kgf, pt(&if32), pt(&ob), &[p as u32; 2], 4, 1);
            let (o0, o1) = (download_f32(&ob[0], p * 2), download_f32(&ob[1], p * 2));
            assert!(o0 == o1 && cos(&o0, &gr_w) > 0.99);
            run2(&kr, pt(&ib), pt(&ob), &[p as u32, 174_080], 4, 1);
            for (r, o) in ob.iter().enumerate() {
                assert!(cos(&f32s(&download_bf16(o, p)), &sum_w[r * p..(r + 1) * p]) > 0.99);
            }
            run2(&kt, pt(&ib), pt(&ob), &[(p * 2) as u32], 4, 1);
            let (t0, t1) = (download_bf16(&ob[0], p * 2), download_bf16(&ob[1], p * 2));
            assert!(t0 == t1 && cos(&f32s(&t0), &sum_w) > 0.985);
        }
    });
}

#[test]
fn arx_ring4_parity() {
    with_gpu(|ctx| {
        let text = format!(
            "#define ARX_RING_RS 1\n{}",
            flatten_arx("arx.cu", arx::source().0)
        );
        let [k_rs, k_rs8, k_two, k_ag] = [
            "rs_bf16io_bf16",
            "rs_bf16io_fp8",
            "two_bf16io_bf16",
            "allgather",
        ]
        .map(|n| ctx.compile(&text, &format!("tessera_arx_{n}")).unwrap());
        let (g, to) = (open_ring4_loopback(ctx), (10.0 * ctx.ticks()) as u64);
        let ar = &g.arenas;
        let run4 = |k: &_, ib: &[B; 4], ob: &[B; 4], xs: &[u32], gr: u32| {
            run_ranks(ctx, 4, &|r| {
                let mut a = ar[r].args(true);
                a.u64(ib[r].device_ptr()).u64(ob[r].device_ptr());
                push_u32s(&mut a, xs);
                push_u32s(&mut a, &[r as u32, 4, 1]);
                launch256(ctx, k, gr, a.u64(to));
            });
            assert_no_gpu_err(ar);
        };
        for (k, part, mp, gr, step, tol) in [
            (&k_rs, 256usize, 128u32, 2u32, 1usize, 0.0625f32),
            (&k_rs8, 262_144, 262_144, 4, 257, 0.25),
        ] {
            let vs: [_; 4] = std::array::from_fn(|r| {
                mk_bf(part * 4, |i| {
                    (r + 1) as f32 * 0.25 + ((i % 13) as f32 - 6.0) * 0.125
                })
            });
            let (ib, ob) = (up_bf(ctx, &vs), alloc_n::<4>(ctx, part * 2));
            run4(k, &ib, &ob, &[part as u32, mp], gr);
            check_bf16(ar, &ob, part, step, tol, |r, i| {
                (0..4).map(|k| bf16_to_f32(vs[k][r * part + i])).sum()
            });
        }
        let n = 4096usize;
        let vs: [_; 4] =
            std::array::from_fn(|r| mk_bf(n, |i| (r + 1) as f32 * 0.5 + (i % 11) as f32 * 0.125));
        let (ib, ob) = (up_bf(ctx, &vs), alloc_n::<4>(ctx, n * 2));
        run4(&k_two, &ib, &ob, &[n as u32], 2);
        check_bf16(ar, &ob, n, 1, 0.0625, |_, i| {
            (0..4).map(|k| bf16_to_f32(vs[k][i])).sum()
        });
        let (rows, width) = (4usize, 20_480usize);
        let vf: [_; 4] = std::array::from_fn(|r| {
            mk_f32(rows * width, |i| {
                (r + 1) as f32 * 10.0 + (i % 61) as f32 * 0.25
            })
        });
        let (ia, oa) = (
            std::array::from_fn(|r| upload_f32(ctx, &vf[r])),
            alloc_n::<4>(ctx, rows * width * 16),
        );
        run4(&k_ag, &ia, &oa, &[rows as u32, width as u32], 4);
        for ob in &oa {
            let got = download_f32(ob, rows * width * 4);
            for (row, src) in (0..rows).flat_map(|row| (0..4).map(move |src| (row, src))) {
                for col in (0..width).step_by(257) {
                    assert_eq!(
                        got[row * width * 4 + src * width + col],
                        vf[src][row * width + col]
                    );
                }
            }
        }
    });
}
