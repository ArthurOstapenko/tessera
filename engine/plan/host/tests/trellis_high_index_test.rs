//! High-index (>= 2^32) trellis codegen decoder regression tests.

use tessera_codegen::Precision;
use tessera_codegen::form::{F32_FORM, Load, named};
use tessera_codegen::ir::{BinOp, Body, Expr, Param, Stmt, Ty};
use tessera_codegen::trellis::packed;
use tessera_host::exec::{self, ArgVal, Grid};

/// Paged 4096x4096 descriptor with distinct tiles at experts 0, 256.
fn paged_two_experts(tile_a: &[u8], tile_b: &[u8]) -> Vec<u8> {
    let inp = 4096u32;
    let out = 4096u32;
    let side = 0x8000_0001u32;
    let inv = (1.0f32 / inp as f32).to_bits();
    let experts = 257usize;
    let base_a = (24 + experts * 8) as u64;
    let base_b = base_a + tile_a.len() as u64;
    let mut buf = Vec::with_capacity(base_b as usize + tile_b.len());
    for word in [inp, out, side, inv, experts as u32, 0] {
        buf.extend_from_slice(&word.to_le_bytes());
    }
    for m in 0..experts {
        let base = if m == 256 { base_b } else { base_a };
        buf.extend_from_slice(&base.to_le_bytes());
    }
    buf.extend_from_slice(tile_a);
    buf.extend_from_slice(tile_b);
    buf
}

/// Paged 16384x262272 matrix mapping tile at `i = 2^32` to `tile`.
fn paged_large_matrix(tile: &[u8]) -> Vec<u8> {
    let inp = 16_384u32;
    let out = 262_272u32;
    let side = 0x8000_0001u32;
    let inv = (1.0f32 / inp as f32).to_bits();
    let tile_off = 32u64;
    let t_high = ((262_144u64 / 128) * (inp as u64 / 2)) * tile.len() as u64;
    let base = tile_off.wrapping_sub(t_high);
    let mut buf = Vec::with_capacity(tile_off as usize + tile.len());
    for word in [inp, out, side, inv, 1, 0] {
        buf.extend_from_slice(&word.to_le_bytes());
    }
    buf.extend_from_slice(&base.to_le_bytes());
    buf.extend_from_slice(tile);
    buf
}

fn eval_decoders(form: &'static dyn Load, buf: &mut [u8], hi: u32, lo: u32) -> [f32; 5] {
    let one = form.decoder(false).unwrap();
    let four = form.decoder(true).unwrap();
    let idx = Expr::bin(
        BinOp::BitOr,
        Expr::bin(
            BinOp::Shl,
            Expr::cast(Ty::U64, Expr::var("hi")),
            Expr::lit(32),
        ),
        Expr::cast(Ty::U64, Expr::var("lo")),
    );
    let body = Body {
        entry: "read_high".into(),
        params: vec![
            Param::Buffer {
                name: "w".into(),
                form,
                writes: false,
            },
            Param::Buffer {
                name: "out".into(),
                form: F32_FORM,
                writes: true,
            },
            Param::Scalar {
                name: "hi".into(),
                ty: Ty::U32,
            },
            Param::Scalar {
                name: "lo".into(),
                ty: Ty::U32,
            },
        ],
        stmts: vec![
            Stmt::Let {
                name: "idx".into(),
                init: idx,
            },
            Stmt::Assign {
                target: Expr::index(Expr::var("out"), Expr::lit(0)),
                op: None,
                value: Expr::Fn(one.name, Ty::F32, vec![Expr::var("w"), Expr::var("idx")]),
            },
            Stmt::Let {
                name: "q".into(),
                init: Expr::Fn(four.name, Ty::F32x4, vec![Expr::var("w"), Expr::var("idx")]),
            },
            Stmt::Assign {
                target: Expr::index(Expr::var("out"), Expr::lit(1)),
                op: None,
                value: Expr::Field(Box::new(Expr::var("q")), 'x'),
            },
            Stmt::Assign {
                target: Expr::index(Expr::var("out"), Expr::lit(2)),
                op: None,
                value: Expr::Field(Box::new(Expr::var("q")), 'y'),
            },
            Stmt::Assign {
                target: Expr::index(Expr::var("out"), Expr::lit(3)),
                op: None,
                value: Expr::Field(Box::new(Expr::var("q")), 'z'),
            },
            Stmt::Assign {
                target: Expr::index(Expr::var("out"), Expr::lit(4)),
                op: None,
                value: Expr::Field(Box::new(Expr::var("q")), 'w'),
            },
        ],
        ret: None,
        helpers: form.header(),
        lanes: 0,
    };
    let mut out = vec![0u8; 20];
    let args = [
        ArgVal::Buf {
            at: 0,
            skip: 0,
            form,
        },
        ArgVal::Buf {
            at: 1,
            skip: 0,
            form: F32_FORM,
        },
        ArgVal::U32(hi),
        ArgVal::U32(lo),
    ];
    let grid = Grid {
        groups: 1,
        threads: 1,
    };
    exec::run(
        &body,
        &args,
        &mut [buf, &mut out],
        grid,
        1,
        Precision::EXACT,
    );
    let mut vals = [0.0f32; 5];
    for (i, chunk) in out.as_chunks::<4>().0.iter().enumerate() {
        vals[i] = f32::from_le_bytes(*chunk);
    }
    vals
}

#[test]
fn decoders_above_u32() {
    for (name, k2) in [
        ("trellis_k1p5_pmcgx", 3usize),
        ("trellis_k2p5_pmcgx", 5),
        ("trellis_k1p5_pmul1x_f16", 3),
        ("trellis_k2p5_pmul1x_f16", 5),
    ] {
        let form = named(name).unwrap();
        let tile_a: Vec<u8> = (0..16 * k2).map(|j| (37 * j + 11) as u8).collect();
        let tile_b: Vec<u8> = (0..16 * k2).map(|j| (53 * j + 97) as u8).collect();
        let want_a = form.unpack_all(&packed(16, 16, 1, &tile_a));
        let want_b = form.unpack_all(&packed(16, 16, 1, &tile_b));
        assert_ne!(want_a[0].to_bits(), want_b[0].to_bits(), "{name}");

        let mut paged = paged_two_experts(&tile_a, &tile_b);
        let got_a = eval_decoders(form, &mut paged, 0, 0);
        let got_b = eval_decoders(form, &mut paged, 1, 0);

        assert_eq!(got_a[0].to_bits(), want_a[0].to_bits(), "{name} m=0 one");
        assert_eq!(got_b[0].to_bits(), want_b[0].to_bits(), "{name} m=256 one");
        for lane in 0..4 {
            assert_eq!(
                got_a[1 + lane].to_bits(),
                want_a[lane].to_bits(),
                "{name} m=0 x4[{lane}]"
            );
            assert_eq!(
                got_b[1 + lane].to_bits(),
                want_b[lane].to_bits(),
                "{name} m=256 x4[{lane}]"
            );
        }
    }
}

#[test]
fn within_matrix_above_u32() {
    for (name, k2) in [
        ("trellis_k1p5_pmcgx", 3usize),
        ("trellis_k2p5_pmcgx", 5),
        ("trellis_k1p5_pmul1x_f16", 3),
        ("trellis_k2p5_pmul1x_f16", 5),
    ] {
        let form = named(name).unwrap();
        let tile: Vec<u8> = (0..16 * k2).map(|j| (71 * j + 29) as u8).collect();
        let want = form.unpack_all(&packed(16, 16, 1, &tile));
        let mut paged = paged_large_matrix(&tile);

        for row in [0u32, 4] {
            let got = eval_decoders(form, &mut paged, 1, row);
            let at = row as usize;
            assert_eq!(got[0].to_bits(), want[at].to_bits(), "{name} r={row} one");
            for lane in 0..4 {
                assert_eq!(
                    got[1 + lane].to_bits(),
                    want[at + lane].to_bits(),
                    "{name} r={row} x4[{lane}]"
                );
            }
        }
    }
}
