//! The E4M3 pmul1x codebook against the exlr8 format's test values.

use ring::digest::{SHA256, digest};
use tessera_graph::{E4M3, F16};
use tessera_mem::trellis::{Codebook, form_for_half, packed, parse_form_half};

fn sha256(bytes: &[u8]) -> String {
    digest(&SHA256, bytes)
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Pairs match the format's E4M3 columns, as f16 bits.
#[test]
fn pmul1x_values() {
    let want: [(u32, [u16; 2]); 7] = [
        (0x00000, [0xc300, 0xc300]),
        (0x00001, [0x3e80, 0xb980]),
        (0x12345, [0x3880, 0x2c00]),
        (0x7ffff, [0x3b00, 0x3980]),
        (0x80000, [0xbb80, 0xbf00]),
        (0xbeef5, [0xae00, 0x9800]),
        (0xfffff, [0xad80, 0x3980]),
    ];
    for (state, pair) in want {
        let got = [false, true].map(|odd| Codebook::Pmul1x.weight(state, odd));
        assert_eq!(got, pair.map(|h| F16(h).to_f32()), "state {state:#x}");
    }
}

/// All pairs, as E4M3 bytes, hash as the format's table.
#[test]
fn pmul1x_table() {
    let mut table = Vec::with_capacity(2 << 20);
    for state in 0..1u32 << 20 {
        for odd in [false, true] {
            table.push(E4M3::from(Codebook::Pmul1x.weight(state, odd)).0);
        }
    }
    let want = "b6973dd205d4bc1b87469240f73cac8c05898ac7e12fd37abcb7e0411928d300";
    assert_eq!(sha256(&table), want);
}

/// Tiles of bytes `37j+11` hash as the format's tile table.
#[test]
fn pmul1x_tiles() {
    let want = [
        (3, "37f9be48867ea152"),
        (4, "98da956a07adbc79"),
        (5, "f4946c25b34b2fe0"),
        (6, "7a72d1dd5f2c8478"),
        (8, "79d9ba536e499ff0"),
    ];
    for (k2, prefix) in want {
        let tile: Vec<u8> = (0..16 * k2 as usize).map(|j| (37 * j + 11) as u8).collect();
        let form = form_for_half(k2, Codebook::Pmul1x).unwrap();
        assert_eq!(parse_form_half(form.name()), Some((k2, 4)));
        let t = form.unpack_all(&packed(16, 16, 1, &tile));
        // The format hashes row-major (input, output) values.
        let mut bytes = Vec::with_capacity(1024);
        for row in 0..16 {
            for col in 0..16 {
                bytes.extend(t[col * 16 + row].to_le_bytes());
            }
        }
        assert_eq!(&sha256(&bytes)[..16], prefix, "k2={k2}");
    }
}
