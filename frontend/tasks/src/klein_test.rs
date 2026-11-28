use crate::api::Image;
use crate::klein::sigmas;
use crate::png::encode;

/// Diffusers' schedule for 512x512 in 4 steps.
#[test]
fn shifted_sigmas() {
    let want = [1.0, 0.958_085, 0.883_982, 0.717_497, 0.0];
    for (got, want) in sigmas(1024, 4).iter().zip(want) {
        assert!((got - want).abs() < 1e-6, "{got} against {want}");
    }
}

fn ref_crc(bytes: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in bytes {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = if c & 1 == 1 {
                0xedb8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
    }
    !c
}

fn ref_encode(image: &Image) -> Vec<u8> {
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |kind: &[u8], data: &[u8]| {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let body = [kind, data].concat();
        out.extend_from_slice(&body);
        out.extend_from_slice(&ref_crc(&body).to_be_bytes());
    };
    let mut head = (image.width as u32).to_be_bytes().to_vec();
    head.extend_from_slice(&(image.height as u32).to_be_bytes());
    head.extend_from_slice(&[8, 6, 0, 0, 0]);
    chunk(b"IHDR", &head);
    let mut raw = Vec::new();
    if image.width > 0 {
        for row in image.rgba.chunks(image.width * 4) {
            raw.push(0);
            raw.extend_from_slice(row);
        }
    }
    let mut z = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65_535).collect();
    for (i, b) in blocks.iter().enumerate() {
        z.push(u8::from(i + 1 == blocks.len()));
        let len = b.len() as u16;
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(b);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &x in &raw {
        a = (a + u32::from(x)) % 65_521;
        b = (b + a) % 65_521;
    }
    z.extend_from_slice(&((b << 16) | a).to_be_bytes());
    chunk(b"IDAT", &z);
    chunk(b"IEND", &[]);
    out
}

#[test]
fn png_bit_exact() {
    let cases = [
        Image {
            width: 0,
            height: 0,
            rgba: vec![],
        },
        Image {
            width: 1,
            height: 1,
            rgba: vec![1, 2, 3, 255],
        },
        Image {
            width: 7,
            height: 5,
            rgba: (0..140).map(|i| (i * 19 + 3) as u8).collect(),
        },
        Image {
            width: 128,
            height: 130,
            rgba: (0..66_560).map(|i| ((i * 37) >> 2) as u8).collect(),
        },
        Image {
            width: 256,
            height: 256,
            rgba: vec![0xff; 262_144],
        },
    ];
    for img in &cases {
        assert_eq!(
            encode(img),
            ref_encode(img),
            "mismatch for {}x{}",
            img.width,
            img.height
        );
    }
}
