use super::*;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use tessera_codec::{Error, MakeInputs, Params, Room, Tower, VisionCodec, encode_png};

struct Stub(Params, AtomicUsize);
impl Tower for Stub {
    fn run(&self, inputs: MakeInputs) -> Result<Vec<f32>, Error> {
        self.1.fetch_add(1, Relaxed);
        let m = inputs()[0].shape[0];
        Ok((0..m * 2).map(|i| (i / 2) as f32 + 10.0).collect())
    }
    fn params(&self) -> &Params {
        &self.0
    }
}

#[test]
fn codec_encode() {
    for (w, h, r) in [(1, 1, (1, 1)), (28, 28, (1, 1)), (3080, 1540, (28, 55))] {
        assert_eq!(plan_grid(w, h, 1540, 3025).unwrap(), r);
    }
    assert_eq!(plan_grid(1540, 1540, 1540, 256).unwrap(), (16, 16));
    assert!(plan_grid(0, 10, 1540, 3025).is_err());
    let al = encode_png(2, 1, &[0, 0, 0, 0, 200, 10, 20, 255]).unwrap();
    let px = decode_rgb_white(&al).unwrap().pixels;
    assert_eq!(px, [255, 255, 255, 200, 10, 20]);
    let p = Params {
        newline: Some(vec![-1.0, -2.0]),
        pos_embed: Some(vec![-3.0, -4.0]),
        max_hw: Some([1540, 1540]),
        pos_grid: 0,
        min_pixels: 0,
        max_pixels: 0,
        max_merged: 4,
    };
    let a = encode_png(56, 56, &vec![128; 56 * 56 * 4]).unwrap();
    let b = encode_png(56, 28, &vec![64; 56 * 28 * 4]).unwrap();
    let t = Stub(p, AtomicUsize::new(0));
    let out = Mistral5.encode(&t, &[a.clone(), b.clone()], Room::new(9));
    let (e, h, sp) = out.unwrap();
    assert_eq!((t.1.load(Relaxed), h), (2, 2));
    assert_eq!(sp, [(6, 0, 2, 2, 3), (3, 6, 1, 2, 3)]);
    assert_eq!(
        (&e[4..6], &e[10..12], &e[16..18]),
        (&[-1., -2.][..], &[-3., -4.][..], &[-3., -4.][..])
    );
    assert!(Mistral5.encode(&t, &[a, b], Room::new(8)).is_err());
    assert_eq!(t.1.load(Relaxed), 2);
    let (fh, fw) = rope_freqs();
    assert!((fh[0] - 1.0).abs() < 1e-12);
    assert!((fw[0] - 10_000.0_f64.powf(-2. / 128.)).abs() < 1e-12);
    let pr = prepare_rgb(&[255, 0, 128].repeat(784), 28, 28, 1540, 3025).unwrap();
    let ts = pack_batch(&[pr]);
    assert!((ts[0].floats().unwrap()[0] - (1.0 - CLIP_MEAN[0]) / CLIP_STD[0]).abs() < 1e-6);
    assert!(
        (ts[1].floats().unwrap()[3 * ROPE_HALF + ROPE_QUARTER] - fw[0].cos() as f32).abs() < 1e-6
    );
    assert!((ts[2].floats().unwrap()[3 * ROPE_HALF] - fh[0].sin() as f32).abs() < 1e-6);
    let big = prepare_rgb(&vec![99; 336 * 336 * 3], 336, 336, 1540, 3025).unwrap();
    let mut seq = vec![0.0f32; big.mh * big.mw * MERGE_AREA * PATCH_DIM];
    patchify_merged_range(&big.rgb, &mut seq, &clip_luts(), big.mw, 0);
    assert_eq!(pack_batch(&[big])[0].floats().unwrap(), seq.as_slice());
}
