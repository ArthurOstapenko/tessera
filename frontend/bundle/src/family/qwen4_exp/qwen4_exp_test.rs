//! Unit tests for `SplitQkvOffer` virtual slicing and bounds checks.

use super::SplitQkvOffer;
use tessera_checkpoint::{Error as CpError, Offer, Slice, Stored};
use tessera_engine::block;
use tessera_engine::form::BF16_FORM;
use tessera_engine::storage::Form;

const FUSED: &str = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight";
const Q: &str = "model.language_model.layers.0.linear_attn.in_proj_q.weight";
const K: &str = "model.language_model.layers.0.linear_attn.in_proj_k.weight";
const V: &str = "model.language_model.layers.0.linear_attn.in_proj_v.weight";

struct StubOffer {
    slices: Vec<Slice>,
    bytes: Vec<u8>,
    floats: Vec<f32>,
    rows_err: Option<String>,
}

impl Offer for StubOffer {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, CpError> {
        assert_eq!(name, FUSED);
        Ok(self.floats.clone())
    }

    fn packed(&self, name: &str) -> Result<Vec<u8>, CpError> {
        assert_eq!(name, FUSED);
        Ok(self.bytes.clone())
    }

    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, CpError> {
        if let Some(msg) = &self.rows_err {
            return Err(CpError::Format(msg.clone()));
        }
        let _ = (name, rows);
        Err(CpError::DType(format!("{name} cannot be read in rows")))
    }
}

fn stub_offer(form: &'static dyn Form, vals: Vec<f32>, bytes: Vec<u8>) -> Box<dyn Offer> {
    let slice = Slice {
        name: FUSED.into(),
        shape: vec![4, 16],
        stored: Stored::Form(form),
    };
    SplitQkvOffer::wrap_sizes(
        Box::new(StubOffer {
            slices: vec![slice],
            bytes,
            floats: vals,
            rows_err: None,
        }),
        1,
        2,
    )
}

#[test]
fn nvfp4_fallback_slices() {
    let vals: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.125).collect();
    let packed = block::NVFP4.pack(&vals);
    assert_eq!(packed.len(), 40);
    let expected = block::NVFP4.unpack_all(&packed);
    let offer = stub_offer(&block::NVFP4, vals, packed);

    let q_bytes = offer.packed(Q).unwrap();
    let k_bytes = offer.packed(K).unwrap();
    let v_bytes = offer.packed(V).unwrap();
    assert_eq!((q_bytes.len(), k_bytes.len(), v_bytes.len()), (13, 13, 22));
    assert_eq!(block::NVFP4.unpack_all(&q_bytes), expected[0..16]);
    assert_eq!(block::NVFP4.unpack_all(&k_bytes), expected[16..32]);
    assert_eq!(block::NVFP4.unpack_all(&v_bytes), expected[32..64]);

    let v0 = offer.packed_share(V, (0, 1)).unwrap();
    let v1 = offer.packed_rows(V, (1, 1)).unwrap();
    assert_eq!((v0.len(), v1.len()), (13, 13));
    assert_eq!(block::NVFP4.unpack_all(&v0), expected[32..48]);
    assert_eq!(block::NVFP4.unpack_all(&v1), expected[48..64]);

    // Non-DType errors from inner.packed_rows must propagate.
    let err_offer = SplitQkvOffer::wrap_sizes(
        Box::new(StubOffer {
            slices: vec![Slice {
                name: FUSED.into(),
                shape: vec![4, 16],
                stored: Stored::Form(&block::NVFP4),
            }],
            bytes: Vec::new(),
            floats: Vec::new(),
            rows_err: Some("corrupt shard".into()),
        }),
        1,
        2,
    );
    assert!(matches!(err_offer.packed(Q), Err(CpError::Format(_))));
}

#[test]
fn axis_and_axes() {
    let vals: Vec<f32> = (0..64).map(|i| i as f32).collect();
    let packed = BF16_FORM.pack(&vals);
    let offer = stub_offer(BF16_FORM, vals, packed);

    assert_eq!(offer.packed_axis(Q, 0, (0, 1)).unwrap().len(), 32);
    assert_eq!(offer.packed_axis(Q, 1, (0, 8)).unwrap().len(), 32);
    assert_eq!(offer.packed_axes(Q, (0, 1), (1, 0, 8)).unwrap().len(), 32);
    assert_eq!(offer.packed_axes(V, (0, 1), (1, 0, 8)).unwrap().len(), 64);
    assert_eq!(
        offer.packed_axes(V, (0, 1), (1, 0, 8)).unwrap(),
        offer.packed(V).unwrap()
    );
}

#[test]
fn rejects_oob_slices() {
    let vals: Vec<f32> = (0..64).map(|i| i as f32).collect();
    let packed = BF16_FORM.pack(&vals);
    let offer = stub_offer(BF16_FORM, vals, packed);

    assert!(matches!(
        offer.packed_rows(Q, (0, 3)),
        Err(CpError::Format(_))
    ));
    assert!(matches!(
        offer.packed_share(Q, (1, 1)),
        Err(CpError::Format(_))
    ));
    assert!(matches!(
        offer.packed_axis(Q, 0, (0, 2)),
        Err(CpError::Format(_))
    ));
    assert!(matches!(
        offer.packed_rows(Q, (usize::MAX, 1)),
        Err(CpError::Format(_))
    ));

    let short = stub_offer(&block::NVFP4, vec![0.0; 10], vec![0u8; 8]);
    assert!(matches!(short.floats(V), Err(CpError::Format(_))));
    assert!(matches!(short.packed(Q), Err(CpError::Format(_))));
}
