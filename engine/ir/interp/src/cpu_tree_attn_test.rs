use crate::cpu_tree_attn::{apply_tree_causal, compact_kept, tree_key_visible};
use tessera_mem::Tensor;

#[test]
fn tree_mask_and_compact() {
    assert!(tree_key_visible(0, 0, 10, 4, 0b0101));
    assert!(tree_key_visible(4, 0, 10, 4, 0b0101));
    assert!(!tree_key_visible(5, 0, 10, 4, 0b0101));
    assert!(tree_key_visible(6, 0, 10, 4, 0b0101));

    let mut scores = vec![1.0f32; 12];
    apply_tree_causal(&mut scores, 6, &[2, 0b0101, 0, 2, 0b1011, 0]).unwrap();
    assert!(scores[3].is_infinite() && scores[3].is_sign_negative());
    assert_eq!(scores[4], 1.0);
    assert!(scores[10].is_infinite() && scores[10].is_sign_negative());
    assert_eq!(scores[11], 1.0);

    // Overlapping cycle: [0, 1, 2] <- [2, 0, 1].
    let kv = Tensor::f32(vec![1, 3, 2], vec![10.0, 11.0, 20.0, 21.0, 30.0, 31.0]);
    let s = Tensor::u32(vec![3], vec![0, 0, 0]);
    let src = Tensor::u32(vec![3], vec![2, 0, 1]);
    let dst = Tensor::u32(vec![3], vec![0, 1, 2]);
    let (next, _) = compact_kept(&kv, &[true; 3], [&s, &src, &dst], 1).unwrap();
    assert_eq!(
        next.floats().unwrap(),
        &[30.0, 31.0, 10.0, 11.0, 20.0, 21.0]
    );
}
