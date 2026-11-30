use crate::draft_vocab::{DraftVocabState, draft_vocab_bucket, initial_draft_vocab};

#[test]
fn vocab_buckets_widen() {
    let full = 248_320;
    assert_eq!(draft_vocab_bucket(0, full), 65_536);
    assert_eq!(draft_vocab_bucket(65_536, full), 81_920);
    assert_eq!(draft_vocab_bucket(248_000, full), full);
    let mut en: Vec<u32> = (0..38).map(|i| 100 + i * 1_500).collect();
    en.extend([75_000, 82_000, 140_000]);
    assert_eq!(initial_draft_vocab(&en, full), 65_536);
    let mut st = DraftVocabState::new(&en, Some(full));
    assert_eq!(st.limit(), Some(65_536));
    st.observe(&[120_000, 100, 200, 300, 400, 500]);
    assert_eq!(st.limit(), Some(65_536));
    st.observe(&[125_000, 130_000, 135_000]);
    assert_eq!(st.limit(), Some(147_456));
    assert_eq!(
        DraftVocabState::new(&[1, 2], Some(32_768)).limit(),
        Some(32_768)
    );
}
