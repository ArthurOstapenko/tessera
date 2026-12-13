use crate::client::refusal;

#[test]
fn refused_cpu_features() {
    assert!(refusal(&[]).is_none());
    let text = refusal(&["adx", "avx2"]).unwrap().to_string();
    assert!(text.contains("adx, avx2") && text.contains("--model"));
}
