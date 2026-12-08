use tessera_bundle::drama3::{Drama3Meta, Drama3Runner, FrameSampling};

#[test]
fn runner_api_surface() {
    let s = FrameSampling::default();
    assert!(s.temperature > 0.0 && s.top_k > 0);
    let _: fn(&Drama3Runner) -> &Drama3Meta = Drama3Runner::meta;
    let _ = Drama3Runner::open;
    let _ = Drama3Runner::tokenizer;
    let _ = Drama3Runner::prefill_slot;
    let _ = Drama3Runner::step_tower;
    let _ = Drama3Runner::step_backbone;
    let _ = Drama3Runner::step_frames;
    let _ = Drama3Runner::deactivate_slot;
}
