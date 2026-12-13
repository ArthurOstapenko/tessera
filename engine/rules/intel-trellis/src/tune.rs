//! Tuning knobs for Intel trellis prefill.

tessera_lower::knob_table! {
    kernel "intel_trellis_prefill" as PrefillTune;
    pre_min_rows = 32, knob 1..=65536;
}

tessera_lower::knob_table! {
    kernel "intel_picked_trellis_prefill" as PickedPrefillTune;
    pre_min_rows = 64, knob 1..=65536;
    // Two same-expert tiles per weight decode.
    pair = 1, knob 0..=1;
}

tessera_lower::knob_table! {
    kernel "intel_trellis_mix" as MixTune;
    bucket_rows = 16, knob 1..=64;
}
