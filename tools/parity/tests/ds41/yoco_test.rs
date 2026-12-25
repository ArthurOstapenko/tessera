#[test]
fn yoco_bounds_lower() {
    tessera_parity::ds41_vision::check_yoco_bounds();
}

#[test]
fn yoco_prefill_parity() {
    tessera_parity::ds41_vision::check_yoco();
}

#[test]
fn yoco_dspark_parity() {
    tessera_parity::ds41_vision::check_yoco_dspark();
}

#[test]
fn yoco_adopt_floor_parity() {
    tessera_parity::ds41_vision::check_yoco_adopt_floor();
}
