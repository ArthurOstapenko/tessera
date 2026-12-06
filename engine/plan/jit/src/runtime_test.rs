use crate::failure;
use crate::runtime::{dot_form, rd_form};
use tessera_codegen::form::LOADS;
use tessera_codegen::trellis::alloc_mixed;

#[test]
fn mixed_reads_fit() {
    // Two 16x16 matrices at two and three bits: `bytes` overshoots.
    let (w, _) = alloc_mixed(16, 16, 1, &[2, 3]);
    let form = LOADS
        .iter()
        .position(|f| f.name() == "trellis_mix")
        .unwrap();
    let x: Vec<u8> = [1.0f32; 256].iter().flat_map(|v| v.to_le_bytes()).collect();
    let (wp, n) = (w.as_ptr(), w.len());
    // SAFETY: each pointer holds the length passed with it.
    let last = unsafe {
        dot_form(form, x.as_ptr(), x.len(), 0, wp, n, 256, 256);
        rd_form(form, wp, n, 511)
    };
    assert_eq!((failure(), last), (None, LOADS[form].unpack(&w, 511)));
}
