//! Codegen trellis lookup overflow regression tests.

use tessera_codegen::trellis::{form_for, form_for_half};
use tessera_mem::trellis::Codebook;

#[test]
fn form_for_overflow() {
    assert!(form_for(2, Codebook::Pmcgx).is_some());
    assert!(form_for_half(3, Codebook::Pmcgx).is_some());
    assert!(form_for_half(5, Codebook::Pmul1xF16).is_some());
    for bad in [0x8000_0002u32, 0x8000_0003, u32::MAX] {
        for book in Codebook::ALL {
            assert!(form_for(bad, book).is_none(), "{bad:#x} {book:?}");
        }
    }
}
