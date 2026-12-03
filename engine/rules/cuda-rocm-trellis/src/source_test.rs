use crate::{prefill_source, trellis_source};

#[test]
fn trellis_entries() {
    for entry in [
        "dtr_prep(",
        "DTR_PRE_DEF(dtr_pre_k4_t4,",
        "DTR_PRE_DEF(dtr_pre_k4_t4s,",
        "DTR_PRE_DEF(dtr_pre_k4_t4r,",
        "DTR_PRE_DEF(dtr_pre_k4_t8,",
        "DTR_PRE_DEF(dtr_pre_k4_t8s,",
        "DTR_PRE_DEF(dtr_pre_k4_t8r,",
        "DTR_PRE_DEF(dtr_pre_k4_t16,",
        "DTR_PRE_DEF(dtr_pre_k4_t16s,",
        "DTR_PRE_DEF(dtr_pre_k4_t16r,",
        "dtr_reduce_epi(",
        "PTR_M1(k2_mul1_t, 4u)",
        "PTR_M1(k3_mul1_t, 6u)",
        "PTR_M1(k4_mul1_t, 8u)",
    ] {
        assert!(prefill_source().contains(entry), "missing {entry}");
    }
    for entry in [
        "DTR_DEF(dtr_k4_t4s,",
        "DTR_DEF(dtr_k4_t4,",
        "DTR_DEF(dtr_k4_mul1_t1s,",
        "DTR_DEF(dtr_k4_mul1_t4,",
        "DTR_GEN_DEF(dtr_gen4,",
        "dtr_reduce(",
        "PTR_PMCGX_DEF(ptr_k3_pmcgx_t,",
        "PTR_PMCGX_DEF(ptr_k4_pmcgx_t,",
        "PTR_BOOK_DEF(ptr_k2_mul1_t,",
        "PTR_BOOK_DEF(ptr_k4_mul1_t,",
        "ptr_pmcgx_t(",
        "ptr_gen(",
    ] {
        assert!(trellis_source().contains(entry), "missing {entry}");
    }
}
