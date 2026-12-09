//! Scalar parity checks for the rows=1 split-K decode kernel.

macro_rules! parity_test {
    ($($name:ident),+ $(,)?) => {
        $(
            #[test]
            fn $name() {
                tessera_intel_trellis::testutil::$name();
            }
        )+
    };
}

parity_test!(wht_window_parity, narrow_parity, ocloc_ze_info_gates);
