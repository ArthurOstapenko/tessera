//! The JSON MTP cases in `tests/cases`, one test per file.

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/cases");

macro_rules! cases {
    ($($name:ident),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                tessera_speculate_cases::testing::run_file(DIR, stringify!($name));
            }
        )*

        #[test]
        fn cases_listed() {
            let mut listed = vec![$(stringify!($name).to_string()),*];
            listed.sort();
            assert_eq!(tessera_speculate_cases::testing::files(DIR), listed);
        }
    };
}

cases!(
    batch_mtp_matches_target,
    batch_mtp_paged,
    batch_mtp_paged_ranked,
    batch_mtp_ranked,
    guided_mtp_matches,
    mtp_matches_greedy,
    mtp_tp_pairs,
    solo_mtp_paged,
);
