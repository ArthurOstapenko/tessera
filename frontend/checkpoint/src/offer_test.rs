use crate::Stored;
use tessera_engine::storage::named;

#[test]
fn names_round_trip() {
    let form = Stored::Form(named("u32").unwrap());
    let names = ["f32", "bf16", "f16", "other"];
    for (name, stored) in
        names
            .into_iter()
            .zip([Stored::F32, Stored::BF16, Stored::F16, Stored::Other])
    {
        assert_eq!(stored.name(), name);
        assert_eq!(Stored::parse(name).unwrap(), stored);
    }
    assert_eq!(Stored::parse(form.name()).unwrap().name(), "u32");
}

#[test]
fn unknown_name_fails() {
    let e = Stored::parse("q9_9").unwrap_err();
    assert!(e.to_string().contains("q9_9"), "{e}");
}
