use crate::status::Report;

#[test]
fn asking_is_base64_line() {
    let osc = Report::Asking("Run tesserax\nserve?".into()).osc();
    let expected = "\x1b]7501;state=blocked:kind=permission:msg=UnVuIHRlc3NlcmF4IHNlcnZlPw==:app=tesserax\x1b\\";
    assert_eq!(osc, expected);
}

#[test]
fn working_carries_its_percent() {
    let osc = Report::Working(Some(40)).osc();
    assert_eq!(
        osc,
        "\x1b]7501;state=working:progress=40:app=tesserax\x1b\\"
    );
}
