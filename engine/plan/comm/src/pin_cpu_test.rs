use crate::pin_cpu::pick_proxy_cpu;

#[test]
fn picks_fastest_cpu() {
    assert_eq!(pick_proxy_cpu(&[0], |_| 3_900_000), None);
    let gb10: Vec<usize> = (0..20).collect();
    let picked = pick_proxy_cpu(&gb10, |c| {
        if (5..=9).contains(&c) || (15..=19).contains(&c) {
            3_900_000
        } else {
            2_800_000
        }
    });
    assert_eq!(picked, Some(19));
}
