use crate::ideogram::overlap::pipelined;
use std::time::Duration;
use tessera_tasks::Error;

#[test]
fn pipelined_orders_errors() {
    let slow = |x: usize| {
        std::thread::sleep(Duration::from_millis(10 - 2 * x as u64));
        Ok::<_, Error>(x)
    };
    assert_eq!(pipelined(0..5, Ok, slow).unwrap(), [0, 1, 2, 3, 4]);
    // An earlier `finish` error wins over a later `make` error.
    let make = |i: usize| (i != 3).then_some(i).ok_or_else(|| Error::from("make"));
    let finish = |x: usize| (x != 1).then_some(x).ok_or_else(|| Error::from("finish"));
    assert_eq!(
        pipelined(0..5, make, finish).unwrap_err().to_string(),
        "finish"
    );
    assert_eq!(pipelined(0..5, make, Ok).unwrap_err().to_string(), "make");
}
