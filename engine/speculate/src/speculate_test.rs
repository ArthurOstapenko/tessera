use crate::speculate::SharedSum;
use std::cell::RefCell;
use std::rc::Rc;
use tessera_graph::DType;
use tessera_run::{AddNorm, Error as RunError, Sum};

struct StubSum;

impl Sum for StubSum {
    fn sum(&mut self, _: u64, _: u64, _: usize, _: DType) -> Result<(), RunError> {
        Ok(())
    }

    fn sum_add_norm(&mut self, _: AddNorm) -> Result<bool, RunError> {
        Ok(true)
    }
}

#[test]
fn sum_add_norm() {
    let inner: Rc<RefCell<Box<dyn Sum>>> = Rc::new(RefCell::new(Box::new(StubSum)));
    let mut shared = SharedSum(inner);
    let args = AddNorm {
        from: 0,
        resid: 0,
        weight: 0,
        out: 0,
        save: None,
        rows: 1,
        width: 16,
        eps: 1e-5,
        wire: DType::Fp8,
        w_bf16: true,
    };
    assert!(shared.sum_add_norm(args).unwrap());
}
