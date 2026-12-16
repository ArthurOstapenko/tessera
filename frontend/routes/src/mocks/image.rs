//! Pictures for `/v1/images/generations`.
use tessera_tasks::api::{GenerateImage, Image, Sizes};
use tessera_tasks::{Error, Worker};
/// Red is the seed, blue the index.
pub(crate) struct MockImage(pub Option<Worker<()>>);
impl GenerateImage for MockImage {
    fn available(&self) -> bool {
        self.0.as_ref().is_none_or(Worker::alive)
    }
    fn takes_requests(&self) -> bool {
        self.0.is_some()
    }
    fn sizes(&self) -> Sizes {
        Sizes {
            step: 2,
            largest: 8,
            default: 2,
            rectangular: true,
        }
    }
    fn generate(
        &self,
        _: &str,
        n: usize,
        seed: u64,
        [width, height]: [usize; 2],
    ) -> Result<Vec<Image>, Error> {
        if let Some(worker) = &self.0 {
            return worker.run_while(|| Ok(()), |_| panic!("failed image worker"));
        }
        let one = |i: usize| Image {
            width,
            height,
            rgba: [seed as u8, 0, i as u8, 255].repeat(width * height),
        };
        Ok((0..n).map(one).collect())
    }
}
