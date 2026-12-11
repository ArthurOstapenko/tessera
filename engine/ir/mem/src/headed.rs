//! Weight forms whose header holds their rows and columns.

/// `(rows, cols)` from a `magic` header. Slot padding may follow.
pub(crate) fn dims(
    bytes: &[u8],
    magic: u32,
    align: usize,
    total: fn(usize, usize) -> usize,
) -> Option<(usize, usize)> {
    let word = |at: usize| Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?));
    if word(0)? != magic {
        return None;
    }
    let (rows, cols) = (word(4)? as usize, word(8)? as usize);
    (cols.is_multiple_of(align) && bytes.len() >= total(rows, cols)).then_some((rows, cols))
}

/// `Form` methods every headed 2D form shares.
macro_rules! headed_form {
    ($head:expr, $dims:path) => {
        fn dtype(&self) -> DType {
            DType::F32
        }

        fn count(&self, bytes: &[u8]) -> Option<usize> {
            $dims(bytes).map(|(rows, cols)| rows * cols)
        }

        fn read(&self) -> Read {
            Read::Decode
        }

        fn fits_size(&self, elements: usize, bytes: usize) -> bool {
            bytes > $head && bytes <= self.bytes(elements)
        }

        fn checks_bytes(&self) -> bool {
            true
        }

        fn fits(&self, elements: usize, bytes: &[u8]) -> bool {
            self.fits_shape(&[elements], bytes)
        }

        fn narrow(&self) -> bool {
            true
        }

        /// Only exact packed bytes, without padding.
        fn fits_shape(&self, shape: &[usize], bytes: &[u8]) -> bool {
            let Some((rows, cols)) = $dims(bytes) else {
                return false;
            };
            let shaped = match *shape {
                [r, c] => (r, c) == (rows, cols),
                [len] => len == rows * cols,
                _ => false,
            };
            shaped && bytes.len() == self.bytes_shape(&[rows, cols])
        }

        fn pack(&self, data: &[f32]) -> Vec<u8> {
            self.pack_shape(&[1, data.len()], data)
        }

        fn unpack_all(&self, bytes: &[u8]) -> Vec<f32> {
            let count = self.count(bytes).expect("a valid header");
            (0..count).map(|i| self.unpack(bytes, i)).collect()
        }

        fn share(&self, _: &[u8], _: [usize; 3], _: [usize; 2]) -> Option<Vec<u8>> {
            None
        }

        fn shares(&self, _: &[usize], _: usize, _: usize) -> bool {
            false
        }
    };
}

pub(crate) use headed_form;
