//! Flatten split MLA weights and join indexer normalization parameters.

use std::collections::HashMap;
use std::sync::Arc;
use tessera_checkpoint::{Error, Offer, RawSpan, Slice};
use tessera_engine::Filed;

type Read<T> = std::result::Result<T, Error>;

pub(super) struct SplitOffer {
    inner: Box<dyn Offer>,
    shapes: HashMap<String, ([usize; 3], usize)>,
    norms: HashMap<String, (String, usize)>,
}

impl SplitOffer {
    pub(super) fn new(inner: Box<dyn Offer>) -> Read<Self> {
        let slices = inner.slices();
        let norms: HashMap<_, _> = slices
            .iter()
            .filter_map(|s| {
                let stem = s.name.strip_suffix(".attention.indexer.k_norm.weight")?;
                let [dim] = s.shape.as_slice() else {
                    return None;
                };
                Some((
                    s.name.clone(),
                    (format!("{stem}.attention.indexer.k_norm.bias"), *dim),
                ))
            })
            .collect();
        let mut shapes = HashMap::new();
        for s in &slices {
            let name = s.name.strip_suffix(".weight").unwrap_or(&s.name);
            if !(name.ends_with(".attention.w_kc") || name.ends_with(".attention.w_vc")) {
                continue;
            }
            let Ok(shape @ [_, r, _]) = <[usize; 3]>::try_from(s.shape.as_slice()) else {
                continue;
            };
            if r == 0 {
                return Err(Error::Format(format!(
                    "{}: split MLA rows must be positive",
                    s.name
                )));
            }
            let elem = match s.stored.name() {
                "bf16" | "f16" => 2,
                "f32" => 4,
                _ => {
                    return Err(Error::DType(format!(
                        "{}: split MLA requires plain floats",
                        s.name
                    )));
                }
            };
            shapes.insert(s.name.clone(), (shape, elem));
        }
        for (weight, (bias, dim)) in &norms {
            let w = slices.iter().find(|s| &s.name == weight).unwrap();
            let b = slices
                .iter()
                .find(|s| &s.name == bias)
                .ok_or_else(|| Error::Missing(bias.clone()))?;
            if b.shape != [*dim] || b.stored != w.stored {
                return Err(Error::Format(format!(
                    "{bias}: norm weight and bias must match"
                )));
            }
        }
        Ok(Self {
            inner,
            shapes,
            norms,
        })
    }

    fn reshape(&self, name: &str, shape: &mut Vec<usize>) {
        if let Some(&([h, r, c], _)) = self.shapes.get(name) {
            *shape = vec![h * r, c];
        } else if let Some((_, dim)) = self.norms.get(name) {
            *shape = vec![2, *dim];
        }
    }

    // Read enclosing heads, then retain the requested flattened rows.
    fn rows<T: Clone>(
        &self,
        name: &str,
        (first, count): (usize, usize),
        elem: usize,
        read: impl FnOnce((usize, usize)) -> Read<Vec<T>>,
    ) -> Read<Vec<T>> {
        let ([h, r, c], _) = self.shapes[name];
        let end = first
            .checked_add(count)
            .filter(|&end| end <= h * r)
            .ok_or_else(|| Error::Format(format!("{name}: row range out of bounds")))?;
        if count == 0 {
            return Ok(Vec::new());
        }
        let head = first / r;
        let bytes = read((head, end.div_ceil(r) - head))?;
        let lo = (first % r) * c * elem;
        let hi = lo + count * c * elem;
        let selected = bytes
            .get(lo..hi)
            .ok_or_else(|| Error::Format(format!("{name}: short row read")))?;
        if lo == 0 && hi == bytes.len() {
            return Ok(bytes);
        }
        Ok(selected.to_vec())
    }
}

impl Offer for SplitOffer {
    fn slices(&self) -> Vec<Slice> {
        self.inner
            .slices()
            .into_iter()
            .map(|mut s| {
                self.reshape(&s.name, &mut s.shape);
                s
            })
            .collect()
    }

    fn floats(&self, name: &str) -> Read<Vec<f32>> {
        let mut values = self.inner.floats(name)?;
        if let Some((bias, _)) = self.norms.get(name) {
            values.extend(self.inner.floats(bias)?);
        }
        Ok(values)
    }
    fn packed(&self, name: &str) -> Read<Vec<u8>> {
        let mut values = self.inner.packed(name)?;
        if let Some((bias, _)) = self.norms.get(name) {
            values.extend(self.inner.packed(bias)?);
        }
        Ok(values)
    }
    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        if self.norms.contains_key(name) {
            return None;
        }
        self.inner.filed(name)
    }
    fn raw_span(&self, name: &str) -> Read<Option<RawSpan>> {
        if self.norms.contains_key(name) {
            return Ok(None);
        }
        let mut span = self.inner.raw_span(name)?;
        if let Some(s) = &mut span {
            self.reshape(name, &mut s.shape);
        }
        Ok(span)
    }

    fn float_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<f32>> {
        if let Some((_, dim)) = self.norms.get(name) {
            return norm_rows(name, rows, *dim, self.floats(name)?);
        }
        if !self.shapes.contains_key(name) {
            return self.inner.float_rows(name, rows);
        }
        self.rows(name, rows, 1, |r| self.inner.float_rows(name, r))
    }
    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        if let Some((_, dim)) = self.norms.get(name) {
            let values = self.packed(name)?;
            let stride = values.len() / 2;
            debug_assert!(stride >= *dim);
            return norm_rows(name, rows, stride, values);
        }
        let Some(&(_, elem)) = self.shapes.get(name) else {
            return self.inner.packed_rows(name, rows);
        };
        self.rows(name, rows, elem, |r| self.inner.packed_rows(name, r))
    }
    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        if self.shapes.contains_key(name) || self.norms.contains_key(name) {
            return self.packed_rows(name, rows);
        }
        self.inner.packed_share(name, rows)
    }
    fn packed_axis(&self, name: &str, axis: u32, range: (usize, usize)) -> Read<Vec<u8>> {
        if self.shapes.contains_key(name) || self.norms.contains_key(name) {
            return if axis == 0 {
                self.packed_rows(name, range)
            } else {
                self.packed(name)
            };
        }
        self.inner.packed_axis(name, axis, range)
    }
    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> Read<Vec<u8>> {
        if self.shapes.contains_key(name) || self.norms.contains_key(name) {
            return self.packed(name);
        }
        self.inner.packed_axes(name, axis0, inner)
    }
    fn is_decoded_float(&self, name: &str) -> bool {
        self.inner.is_decoded_float(name)
    }
    tessera_checkpoint::forward_offer!(
        self.inner, name => name;
        notes, origin, mixed_widths, share_align, i64s, max_readers, input_scale,
    );
}

fn norm_rows<T: Clone>(
    name: &str,
    (first, count): (usize, usize),
    stride: usize,
    values: Vec<T>,
) -> Read<Vec<T>> {
    let end = first
        .checked_add(count)
        .filter(|&end| end <= 2)
        .ok_or_else(|| Error::Format(format!("{name}: norm rows out of bounds")))?;
    Ok(values[first * stride..end * stride].to_vec())
}
