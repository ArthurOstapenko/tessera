//! Dimension sizes bound for one interpreter launch.

use crate::tensor::Error;
use std::collections::BTreeMap;
use tessera_graph::{DimExpr, DimName, Graph, Shape, Size};

/// Dimension sizes for one launch.
pub(crate) struct Sizes<'a> {
    g: &'a Graph,
    bound: BTreeMap<DimName, u64>,
}

impl<'a> Sizes<'a> {
    pub(crate) fn new(g: &'a Graph) -> Self {
        Self {
            g,
            bound: BTreeMap::new(),
        }
    }

    fn of(&self, name: DimName) -> Option<u64> {
        match self.g.dims.iter().find(|d| d.name == name)?.size {
            Size::Fixed(n) => Some(n),
            // A bounded axis no port names is its bound.
            Size::Bounded(max) => Some(self.bound.get(&name).copied().unwrap_or(max)),
        }
    }

    pub(crate) fn expr(&self, e: &DimExpr) -> Result<usize, Error> {
        let unknown = || Error::Mismatch(format!("{e} has no size in this launch"));
        let poly = e.poly(&self.g.dims).map_err(|_| unknown())?;
        let n = poly.eval(&|name| self.of(name)).ok_or_else(unknown)?;
        Ok(n as usize)
    }

    pub(crate) fn shape(&self, s: &Shape) -> Result<Vec<usize>, Error> {
        s.0.iter().map(|e| self.expr(e)).collect()
    }

    /// Binds bounded names that appear bare in `s`.
    pub(crate) fn learn(&mut self, s: &Shape, actual: &[usize]) -> Result<(), Error> {
        if s.rank() != actual.len() {
            return Err(Error::Mismatch(format!("{actual:?} does not fit {s}")));
        }
        for (e, &n) in s.0.iter().zip(actual) {
            let DimExpr::Dim(name) = e else { continue };
            let Some(dim) = self.g.dims.iter().find(|d| d.name == *name) else {
                continue;
            };
            if let Size::Bounded(max) = dim.size {
                let n = n as u64;
                let seen = *self.bound.entry(*name).or_insert(n);
                if n > max || seen != n {
                    let msg = format!("{name:?} = {n} (bound {max}, seen {seen})");
                    return Err(Error::Mismatch(msg));
                }
            }
        }
        Ok(())
    }
}
