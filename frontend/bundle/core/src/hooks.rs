//! Hooks that wrap the weight offer of a model folder.

use std::error::Error;
use std::path::Path;
use tessera_checkpoint::Offer;

/// Wraps a folder's offer it owns. Returns others unchanged.
pub type OfferHook =
    fn(&Path, Box<dyn Offer>) -> Result<Box<dyn Offer>, Box<dyn Error + Send + Sync>>;

tessera_frontend_registry::registry! {
    /// Every offer hook linked into this binary.
    pub static OFFER_HOOKS: All<OfferHook>;
}

/// `offer` of `dir` through each registered hook.
pub(crate) fn hooked(
    dir: &Path,
    mut offer: Box<dyn Offer>,
) -> Result<Box<dyn Offer>, Box<dyn Error + Send + Sync>> {
    for hook in OFFER_HOOKS.iter() {
        offer = (hook.value)(dir, offer)?;
    }
    Ok(offer)
}
