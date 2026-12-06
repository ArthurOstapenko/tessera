//! CUDA LM head picks, screened by an INT4 copy.

mod dualhead;

pub use dualhead::SCREEN_KERNEL;

use tessera_device::module_text as kernel_text;
