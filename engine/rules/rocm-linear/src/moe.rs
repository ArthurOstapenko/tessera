//! RDNA 3/3.5 ROCm picked trellis matmul for MoE experts.

use tessera_device::rocm_rule;
use tessera_device_linear::{BLOCK, PickedTrellis, RocmSource};
use tessera_lower::sites::Coded;
use tessera_lower::{Draft, T, Tree};
use tessera_mem::trellis::{parse_form, parse_mix_form};

const ROCM_MOE: &str = include_str!("moe.cu");

tessera_device::device_module!(pub(crate) rocm_moe_source = Rocm("rocm_moe.kernel", ROCM_MOE));

/// Matches rotated or plain picked trellis matmuls on ROCm.
fn propose_rocm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find(tree, at, BLOCK)?;
    if site.any_bf16() {
        return None;
    }
    let name = site.form.name();
    let (bits, book) = parse_form(name).or_else(|| parse_mix_form(name).map(|b| (0, b)))?;
    let kernel = PickedTrellis {
        site,
        bits,
        book,
        rocm: RocmSource(Some(rocm_moe_source())),
        chunk: None,
        min_blocks: None,
        gen_min_blocks: None,
    };
    Some(vec![Draft::new(kernel, reads, site.rows * site.n)])
}

rocm_rule!("rocm_picked_trellis", propose_rocm);
