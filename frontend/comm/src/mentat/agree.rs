//! Pre-RDMA rank agreement over the bootstrap TCP transport.

use serde::{Deserialize, Serialize};
use tessera_engine::comm::{Error, Transport};

/// Cluster identity and planned RDMA rails exchanged before RDMA setup.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ClusterSpec {
    pub(crate) model: String,
    pub(crate) claim_tag: String,
    #[serde(default)]
    pub(crate) rail_ips: Vec<Vec<String>>,
}

/// Authoritative cluster configuration agreed across every rank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AgreedCluster {
    pub(crate) model: String,
    pub(crate) claim_tag: String,
    pub(crate) rail_ips: Vec<Vec<String>>,
    pub(crate) my_rails: Vec<String>,
}

/// Exchanges specs over `boot`, validates parity, adopts rank-0 rails.
pub(crate) fn agree(boot: &mut dyn Transport, mine: &ClusterSpec) -> Result<AgreedCluster, Error> {
    let encoded =
        serde_json::to_vec(mine).map_err(|e| Error::Fit(format!("encoding cluster spec: {e}")))?;
    let raw = boot.exchange(&encoded)?;
    let ranks = boot.ranks() as usize;
    if raw.len() != ranks {
        return Err(Error::Fit(format!(
            "expected {ranks} cluster specs, got {}",
            raw.len()
        )));
    }
    let mut specs = Vec::with_capacity(ranks);
    for (r, bytes) in raw.iter().enumerate() {
        let spec: ClusterSpec = serde_json::from_slice(bytes)
            .map_err(|e| Error::Fit(format!("rank {r} sent invalid cluster spec: {e}")))?;
        specs.push(spec);
    }
    let Some(head) = specs.first() else {
        return Err(Error::Fit(
            "cluster agreement requires at least one rank".into(),
        ));
    };
    for (r, spec) in specs.iter().enumerate().skip(1) {
        if spec.model != head.model {
            return Err(Error::Fit(format!(
                "rank {r} model {:?} disagrees with rank 0 {:?}",
                spec.model, head.model
            )));
        }
        if spec.claim_tag != head.claim_tag {
            return Err(Error::Fit(format!(
                "rank {r} claim {:?} disagrees with rank 0 {:?}",
                spec.claim_tag, head.claim_tag
            )));
        }
    }
    if !head.rail_ips.is_empty() && head.rail_ips.len() != ranks {
        return Err(Error::Fit(format!(
            "rank 0 rail table has {} entries for {ranks} ranks",
            head.rail_ips.len()
        )));
    }
    let rank = boot.rank() as usize;
    let my_rails = head.rail_ips.get(rank).cloned().unwrap_or_default();
    Ok(AgreedCluster {
        model: head.model.clone(),
        claim_tag: head.claim_tag.clone(),
        rail_ips: head.rail_ips.clone(),
        my_rails,
    })
}
