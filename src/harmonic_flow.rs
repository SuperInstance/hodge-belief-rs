use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::belief_network::BeliefNetwork;
use crate::error::HodgeError;
use crate::gradient_flow::{is_curl_free, is_divergence_free};
use crate::hodge_decomposition::check_flow;
use crate::simplicial::{boundary2_columns, boundary2_rank};

/// Information about detected echo chambers (harmonic components).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EchoChamber {
    /// Node indices participating in this echo chamber.
    pub nodes: Vec<usize>,
    /// Edge indices carrying harmonic flow.
    pub edges: Vec<usize>,
    /// Strength of the echo chamber (L2 norm of harmonic flow).
    pub strength: f64,
}

/// Connected groups of edges that carry harmonic flow (above 1e-8).
pub fn detect_echo_chambers(
    network: &BeliefNetwork,
    harmonic_flow: &[f64],
) -> Result<Vec<EchoChamber>, HodgeError> {
    check_flow(network, harmonic_flow)?;
    let edges = network.to_edges();
    fn root(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let mut parent: Vec<usize> = (0..network.num_nodes()).collect();
    let active: Vec<usize> = (0..edges.len())
        .filter(|&i| harmonic_flow[i].abs() > 1e-8)
        .collect();
    for &i in &active {
        let a = root(&mut parent, edges[i].from);
        let b = root(&mut parent, edges[i].to);
        parent[a] = b;
    }
    let mut groups: BTreeMap<usize, (BTreeSet<usize>, Vec<usize>)> = BTreeMap::new();
    for &i in &active {
        let group = groups.entry(root(&mut parent, edges[i].from)).or_default();
        group.0.extend([edges[i].from, edges[i].to]);
        group.1.push(i);
    }
    groups
        .into_values()
        .map(|(nodes, edges)| {
            let strength: f64 = edges.iter().map(|&i| harmonic_flow[i].powi(2)).sum();
            if !strength.is_finite() {
                return Err(HodgeError::NotFinite);
            }
            Ok(EchoChamber {
                nodes: nodes.into_iter().collect(),
                edges,
                strength,
            })
        })
        .collect()
}

/// The first Betti number: independent cycles not filled by triangles.
pub fn harmonic_dimension(network: &BeliefNetwork) -> Result<usize, HodgeError> {
    let edges = network.to_edges();
    let columns = boundary2_columns(&edges, &network.detect_triangles()?)?;
    // rank of the node-edge operator = edges in a spanning forest
    let mut parent: Vec<usize> = (0..network.num_nodes()).collect();
    let mut forest = 0;
    for e in &edges {
        let (mut a, mut b) = (e.from, e.to);
        while parent[a] != a {
            parent[a] = parent[parent[a]];
            a = parent[a];
        }
        while parent[b] != b {
            parent[b] = parent[parent[b]];
            b = parent[b];
        }
        if a != b {
            parent[a] = b;
            forest += 1;
        }
    }
    Ok(edges.len() - forest - boundary2_rank(&columns))
}

/// Whether the flow is both divergence-free and curl-free (to 1e-8).
pub fn is_harmonic(network: &BeliefNetwork, flow: &[f64]) -> Result<bool, HodgeError> {
    Ok(is_divergence_free(network, flow)? && is_curl_free(network, flow)?)
}
