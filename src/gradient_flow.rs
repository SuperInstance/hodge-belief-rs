use serde::{Deserialize, Serialize};

use crate::belief_network::BeliefNetwork;
use crate::error::HodgeError;
use crate::hodge_decomposition::{check_flow, curl_on_triangles, divergence};
use crate::project;

/// The scalar belief potential at each node.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GradientPotential {
    /// Potential value at each node.
    pub potential: Vec<f64>,
    /// Gradient flow on edges.
    pub gradient_flow: Vec<f64>,
    /// Total conservative energy.
    pub energy: f64,
}

/// Solve by grounding the first node (setting its potential to 0).
/// The gradient part of a flow. The potential is fixed only up to a constant
/// on each connected component.
pub fn compute_gradient(
    network: &BeliefNetwork,
    flow: &[f64],
) -> Result<GradientPotential, HodgeError> {
    check_flow(network, flow)?;
    let (potential, gradient_flow) =
        project::gradient(network.num_nodes(), &network.to_edges(), flow)?;
    let energy = flow_energy(&gradient_flow);
    if !energy.is_finite() {
        return Err(HodgeError::NotFinite);
    }
    Ok(GradientPotential {
        potential,
        gradient_flow,
        energy,
    })
}

/// Whether the flow around every triangle is zero (to 1e-8).
pub fn is_curl_free(network: &BeliefNetwork, flow: &[f64]) -> Result<bool, HodgeError> {
    Ok(curl_on_triangles(network, flow)?
        .iter()
        .all(|c| c.abs() < 1e-8))
}

/// Whether the net flow at every node is zero (to 1e-8).
pub fn is_divergence_free(network: &BeliefNetwork, flow: &[f64]) -> Result<bool, HodgeError> {
    Ok(divergence(network, flow)?.iter().all(|d| d.abs() < 1e-8))
}

/// Sum of squares.
pub fn flow_energy(flow: &[f64]) -> f64 {
    flow.iter().map(|x| x * x).sum()
}

/// Move each edge's target towards the potential. Returns the total absolute
/// change. Nothing is changed if any input is unusable.
pub fn gradient_flow_step(
    network: &mut BeliefNetwork,
    potential: &[f64],
    dt: f64,
) -> Result<f64, HodgeError> {
    network.check()?;
    if potential.len() != network.num_nodes() {
        return Err(HodgeError::WrongLength);
    }
    if network
        .edges
        .iter()
        .any(|e| network.nodes[e.to].beliefs.is_empty())
    {
        return Err(HodgeError::NotEnoughData);
    }
    let mut nodes = network.nodes.clone();
    let mut total_change = 0.0;
    for e in &network.edges {
        let change = dt * e.influence * e.agreement * (potential[e.to] - potential[e.from]);
        let beliefs = &mut nodes[e.to].beliefs;
        let dim = beliefs.len() as f64;
        for b in beliefs.iter_mut() {
            *b += change / dim;
        }
        total_change += change.abs();
    }
    if !total_change.is_finite()
        || nodes
            .iter()
            .flat_map(|n| &n.beliefs)
            .any(|b| !b.is_finite())
    {
        return Err(HodgeError::NotFinite);
    }
    network.nodes = nodes;
    Ok(total_change)
}
