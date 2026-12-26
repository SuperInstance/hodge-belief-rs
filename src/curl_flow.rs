use serde::{Deserialize, Serialize};

use crate::belief_network::BeliefNetwork;
use crate::error::HodgeError;
use crate::hodge_decomposition;
use crate::project;
use crate::simplicial::boundary2_columns;

/// Curl analysis result for a belief network.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CurlAnalysis {
    /// Divergence at each node.
    /// Positive = belief source (conversion).
    /// Negative = belief sink (apostasy).
    pub divergence: Vec<f64>,
    /// Curl on each triangle.
    pub curl_on_triangles: Vec<f64>,
    /// Curl (coexact) flow on edges.
    pub curl_flow: Vec<f64>,
    /// Total divergent energy.
    pub energy: f64,
}

/// Compute the curl (coexact) component of belief flow.
///
/// The curl component is d₁ᵀβ = B₂ · β for some β on triangles.
/// It represents beliefs that appear or disappear at nodes —
/// conversion (source) and apostasy (sink).
pub fn compute_curl(network: &BeliefNetwork, flow: &[f64]) -> Result<CurlAnalysis, HodgeError> {
    let divergence = hodge_decomposition::divergence(network, flow)?;
    let curl_on_tri = hodge_decomposition::curl_on_triangles(network, flow)?;
    let columns = boundary2_columns(&network.to_edges(), &network.detect_triangles()?)?;
    let curl_flow = project::curl(&columns, flow)?;

    let energy: f64 = curl_flow.iter().map(|x| x * x).sum();

    if !energy.is_finite() {
        return Err(HodgeError::NotFinite);
    }
    Ok(CurlAnalysis {
        divergence,
        curl_on_triangles: curl_on_tri,
        curl_flow,
        energy,
    })
}

/// Classify nodes as converters (source), apostates (sink), or neutral.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum NodeType {
    /// Belief source — this agent converts others.
    Converter,
    /// Belief sink — this agent abandons beliefs.
    Apostate,
    /// Neutral — neither source nor sink.
    Neutral,
}

/// Nodes with net inflow above `threshold` are converters, with net outflow
/// apostates. NaN or a negative threshold is an error.
pub fn classify_nodes(divergence: &[f64], threshold: f64) -> Result<Vec<NodeType>, HodgeError> {
    if threshold.is_nan() || threshold < 0.0 || divergence.iter().any(|d| !d.is_finite()) {
        return Err(HodgeError::NotFinite);
    }
    Ok(divergence
        .iter()
        .map(|&d| {
            if d > threshold {
                NodeType::Converter
            } else if d < -threshold {
                NodeType::Apostate
            } else {
                NodeType::Neutral
            }
        })
        .collect())
}
