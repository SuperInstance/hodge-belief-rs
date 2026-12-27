use serde::{Deserialize, Serialize};

use crate::belief_network::BeliefNetwork;
use crate::error::HodgeError;
use crate::project;
use crate::simplicial::boundary2_columns;

/// The three orthogonal components of the Hodge decomposition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HodgeDecomposition {
    /// Gradient (exact) component: beliefs flowing along a potential.
    pub gradient: Vec<f64>,
    /// Harmonic component: circular beliefs (echo chambers).
    pub harmonic: Vec<f64>,
    /// Curl (coexact) component: divergent beliefs (conversion/apostasy).
    pub curl: Vec<f64>,
}

impl HodgeDecomposition {
    /// The original flow is the sum of the three components.
    pub fn total_flow(&self) -> Vec<f64> {
        self.gradient
            .iter()
            .zip(self.harmonic.iter().zip(self.curl.iter()))
            .map(|(g, (h, c))| g + h + c)
            .collect()
    }

    /// Relative energy of each component.
    /// Shares of the squared flow as (gradient, harmonic, curl), or `None`
    /// when there is no flow or the parts are not finite.
    pub fn energy_fractions(&self) -> Option<(f64, f64, f64)> {
        let parts = [&self.gradient, &self.harmonic, &self.curl];
        let scale = parts
            .iter()
            .flat_map(|p| p.iter())
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        if scale == 0.0 || parts.iter().flat_map(|p| p.iter()).any(|v| !v.is_finite()) {
            return None;
        }
        let [g, h, c] = parts.map(|p| p.iter().map(|x| (x / scale).powi(2)).sum::<f64>());
        let total = g + h + c;
        Some((g / total, h / total, c / total))
    }
}

/// Split an edge flow into gradient, curl (triangle circulation) and harmonic
/// parts, which are orthogonal to each other.
pub fn decompose(network: &BeliefNetwork, flow: &[f64]) -> Result<HodgeDecomposition, HodgeError> {
    network.check()?;
    let edges = network.to_edges();
    if flow.len() != edges.len() {
        return Err(HodgeError::WrongLength);
    }
    let columns = boundary2_columns(&edges, &network.detect_triangles()?)?;
    let (_, gradient) = project::gradient(network.num_nodes(), &edges, flow)?;
    let curl = project::curl(&columns, flow)?;
    let harmonic: Vec<f64> = flow
        .iter()
        .zip(gradient.iter().zip(&curl))
        .map(|(f, (g, c))| f - g - c)
        .collect();
    Ok(HodgeDecomposition {
        gradient,
        harmonic,
        curl,
    })
}

/// Net flow into each node.
pub fn divergence(network: &BeliefNetwork, flow: &[f64]) -> Result<Vec<f64>, HodgeError> {
    check_flow(network, flow)?;
    Ok(project::divergence(
        network.num_nodes(),
        &network.to_edges(),
        flow,
    ))
}

/// Flow around each triangle, in the order of `detect_triangles`.
pub fn curl_on_triangles(network: &BeliefNetwork, flow: &[f64]) -> Result<Vec<f64>, HodgeError> {
    check_flow(network, flow)?;
    let columns = boundary2_columns(&network.to_edges(), &network.detect_triangles()?)?;
    Ok(project::circulation(&columns, flow))
}

pub(crate) fn check_flow(network: &BeliefNetwork, flow: &[f64]) -> Result<(), HodgeError> {
    network.check()?;
    if flow.len() != network.num_edges() {
        return Err(HodgeError::WrongLength);
    }
    if flow.iter().any(|v| !v.is_finite()) {
        return Err(HodgeError::NotFinite);
    }
    Ok(())
}
