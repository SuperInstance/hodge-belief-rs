use serde::{Deserialize, Serialize};

use crate::error::HodgeError;
use crate::simplicial::{self, Edge};

/// A single agent holding a belief state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BeliefNode {
    pub id: String,
    /// Probability vector over belief topics (need not sum to 1).
    pub beliefs: Vec<f64>,
    /// Overall conviction strength [0, 1].
    pub conviction: f64,
}

/// A directed influence edge between two agents.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BeliefEdge {
    pub from: usize,
    pub to: usize,
    /// Influence weight ∈ [0, 1].
    pub influence: f64,
    /// Agreement score between the two agents ∈ [-1, 1].
    pub agreement: f64,
}

/// The full belief network.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BeliefNetwork {
    pub nodes: Vec<BeliefNode>,
    pub edges: Vec<BeliefEdge>,
}

impl BeliefNetwork {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            edges: Vec::new(),
        }
    }

    pub fn add_node(&mut self, node: BeliefNode) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(node);
        idx
    }

    pub fn add_edge(&mut self, from: usize, to: usize, influence: f64, agreement: f64) {
        self.edges.push(BeliefEdge {
            from,
            to,
            influence,
            agreement,
        });
    }

    /// Number of nodes.
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Number of edges.
    pub fn num_edges(&self) -> usize {
        self.edges.len()
    }

    /// Compute belief flow on each edge: the signed difference in belief energy
    /// weighted by influence and agreement.
    ///
    /// flow[e] = influence[e] * agreement[e] * (Σ beliefs[to] - Σ beliefs[from])
    /// Flow on each edge: `influence * agreement * (sum(to) - sum(from))`.
    /// Only the sum of each belief vector is used, so vectors that all add up
    /// to the same total (probabilities, say) give zero flow.
    pub fn belief_flow(&self) -> Result<Vec<f64>, HodgeError> {
        self.check()?;
        self.edges
            .iter()
            .map(|e| {
                let sum_from: f64 = self.nodes[e.from].beliefs.iter().sum();
                let sum_to: f64 = self.nodes[e.to].beliefs.iter().sum();
                let flow = e.influence * e.agreement * (sum_to - sum_from);
                flow.is_finite()
                    .then_some(flow)
                    .ok_or(HodgeError::NotFinite)
            })
            .collect()
    }

    /// Check the size limits and that every edge joins two different nodes.
    pub fn check(&self) -> Result<(), HodgeError> {
        simplicial::check_edges(self.num_nodes(), &self.to_edges())
    }

    pub fn to_edges(&self) -> Vec<Edge> {
        self.edges
            .iter()
            .map(|e| Edge {
                from: e.from,
                to: e.to,
                weight: e.influence,
            })
            .collect()
    }

    /// Detect triangles (3-cliques) in the network.
    /// All triangles of the network, ignoring edge direction.
    pub fn detect_triangles(&self) -> Result<Vec<[usize; 3]>, HodgeError> {
        simplicial::triangles(self.num_nodes(), &self.to_edges())
    }

    /// Every pair joined. `n` is capped at 447 so the edge limit holds.
    pub fn complete_graph(n: usize) -> Self {
        let n = n.min(447);
        let mut net = Self::new();
        for i in 0..n {
            net.add_node(BeliefNode {
                id: format!("n{i}"),
                beliefs: vec![0.0],
                conviction: 1.0,
            });
        }
        for i in 0..n {
            for j in (i + 1)..n {
                net.add_edge(i, j, 1.0, 1.0);
            }
        }
        net
    }

    /// Build a ring graph on n nodes.
    /// `n` is capped at the node limit.
    pub fn ring_graph(n: usize) -> Self {
        let n = n.min(simplicial::MAX_NODES);
        let mut net = Self::new();
        for i in 0..n {
            net.add_node(BeliefNode {
                id: format!("n{i}"),
                beliefs: vec![0.0],
                conviction: 1.0,
            });
        }
        for i in 0..n {
            net.add_edge(i, (i + 1) % n, 1.0, 1.0);
        }
        net
    }

    /// Build a star graph: center node 0 connected to all others.
    /// `n` is capped at the node limit.
    pub fn star_graph(n: usize) -> Self {
        let n = n.min(simplicial::MAX_NODES);
        let mut net = Self::new();
        for i in 0..n {
            net.add_node(BeliefNode {
                id: format!("n{i}"),
                beliefs: vec![0.0],
                conviction: 1.0,
            });
        }
        for i in 1..n {
            net.add_edge(0, i, 1.0, 1.0);
        }
        net
    }
}

impl Default for BeliefNetwork {
    fn default() -> Self {
        Self::new()
    }
}
