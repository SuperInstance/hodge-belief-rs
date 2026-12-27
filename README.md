# hodge-belief-rs

**Hodge decomposition of belief systems** — applying Hodge theory from differential geometry to analyze how beliefs flow, conflict, and stabilize in multi-agent networks.

[![Crates.io](https://img.shields.io/crates/v/hodge-belief-rs.svg)](https://crates.io/crates/hodge-belief-rs)

## The Big Idea

Beliefs spread through networks of influencing agents. Some beliefs flow predictably from authorities to followers. Others circulate endlessly in echo chambers. And some go round inside small groups of three. (Net gain or loss at a node, a conversion or an apostasy, is the divergence, which belongs to the gradient part.)

**Hodge theory** gives us a mathematical lens to decompose any belief flow into three orthogonal components:

| Component | Analogy | Meaning |
|-----------|---------|---------|
| **Gradient** (∇f) | Water flowing downhill | Beliefs explained by a scalar potential — conservative, predictable, stable |
| **Harmonic** (h) | Whirlpools with no drain | Beliefs circulating in loops that no triangle fills — echo chambers |
| **Curl** (δβ) | Small eddies | Beliefs circulating around triangles of three connected agents |

Given a belief flow **F** on a network:

> **F = ∇f + h + δβ**

This is the **Hodge decomposition**: every flow is uniquely the sum of a gradient component, a harmonic component, and a coexact (curl) component.

## How It Works

### Simplicial Complexes from Social Networks

We model a belief network as a **simplicial complex**:

- **0-simplices** → agents (nodes)
- **1-simplices** → influence relationships (edges)
- **2-simplices** → group interactions (triangles)

From this we build:
- **Boundary operators** B₁ (nodes × edges) and B₂ (edges × triangles)
- **Hodge Laplacian** L₁ = B₁ᵀB₁ + B₂B₂ᵀ on edges

### The Decomposition

For a flow ω on edges:

1. **Gradient**: Solve L₀f = B₁ω for potential f, then ∇f = B₁ᵀf
2. **Curl**: Solve B₂ᵀB₂β = B₂ᵀ(ω − ∇f) for β, then δβ = B₂β
3. **Harmonic**: h = ω − ∇f − δβ (the residual)

### Echo Chambers = Harmonic Flow

The **harmonic component** lives in ker(L₁) — flows that are both divergence-free (no source/sink) and curl-free. These are beliefs that circulate in cycles without any external input or drain. The dimension of this space is the **first Betti number β₁**, which counts independent cycles in the network.

A ring of four or more has β₁ = 1 (one echo chamber); a ring of three is a filled triangle. A complete graph has β₁ = 0. Two disconnected rings of four have β₁ = 2.

### Stability Analysis

Beliefs are **stable** when dominated by the gradient component (predictable potential-driven flow). They're **unstable** when harmonic or curl components dominate — indicating echo chambers or active conversions.

`lyapunov_stability` reports whether the squared flow ever rose over the samples you give it. It does not prove convergence.

## Install

```sh
cargo add hodge-belief-rs
```

## Quick Start

```rust
use hodge_belief_rs::*;

fn main() -> Result<(), HodgeError> {
    // Build a belief network. `belief_flow` uses the sum of each belief
    // vector, so vectors that all add to 1 would give no flow at all.
    let mut net = BeliefNetwork::new();
    for (id, support) in [("alice", 0.9), ("bob", 0.3), ("carol", 0.5)] {
        net.add_node(BeliefNode { id: id.into(), beliefs: vec![support], conviction: 0.5 });
    }
    net.add_edge(0, 1, 0.8, 0.5); // alice → bob, strong influence, moderate agreement
    net.add_edge(1, 2, 0.6, -0.3); // bob → carol, moderate influence, disagreement
    net.add_edge(2, 0, 0.4, 0.7); // carol → alice, weak influence, high agreement

    // Compute belief flow
    let flow = net.belief_flow()?;

    // Decompose into gradient + harmonic + curl
    let decomp = hodge_decomposition::decompose(&net, &flow)?;
    if let Some((grad, harm, curl)) = decomp.energy_fractions() {
        println!("Gradient: {:.1}%  Harmonic: {:.1}%  Curl: {:.1}%",
            grad * 100.0, harm * 100.0, curl * 100.0);
    }

    // Detect echo chambers
    for ec in harmonic_flow::detect_echo_chambers(&net, &decomp.harmonic)? {
        println!("Echo chamber: nodes {:?}, strength {:.3}", ec.nodes, ec.strength);
    }

    // Analyze stability
    let report = stability::analyze_stability(&net, &flow, &decomp)?;
    println!("Stability score: {:?}", report.stability_score);
    println!("Stable nodes: {:?}", report.stable_nodes);
    println!("Unstable nodes: {:?}", report.unstable_nodes);
    Ok(())
}
```

## Modules

| Module | Description |
|--------|-------------|
| `belief_network` | Belief graphs: nodes with belief states, edges with influence/agreement |
| `simplicial` | Edges, triangles and size limits |
| `hodge_decomposition` | Core Hodge decomposition: F = gradient + harmonic + curl |
| `gradient_flow` | Conservative (potential-driven) belief flow |
| `harmonic_flow` | Echo chamber detection via harmonic component analysis |
| `curl_flow` | Triangle circulation, plus divergence (conversions and apostasies) |
| `stability` | Stability analysis and Lyapunov convergence |

## Core Types

```text
struct BeliefNetwork { nodes: Vec<BeliefNode>, edges: Vec<BeliefEdge> }
struct BeliefNode { id: String, beliefs: Vec<f64>, conviction: f64 }
struct BeliefEdge { from: usize, to: usize, influence: f64, agreement: f64 }
struct HodgeDecomposition { gradient: Vec<f64>, harmonic: Vec<f64>, curl: Vec<f64> }
struct StabilityReport { stable_nodes: Vec<usize>, unstable_nodes: Vec<usize>, echo_chambers: Vec<Vec<usize>>, stability_score: Option<f64> }
struct EchoChamber { nodes: Vec<usize>, edges: Vec<usize>, strength: f64 }
```

## Examples

### Ring Network — Echo Chamber Detection

A ring network where everyone influences the next person in line:

```rust
use hodge_belief_rs::*;
let net = BeliefNetwork::ring_graph(5);
let circular_flow = vec![1.0; 5]; // uniform circular flow
let decomp = hodge_decomposition::decompose(&net, &circular_flow).unwrap();
// Harmonic energy ≈ 100% — this is a pure echo chamber
```

### Complete Network — Stable Beliefs

A fully connected network where everyone talks to everyone:

```rust
use hodge_belief_rs::*;
let net = BeliefNetwork::complete_graph(4);
// β₁ = 0 — no echo chambers possible
// Any flow decomposes into gradient + curl only
```

### Star Network — Authority-Driven

A central authority with many followers:

```rust
use hodge_belief_rs::*;
let net = BeliefNetwork::star_graph(5);
// Belief flow is almost entirely gradient
// Followers receive from the center, no cycles possible
```

## Mathematical Background

### Hodge Theory

In differential geometry, the Hodge decomposition theorem states that any differential form on a compact Riemannian manifold can be decomposed into exact, coexact, and harmonic components. We apply the **discrete** (combinatorial) version to graphs.

### Combinatorial Hodge Decomposition

For a simplicial complex with boundary operators B₁ and B₂:

- **Exact (gradient)**: im(B₁ᵀ) — flows that are gradients of a scalar potential
- **Coexact (curl)**: im(B₂) — flows that are curls of a 2-form
- **Harmonic**: ker(L₁) where L₁ = B₁ᵀB₁ + B₂B₂ᵀ

These three spaces are orthogonal in the L₂ inner product, giving a unique decomposition.

### Betti Numbers

- **β₀** = dim(ker L₀) = number of connected components
- **β₁** = dim(ker L₁) = number of independent cycles (echo chambers)
- **β₂** = dim(ker L₂) = number of enclosed cavities

## Implementation Notes

- **Sparse solver**: conjugate gradient on the edge and triangle operators, no external LAPACK/BLAS dependency. Limits: 100,000 nodes, 100,000 edges, 1,000,000 triangles
- **Serde support**: All core types implement `Serialize`/`Deserialize`

## Version history

See [CHANGELOG.md](CHANGELOG.md). Current release: see crates.io.

## Installation

```toml
[dependencies]
hodge-belief-rs = "0.2"
```

## License

MIT
