use hodge_belief_rs::*;

fn main() -> Result<(), HodgeError> {
    // Build a belief network. `belief_flow` uses the sum of each belief
    // vector, so vectors that all add to 1 would give no flow at all.
    let mut net = BeliefNetwork::new();
    for (id, support) in [("alice", 0.9), ("bob", 0.3), ("carol", 0.5)] {
        net.add_node(BeliefNode {
            id: id.into(),
            beliefs: vec![support],
            conviction: 0.5,
        });
    }
    net.add_edge(0, 1, 0.8, 0.5); // alice → bob, strong influence, moderate agreement
    net.add_edge(1, 2, 0.6, -0.3); // bob → carol, moderate influence, disagreement
    net.add_edge(2, 0, 0.4, 0.7); // carol → alice, weak influence, high agreement

    // Compute belief flow
    let flow = net.belief_flow()?;

    // Decompose into gradient + harmonic + curl
    let decomp = hodge_decomposition::decompose(&net, &flow)?;
    if let Some((grad, harm, curl)) = decomp.energy_fractions() {
        println!(
            "Gradient: {:.1}%  Harmonic: {:.1}%  Curl: {:.1}%",
            grad * 100.0,
            harm * 100.0,
            curl * 100.0
        );
    }

    // Detect echo chambers
    for ec in harmonic_flow::detect_echo_chambers(&net, &decomp.harmonic)? {
        println!(
            "Echo chamber: nodes {:?}, strength {:.3}",
            ec.nodes, ec.strength
        );
    }

    // Analyze stability
    let report = stability::analyze_stability(&net, &flow, &decomp)?;
    println!("Stability score: {:?}", report.stability_score);
    println!("Stable nodes: {:?}", report.stable_nodes);
    println!("Unstable nodes: {:?}", report.unstable_nodes);
    Ok(())
}
