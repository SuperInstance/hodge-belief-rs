use hodge_belief_rs::*;

fn net(n: usize, edges: &[(usize, usize)]) -> BeliefNetwork {
    let mut net = BeliefNetwork::ring_graph(n);
    net.edges.clear();
    for &(a, b) in edges {
        net.add_edge(a, b, 1.0, 1.0);
    }
    net
}

fn close(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-7)
}

/// Slow and plain: orthonormalise the columns, then project.
fn project(columns: Vec<Vec<f64>>, v: &[f64]) -> (Vec<f64>, usize) {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for mut c in columns {
        for _ in 0..2 {
            for q in &basis {
                let d = dot(&c, q);
                c.iter_mut().zip(q).for_each(|(c, q)| *c -= d * q);
            }
        }
        let norm = dot(&c, &c).sqrt();
        if norm > 1e-9 {
            basis.push(c.iter().map(|x| x / norm).collect());
        }
    }
    let mut out = vec![0.0; v.len()];
    for q in &basis {
        let d = dot(v, q);
        out.iter_mut().zip(q).for_each(|(o, q)| *o += d * q);
    }
    (out, basis.len())
}

#[test]
fn random_networks_match_a_plain_projection() {
    let mut seed = 0x2545F4914F6CDD1Du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..500 {
        let n = 2 + (next() % 7) as usize;
        let mut edges = Vec::new();
        for a in 0..n {
            for b in a + 1..n {
                if next() % 100 < 55 {
                    edges.push(if next() % 2 == 0 { (a, b) } else { (b, a) });
                }
            }
        }
        let g = net(n, &edges);
        let flow: Vec<f64> = edges.iter().map(|_| (next() % 21) as f64 - 10.0).collect();
        let grad_cols: Vec<Vec<f64>> = (0..n)
            .map(|v| {
                edges
                    .iter()
                    .map(|&(a, b)| (b == v) as i32 as f64 - (a == v) as i32 as f64)
                    .collect()
            })
            .collect();
        let curl_cols: Vec<Vec<f64>> = g
            .detect_triangles()
            .unwrap()
            .iter()
            .map(|&[x, y, z]| {
                edges
                    .iter()
                    .map(|&e| {
                        [(x, y), (y, z), (z, x)]
                            .iter()
                            .map(|&(a, b)| (e == (a, b)) as i32 - (e == (b, a)) as i32)
                            .sum::<i32>() as f64
                    })
                    .collect()
            })
            .collect();
        let (gradient, r1) = project(grad_cols, &flow);
        let (curl, r2) = project(curl_cols, &flow);
        let d = hodge_decomposition::decompose(&g, &flow).unwrap();
        assert!(close(&d.gradient, &gradient), "{edges:?} {flow:?}");
        assert!(close(&d.curl, &curl), "{edges:?} {flow:?}");
        assert!(close(
            &curl_flow::compute_curl(&g, &flow).unwrap().curl_flow,
            &curl
        ));
        assert_eq!(
            harmonic_flow::harmonic_dimension(&g).unwrap(),
            edges.len() - r1 - r2
        );
    }
}

#[test]
fn one_triangle_circulation_is_curl() {
    let g = net(3, &[(0, 1), (1, 2), (2, 0)]);
    let d = hodge_decomposition::decompose(&g, &[1.0; 3]).unwrap();
    assert!(close(&d.curl, &[1.0; 3]), "{d:?}");
}

#[test]
fn disconnected_gradient_and_chamber_strength() {
    let g = net(4, &[(0, 1), (2, 3)]);
    let p = gradient_flow::compute_gradient(&g, &[1.0, 2.0]).unwrap();
    assert!((p.energy - 5.0).abs() < 1e-8);
    let ring = BeliefNetwork::ring_graph(4);
    let c = harmonic_flow::detect_echo_chambers(&ring, &[1.0; 4]).unwrap();
    assert_eq!((c.len(), c[0].strength), (1, 4.0));
}

#[test]
fn bad_input_is_an_error() {
    let g = net(2, &[(0, 5)]);
    assert_eq!(g.belief_flow(), Err(HodgeError::BadEdge));
    assert!(hodge_decomposition::decompose(&g, &[1.0]).is_err());
    let ring = BeliefNetwork::ring_graph(4);
    assert!(hodge_decomposition::decompose(&ring, &[1.0]).is_err());
    assert!(hodge_decomposition::decompose(&ring, &[f64::NAN; 4]).is_err());
    assert!(stability::lyapunov_stability(&[vec![f64::NAN], vec![1.0]]).is_err());
    assert!(stability::lyapunov_stability(&[]).is_err());
    let zero = hodge_decomposition::decompose(&ring, &[0.0; 4]).unwrap();
    assert_eq!(zero.energy_fractions(), None);
}
