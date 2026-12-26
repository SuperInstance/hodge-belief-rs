//! The clique complex of a network: nodes, edges and filled triangles.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::{Deserialize, Serialize};

use crate::error::HodgeError;

/// Largest number of nodes analysed.
pub const MAX_NODES: usize = 100_000;
/// Largest number of edges analysed.
pub const MAX_EDGES: usize = 100_000;
/// Largest number of triangles analysed.
pub const MAX_TRIANGLES: usize = 1_000_000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Edge {
    pub from: usize,
    pub to: usize,
    pub weight: f64,
}

/// Check sizes and that every edge joins two different existing nodes.
pub fn check_edges(num_nodes: usize, edges: &[Edge]) -> Result<(), HodgeError> {
    if num_nodes > MAX_NODES || edges.len() > MAX_EDGES {
        return Err(HodgeError::TooLarge);
    }
    if edges
        .iter()
        .any(|e| e.from >= num_nodes || e.to >= num_nodes || e.from == e.to)
    {
        return Err(HodgeError::BadEdge);
    }
    Ok(())
}

/// All triples `a < b < c` that are pairwise joined, ignoring direction.
pub fn triangles(num_nodes: usize, edges: &[Edge]) -> Result<Vec<[usize; 3]>, HodgeError> {
    check_edges(num_nodes, edges)?;
    let mut higher: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for e in edges {
        higher
            .entry(e.from.min(e.to))
            .or_default()
            .insert(e.from.max(e.to));
    }
    let mut out = Vec::new();
    for (&a, ups) in &higher {
        for &b in ups {
            let Some(more) = higher.get(&b) else { continue };
            for &c in ups.intersection(more) {
                if out.len() == MAX_TRIANGLES {
                    return Err(HodgeError::TooLarge);
                }
                out.push([a, b, c]);
            }
        }
    }
    Ok(out)
}

/// One column of the second boundary operator: three (edge row, sign) pairs.
pub(crate) type Column = [(usize, f64); 3];

/// The boundary of each triangle as signed edges. If two nodes are joined by
/// several edges, the first one borders the triangle.
pub(crate) fn boundary2_columns(
    edges: &[Edge],
    triangles: &[[usize; 3]],
) -> Result<Vec<Column>, HodgeError> {
    let mut row: HashMap<(usize, usize), (usize, f64)> = HashMap::new();
    for (i, e) in edges.iter().enumerate() {
        let sign = if e.from < e.to { 1.0 } else { -1.0 };
        row.entry((e.from.min(e.to), e.from.max(e.to)))
            .or_insert((i, sign));
    }
    triangles
        .iter()
        .map(|&[a, b, c]| {
            let mut col = [(0, 0.0); 3];
            for (slot, (pair, s)) in
                col.iter_mut()
                    .zip([((b, c), 1.0), ((a, c), -1.0), ((a, b), 1.0)])
            {
                let &(i, dir) = row.get(&pair).ok_or(HodgeError::BadEdge)?;
                *slot = (i, s * dir);
            }
            Ok(col)
        })
        .collect()
}

/// Rank of the second boundary operator, by exact elimination modulo a prime.
pub(crate) fn boundary2_rank(columns: &[Column]) -> usize {
    const P: u64 = 2_147_483_647;
    fn pow(mut b: u64, mut e: u64) -> u64 {
        let mut r = 1;
        while e > 0 {
            if e & 1 == 1 {
                r = r * b % P;
            }
            b = b * b % P;
            e >>= 1;
        }
        r
    }
    let mut pivots: HashMap<usize, BTreeMap<usize, u64>> = HashMap::new();
    for column in columns {
        let mut col: BTreeMap<usize, u64> = column
            .iter()
            .map(|&(i, s)| (i, if s > 0.0 { 1 } else { P - 1 }))
            .collect();
        while let Some((&lead, &value)) = col.iter().next_back() {
            if let Some(pivot) = pivots.get(&lead) {
                for (&i, &v) in pivot {
                    let x = col.entry(i).or_insert(0);
                    *x = (*x + P - value * v % P) % P;
                    if *x == 0 {
                        col.remove(&i);
                    }
                }
            } else {
                let inverse = pow(value, P - 2);
                col.values_mut().for_each(|v| *v = *v * inverse % P);
                pivots.insert(lead, col);
                break;
            }
        }
    }
    pivots.len()
}
