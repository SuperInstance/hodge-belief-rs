//! Sparse least squares: the orthogonal projections behind the decomposition.

use crate::error::HodgeError;
use crate::simplicial::{Column, Edge};

const MAX_ITERATIONS: usize = 20_000;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Project `b` onto the range of `a` (conjugate gradient on the normal
/// equations). Returns the coefficients and the projection. This also works
/// when `a` does not have full column rank.
fn cgls(
    b: &[f64],
    cols: usize,
    a: impl Fn(&[f64]) -> Vec<f64>,
    at: impl Fn(&[f64]) -> Vec<f64>,
) -> Result<(Vec<f64>, Vec<f64>), HodgeError> {
    if b.iter().any(|v| !v.is_finite()) {
        return Err(HodgeError::NotFinite);
    }
    let scale = b.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let mut x = vec![0.0; cols];
    if scale == 0.0 || cols == 0 {
        return Ok((x, vec![0.0; b.len()]));
    }
    let b: Vec<f64> = b.iter().map(|v| v / scale).collect();
    let norm = dot(&b, &b).sqrt();
    let mut r = b.clone();
    let mut s = at(&r);
    let mut p = s.clone();
    let mut gamma = dot(&s, &s);
    let limit = MAX_ITERATIONS.min(10 * cols + 100);
    for _ in 0..limit {
        if gamma.sqrt() <= 1e-12 * norm {
            break;
        }
        let q = a(&p);
        let qq = dot(&q, &q);
        if qq == 0.0 {
            break;
        }
        let alpha = gamma / qq;
        x.iter_mut().zip(&p).for_each(|(x, p)| *x += alpha * p);
        r.iter_mut().zip(&q).for_each(|(r, q)| *r -= alpha * q);
        s = at(&r);
        let next = dot(&s, &s);
        p.iter_mut()
            .zip(&s)
            .for_each(|(p, s)| *p = s + next / gamma * *p);
        gamma = next;
    }
    if gamma.sqrt() > 1e-8 * norm {
        return Err(HodgeError::NotConverged);
    }
    x.iter_mut().for_each(|v| *v *= scale);
    let projection: Vec<f64> = b.iter().zip(&r).map(|(b, r)| (b - r) * scale).collect();
    if x.iter().chain(&projection).any(|v| !v.is_finite()) {
        return Err(HodgeError::NotFinite);
    }
    Ok((x, projection))
}

/// Node potential (up to a constant per component) and its gradient flow.
pub(crate) fn gradient(
    num_nodes: usize,
    edges: &[Edge],
    flow: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), HodgeError> {
    cgls(
        flow,
        num_nodes,
        |f| edges.iter().map(|e| f[e.to] - f[e.from]).collect(),
        |r| divergence(num_nodes, edges, r),
    )
}

/// The part of `flow` that is a sum of triangle circulations.
pub(crate) fn curl(columns: &[Column], flow: &[f64]) -> Result<Vec<f64>, HodgeError> {
    let (_, projection) = cgls(
        flow,
        columns.len(),
        |beta| {
            let mut out = vec![0.0; flow.len()];
            for (col, &b) in columns.iter().zip(beta) {
                for &(i, s) in col {
                    out[i] += s * b;
                }
            }
            out
        },
        |r| circulation(columns, r),
    )?;
    Ok(projection)
}

/// Net flow into each node.
pub(crate) fn divergence(num_nodes: usize, edges: &[Edge], flow: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; num_nodes];
    for (e, &v) in edges.iter().zip(flow) {
        out[e.from] -= v;
        out[e.to] += v;
    }
    out
}

/// Flow around each triangle.
pub(crate) fn circulation(columns: &[Column], flow: &[f64]) -> Vec<f64> {
    columns
        .iter()
        .map(|col| col.iter().map(|&(i, s)| s * flow[i]).sum())
        .collect()
}
