# Changelog

## 0.2.0

- The curl part was wrong: one triangle carrying a pure circulation was reported as harmonic, and densely joined networks reported no curl at all. The decomposition is now computed by sparse least squares.
- The gradient part was silently zero on a disconnected network.
- Echo chamber strength could count an edge twice.
- Functions that could panic on a bad edge, a short vector or NaN now return `Result<_, HodgeError>`.
- No flow gives `None` for the energy shares and the stability score; fewer than two samples is an error in `lyapunov_stability`.
- Removed the dense `linalg` module, the dense matrix functions in `simplicial`, and `net_creation_rate` (it was zero for every input).
