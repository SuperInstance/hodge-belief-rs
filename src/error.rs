//! Why an analysis could not be done.

/// Returned instead of a panic or a made-up number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HodgeError {
    /// An edge or triangle names a node that does not exist, or joins a node to itself.
    BadEdge,
    /// A vector does not have one entry per edge, node or other expected item.
    WrongLength,
    /// An input, or a result computed from it, is NaN or infinite.
    NotFinite,
    /// More nodes, edges or triangles than the limits in [`crate::simplicial`].
    TooLarge,
    /// The least-squares iteration did not reach its tolerance.
    NotConverged,
    /// There is too little data to say anything.
    NotEnoughData,
}

impl std::fmt::Display for HodgeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::BadEdge => "an edge names a missing node or joins a node to itself",
            Self::WrongLength => "a vector has the wrong length",
            Self::NotFinite => "a value is NaN or infinite",
            Self::TooLarge => "the network is too large",
            Self::NotConverged => "the solver did not converge",
            Self::NotEnoughData => "not enough data",
        })
    }
}

impl std::error::Error for HodgeError {}
