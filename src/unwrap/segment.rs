//! Cutting the surface into charts.

use super::mesh::Topology;

/// One chart per non-degenerate face.
pub(super) fn per_face(topo: &Topology) -> Vec<Vec<u32>> {
    (0..topo.degenerate.len() as u32)
        .filter(|&f| !topo.degenerate[f as usize])
        .map(|f| vec![f])
        .collect()
}
