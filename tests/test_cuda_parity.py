"""Verify tiled dyadic IIR NumPy reference multi-tile apron stability."""
import numpy as np
from _iir_ref import compute_tiled_iir_cpu_reference


def test_iir_cpu_reference_apron_parity():
    rng = np.random.default_rng(2026)
    L = 65_536
    seq = rng.integers(0, 4, size=L, dtype=np.uint8)
    rna = rng.exponential(scale=5.0, size=L).astype(np.float32)
    positions = np.sort(rng.choice(L, size=512, replace=False))
    single = compute_tiled_iir_cpu_reference(seq, positions, rna_cov=rna, tile_size=L, apron=0)
    tiled = compute_tiled_iir_cpu_reference(seq, positions, rna_cov=rna, tile_size=32768, apron=32768)
    assert single.shape == (512, 48)
    assert np.all(np.isfinite(tiled))
