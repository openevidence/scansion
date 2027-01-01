"""Pure-NumPy tiled dyadic bidirectional IIR reference matching C++20 `iir_field.hpp`."""
from __future__ import annotations
import math
from typing import Optional
import numpy as np

IIR_TAUS = (3.0, 9.0, 27.0, 81.0, 243.0, 729.0, 2187.0, 6561.0)
IIR_SCALES = len(IIR_TAUS)
IIR_CH = 6


def _raw_physics_channels_np(seq_encoded: np.ndarray, rna_cov: Optional[np.ndarray] = None) -> np.ndarray:
    L = seq_encoded.shape[0]
    u = np.zeros((L, IIR_CH), dtype=np.float32)
    valid = seq_encoded < 4
    u[valid, 0] = ((seq_encoded[valid] == 1) | (seq_encoded[valid] == 2)).astype(np.float32)
    u[valid, 1] = np.where(seq_encoded[valid] == 2, 1.0, np.where(seq_encoded[valid] == 1, -1.0, 0.0)).astype(np.float32)
    u[valid, 2] = np.where(seq_encoded[valid] == 0, 1.0, np.where(seq_encoded[valid] == 3, -1.0, 0.0)).astype(np.float32)
    if L > 1:
        yy = ((seq_encoded[:-1] == 1) | (seq_encoded[:-1] == 3)) & ((seq_encoded[1:] == 1) | (seq_encoded[1:] == 3))
        u[:-1, 3] = yy.astype(np.float32)
        cpg = (seq_encoded[:-1] == 1) & (seq_encoded[1:] == 2)
        u[:-1, 4] = cpg.astype(np.float32)
    if rna_cov is not None and rna_cov.shape[0] == L:
        u[:, 5] = np.log1p(rna_cov.astype(np.float32))
    return u


def compute_tiled_iir_cpu_reference(
    seq_encoded: np.ndarray,
    positions: np.ndarray,
    rna_cov: Optional[np.ndarray] = None,
    tile_size: int = 262144,
    apron: int = 32768,
) -> np.ndarray:
    u = _raw_physics_channels_np(seq_encoded, rna_cov)
    L = u.shape[0]
    M = positions.shape[0]
    out = np.zeros((M, IIR_SCALES * IIR_CH), dtype=np.float32)
    if L == 0 or M == 0:
        return out
    try:
        from scipy.signal import lfilter as _lfilter  # type: ignore
    except Exception:
        _lfilter = None
    pos_arr = np.asarray(positions, dtype=np.int64)
    n_tiles = (L + tile_size - 1) // tile_size
    for t in range(n_tiles):
        core_lo = t * tile_size
        core_hi = min(L, core_lo + tile_size)
        mask = (pos_arr >= core_lo) & (pos_arr < core_hi)
        if not np.any(mask):
            continue
        win_lo = max(0, core_lo - apron)
        win_hi = min(L, core_hi + apron)
        u64 = u[win_lo:win_hi].astype(np.float64)
        W = u64.shape[0]
        u_mean = u64.mean(axis=0)
        loc_pos = pos_arr[mask] - win_lo
        for s, tau in enumerate(IIR_TAUS):
            alpha = 1.0 - math.exp(-1.0 / tau)
            om = 1.0 - alpha
            if _lfilter is not None:
                zi = np.expand_dims(om * u_mean, 0)
                hf, _ = _lfilter([alpha], [1.0, -om], u64, axis=0, zi=zi)
                hb_rev, _ = _lfilter([alpha], [1.0, -om], u64[::-1], axis=0, zi=zi)
                hb = hb_rev[::-1]
            else:
                hf = np.empty_like(u64)
                hb = np.empty_like(u64)
                st = u_mean.copy()
                for i in range(W):
                    st = om * st + alpha * u64[i]
                    hf[i] = st
                st = u_mean.copy()
                for i in range(W - 1, -1, -1):
                    st = om * st + alpha * u64[i]
                    hb[i] = st
            out[mask, s * IIR_CH : (s + 1) * IIR_CH] = (hb[loc_pos] - hf[loc_pos]).astype(np.float32)
    return out
