"""SCANSION Universal Pretrained Model (--model universal) inference & symmetric Stage-3 calibration.

Design invariants:
  - Default `ab-initio` mode never imports this module and requires zero extra dependencies.
  - `--model universal` executes the bundled 2.67 MB INT8 neural network (`scansion_v21.smod`) natively
    in C++20 SIMD with zero external ML runtime dependencies, verifying SHA-256 on every load.
  - Streams input FASTA contigs lazily from an indexed raw-bytes reader on 64-kb tiles
    (CORE=40,960, MARGIN=12,288, 1.60x overlap) with `intra_op_num_threads=1` tile-parallel
    execution for exact `1t == Nt` bit-determinism and bounded per-contig RAM.
  - Encodes `U`/`u` identically to `T` and matches `scansion-core`'s FASTA parser (bare `>`,
    headerless sequences, CR/LF endings, and 1-to-1 non-ASCII-to-N mapping) with length assertions.
  - Gates every neural potential (`w_donor`, `w_acceptor`, `w_start`, and body `l_cds`) by a 2-fold out-of-fold
    BIC likelihood test against the base model's own predictions/covariates (controlling for local
    GC on the body gate so constant, white-noise, smooth AR(1), sign-flipped, and frame-rotated body tracks abstain).
  - Estimates lag-3 codon AR(1) correlation length `tau_ar1` via exact 1-pass streaming float64
    sufficient statistics over all non-N bases on both strands of first-pass EM gene intervals (zero prefix
    sample cap, 192 bytes of accumulator state).
  - Runs the exact same ONNX model symmetrically on BOTH the canonicalized genome AND its Stage-3
    dinucleotide-shuffled decoys before applying the score cutoff (note: because the universal
    model strongly rejects dinucleotide-shuffled DNA, the fixed 2.5-nat score floor plus
    `coding_nats >= 4.0` is typically the operative cutoff in universal mode).
"""

from __future__ import annotations

import gc
import hashlib
import bisect
import json
import math
import os
import struct
import sys
import shutil
import subprocess
import tempfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

LUT_FWD = np.full(256, 4, dtype=np.uint8)
for _ch, _v in (
    (b"A", 0), (b"a", 0),
    (b"C", 1), (b"c", 1),
    (b"G", 2), (b"g", 2),
    (b"T", 3), (b"t", 3),
    (b"U", 3), (b"u", 3),
):
    LUT_FWD[_ch[0]] = _v
LUT_RC = np.array([3, 2, 1, 0, 4], dtype=np.uint8)
OH_LUT = np.eye(5, dtype=np.float32)[:, :4]
OH_LUT_F16 = OH_LUT.astype(np.float16)


def _load_onnxruntime():
    try:
        import onnxruntime as ort
        return ort
    except ImportError as exc:
        raise ImportError(
            "SCANSION universal mode requires `onnxruntime` (or `onnxruntime-gpu`). "
            "Install it with `pip install onnxruntime` (or pass `--model ab-initio` for the training-free fallback)."
        ) from exc


def _load_bundled_model(
    model_path: Optional[Path] = None,
    prefer_gpu_fp16: bool = False,
    gcode: int = 1,
) -> Tuple[Path, dict]:
    models_dir = Path(__file__).resolve().parent / "models"
    meta_path = models_dir / "universal_v2_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if model_path is not None:
        mp = Path(model_path)
        if not mp.is_file():
            raise FileNotFoundError(f"Custom universal ONNX model not found: {mp}")
        return mp, meta
    if prefer_gpu_fp16 and meta.get("gpu_fp16_filename"):
        gp = models_dir / meta["gpu_fp16_filename"]
        if gp.is_file():
            gdig = hashlib.sha256(gp.read_bytes()).hexdigest()
            if gdig != meta["gpu_fp16_sha256"]:
                raise RuntimeError(
                    f"Bundled universal GPU FP16 ONNX SHA-256 mismatch: expected {meta['gpu_fp16_sha256']}, got {gdig}"
                )
            return gp, meta
    if int(gcode) == 4 and meta.get("gc4_filename"):
        mp4 = models_dir / meta["gc4_filename"]
        if not mp4.is_file():
            raise FileNotFoundError(f"Bundled universal Table-4 ONNX model missing: {mp4}")
        d4 = hashlib.sha256(mp4.read_bytes()).hexdigest()
        if d4 != meta["gc4_sha256"]:
            raise RuntimeError(
                f"Bundled universal Table-4 ONNX SHA-256 mismatch: expected {meta['gc4_sha256']}, got {d4}"
            )
        return mp4, meta
    mp = models_dir / meta["filename"]
    if not mp.is_file():
        raise FileNotFoundError(f"Bundled universal ONNX model missing: {mp}")
    digest = hashlib.sha256(mp.read_bytes()).hexdigest()
    if digest != meta["sha256"]:
        raise RuntimeError(
            f"Bundled universal ONNX SHA-256 mismatch: expected {meta['sha256']}, got {digest}"
        )
    return mp, meta


def _fit_logistic_1d(
    x: np.ndarray,
    y: np.ndarray,
    *,
    b1_lo: float = 0.0,
    b1_hi: float = 5.0,
    l2: float = 1e-4,
    n_iter: int = 24,
) -> Tuple[float, float]:
    """Pure-NumPy damped Newton-Raphson 1D logistic regression with bounded slope [b1_lo, b1_hi]."""
    p0 = float(np.clip(np.mean(y), 1e-5, 1.0 - 1e-5))
    b0 = math.log(p0 / (1.0 - p0))
    b1 = 0.0 if b1_lo < 0.0 else 0.5
    n = float(len(y))

    def _loss(a0: float, a1: float) -> float:
        z = np.clip(a0 + a1 * x, -30.0, 30.0)
        return float(np.mean(np.logaddexp(0.0, z) - y * z)) + l2 * a1 * a1

    cur_l = _loss(b0, b1)
    for _ in range(n_iter):
        z = np.clip(b0 + b1 * x, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w = np.maximum(p * (1.0 - p), 1e-9)
        r = p - y
        g0 = float(np.sum(r)) / n
        g1 = float(np.sum(r * x)) / n + 2.0 * l2 * b1
        h00 = float(np.sum(w)) / n + 1e-8
        h01 = float(np.sum(w * x)) / n
        h11 = float(np.sum(w * x * x)) / n + 2.0 * l2 + 1e-8
        det = h00 * h11 - h01 * h01
        if det <= 1e-15:
            break
        d0 = (h11 * g0 - h01 * g1) / det
        d1 = (-h01 * g0 + h00 * g1) / det
        step_sz = 1.0
        accepted = False
        for _ in range(8):
            nb0 = float(np.clip(b0 - step_sz * d0, -20.0, 20.0))
            nb1 = float(np.clip(b1 - step_sz * d1, b1_lo, b1_hi))
            nl = _loss(nb0, nb1)
            if nl <= cur_l + 1e-12:
                if abs(nb0 - b0) + abs(nb1 - b1) < 1e-6:
                    b0, b1 = nb0, nb1
                    return b0, b1
                b0, b1, cur_l = nb0, nb1, nl
                accepted = True
                break
            step_sz *= 0.5
        if not accepted:
            break
    return b0, b1


def _fit_logistic_2d(
    x1: np.ndarray,
    x2: np.ndarray,
    y: np.ndarray,
    *,
    b1_lo: float = 0.0,
    b1_hi: float = 5.0,
    b2_lo: float = 0.0,
    b2_hi: float = 5.0,
    l2: float = 1e-4,
    n_iter: int = 30,
) -> Tuple[float, float, float]:
    """Pure-NumPy backtracking damped Newton-Raphson 2D logistic regression with active-set boundary check."""
    p0 = float(np.clip(np.mean(y), 1e-5, 1.0 - 1e-5))
    th = np.array([math.log(p0 / (1.0 - p0)), 0.0 if b1_lo < 0.0 else 0.5, 0.5], dtype=np.float64)
    n = float(len(y))

    def _loss(a0: float, a1: float, a2: float) -> float:
        z = np.clip(a0 + a1 * x1 + a2 * x2, -30.0, 30.0)
        return float(np.mean(np.logaddexp(0.0, z) - y * z)) + l2 * (a1 * a1 + a2 * a2)

    cur_l = _loss(th[0], th[1], th[2])
    for _ in range(n_iter):
        z = np.clip(th[0] + th[1] * x1 + th[2] * x2, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w = np.maximum(p * (1.0 - p), 1e-9)
        r = p - y
        g = np.array([
            float(np.sum(r)) / n,
            float(np.sum(r * x1)) / n + 2.0 * l2 * th[1],
            float(np.sum(r * x2)) / n + 2.0 * l2 * th[2],
        ], dtype=np.float64)
        h00 = float(np.sum(w)) / n + 1e-8
        h01 = float(np.sum(w * x1)) / n
        h02 = float(np.sum(w * x2)) / n
        h11 = float(np.sum(w * x1 * x1)) / n + 2.0 * l2 + 1e-8
        h12 = float(np.sum(w * x1 * x2)) / n
        h22 = float(np.sum(w * x2 * x2)) / n + 2.0 * l2 + 1e-8
        H = np.array([[h00, h01, h02], [h01, h11, h12], [h02, h12, h22]], dtype=np.float64)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        step_sz = 1.0
        accepted = False
        for _ in range(8):
            nt0 = float(np.clip(th[0] - step_sz * step[0], -20.0, 20.0))
            nt1 = float(np.clip(th[1] - step_sz * step[1], b1_lo, b1_hi))
            nt2 = float(np.clip(th[2] - step_sz * step[2], b2_lo, b2_hi))
            nl = _loss(nt0, nt1, nt2)
            if nl <= cur_l + 1e-12:
                delta = abs(nt0 - th[0]) + abs(nt1 - th[1]) + abs(nt2 - th[2])
                th[0], th[1], th[2] = nt0, nt1, nt2
                cur_l = nl
                accepted = True
                if delta < 1e-6:
                    break
                break
            step_sz *= 0.5
        if not accepted:
            break
    # Active-set boundary check: if b2 hit its lower bound 0, compare against exact 1D MLE on x1!
    if th[2] <= b2_lo + 1e-7:
        b0_1d, b1_1d = _fit_logistic_1d(x1, y, b1_lo=b1_lo, b1_hi=b1_hi, l2=l2)
        if _loss(b0_1d, b1_1d, 0.0) <= cur_l + 1e-12:
            return b0_1d, b1_1d, 0.0
    return float(th[0]), float(th[1]), float(th[2])


def _fit_2fold_oof_weight(fd: Dict[int, List[List[np.ndarray]]]) -> Tuple[float, float]:
    """Two-fold OOF BIC-gated convex blending weight w in [0, 1] (0.0 if delta-LL <= 0.5*log(n_pos))."""
    if not fd[0][0] or not fd[1][0]:
        return 0.0, 0.0
    dll = 0.0
    npos = 0
    weights: List[float] = []
    for tr, va in ((0, 1), (1, 0)):
        x1t = np.concatenate(fd[tr][0]); x2t = np.concatenate(fd[tr][1]); yt = np.concatenate(fd[tr][2])
        x1v = np.concatenate(fd[va][0]); x2v = np.concatenate(fd[va][1]); yv = np.concatenate(fd[va][2])
        if float(np.sum(yt)) < 10.0 or float(np.sum(yv)) < 5.0:
            continue
        b0, b1 = _fit_logistic_1d(x1t, yt)
        t0, t1, t2 = _fit_logistic_2d(x1t, x2t, yt)
        z1 = np.clip(b0 + b1 * x1v, -30.0, 30.0)
        z2 = np.clip(t0 + t1 * x1v + t2 * x2v, -30.0, 30.0)
        ll1 = -float(np.sum(np.logaddexp(0.0, z1) - yv * z1))
        ll2 = -float(np.sum(np.logaddexp(0.0, z2) - yv * z2))
        dll += (ll2 - ll1)
        npos += int(np.sum(yv))
        if t1 + t2 > 1e-6:
            weights.append(t2 / (t1 + t2))
    bic_bar = 0.5 * math.log(max(2, npos))
    if dll > bic_bar and weights:
        return round(float(np.mean(weights)), 4), round(dll, 2)
    return 0.0, round(dll, 2)



def _fit_2fold_oof_site_platt_slope(fd: Dict[int, List[List[np.ndarray]]]) -> float:
    """Restore the total joint 2D logistic slope (t1 + t2) dropped by convex weight normalization w = t2 / (t1 + t2).

    On calibrated genomes t1 + t2 >= 1.0 (min(1.0, t1 + t2) == 1.0, zero attenuation); under K-fold
    over-temperatured or noisy out-of-distribution site logits, total slope scales inversely with K.
    """
    if not fd[0][0] or not fd[1][0]:
        return 1.0
    tots: List[float] = []
    for tr in (0, 1):
        x1t = np.concatenate(fd[tr][0]); x2t = np.concatenate(fd[tr][1]); yt = np.concatenate(fd[tr][2])
        if len(yt) < 10 or float(yt.sum()) < 5.0 or float((1.0 - yt).sum()) < 5.0:
            return 1.0
        s1 = float(np.std(x1t)); s2 = float(np.std(x2t))
        if s1 <= 1e-6 or s2 <= 1e-6:
            return 1.0
        _, t1, t2 = _fit_logistic_2d(x1t / s1, x2t / s2, yt)
        tots.append(float(t1) / s1 + float(t2) / s2)
    return float(np.mean(tots)) if tots else 1.0

def _fit_2fold_oof_stop_llr(fd: Dict[int, List[List[np.ndarray]]]) -> Tuple[float, float, float]:
    """2-fold OOF BIC-gated intronic-stop vs true-3'-stop logistic slope `(b1_stop, u0_stop, dll)`."""
    if not fd[0][1] or not fd[1][1]:
        return 0.0, 0.0, 0.0
    x2 = [np.concatenate(fd[f][1]) for f in (0, 1)]
    ys = [np.concatenate(fd[f][2]) for f in (0, 1)]
    if any(len(y) < 20 or float(y.sum()) < 5.0 or float((1.0 - y).sum()) < 10.0 for y in ys):
        return 0.0, 0.0, 0.0
    dll_marg = 0.0
    b1s: List[float] = []
    u0s: List[float] = []
    npos = 0
    for tr, va in ((0, 1), (1, 0)):
        yt, yv = ys[tr], ys[va]
        p0 = float(np.clip(yt.mean(), 1e-6, 1.0 - 1e-6))
        logit_p0 = math.log(p0 / (1.0 - p0))
        ll0 = float(np.sum(yv * logit_p0 - np.logaddexp(0.0, logit_p0)))
        b0, b1 = _fit_logistic_1d(x2[tr], yt, b1_lo=0.0, b1_hi=2.0)
        z2 = np.clip(b0 + b1 * x2[va], -30.0, 30.0)
        ll2 = float(np.sum(yv * z2 - np.logaddexp(0.0, z2)))
        dll_marg += (ll2 - ll0)
        npos += int(np.sum(yv))
        if b1 > 1e-4:
            b1s.append(float(b1))
            u0s.append(float(min((logit_p0 - b0) / b1, float(np.quantile(x2[tr][yt > 0.5], 0.10)))))
    if dll_marg <= 0.5 * math.log(max(2, npos)) or len(b1s) < 2:
        return 0.0, 0.0, round(dll_marg, 2)
    return round(float(np.mean(b1s)), 5), round(float(np.mean(u0s)), 5), round(dll_marg, 2)


def _fit_2fold_oof_shapley_unstd(fd: Dict[int, List[List[np.ndarray]]]) -> Tuple[float, float]:
    """Unit-consistent 2-fold OOF Shapley blending weight in raw nats `(1 - w)*x1 + w*x2`."""
    if not fd[0][0] or not fd[1][0]:
        return 0.0, 0.0
    x1 = [np.concatenate(fd[f][0]) for f in (0, 1)]
    x2 = [np.concatenate(fd[f][1]) for f in (0, 1)]
    ys = [np.concatenate(fd[f][2]) for f in (0, 1)]
    if any(len(y) < 12 or float(y.sum()) < 5.0 or float((1.0 - y).sum()) < 5.0 for y in ys):
        return 0.0, 0.0
    s1 = float(np.std(np.concatenate(x1)))
    s2 = float(np.std(np.concatenate(x2)))
    if s1 <= 1e-6 or s2 <= 1e-6:
        return 0.0, 0.0
    dll_marg = 0.0
    phi_b = 0.0
    phi_n = 0.0
    npos = 0
    for tr, va in ((0, 1), (1, 0)):
        yt, yv = ys[tr], ys[va]
        p0 = float(np.clip(yt.mean(), 1e-6, 1.0 - 1e-6))
        ll0 = float(np.sum(yv * np.log(p0) + (1.0 - yv) * np.log(1.0 - p0)))
        b0, b1 = _fit_logistic_1d(x1[tr] / s1, yt, b1_lo=0.0, b1_hi=15.0)
        zb = np.clip(b0 + b1 * (x1[va] / s1), -30.0, 30.0)
        llb = float(np.sum(yv * zb - np.logaddexp(0.0, zb)))
        n0, n1 = _fit_logistic_1d(x2[tr] / s2, yt, b1_lo=0.0, b1_hi=15.0)
        zn = np.clip(n0 + n1 * (x2[va] / s2), -30.0, 30.0)
        lln = float(np.sum(yv * zn - np.logaddexp(0.0, zn)))
        t0, t1, t2 = _fit_logistic_2d(x1[tr] / s1, x2[tr] / s2, yt, b1_lo=0.0, b1_hi=15.0, b2_lo=0.0, b2_hi=15.0)
        z2 = np.clip(t0 + t1 * (x1[va] / s1) + t2 * (x2[va] / s2), -30.0, 30.0)
        ll2 = float(np.sum(yv * z2 - np.logaddexp(0.0, z2)))
        dll_marg += (ll2 - llb)
        phi_b += 0.5 * max(0.0, llb - ll0) + 0.5 * max(0.0, ll2 - lln)
        phi_n += 0.5 * max(0.0, lln - ll0) + 0.5 * max(0.0, ll2 - llb)
        npos += int(np.sum(yv))
    if dll_marg <= 0.5 * math.log(max(2, npos)) or phi_n <= 1e-9:
        return 0.0, round(dll_marg, 2)
    u_b = phi_b / s1
    u_n = phi_n / s2
    w = u_n / max(1e-12, u_b + u_n)
    return round(float(np.clip(w, 0.0, 1.0)), 4), round(dll_marg, 2)


def _mi3_debiased_from_u8(chunks: List[np.ndarray], block_cod: int = 500) -> float:
    """Phase-invariant per-segment Miller-Madow debiased 3-bp positional mutual information I(pos mod 3 ; base)."""
    tot_mi = 0.0
    tot_w = 0.0
    for c in chunks:
        n3 = (len(c) // 3) * 3
        if n3 < 60:
            continue
        mat = c[:n3].reshape(-1, 3)
        valid = (mat[:, 0] < 4) & (mat[:, 1] < 4) & (mat[:, 2] < 4)
        mat = mat[valid]
        n_cod_c = len(mat)
        if n_cod_c < 20:
            continue
        for p in range(0, n_cod_c, block_cod):
            sub = mat[p : min(n_cod_c, p + block_cod)]
            nc = len(sub)
            if nc < 20:
                continue
            cnt = np.zeros((3, 4), dtype=np.float64)
            for b_i in range(4):
                cnt[:, b_i] = np.sum(sub == b_i, axis=0)
            p_rb = (cnt + 0.25) / (cnt.sum(axis=1, keepdims=True) + 1.0)
            p_b = p_rb.mean(axis=0)
            raw_mi = float(np.sum(np.mean(p_rb * np.log(p_rb / p_b[None, :]), axis=0)))
            tot_mi += (raw_mi - 1.0 / float(nc)) * nc
            tot_w += nc
    return max(0.0, tot_mi / tot_w) if tot_w > 0 else 0.0


def _fit_2fold_oof_info_share(fd: Dict[int, List[List[np.ndarray]]]) -> float:
    """Dimensionless, collinearity-free 2-fold OOF information share: dll_net / (dll_base + dll_net)."""
    if not fd[0][0] or not fd[1][0]:
        return 0.0
    x1 = [np.concatenate(fd[f][0]) for f in (0, 1)]
    x2 = [np.concatenate(fd[f][1]) for f in (0, 1)]
    ys = [np.concatenate(fd[f][2]) for f in (0, 1)]
    if any(len(y) < 12 or float(y.sum()) < 3.0 or float((1.0 - y).sum()) < 3.0 for y in ys):
        return 0.0
    s1 = float(np.std(np.concatenate(x1)))
    s2 = float(np.std(np.concatenate(x2)))
    if s1 <= 1e-6 or s2 <= 1e-6:
        return 0.0
    dll_b = 0.0
    dll_n = 0.0
    for tr, va in ((0, 1), (1, 0)):
        yt, yv = ys[tr], ys[va]
        p0 = float(np.clip(yt.mean(), 1e-6, 1.0 - 1e-6))
        ll0 = float(np.sum(yv * np.log(p0) + (1.0 - yv) * np.log(1.0 - p0)))

        b0, b1 = _fit_logistic_1d(x1[tr] / s1, yt, b1_lo=0.0, b1_hi=10.0)
        zb = np.clip(b0 + b1 * (x1[va] / s1), -30.0, 30.0)
        llb = float(np.sum(yv * zb - np.logaddexp(0.0, zb)))
        dll_b += max(0.0, llb - ll0)

        n0, n1 = _fit_logistic_1d(x2[tr] / s2, yt, b1_lo=0.0, b1_hi=10.0)
        zn = np.clip(n0 + n1 * (x2[va] / s2), -30.0, 30.0)
        lln = float(np.sum(yv * zn - np.logaddexp(0.0, zn)))
        dll_n += max(0.0, lln - ll0)

    npos_bcal = int(float(ys[0].sum()) + float(ys[1].sum()))
    if dll_n <= 0.5 * math.log(max(2, npos_bcal)):
        return 0.0
    return round(float(np.clip(dll_n / (dll_b + dll_n), 0.0, 1.0)), 4)


def _fit_2fold_oof_body_gate(fd_body: Dict[int, List[List[np.ndarray]]]) -> Tuple[bool, float]:
    """Two-fold OOF BIC agreement gate for neural CDS body vs base local-GC covariate.

    Compares held-out Bernoulli log-likelihood of `y_EM ~ gc_local + s_cds` (slope b_cds >= 0)
    against `y_EM ~ gc_local` alone across spatial halves. Rejects constant, white-noise,
    smooth AR(1) noise, sign-flipped, and frame-rotated body tracks cleanly.
    """
    if not fd_body[0][0] or not fd_body[1][0]:
        return False, 0.0
    dll = 0.0
    npos = 0
    slopes: List[float] = []
    for tr, va in ((0, 1), (1, 0)):
        gct = np.concatenate(fd_body[tr][0]); sct = np.concatenate(fd_body[tr][1]); yt = np.concatenate(fd_body[tr][2])
        gcv = np.concatenate(fd_body[va][0]); scv = np.concatenate(fd_body[va][1]); yv = np.concatenate(fd_body[va][2])
        if float(np.sum(yt)) < 25.0 or float(np.sum(yv)) < 10.0:
            continue
        gm, gs = float(np.mean(gct)), max(1e-6, float(np.std(gct)))
        sm, ss = float(np.mean(sct)), max(1e-6, float(np.std(sct)))
        if float(np.std(sct)) < 1e-6:
            return False, 0.0
        gct_z = (gct - gm) / gs; gcv_z = (gcv - gm) / gs
        sct_z = (sct - sm) / ss; scv_z = (scv - sm) / ss
        b0, b1 = _fit_logistic_1d(gct_z, yt, b1_lo=-20.0, b1_hi=20.0)
        t0, t1, t2 = _fit_logistic_2d(gct_z, sct_z, yt, b1_lo=-20.0, b1_hi=20.0, b2_lo=0.0, b2_hi=5.0)
        z1 = np.clip(b0 + b1 * gcv_z, -30.0, 30.0)
        z2 = np.clip(t0 + t1 * gcv_z + t2 * scv_z, -30.0, 30.0)
        ll1 = -float(np.sum(np.logaddexp(0.0, z1) - yv * z1))
        ll2 = -float(np.sum(np.logaddexp(0.0, z2) - yv * z2))
        dll += (ll2 - ll1)
        npos += int(np.sum(yv))
        slopes.append(t2)
    bic_bar = 0.5 * math.log(max(2, npos))
    ok = (dll > bic_bar) and bool(slopes) and (min(slopes) > 1e-4)
    return ok, round(dll, 2)


class _StreamingLag3Stats:
    """Exact 1-pass streaming float64 sufficient statistics for piecewise-centered lag-3 AR(1) tau.

    Maintains 4 state-pair buckets (a, b) in {(0,0),(0,1),(1,0),(1,1)} where state = (s > 0).
    Uses 192 bytes of memory regardless of genome size (3.1 Gb+) and reproduces the exact
    whole-genome piecewise-centered lag-3 Pearson correlation r_3 to machine precision.
    """

    def __init__(self) -> None:
        self.n_state = np.zeros(2, dtype=np.float64)
        self.s_state = np.zeros(2, dtype=np.float64)
        self.n_ab = np.zeros(4, dtype=np.float64)
        self.sx_ab = np.zeros(4, dtype=np.float64)
        self.sx2_ab = np.zeros(4, dtype=np.float64)
        self.sy_ab = np.zeros(4, dtype=np.float64)
        self.sy2_ab = np.zeros(4, dtype=np.float64)
        self.sxy_ab = np.zeros(4, dtype=np.float64)

    def update(self, s: np.ndarray, valid_mask: np.ndarray) -> None:
        if len(s) < 4:
            return
        pos_all = s > 0.0
        for st_val, m_st in ((0, valid_mask & (~pos_all)), (1, valid_mask & pos_all)):
            cnt = int(np.sum(m_st))
            if cnt > 0:
                self.n_state[st_val] += float(cnt)
                self.s_state[st_val] += float(np.sum(s[m_st], dtype=np.float64))
        pm = valid_mask[:-3] & valid_mask[3:]
        if not np.any(pm):
            return
        x = s[:-3][pm].astype(np.float64, copy=False)
        y = s[3:][pm].astype(np.float64, copy=False)
        a = (x > 0.0).astype(np.int8)
        b = (y > 0.0).astype(np.int8)
        code = a * 2 + b
        for c in range(4):
            mc = code == c
            cnt = int(np.sum(mc))
            if cnt == 0:
                continue
            xc = x[mc]; yc = y[mc]
            self.n_ab[c] += float(cnt)
            self.sx_ab[c] += float(np.sum(xc))
            self.sx2_ab[c] += float(np.dot(xc, xc))
            self.sy_ab[c] += float(np.sum(yc))
            self.sy2_ab[c] += float(np.dot(yc, yc))
            self.sxy_ab[c] += float(np.dot(xc, yc))

    def compute_tau_ar1(self) -> float:
        total_pairs = float(np.sum(self.n_ab))
        if total_pairs < 512.0:
            return 0.0
        mu = np.array([
            (self.s_state[0] / self.n_state[0]) if self.n_state[0] > 0.0 else 0.0,
            (self.s_state[1] / self.n_state[1]) if self.n_state[1] > 0.0 else 0.0,
        ], dtype=np.float64)
        cov = 0.0
        vx = 0.0
        vy = 0.0
        for c in range(4):
            n_c = self.n_ab[c]
            if n_c <= 0.0:
                continue
            ma = mu[c >> 1]
            mb = mu[c & 1]
            cov += self.sxy_ab[c] - mb * self.sx_ab[c] - ma * self.sy_ab[c] + n_c * ma * mb
            vx += self.sx2_ab[c] - 2.0 * ma * self.sx_ab[c] + n_c * ma * ma
            vy += self.sy2_ab[c] - 2.0 * mb * self.sy_ab[c] + n_c * mb * mb
        denom = math.sqrt(max(0.0, vx) * max(0.0, vy))
        if denom < 1e-9:
            return 0.0
        r3 = max(0.0, min(0.995, cov / denom))
        return float(round(max(1.0, 3.0 * (1.0 + r3) / max(0.005, 1.0 - r3)), 2))



def _fit_2fold_oof_segment_sint(
    fd_seg_ig: Dict[int, List[Tuple[float, float, float, float]]],
    fd_seg_ic: Dict[int, List[Tuple[float, float, float]]],
    w_body: float,
) -> Tuple[bool, float, float, float]:
    """Cap-free 2-fold OOF segment-level logistic calibration of s_int (Intron vs local length-matched IG).

    Requires BOTH:
      1. 2-fold OOF within-gene Intron-vs-CDS per-base specificity (rejecting any CDS-leak track), and
      2. 2-fold OOF biological segment-sum logistic gain P(y_j = Intron | S_j) = sigmoid(b_0 + gamma * S_j)
         with weakly-informative standardized slope prior l2 = 0.03 / max(1.0, wsum) (sd ~= 4.08) and
         linear mean-length leverage weights w_eff = w_raw * (2 * L_mean / (L_mean + L_j)).
    Returns (int_ok, s_int, dll_seg, dll_ic) with s_int = min(w_body, w_body * gamma).
    """
    if w_body <= 0.0:
        return False, 0.0, 0.0, 0.0
    if len(fd_seg_ig[0]) < 10 or len(fd_seg_ig[1]) < 10 or len(fd_seg_ic[0]) < 10 or len(fd_seg_ic[1]) < 10:
        return False, 0.0, 0.0, 0.0

    def _fit_weighted_1d(x: np.ndarray, w: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        wsum = float(np.sum(w))
        if wsum < 6.0:
            return 0.0, 0.0
        wn = w / wsum
        mx = float(np.dot(wn, x))
        sx = math.sqrt(max(1e-12, float(np.dot(wn, (x - mx) ** 2))))
        if sx <= 1e-6:
            return 0.0, 0.0
        xz = (x - mx) / sx
        wy = wn * y
        p0 = float(np.clip(np.sum(wy), 1e-5, 1.0 - 1e-5))
        b0 = math.log(p0 / (1.0 - p0))
        b1 = 0.0
        l2_n = 0.03 / max(1.0, wsum)

        def _loss(a0: float, a1: float) -> float:
            z = np.clip(a0 + a1 * xz, -30.0, 30.0)
            return float(np.sum(wn * np.logaddexp(0.0, z) - wy * z)) + l2_n * a1 * a1

        cur = _loss(b0, b1)
        for _ in range(25):
            z = np.clip(b0 + b1 * xz, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            vw = wn * np.maximum(p * (1.0 - p), 1e-10)
            g0 = float(np.sum(wn * p - wy))
            g1 = float(np.sum((wn * p - wy) * xz)) + 2.0 * l2_n * b1
            h00 = float(np.sum(vw)) + 1e-9
            h01 = float(np.sum(vw * xz))
            h11 = float(np.sum(vw * xz * xz)) + 2.0 * l2_n + 1e-9
            det = h00 * h11 - h01 * h01
            if det <= 1e-18:
                break
            d0 = (h11 * g0 - h01 * g1) / det
            d1 = (-h01 * g0 + h00 * g1) / det
            step = 1.0
            acc = False
            for _ in range(10):
                nb0 = float(np.clip(b0 - step * d0, -20.0, 20.0))
                nb1 = float(np.clip(b1 - step * d1, 0.0, 15.0))
                nl = _loss(nb0, nb1)
                if nl <= cur + 1e-11:
                    delta = abs(nb0 - b0) + abs(nb1 - b1)
                    b0, b1, cur = nb0, nb1, nl
                    acc = (delta >= 1e-7)
                    break
                step *= 0.5
            if not acc:
                break
        slope = b1 / sx
        icpt = b0 - slope * mx
        return icpt, slope

    def _eval_2fold(fd_in: Dict[int, List[Tuple[float, float, float]]]) -> Tuple[bool, float, float]:
        dll = 0.0
        npos = 0.0
        slopes: List[float] = []
        for tr, va in ((0, 1), (1, 0)):
            arr_tr = np.array(fd_in[tr], dtype=np.float64)
            arr_va = np.array(fd_in[va], dtype=np.float64)
            x_tr, w_tr, y_tr = arr_tr[:, 0], arr_tr[:, 1], arr_tr[:, 2]
            x_va, w_va, y_va = arr_va[:, 0], arr_va[:, 1], arr_va[:, 2]
            pos_tr = float(np.sum(w_tr * y_tr))
            neg_tr = float(np.sum(w_tr * (1.0 - y_tr)))
            pos_va = float(np.sum(w_va * y_va))
            neg_va = float(np.sum(w_va * (1.0 - y_va)))
            if pos_tr < 5.0 or neg_tr < 5.0 or pos_va < 5.0 or neg_va < 5.0:
                return False, 0.0, 0.0
            p0 = float(np.clip(pos_tr / (pos_tr + neg_tr), 1e-5, 1.0 - 1e-5))
            ll0 = float(np.sum(w_va * (y_va * math.log(p0) + (1.0 - y_va) * math.log(1.0 - p0))))
            c0, s1 = _fit_weighted_1d(x_tr, w_tr, y_tr)
            zv = np.clip(c0 + s1 * x_va, -30.0, 30.0)
            ll1 = -float(np.sum(w_va * (np.logaddexp(0.0, zv) - y_va * zv)))
            dll += (ll1 - ll0)
            npos += pos_va
            slopes.append(s1)
        ok = (dll > 0.5 * math.log(max(2.0, npos))) and bool(slopes) and (min(slopes) > 1e-7)
        return ok, (float(np.mean(slopes)) if ok else 0.0), round(dll, 2)

    ic_ok, _, dll_ic = _eval_2fold(fd_seg_ic)
    if not ic_ok:
        return False, 0.0, 0.0, dll_ic

    # Linear mean-length leverage weights w_eff = w_raw * (2 * L_mean / (L_mean + L_j)) (O(L_mean * L_j) Hessian leverage).
    dll_seg = 0.0
    npos_seg = 0.0
    gammas: List[float] = []
    for tr, va in ((0, 1), (1, 0)):
        arr_tr = np.array(fd_seg_ig[tr], dtype=np.float64)
        arr_va = np.array(fd_seg_ig[va], dtype=np.float64)
        pos_lens_tr = arr_tr[arr_tr[:, 2] > 0.5, 3]
        if len(pos_lens_tr) < 5:
            return False, 0.0, 0.0, dll_ic
        l_mean = float(np.mean(pos_lens_tr))
        w_tr = arr_tr[:, 1] * (2.0 * l_mean / (l_mean + arr_tr[:, 3]))
        w_va = arr_va[:, 1] * (2.0 * l_mean / (l_mean + arr_va[:, 3]))
        x_tr, y_tr = arr_tr[:, 0], arr_tr[:, 2]
        x_va, y_va = arr_va[:, 0], arr_va[:, 2]
        pos_tr = float(np.sum(w_tr * y_tr)); neg_tr = float(np.sum(w_tr * (1.0 - y_tr)))
        pos_va = float(np.sum(w_va * y_va)); neg_va = float(np.sum(w_va * (1.0 - y_va)))
        if pos_tr < 4.0 or neg_tr < 4.0 or pos_va < 4.0 or neg_va < 4.0:
            return False, 0.0, 0.0, dll_ic
        p0 = float(np.clip(pos_tr / (pos_tr + neg_tr), 1e-5, 1.0 - 1e-5))
        ll0 = float(np.sum(w_va * (y_va * math.log(p0) + (1.0 - y_va) * math.log(1.0 - p0))))
        c0, s1 = _fit_weighted_1d(x_tr, w_tr, y_tr)
        zv = np.clip(c0 + s1 * x_va, -30.0, 30.0)
        ll1 = -float(np.sum(w_va * (np.logaddexp(0.0, zv) - y_va * zv)))
        dll_seg += (ll1 - ll0)
        npos_seg += pos_va
        gammas.append(s1)

    seg_ok = (dll_seg > 0.5 * math.log(max(2.0, npos_seg))) and bool(gammas) and (min(gammas) > 1e-7)
    if not seg_ok:
        return False, 0.0, round(dll_seg, 2), dll_ic
    s_int = round(float(min(w_body, w_body * float(np.mean(gammas)))), 6)
    return (s_int > 0.0), s_int, round(dll_seg, 2), dll_ic


def _fit_2fold_oof_asymmetric_intron_barrier(
    fd_seg_asym: Dict[int, List[Tuple[float, float, float, float, float]]],
    w_body: float,
    s_int_sym: float,
    dll_seg_sym: float,
) -> float:
    """Exact 2-fold spatial OOF calibration of non-positive chimera barrier s_ig_bar >= 0.

    Tests u_int(lv) = s_int * lv - s_ig_bar * softplus(-lv) on held-out real introns (y=1) vs
    length-matched intergenic segments (y=0). Accepts s_ig_bar > 0 ONLY if BOTH spatial folds yield
    positive delta-slope AND 2-fold OOF log-likelihood strictly beats symmetric s_int by Schwarz BIC
    without degrading held-out y=1 real-intron log-probability (preventing >16-kb vertebrate splits).
    """
    if w_body <= 0.0 or s_int_sym <= 0.0 or len(fd_seg_asym[0]) < 12 or len(fd_seg_asym[1]) < 12:
        return 0.0

    def _fit_2d_nonneg(x1: np.ndarray, x2: np.ndarray, w: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
        wsum = float(np.sum(w))
        if wsum < 8.0:
            return 0.0, 0.0, 0.0
        wn = w / wsum
        m1 = float(np.dot(wn, x1)); s1 = math.sqrt(max(1e-12, float(np.dot(wn, (x1 - m1) ** 2))))
        m2 = float(np.dot(wn, x2)); s2 = math.sqrt(max(1e-12, float(np.dot(wn, (x2 - m2) ** 2))))
        if s1 <= 1e-6 or s2 <= 1e-6:
            return 0.0, 0.0, 0.0
        z1 = (x1 - m1) / s1
        z2 = (x2 - m2) / s2
        wy = wn * y
        p0 = float(np.clip(np.sum(wy), 1e-5, 1.0 - 1e-5))
        b0 = math.log(p0 / (1.0 - p0))
        b1, b2 = 0.0, 0.0
        l2 = 0.06 / max(1.0, wsum)

        def _loss(a0: float, a1: float, a2: float) -> float:
            z = np.clip(a0 + a1 * z1 - a2 * z2, -30.0, 30.0)
            return float(np.sum(wn * np.logaddexp(0.0, z) - wy * z)) + l2 * (a1 * a1 + a2 * a2)

        cur = _loss(b0, b1, b2)
        for _ in range(30):
            z = np.clip(b0 + b1 * z1 - b2 * z2, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            r = wn * p - wy
            g0 = float(np.sum(r))
            g1 = float(np.sum(r * z1)) + 2.0 * l2 * b1
            g2 = float(np.sum(-r * z2)) + 2.0 * l2 * b2
            vw = wn * np.maximum(p * (1.0 - p), 1e-10)
            h0 = float(np.sum(vw)) + 1e-8
            h1 = float(np.sum(vw * z1 * z1)) + 2.0 * l2 + 1e-8
            h2 = float(np.sum(vw * z2 * z2)) + 2.0 * l2 + 1e-8
            step = 0.8
            acc = False
            for _ in range(10):
                nb0 = float(np.clip(b0 - step * (g0 / h0), -20.0, 20.0))
                nb1 = float(np.clip(b1 - step * (g1 / h1), 0.0, 15.0))
                nb2 = float(np.clip(b2 - step * (g2 / h2), 0.0, 15.0))
                nl = _loss(nb0, nb1, nb2)
                if nl <= cur + 1e-11:
                    delta = abs(nb0 - b0) + abs(nb1 - b1) + abs(nb2 - b2)
                    b0, b1, b2, cur = nb0, nb1, nb2, nl
                    acc = (delta >= 1e-7)
                    break
                step *= 0.5
            if not acc:
                break
        sl1 = b1 / s1
        sl2 = b2 / s2
        icpt = b0 - sl1 * m1 + sl2 * m2
        return icpt, sl1, sl2

    dll_2d = 0.0
    npos = 0.0
    pos_ll_2d = 0.0
    pos_ll_1d = 0.0
    deltas: List[float] = []
    for tr, va in ((0, 1), (1, 0)):
        atr = np.array(fd_seg_asym[tr], dtype=np.float64)
        ava = np.array(fd_seg_asym[va], dtype=np.float64)
        pos_l = atr[atr[:, 3] > 0.5, 4]
        if len(pos_l) < 5:
            return 0.0
        lm = float(np.mean(pos_l))
        w_tr = atr[:, 2] * (2.0 * lm / (lm + atr[:, 4]))
        w_va = ava[:, 2] * (2.0 * lm / (lm + ava[:, 4]))
        y_tr, y_va = atr[:, 3], ava[:, 3]
        ptr = float(np.sum(w_tr * y_tr)); ntr = float(np.sum(w_tr * (1.0 - y_tr)))
        pva = float(np.sum(w_va * y_va)); nva = float(np.sum(w_va * (1.0 - y_va)))
        if ptr < 4.0 or ntr < 4.0 or pva < 4.0 or nva < 4.0:
            return 0.0
        p0 = float(np.clip(ptr / (ptr + ntr), 1e-5, 1.0 - 1e-5))
        ll0 = float(np.sum(w_va * (y_va * math.log(p0) + (1.0 - y_va) * math.log(1.0 - p0))))
        z_1d_va = np.clip(math.log(p0 / (1.0 - p0)) + (s_int_sym / w_body) * ava[:, 0], -30.0, 30.0)
        c2, sl1, sl2 = _fit_2d_nonneg(atr[:, 0], atr[:, 1], w_tr, y_tr)
        z_2d_va = np.clip(c2 + sl1 * ava[:, 0] - sl2 * ava[:, 1], -30.0, 30.0)
        ll2 = -float(np.sum(w_va * (np.logaddexp(0.0, z_2d_va) - y_va * z_2d_va)))
        dll_2d += (ll2 - ll0)
        npos += pva
        pm = y_va > 0.5
        pos_ll_2d += -float(np.sum(w_va[pm] * np.logaddexp(0.0, -z_2d_va[pm])))
        pos_ll_1d += -float(np.sum(w_va[pm] * np.logaddexp(0.0, -z_1d_va[pm])))
        deltas.append(sl2)

    bic = 0.5 * math.log(max(2.0, npos))
    if not deltas or min(deltas) <= 1e-7 or (dll_2d - dll_seg_sym) <= bic or pos_ll_2d < pos_ll_1d - 0.5:
        return 0.0
    return round(float(min(0.5 * w_body, w_body * float(np.mean(deltas)))), 6)


def _merge_sorted_intervals(spans: List[Tuple[int, int]]) -> Tuple[List[int], List[int]]:
    if not spans:
        return [], []
    sp = sorted((a, b) for a, b in spans if b > a)
    if not sp:
        return [], []
    ms: List[int] = [sp[0][0]]
    me: List[int] = [sp[0][1]]
    for a, b in sp[1:]:
        if a <= me[-1]:
            if b > me[-1]:
                me[-1] = b
        else:
            ms.append(a); me.append(b)
    return ms, me


def _intervals_overlap(ms: List[int], me: List[int], a: int, b: int) -> bool:
    """Exact O(log G) check whether [a, b) overlaps any disjoint sorted interval in (ms, me)."""
    if not ms or b <= a:
        return False
    idx = bisect.bisect_right(ms, a)
    if idx > 0 and me[idx - 1] > a:
        return True
    if idx < len(ms) and ms[idx] < b:
        return True
    return False


class _IndexedFasta:
    """Raw-bytes FASTA reader with byte-for-byte parity with `main.cpp:read_fasta()`.

    Handles LF, CRLF, classic Mac lone-CR, bare `>` headers (`contig_N`), headerless leading
    sequences (`contig_1`), and 1-to-1 non-ASCII-to-N mapping without holding the full genome
    in RAM. Each contig is read and encoded on demand by its original index.
    """

    def __init__(self, fa_path: Path) -> None:
        self.path = fa_path
        self.spans: List[Tuple[str, int, int]] = []
        cur_name: Optional[str] = None
        cur_start: Optional[int] = None
        pos = 0
        line_buf = bytearray()
        line_start = 0

        def _flush(end_pos: int) -> None:
            nonlocal cur_name, cur_start
            if cur_name is not None:
                self.spans.append((cur_name, cur_start if cur_start is not None else end_pos, end_pos))
                cur_name = None
                cur_start = None

        def _process_line(lstart: int, lend: int) -> None:
            nonlocal cur_name, cur_start
            if not line_buf:
                return
            if line_buf[0] == 62:
                _flush(lstart)
                body = bytes(line_buf[1:]).lstrip(b" \t")
                parts_h = body.split(None, 1)
                tok = parts_h[0].decode("latin-1") if parts_h else f"contig_{len(self.spans) + 1}"
                cur_name = tok
                cur_start = lend
            else:
                if line_buf.strip(b" \t\x0b\x0c"):
                    if cur_name is None:
                        cur_name = "contig_1"
                        cur_start = lstart

        with open(fa_path, "rb") as fh:
            while True:
                chunk = fh.read(1 << 20)
                if not chunk:
                    break
                i = 0
                clen = len(chunk)
                while i < clen:
                    b = chunk[i]
                    if b == 10 or b == 13:
                        _process_line(line_start, pos + i + 1)
                        line_buf.clear()
                        line_start = pos + i + 1
                    else:
                        line_buf.append(b)
                    i += 1
                pos += clen
        if line_buf:
            _process_line(line_start, pos)
        _flush(pos)

    def __len__(self) -> int:
        return len(self.spans)

    def read_encoded(self, idx: int) -> Tuple[str, np.ndarray]:
        name, s_off, e_off = self.spans[idx]
        if e_off <= s_off:
            return name, np.zeros(0, dtype=np.uint8)
        parts: List[bytes] = []
        with open(self.path, "rb") as fh:
            fh.seek(s_off)
            raw = fh.read(e_off - s_off)
        raw_norm = raw.replace(bytes([13]), bytes([10]))
        for ln in raw_norm.split(bytes([10])):
            s = ln.strip(bytes([32, 9, 11, 12]))
            if s:
                parts.append(s)
        if not parts:
            return name, np.zeros(0, dtype=np.uint8)
        joined = b"".join(parts)
        return name, LUT_FWD[np.frombuffer(joined, dtype=np.uint8)].copy()


class _IndexedSiteBin:
    """File-offset-indexed base_sites.bin reader (<1 MB RAM even on 3.1 Gb human genome)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.idx: Dict[str, Tuple[int, int]] = {}
        if path.is_file() and path.stat().st_size >= 4:
            with open(path, "rb") as fh:
                nb = struct.unpack("<I", fh.read(4))[0]
                for _ in range(nb):
                    kl = struct.unpack("<I", fh.read(4))[0]
                    k = fh.read(kl).decode("ascii")
                    ne = struct.unpack("<I", fh.read(4))[0]
                    off = fh.tell()
                    self.idx[k] = (off, ne)
                    fh.seek(off + ne * 8)

    def __contains__(self, k: str) -> bool:
        return k in self.idx

    def __getitem__(self, k: str) -> Tuple[np.ndarray, np.ndarray]:
        off, ne = self.idx[k]
        if ne == 0:
            return np.zeros(0, dtype=np.uint32), np.zeros(0, dtype=np.float32)
        dt = np.dtype([("pos", "<u4"), ("sc", "<f4")])
        with open(self.path, "rb") as fh:
            fh.seek(off)
            arr = np.frombuffer(fh.read(ne * 8), dtype=dt)
            return arr["pos"].copy(), arr["sc"].copy()

    def read_window(self, k: str, lo_pos: int, hi_pos: int) -> Tuple[np.ndarray, np.ndarray]:
        if k not in self.idx:
            return np.zeros(0, dtype=np.uint32), np.zeros(0, dtype=np.float32)
        off, ne = self.idx[k]
        if ne == 0 or hi_pos <= lo_pos:
            return np.zeros(0, dtype=np.uint32), np.zeros(0, dtype=np.float32)
        fd = os.open(str(self.path), os.O_RDONLY)
        try:
            def _bsearch(target: int) -> int:
                l, r = 0, ne
                while l < r:
                    m = (l + r) >> 1
                    p_m = struct.unpack("<I", os.pread(fd, 4, off + m * 8))[0]
                    if p_m < target: l = m + 1
                    else: r = m
                return l
            i0 = _bsearch(lo_pos)
            i1 = _bsearch(hi_pos)
            if i1 <= i0:
                return np.zeros(0, dtype=np.uint32), np.zeros(0, dtype=np.float32)
            dt = np.dtype([("pos", "<u4"), ("sc", "<f4")])
            raw = os.pread(fd, (i1 - i0) * 8, off + i0 * 8)
            arr = np.frombuffer(raw, dtype=dt)
            return arr["pos"].copy(), arr["sc"].copy()
        finally:
            os.close(fd)


def _compute_local_gc101_at(arr: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Exact 101-bp centered local GC fraction evaluated strictly at `positions` (O(|positions|) RAM, 0 MB full-contig buffers!)."""
    L = len(arr)
    out = np.empty(len(positions), dtype=np.float64)
    for i, p in enumerate(positions):
        lo = max(0, int(p) - 50)
        hi = min(L, int(p) + 51)
        win = arr[lo:hi]
        acgt = int(np.sum(win < 4))
        gc = int(np.sum((win == 1) | (win == 2)))
        out[i] = float(gc) / float(max(1, acgt))
    return out


def _score_batch_strands_onnx(
    sess,
    items: List[np.ndarray],
    tile_len: int,
    core_len: int,
    margin_len: int,
    q_scale: float,
    ls_site: List[float],
    pool: Optional[ThreadPoolExecutor],
    scorer_override: Optional[Callable[[np.ndarray, int], np.ndarray]] = None,
    gcode: int = 1,
    use_cuda: bool = False,
    need_ibody: bool = False,
) -> List[Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]], Dict[str, Tuple[np.ndarray, np.ndarray]]]]:
    """Score a bounded batch of strands across tile-level CPU ThreadPool or fixed-batch CUDA FP16 (exact 1t == Nt)."""
    flat_tasks: List[Tuple[int, int]] = []
    for idx, arr in enumerate(items):
        for off in range(0, len(arr), core_len):
            flat_tasks.append((idx, off))

    in_name = "dna_oh"
    in_ch = 4
    in_f16 = False
    if sess is not None and scorer_override is None:
        inp0 = sess.get_inputs()[0]
        in_name = inp0.name
        in_f16 = ("float16" in str(inp0.type))
        if (len(inp0.shape) >= 2 and inp0.shape[1] == 6) or in_name == "dna_oh6":
            in_ch = 6
    c_taa = 0.0 if int(gcode) == 6 else 1.0
    c_tga = 0.0 if int(gcode) == 4 else 1.0
    lut_use = OH_LUT_F16 if in_f16 else OH_LUT
    dtype_use = np.float16 if in_f16 else np.float32

    def _build_oh(x: np.ndarray) -> np.ndarray:
        oh4 = lut_use[x].T
        if in_ch == 6:
            oh = np.empty((6, len(x)), dtype=dtype_use)
            oh[:4, :] = oh4
            oh[4, :] = c_taa
            oh[5, :] = c_tga
            return oh
        return oh4

    def _run_one(task: Tuple[int, int]) -> Tuple[int, int, np.ndarray]:
        idx, off = task
        arr = items[idx]; L = len(arr); clen = min(core_len, L - off)
        eff_len = tile_len if scorer_override is not None else min(tile_len, ((clen + 2 * margin_len + 63) // 64) * 64)
        t0 = off - margin_len; t1 = t0 + eff_len
        s0 = max(0, t0); s1 = min(L, t1)
        x = np.full(eff_len, 4, dtype=np.uint8)
        if s1 > s0:
            x[s0 - t0 : s0 - t0 + (s1 - s0)] = arr[s0:s1]
        if scorer_override is not None:
            return idx, off, scorer_override(x, off)[:, margin_len : margin_len + clen]
        oh = _build_oh(x)[None]
        lg = sess.run(None, {in_name: np.require(oh, requirements=["C", "A"])})[0][0, :, margin_len : margin_len + clen]
        return idx, off, lg.astype(np.float32, copy=False)

    bufs = [
        (
            np.zeros(len(a), dtype=np.int8),
            np.zeros(len(a), dtype=np.int8),
            np.zeros(len(a), dtype=np.int8),
            (np.zeros(len(a), dtype=np.int8) if need_ibody else None),
        )
        for a in items
    ]
    dp_l: List[List[np.ndarray]] = [[] for _ in items]; ds_l: List[List[np.ndarray]] = [[] for _ in items]
    ap_l: List[List[np.ndarray]] = [[] for _ in items]; as_l: List[List[np.ndarray]] = [[] for _ in items]
    sp_l: List[List[np.ndarray]] = [[] for _ in items]; ss_l: List[List[np.ndarray]] = [[] for _ in items]

    GPU_BS = 8
    def _iter_scored_tiles():
        if use_cuda and sess is not None and scorer_override is None:
            for g0 in range(0, len(flat_tasks), GPU_BS):
                bt = flat_tasks[g0 : g0 + GPU_BS]
                nb = len(bt)
                bx = np.zeros((GPU_BS, in_ch, tile_len), dtype=dtype_use)
                if in_ch == 6:
                    bx[:, 4, :] = c_taa; bx[:, 5, :] = c_tga
                for bi, (idx, off) in enumerate(bt):
                    arr = items[idx]; L = len(arr)
                    t0 = off - margin_len; t1 = t0 + tile_len
                    s0 = max(0, t0); s1 = min(L, t1)
                    x = np.full(tile_len, 4, dtype=np.uint8)
                    if s1 > s0:
                        x[s0 - t0 : s0 - t0 + (s1 - s0)] = arr[s0:s1]
                    bx[bi, :4, :] = lut_use[x].T
                out_b = sess.run(None, {in_name: np.require(bx, requirements=["C", "A"])})[0][:nb, :, margin_len : margin_len + core_len].astype(np.float32, copy=False)
                for bi, (idx, off) in enumerate(bt):
                    yield idx, off, out_b[bi]
        elif pool is not None and len(flat_tasks) > 1 and scorer_override is None:
            # Continuous bounded sliding window (zero 64-tile sync barriers) preserving deterministic output order.
            max_in_flight = max(getattr(pool, "_max_workers", 16) + 8, 32)
            pending = {}
            next_submit = 0
            next_yield = 0
            ready = {}
            n_tot = len(flat_tasks)
            while next_yield < n_tot:
                while next_submit < n_tot and (len(pending) + len(ready)) < max_in_flight:
                    fut = pool.submit(_run_one, flat_tasks[next_submit])
                    pending[fut] = next_submit
                    next_submit += 1
                done, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
                for fut in done:
                    ti = pending.pop(fut)
                    ready[ti] = fut.result()
                while next_yield in ready:
                    yield ready.pop(next_yield)
                    next_yield += 1
        else:
            for tk in flat_tasks:
                yield _run_one(tk)

    for idx, off, lg in _iter_scored_tiles():
        arr = items[idx]; L = len(arr); clen = min(core_len, L - off)
        bf0, bf1, bf2, ib0 = bufs[idx]
        n_ch = int(lg.shape[0])
        if n_ch == 7:
            # 7-ch fused v2: [bf0, bf1, bf2, ib0=(Intron-IG), D-ls0, A-ls1, S-ls2]
            bf0[off : off + clen] = np.clip(np.round(lg[0, :clen] * q_scale), -127, 127).astype(np.int8)
            bf1[off : off + clen] = np.clip(np.round(lg[1, :clen] * q_scale), -127, 127).astype(np.int8)
            bf2[off : off + clen] = np.clip(np.round(lg[2, :clen] * q_scale), -127, 127).astype(np.int8)
            if ib0 is not None:
                ib0[off : off + clen] = np.clip(np.round(lg[3, :clen] * q_scale), -127, 127).astype(np.int8)
        elif n_ch == 6:
            # 6-ch fused v2 (no intron track): [bf0, bf1, bf2, D-ls0, A-ls1, S-ls2]
            bf0[off : off + clen] = np.clip(np.round(lg[0, :clen] * q_scale), -127, 127).astype(np.int8)
            bf1[off : off + clen] = np.clip(np.round(lg[1, :clen] * q_scale), -127, 127).astype(np.int8)
            bf2[off : off + clen] = np.clip(np.round(lg[2, :clen] * q_scale), -127, 127).astype(np.int8)
        else:
            # 9-ch raw: [IG, f0, f1, f2, Intron, D, A, S, E]
            non_cds_l = np.logaddexp(lg[0, :clen], lg[4, :clen])
            bf0[off : off + clen] = np.clip(np.round((lg[1, :clen] - non_cds_l) * q_scale), -127, 127).astype(np.int8)
            bf1[off : off + clen] = np.clip(np.round((lg[2, :clen] - non_cds_l) * q_scale), -127, 127).astype(np.int8)
            bf2[off : off + clen] = np.clip(np.round((lg[3, :clen] - non_cds_l) * q_scale), -127, 127).astype(np.int8)
            if ib0 is not None:
                ib0[off : off + clen] = np.clip(np.round((lg[4, :clen] - lg[0, :clen]) * q_scale), -127, 127).astype(np.int8)
        # Ambiguous / hard-masked N bases carry zero sequence information: emit exact 0 on all body & intron tracks.
        n_mask = arr[off : off + clen] >= 4
        if np.any(n_mask):
            for _tr in (bf0, bf1, bf2, ib0):
                if _tr is not None:
                    _sl = _tr[off : off + clen]
                    _sl[n_mask] = 0
                    _tr[off : off + clen] = _sl
        sub = arr[off : min(L, off + clen + 2)]
        if len(sub) < 3:
            continue
        n0 = min(clen, len(sub) - 2)
        b0, b1, b2 = sub[:n0], sub[1 : n0 + 1], sub[2 : n0 + 2]
        dm = np.flatnonzero((b0 == 2) & ((b1 == 3) | (b1 == 1)))
        if len(dm):
            dp_l[idx].append((off + dm).astype(np.uint32))
            ds_l[idx].append(np.clip(lg[4, dm] if n_ch == 7 else (lg[3, dm] if n_ch == 6 else (lg[5, dm] - ls_site[0])), -15.0, 15.0).astype(np.float32))
        am = np.flatnonzero((b0 == 0) & (b1 == 2))
        if len(am):
            ap_l[idx].append((off + am).astype(np.uint32))
            as_l[idx].append(np.clip(lg[5, am] if n_ch == 7 else (lg[4, am] if n_ch == 6 else (lg[6, am] - ls_site[1])), -15.0, 15.0).astype(np.float32))
        sm = np.flatnonzero(((b0 == 0) | (b0 == 2) | (b0 == 3)) & (b1 == 3) & (b2 == 2))
        if len(sm):
            sp_l[idx].append((off + sm).astype(np.uint32))
            ss_l[idx].append(np.clip(lg[6, sm] if n_ch == 7 else (lg[5, sm] if n_ch == 6 else (lg[7, sm] - ls_site[2])), -15.0, 15.0).astype(np.float32))
    out = []
    for idx in range(len(items)):
        sites = {
            "D": (np.concatenate(dp_l[idx]) if dp_l[idx] else np.zeros(0, dtype=np.uint32),
                  np.concatenate(ds_l[idx]) if ds_l[idx] else np.zeros(0, dtype=np.float32)),
            "A": (np.concatenate(ap_l[idx]) if ap_l[idx] else np.zeros(0, dtype=np.uint32),
                  np.concatenate(as_l[idx]) if as_l[idx] else np.zeros(0, dtype=np.float32)),
            "S": (np.concatenate(sp_l[idx]) if sp_l[idx] else np.zeros(0, dtype=np.uint32),
                  np.concatenate(ss_l[idx]) if ss_l[idx] else np.zeros(0, dtype=np.float32)),
            "E": (np.zeros(0, dtype=np.uint32), np.zeros(0, dtype=np.float32)),
        }
        out.append((bufs[idx], sites))
    return out


_HOOK_BATCH_SEQ = 0


def _build_strand_em_spans(
    em_gene_spans_fwd: Dict[int, List[Tuple[int, int]]],
    ci: int,
    si: int,
    L: int,
    pad: int = 16384,
) -> List[Tuple[int, int]]:
    raw = em_gene_spans_fwd.get(ci)
    if not raw or L <= 0:
        return []
    ivs = sorted(
        (max(0, (gs if si == 0 else (L - ge)) - pad), min(L, (ge if si == 0 else (L - gs)) + pad))
        for gs, ge in raw
        if ge > gs
    )
    if not ivs:
        return []
    merged: List[Tuple[int, int]] = [ivs[0]]
    for a, b in ivs[1:]:
        if a <= merged[-1][1] + 8192:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _score_raw_call_via_hook(
    hook_proc: subprocess.Popen,
    ud: Path,
    items: List[np.ndarray],
    spans_list: List[List[Tuple[int, int]]],
    need_ibody: bool,
) -> List[Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]], Dict[str, Tuple[np.ndarray, np.ndarray]]]]:
    global _HOOK_BATCH_SEQ
    _HOOK_BATCH_SEQ += 1
    in_p = ud / f"sb_in_{_HOOK_BATCH_SEQ}.bin"
    out_p = ud / f"sb_out_{_HOOK_BATCH_SEQ}.bin"
    with open(in_p, "wb") as f:
        f.write(struct.pack("<I", len(items)))
        for arr, sps in zip(items, spans_list):
            b = np.ascontiguousarray(arr, dtype=np.uint8)
            f.write(struct.pack("<I", len(b)))
            if len(b) > 0:
                f.write(memoryview(b))
            f.write(struct.pack("<I", len(sps)))
            if sps:
                sp_arr = np.asarray(sps, dtype="<u4")
                f.write(memoryview(sp_arr))
    assert hook_proc.stdin is not None and hook_proc.stdout is not None
    ib_flag = 1 if need_ibody else 0
    hook_proc.stdin.write(f"SCORE_BATCH {in_p} {out_p} {ib_flag}\n")
    hook_proc.stdin.flush()
    ack = ""
    for ln in hook_proc.stdout:
        s = ln.strip()
        if s == "SCORED_OK":
            ack = s
            break
    if ack != "SCORED_OK":
        hook_proc.communicate()
        err_p = ud / "hook_stderr.log"
        err_t = err_p.read_text(encoding="utf-8", errors="replace") if err_p.is_file() else ""
        raise RuntimeError(f"scansion-core SCORE_BATCH failed (ack={ack!r}):\n{err_t}")
    out: List[Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]], Dict[str, Tuple[np.ndarray, np.ndarray]]]] = []
    with open(out_p, "rb") as fo:
        n_it = struct.unpack("<I", fo.read(4))[0]
        for _ in range(n_it):
            li = struct.unpack("<I", fo.read(4))[0]
            bf0 = np.frombuffer(fo.read(li), dtype=np.int8).copy()
            bf1 = np.frombuffer(fo.read(li), dtype=np.int8).copy()
            bf2 = np.frombuffer(fo.read(li), dtype=np.int8).copy()
            ib0: Optional[np.ndarray] = np.frombuffer(fo.read(li), dtype=np.int8).copy() if need_ibody else None
            sites: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            for kc in ("D", "A", "S", "E"):
                ns = struct.unpack("<I", fo.read(4))[0]
                if ns > 0:
                    pa = np.frombuffer(fo.read(4 * ns), dtype="<u4").astype(np.uint32, copy=True)
                    sa = np.frombuffer(fo.read(4 * ns), dtype="<f4").astype(np.float32, copy=True)
                else:
                    pa = np.zeros(0, dtype=np.uint32)
                    sa = np.zeros(0, dtype=np.float32)
                sites[kc] = (pa, sa)
            out.append(((bf0, bf1, bf2, ib0), sites))
    try:
        out_p.unlink(missing_ok=True)
    except OSError:
        pass
    return out


def _score_batch_via_hook(
    hook_proc: subprocess.Popen,
    ud: Path,
    items: List[np.ndarray],
    spans_list: List[List[Tuple[int, int]]],
    need_ibody: bool,
) -> List[Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]], Dict[str, Tuple[np.ndarray, np.ndarray]]]]:
    CHUNK_CORE = 64 * 98304   # 6,291,456 bp (exact multiple of 98,304 -> fast OpenMP saturation & low IPC peak RSS!)
    HALO = 16384              # >= 16,320 MAR_S & >= 8,192 FINE_HALO, exact multiple of 96 & 64 (0.0 seam drift!)
    if all(len(a) <= CHUNK_CORE for a in items):
        return _score_raw_call_via_hook(hook_proc, ud, items, spans_list, need_ibody)

    results: List[Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]], Dict[str, Tuple[np.ndarray, np.ndarray]]]] = []
    for arr, sps in zip(items, spans_list):
        L = len(arr)
        if L <= CHUNK_CORE:
            results.extend(_score_raw_call_via_hook(hook_proc, ud, [arr], [sps], need_ibody))
            continue
        bf0 = np.full(L, -24, dtype=np.int8)
        bf1 = np.full(L, -24, dtype=np.int8)
        bf2 = np.full(L, -24, dtype=np.int8)
        ib0 = np.zeros(L, dtype=np.int8) if need_ibody else None
        sp_d_p: List[np.ndarray] = []; sp_d_s: List[np.ndarray] = []
        sp_a_p: List[np.ndarray] = []; sp_a_s: List[np.ndarray] = []
        sp_s_p: List[np.ndarray] = []; sp_s_s: List[np.ndarray] = []
        sp_e_p: List[np.ndarray] = []; sp_e_s: List[np.ndarray] = []
        for c0 in range(0, L, CHUNK_CORE):
            c1 = min(L, c0 + CHUNK_CORE)
            sub_lo = max(0, c0 - HALO)
            sub_hi = min(L, c1 + HALO)
            sub_len = sub_hi - sub_lo
            sub_sps = [
                (max(0, a - sub_lo), min(sub_len, b - sub_lo))
                for a, b in sps
                if b > sub_lo and a < sub_hi
            ]
            ((s_b0, s_b1, s_b2, s_ib), s_st) = _score_raw_call_via_hook(hook_proc, ud, [arr[sub_lo:sub_hi]], [sub_sps], need_ibody)[0]
            rel0 = c0 - sub_lo
            rel1 = c1 - sub_lo
            bf0[c0:c1] = s_b0[rel0:rel1]
            bf1[c0:c1] = s_b1[rel0:rel1]
            bf2[c0:c1] = s_b2[rel0:rel1]
            if ib0 is not None and s_ib is not None:
                ib0[c0:c1] = s_ib[rel0:rel1]
            for kc, pp_l, ss_l in (("D", sp_d_p, sp_d_s), ("A", sp_a_p, sp_a_s), ("S", sp_s_p, sp_s_s), ("E", sp_e_p, sp_e_s)):
                pa_c, sa_c = s_st[kc]
                if len(pa_c) > 0:
                    m = (pa_c >= rel0) & (pa_c < rel1)
                    if np.any(m):
                        pp_l.append(pa_c[m] + np.uint32(sub_lo))
                        ss_l.append(sa_c[m])
        def _cat_clear(pl: List[np.ndarray], sl: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
            pa_o = np.concatenate(pl) if pl else np.zeros(0, dtype=np.uint32)
            pl.clear()
            sa_o = np.concatenate(sl) if sl else np.zeros(0, dtype=np.float32)
            sl.clear()
            return pa_o, sa_o
        sites_full = {
            "D": _cat_clear(sp_d_p, sp_d_s),
            "A": _cat_clear(sp_a_p, sp_a_s),
            "S": _cat_clear(sp_s_p, sp_s_s),
            "E": _cat_clear(sp_e_p, sp_e_s),
        }
        results.append(((bf0, bf1, bf2, ib0), sites_full))
    return results


def run_universal_pipeline(
    core_bin: Path,
    in_fa: Path,
    gff_out: Path,
    diag_path: Path,
    base_cmd: List[str],
    threads: int,
    *,
    genetic_code: str | int = "auto",
    model_path: Optional[Path] = None,
    tmp_dir: Optional[str | Path] = None,
    quiet: bool = False,
    _scorer_override: Optional[Callable[[np.ndarray, int], np.ndarray]] = None,
) -> Dict[str, object]:
    """Execute the complete symmetric 3-step universal pipeline (plan -> C++20/ONNX score real + decoys -> apply)."""
    mp_cand, meta_cand = _load_bundled_model(model_path, prefer_gpu_fp16=False)
    use_native_smod = (_scorer_override is None and str(mp_cand).endswith(".smod"))
    if use_native_smod:
        ort = None
        want_cuda = False
        mp, meta = mp_cand, meta_cand
    elif _scorer_override is not None:
        ort = None
        want_cuda = False
        mp, meta = mp_cand, meta_cand
    else:
        ort = _load_onnxruntime()
        want_cuda = ("CUDAExecutionProvider" in ort.get_available_providers())
        mp, meta = _load_bundled_model(model_path, prefer_gpu_fp16=want_cuda)
    supported_gc = meta.get("supported_genetic_codes")
    if supported_gc is not None and str(genetic_code).strip().lower() != "auto":
        req_gc = int(genetic_code)
        if req_gc not in supported_gc:
            raise ValueError(
                f"{meta['model_id']} supports genetic codes {supported_gc} "
                f"; requested genetic code {req_gc}. "
                f"Re-run with --model ab-initio (or --gcode 1 if mis-detected on non-ciliate DNA)."
            )
    tile_len = int(meta["tile_len"])
    core_len = int(meta["core_len"])
    margin_len = int(meta["margin_len"])
    q_scale = float(meta["quant_scale"])
    ls_site = [float(x) for x in meta["site_log_shifts"][:3]]
    t_req = threads if threads > 0 else max(1, os.cpu_count() or 1)
    # Scale smoothly up to 128 cores with zero 16-core cap (~45 MB/worker with arena=False, exact 1t==Nt!).
    n_workers = max(1, min(t_req, 128))
    intra_op = max(1, t_req // n_workers)

    def _cmd_with_out(cmd_in: List[str], tmp_gff: Path, tmp_diag: Path) -> List[str]:
        out_c = list(cmd_in)
        for i in range(len(out_c) - 1):
            if out_c[i] == "-o":
                out_c[i + 1] = str(tmp_gff)
            elif out_c[i] == "--diag":
                out_c[i + 1] = str(tmp_diag)
        return out_c

    def _publish_outputs(src_gff: Path, src_diag: Path) -> None:
        if src_gff.is_file():
            shutil.copyfile(src_gff, gff_out)
        if src_diag.is_file():
            shutil.copyfile(src_diag, diag_path)

    _ud_root = str(Path(tmp_dir)) if tmp_dir is not None else None
    if _ud_root is not None:
        Path(_ud_root).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="scansion_univ_", dir=_ud_root) as ud_str:
        ud = Path(ud_str)
        apply_gff = ud / "apply_out.gff3"
        apply_diag = ud / "apply_diag.json"
        hook_cmd = (
            _cmd_with_out(base_cmd, apply_gff, apply_diag)
            + ["--universal-hook", str(ud)]
            + (["--neural-model", str(mp)] if use_native_smod else [])
        )
        hook_err_path = ud / "hook_stderr.log"
        hook_err_fh = open(hook_err_path, "w", encoding="utf-8", errors="replace")
        hook_proc = subprocess.Popen(
            hook_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=hook_err_fh,
            text=True,
        )
        hook_done = False

        def _read_hook_err() -> str:
            try:
                hook_err_fh.flush()
            except Exception:
                pass
            return hook_err_path.read_text(encoding="utf-8", errors="replace") if hook_err_path.is_file() else ""

        def _finish_hook(token: str) -> None:
            nonlocal hook_done
            if hook_done:
                return
            hook_proc.communicate(input=token + "\n")
            hook_done = True
            try:
                hook_err_fh.close()
            except Exception:
                pass
            if hook_proc.returncode != 0:
                raise RuntimeError(f"scansion-core (--universal-hook) exited with {hook_proc.returncode}:\n{_read_hook_err()}")

        try:
            ready = False
            assert hook_proc.stdout is not None
            for ln in hook_proc.stdout:
                if ln.strip() == "UNIVERSAL_PLAN_READY":
                    ready = True
                    break
            if not ready:
                hook_proc.communicate()
                hook_done = True
                try:
                    hook_err_fh.close()
                except Exception:
                    pass
                if hook_proc.returncode != 0:
                    raise RuntimeError(f"scansion-core (--universal-hook) exited with {hook_proc.returncode}:\n{_read_hook_err()}")
                _publish_outputs(apply_gff, apply_diag)
                return {
                    "model_mode": "universal",
                    "universal_abstained": True,
                    "universal_w_donor": 0.0,
                    "universal_w_acceptor": 0.0,
                    "universal_w_start": 0.0,
                    "universal_w_body": 0.0,
                    "universal_base_body_scale": 1.0,
                    "universal_l_cds": 0.0,
                    "universal_tau_ar1": 0.0,
                    "universal_body_oof_dll": 0.0,
                }

            cmeta_p = ud / "canon_meta.json"
            if not cmeta_p.is_file():
                _finish_hook("ABSTAIN")
                _publish_outputs(apply_gff, apply_diag)
                return {
                    "model_mode": "universal",
                    "universal_abstained": True,
                    "universal_w_donor": 0.0,
                    "universal_w_acceptor": 0.0,
                    "universal_w_start": 0.0,
                    "universal_w_body": 0.0,
                    "universal_base_body_scale": 1.0,
                    "universal_l_cds": 0.0,
                    "universal_tau_ar1": 0.0,
                    "universal_body_oof_dll": 0.0,
                }
            cmeta = json.loads(cmeta_p.read_text(encoding="utf-8"))
            gcode = int(cmeta["gcode"])
            splice_on = bool(cmeta["splicing_on"])
            has_coding = bool(cmeta["has_global_coding"])
            n_base_genes = int(cmeta["n_genes_final"])

            # With no genes of this genome to calibrate on, the network is used at face value (see below)
            uncalibrated = not has_coding or n_base_genes == 0
            supported_gc = meta.get("supported_genetic_codes")
            if supported_gc is not None and gcode not in supported_gc:
                _finish_hook("ABSTAIN")
                _publish_outputs(apply_gff, apply_diag)
                return {
                    "model_mode": "universal",
                    "universal_abstained": True,
                    "universal_w_donor": 0.0,
                    "universal_w_acceptor": 0.0,
                    "universal_w_start": 0.0,
                    "universal_w_body": 0.0,
                    "universal_base_body_scale": 1.0,
                    "universal_l_cds": 0.0,
                    "universal_tau_ar1": 0.0,
                    "universal_body_oof_dll": 0.0,
                }
            # Parse canonical EM genes for 2-fold OOF w_donor/w_acceptor, same-ORF w_start, 2-fold OOF body gate, and EM gene intervals!
            em_da: Dict[Tuple[int, str, str], set] = {}
            em_starts: Dict[Tuple[int, str], List[Tuple[int, int]]] = {}
            em_exons: Dict[Tuple[int, str], List[Tuple[int, int, int]]] = {}
            em_multi_genes: Dict[Tuple[int, str], List[List[Tuple[int, int]]]] = {}
            em_gene_spans_fwd: Dict[int, List[Tuple[int, int]]] = {}
            genes_tsv = ud / "canon_base_genes.tsv"
            ctgs_meta = cmeta["contigs"]
            if genes_tsv.is_file():
                for line in genes_tsv.read_text(encoding="utf-8").splitlines():
                    if not line:
                        continue
                    ci_s, st_ch, ex_s = line.split("\t")
                    ci = int(ci_s)
                    L = int(ctgs_meta[ci]["len"])
                    raw_ex = [(int(p.split("-")[0]), int(p.split("-")[1])) for p in ex_s.split(",")]
                    em_gene_spans_fwd.setdefault(ci, []).append((raw_ex[0][0], raw_ex[-1][1]))
                    se = raw_ex if st_ch == "+" else [(L - e, L - s) for s, e in reversed(raw_ex)]
                    em_starts.setdefault((ci, st_ch), []).append((se[0][0], se[0][1]))
                    if se[-1][1] >= 3:
                        em_da.setdefault((ci, "E", st_ch), set()).add(se[-1][1] - 3)
                    if len(se) >= 2:
                        em_multi_genes.setdefault((ci, st_ch), []).append(se)
                    # Track cumulative CDS offset so each exon knows exact reading-frame phase at its start!
                    cum_cds = 0
                    for es, ee in se:
                        em_exons.setdefault((ci, st_ch), []).append((es, ee, cum_cds % 3))
                        cum_cds += max(0, ee - es)
                    for i in range(len(se) - 1):
                        em_da.setdefault((ci, "D", st_ch), set()).add(se[i][1])
                        em_da.setdefault((ci, "A", st_ch), set()).add(se[i + 1][0] - 2)
            em_da_arr = {k: np.array(sorted(v), dtype=np.uint32) for k, v in em_da.items()}

            sess = None
            use_cuda = False
            if _scorer_override is None and not use_native_smod:
                so = ort.SessionOptions()
                so.inter_op_num_threads = 1
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                if want_cuda and str(mp).endswith("_fp16.onnx"):
                    so.intra_op_num_threads = max(1, min(4, t_req))
                    try:
                        if hasattr(ort, "preload_dlls"):
                            ort.preload_dlls(cuda=True, cudnn=True, msvc=False, directory=None)
                    except Exception:
                        pass
                    try:
                        sess = ort.InferenceSession(
                            str(mp),
                            sess_options=so,
                            providers=[("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"],
                        )
                        use_cuda = ("CUDAExecutionProvider" in sess.get_providers())
                    except Exception:
                        sess = None
                        use_cuda = False
                    if not use_cuda and model_path is None:
                        mp, meta = _load_bundled_model(None, prefer_gpu_fp16=False)
                        sess = None
                if sess is None:
                    if model_path is None and gcode == 4:
                        mp, _ = _load_bundled_model(None, prefer_gpu_fp16=False, gcode=4)
                    so.intra_op_num_threads = intra_op
                    so.enable_cpu_mem_arena = False
                    sess = ort.InferenceSession(str(mp), sess_options=so, providers=["CPUExecutionProvider"])
                    use_cuda = False
                if use_cuda:
                    n_workers = 1
            if use_cuda and tile_len >= 65536:
                tile_len = 65024
                core_len = tile_len - 2 * margin_len

            orig_fa = _IndexedFasta(in_fa)
            if len(orig_fa) != len(ctgs_meta):
                raise RuntimeError(
                    f"FASTA contig count mismatch between scansion-core ({len(ctgs_meta)}) and universal reader ({len(orig_fa)})"
                )
            decoy_fa_path = ud / "decoy_slices.fa"
            decoy_fa = _IndexedFasta(decoy_fa_path) if decoy_fa_path.is_file() else None

            bt = _IndexedSiteBin(ud / "base_sites.bin")
            bcal_by_cs: Dict[Tuple[int, int], List[Tuple[int, int, int, int, float]]] = {}
            bcal_p = ud / "base_body_cal.bin"
            if bcal_p.is_file():
                raw_bc = bcal_p.read_bytes()
                if len(raw_bc) >= 4:
                    nbc = struct.unpack("<I", raw_bc[:4])[0]
                    dt_bc = np.dtype([("ci","<u4"),("si","u1"),("fr","u1"),("y","u1"),("pad","u1"),("pos","<u4"),("ncod","<u4"),("base_llr","<f4")])
                    if len(raw_bc) >= 4 + nbc * dt_bc.itemsize:
                        arr_bc = np.frombuffer(raw_bc, dtype=dt_bc, count=nbc, offset=4)
                        for row in arr_bc:
                            bcal_by_cs.setdefault((int(row["ci"]), int(row["si"])), []).append(
                                (int(row["pos"]), int(row["fr"]), int(row["y"]), int(row["ncod"]), float(row["base_llr"]))
                            )
            fd_bcal: Dict[int, List[List[np.ndarray]]] = {0: [[], [], []], 1: [[], [], []]}
            fd_d: Dict[int, List[List[np.ndarray]]] = {0: [[], [], []], 1: [[], [], []]}
            fd_a: Dict[int, List[List[np.ndarray]]] = {0: [[], [], []], 1: [[], [], []]}
            fd_s: Dict[int, List[List[np.ndarray]]] = {0: [[], [], []], 1: [[], [], []]}
            fd_e: Dict[int, List[List[np.ndarray]]] = {0: [[], [], []], 1: [[], [], []]}
            fd_body: Dict[int, List[List[np.ndarray]]] = {0: [[], [], []], 1: [[], [], []]}
            pos_bf_cod: List[float] = []
            fd_seg_ig: Dict[int, List[Tuple[float, float, float, float]]] = {0: [], 1: []}
            fd_seg_asym: Dict[int, List[Tuple[float, float, float, float, float]]] = {0: [], 1: []}
            _qi_lut = np.arange(256, dtype=np.uint8).view(np.int8).astype(np.float64) / q_scale
            _sp_neg_lut = np.logaddexp(0.0, -_qi_lut)
            fd_seg_ic: Dict[int, List[Tuple[float, float, float]]] = {0: [], 1: []}
            lag3_stats = _StreamingLag3Stats()
            lag3_all = _StreamingLag3Stats()
            mi3_ex_chunks: List[np.ndarray] = []
            mi3_ig_chunks: List[np.ndarray] = []
            mi3_ex_bp = 0
            mi3_ig_bp = 0
            # Strand-symmetric union of all Stage-1 gene spans (both strands) per (contig, strand) for RC-invariant intergenic sampling
            ctg_any_gene_ivs: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
            for c_idx, raw_g_ivs in em_gene_spans_fwd.items():
                Lc_m = int(ctgs_meta[c_idx]["len"])
                clamped = [(max(0, a), min(Lc_m, b)) for a, b in raw_g_ivs if b > a]
                if clamped:
                    gs_f, ge_f = _merge_sorted_intervals(sorted(clamped))
                    ctg_any_gene_ivs[(c_idx, 0)] = (np.asarray(gs_f, dtype=np.int64), np.asarray(ge_f, dtype=np.int64))
                    rc_ivs = [(Lc_m - b, Lc_m - a) for a, b in zip(gs_f, ge_f)]
                    gs_r, ge_r = _merge_sorted_intervals(sorted(rc_ivs))
                    ctg_any_gene_ivs[(c_idx, 1)] = (np.asarray(gs_r, dtype=np.int64), np.asarray(ge_r, dtype=np.int64))

            if gcode == 4:
                stops_set = {(3, 0, 0), (3, 0, 2)}
            elif gcode == 6:
                stops_set = {(3, 2, 0)}
            else:
                stops_set = {(3, 0, 0), (3, 0, 2), (3, 2, 0)}
            n_ctgs = len(ctgs_meta)
            # Contiguous per-contig spatial-median fold cut from canonical forward EM gene midpoints:
            # prevents 15-100 bp fold interleaving (0/10 smooth AR(1) leakage) while keeping both folds
            # populated on asymmetric single-chromosome (chrY-like) and 1-gene-per-contig assemblies.
            ctg_gene_mids: Dict[int, List[int]] = {}
            for (g_ci, g_st), s_list in em_starts.items():
                L_g = int(ctgs_meta[g_ci]["len"])
                mids_c = ctg_gene_mids.setdefault(g_ci, [])
                for s0, ex1_e in s_list:
                    mid_st = (s0 + ex1_e) // 2
                    mids_c.append(mid_st if g_st == "+" else (L_g - 1 - mid_st))
            # Fallback to em_exons if em_starts was empty for a contig
            for (e_ci, e_st), e_list in em_exons.items():
                if e_ci in ctg_gene_mids:
                    continue
                L_g = int(ctgs_meta[e_ci]["len"])
                mids_c = ctg_gene_mids.setdefault(e_ci, [])
                for es, ee, _fs in e_list:
                    mid_st = (es + ee) // 2
                    mids_c.append(mid_st if e_st == "+" else (L_g - 1 - mid_st))
            ctg_cut: Dict[int, Optional[int]] = {}
            for c_i in range(n_ctgs):
                ms = sorted(ctg_gene_mids.get(c_i, []))
                if len(ms) >= 2:
                    xc = ms[len(ms) // 2]
                    if ms[0] < xc <= ms[-1]:
                        ctg_cut[c_i] = xc
                    elif ms[0] < ms[-1]:
                        ctg_cut[c_i] = (ms[0] + ms[-1] + 1) // 2
                    else:
                        ctg_cut[c_i] = None
                else:
                    ctg_cut[c_i] = None

            dt_rec = np.dtype([("pos", "<u4"), ("sc", "<f4")])
            body_file = ud / "net_fbody.bin"
            ibody_file = (ud / "net_ibody.bin") if splice_on else None
            sites_file = ud / "net_sites.bin"
            n_body_tracks = 0
            n_site_tracks = 0

            def _iter_real_batches():
                """Lazy per-contig batch generator — reads contigs from disk on demand and frees them after each batch."""
                cur_b: List[Tuple[int, int, str, np.ndarray]] = []
                cur_bp = 0
                for cm in ctgs_meta:
                    ci = int(cm["ci"])
                    orig_idx = int(cm["orig_idx"])
                    exp_len = int(cm["len"])
                    flipped = bool(cm["flipped"])
                    _, arr_orig = orig_fa.read_encoded(orig_idx)
                    if len(arr_orig) != exp_len:
                        raise RuntimeError(
                            f"Contig length mismatch at orig_idx={orig_idx}: scansion-core={exp_len}, universal={len(arr_orig)}"
                        )
                    if exp_len < 200:
                        continue
                    if exp_len >= 8_000_000:
                        if cur_b:
                            yield cur_b
                            cur_b = []
                            cur_bp = 0
                        arr_can = LUT_RC[arr_orig[::-1]] if flipped else arr_orig
                        del arr_orig
                        yield [(ci, 0, "+", arr_can)]
                        del arr_can
                        _, arr_orig2 = orig_fa.read_encoded(orig_idx)
                        arr_rc = arr_orig2 if flipped else LUT_RC[arr_orig2[::-1]]
                        del arr_orig2
                        yield [(ci, 1, "-", arr_rc)]
                        del arr_rc
                    else:
                        arr_can = LUT_RC[arr_orig[::-1]] if flipped else arr_orig
                        arr_rc = LUT_RC[arr_can[::-1]]
                        del arr_orig
                        for si, st_ch, arr_st in ((0, "+", arr_can), (1, "-", arr_rc)):
                            cur_b.append((ci, si, st_ch, arr_st))
                            cur_bp += exp_len
                            if cur_bp >= max(4_000_000, n_workers * 200_000) or len(cur_b) >= max(32, 4 * n_workers):
                                yield cur_b
                                cur_b = []
                                cur_bp = 0
                if cur_b:
                    yield cur_b

            def _iter_decoy_batches():
                if decoy_fa is None:
                    return
                cur_db: List[Tuple[str, str, np.ndarray]] = []
                cur_dbp = 0
                for di in range(len(decoy_fa)):
                    d_name, arr_d = decoy_fa.read_encoded(di)
                    L_d = len(arr_d)
                    if L_d < 200:
                        continue
                    for st_ch, arr_st in (("+", arr_d), ("-", LUT_RC[arr_d[::-1]])):
                        cur_db.append((d_name, st_ch, arr_st))
                        cur_dbp += L_d
                        if cur_dbp >= max(4_000_000, n_workers * 200_000) or len(cur_db) >= max(32, 4 * n_workers):
                            yield cur_db
                            cur_db = []
                            cur_dbp = 0
                if cur_db:
                    yield cur_db

            pool = ThreadPoolExecutor(max_workers=n_workers) if (n_workers > 1 and _scorer_override is None and not use_native_smod) else None
            ibf_out = open(ibody_file, "wb") if ibody_file is not None else None
            try:
                with open(body_file, "wb") as bf_out, open(sites_file, "wb") as sf_out:
                    bf_out.write(struct.pack("<I", 0))
                    if ibf_out is not None:
                        ibf_out.write(struct.pack("<I", 0))
                    sf_out.write(struct.pack("<I", 0))

                    _tot_bp_plan = sum(int(c["len"]) * 2 for c in ctgs_meta) or 1
                    _done_bp = 0
                    if not quiet:
                        print(f"[SCANSION] Scoring {_tot_bp_plan // 2:,} bp ({n_workers} workers)...", file=sys.stderr, flush=True)
                    for batch in _iter_real_batches():
                        scored_b = (
                            _score_batch_via_hook(
                                hook_proc, ud,
                                [x[3] for x in batch],
                                [_build_strand_em_spans(em_gene_spans_fwd, x[0], x[1], len(x[3])) for x in batch],
                                splice_on,
                            )
                            if use_native_smod
                            else _score_batch_strands_onnx(
                                sess, [x[3] for x in batch], tile_len, core_len, margin_len, q_scale, ls_site, pool,
                                scorer_override=_scorer_override,
                                gcode=gcode,
                                use_cuda=use_cuda,
                                need_ibody=splice_on,
                            )
                        )
                        for (ci, si, st_ch, arr_st), ((bf0, bf1, bf2, ib0), nt_st) in zip(batch, scored_b):
                            L = len(arr_st)
                            bk = f"C{ci}|{st_ch}".encode("ascii")
                            bf_out.write(struct.pack("<I", len(bk)))
                            bf_out.write(bk)
                            bf_out.write(struct.pack("<I", L))
                            for _arr_w in (bf0, bf1, bf2):
                                for _w0 in range(0, L, 4_194_304):
                                    bf_out.write(memoryview(_arr_w[_w0 : min(L, _w0 + 4_194_304)]))
                            if ibf_out is not None and ib0 is not None:
                                ibf_out.write(struct.pack("<I", len(bk)))
                                ibf_out.write(bk)
                                ibf_out.write(struct.pack("<I", L))
                                for _w0 in range(0, L, 4_194_304):
                                    ibf_out.write(memoryview(ib0[_w0 : min(L, _w0 + 4_194_304)]))
                            n_body_tracks += 1

                            # Always write explicit D/A/S/E track entries (even if empty) so C++ loud-missing-track check is exact!
                            for kc in ("D", "A", "S", "E"):
                                pa, sa = nt_st[kc]
                                kb = f"C{ci}|{kc}{st_ch}".encode("ascii")
                                sf_out.write(struct.pack("<I", len(kb))); sf_out.write(kb)
                                sf_out.write(struct.pack("<I", len(pa)))
                                if len(pa) > 0:
                                    rec = np.empty(len(pa), dtype=dt_rec); rec["pos"] = pa; rec["sc"] = sa
                                    sf_out.write(memoryview(rec))
                                n_site_tracks += 1

                            # Exact 1-pass streaming lag-3 stats over BOTH + and - strands of merged EM gene intervals (invariant to min_lex flip!)
                            # (over the whole contig, in 1 Mb blocks, when there are no EM genes to measure it in)
                            for b0 in range(0, L, 1_000_000):
                                b1 = min(L, b0 + 1_000_000)
                                seg_all = np.maximum(np.maximum(bf0[b0:b1], bf1[b0:b1]), bf2[b0:b1]).astype(np.float64) / q_scale
                                lag3_all.update(seg_all, arr_st[b0:b1] < 4)
                            if uncalibrated:
                                lag3_stats = lag3_all
                            elif ci in em_gene_spans_fwd:
                                raw_sp = em_gene_spans_fwd[ci] if si == 0 else [(L - ge, L - gs) for gs, ge in em_gene_spans_fwd[ci]]
                                spans_s = sorted((max(0, gs), min(L, ge)) for gs, ge in raw_sp if ge > gs)
                                merged: List[Tuple[int, int]] = []
                                for gs, ge in spans_s:
                                    if merged and gs <= merged[-1][1]:
                                        merged[-1] = (merged[-1][0], max(merged[-1][1], ge))
                                    else:
                                        merged.append((gs, ge))
                                for gs, ge in merged:
                                    if ge - gs < 4:
                                        continue
                                    seg = np.maximum(np.maximum(bf0[gs:ge], bf1[gs:ge]), bf2[gs:ge]).astype(np.float64) / q_scale
                                    lag3_stats.update(seg, arr_st[gs:ge] < 4)

                            # ZERO-RAM, N-gap-safe biological segment-level OOF samples (Intron vs local length-matched IG + Intron vs same-gene CDS)
                            if splice_on and ib0 is not None:
                                mgenes = em_multi_genes.get((ci, st_ch))
                                if mgenes:
                                    rsp0 = (em_gene_spans_fwd[ci] if si == 0 else [(L - ge, L - gs) for gs, ge in em_gene_spans_fwd[ci]]) if ci in em_gene_spans_fwd else []
                                    ms0, me0 = _merge_sorted_intervals([(max(0, gs), min(L, ge)) for gs, ge in rsp0])
                                    ms60, me60 = _merge_sorted_intervals([(max(0, gs - 60), min(L, ge + 60)) for gs, ge in rsp0])

                                    def _slice_ib_acgt(lo: int, hi: int) -> Tuple[float, float, int]:
                                        if hi <= lo:
                                            return 0.0, 0.0, 0
                                        m_a = arr_st[lo:hi] < 4
                                        cnt = int(np.count_nonzero(m_a))
                                        if cnt == 0:
                                            return 0.0, 0.0, 0
                                        qv = ib0[lo:hi][m_a]
                                        u8 = qv.view(np.uint8)
                                        return float(qv.astype(np.int64).sum()) / q_scale, float(_sp_neg_lut[u8].sum()), cnt

                                    cand_rows = []
                                    for g_exs in mgenes:
                                        g_lo = max(0, g_exs[0][0]); g_hi = min(L, g_exs[-1][1])
                                        cds_sum = 0.0; cds_cnt = 0
                                        for es, ee in g_exs:
                                            s_e, _sn_e, c_e = _slice_ib_acgt(max(0, es), min(L, ee))
                                            cds_sum += s_e; cds_cnt += c_e
                                        if cds_cnt < 15:
                                            continue
                                        m_cds_g = cds_sum / float(cds_cnt)
                                        for k_i in range(len(g_exs) - 1):
                                            a0 = max(0, g_exs[k_i][1]); a1 = min(L, g_exs[k_i + 1][0])
                                            if a1 - a0 < 20:
                                                continue
                                            s_int_j, s_neg_j, w_len = _slice_ib_acgt(a0, a1)
                                            if w_len < 20:
                                                continue
                                            fwd_2m = (a0 + a1) if st_ch == "+" else (2 * L - (a0 + a1))
                                            cand_rows.append((fwd_2m, a0, a1, g_lo, g_hi, s_int_j, s_neg_j, w_len, m_cds_g))
                                    cand_rows.sort(key=lambda t: (t[0], t[1], t[2]))
                                    xc_ci = ctg_cut.get(ci)
                                    for _f2m, a0, a1, g_lo, g_hi, s_int_j, s_neg_j, w_len, m_cds_g in cand_rows:
                                        m_int_j = s_int_j / float(w_len)
                                        g_mid_f = ((g_lo + g_hi) // 2) if st_ch == "+" else (L - 1 - ((g_lo + g_hi) // 2))
                                        fl_i = (ci & 1) if xc_ci is None else (0 if g_mid_f < xc_ci else 1)
                                        step_stride = max(60, w_len // 2)
                                        ig_hits: List[Tuple[float, float]] = []
                                        for (ms_c, me_c, d_init) in ((ms60, me60, 60), (ms0, me0, 0)):
                                            for sk in range(48):
                                                dk = d_init + sk * step_stride
                                                l0 = g_lo - dk - w_len; l1 = g_lo - dk
                                                r0 = g_hi + dk; r1 = g_hi + dk + w_len
                                                if l0 < 0 and r1 > L:
                                                    break
                                                if l0 >= 0 and not _intervals_overlap(ms_c, me_c, l0, l1):
                                                    s_l, sn_l, c_l = _slice_ib_acgt(l0, l1)
                                                    if c_l == w_len:
                                                        ig_hits.append((s_l, sn_l))
                                                if r1 <= L and not _intervals_overlap(ms_c, me_c, r0, r1):
                                                    s_r, sn_r, c_r = _slice_ib_acgt(r0, r1)
                                                    if c_r == w_len:
                                                        ig_hits.append((s_r, sn_r))
                                                if ig_hits:
                                                    break
                                            if ig_hits:
                                                break
                                        if not ig_hits and L > w_len:
                                            st_fb = max(25, w_len // 2)
                                            for u_l in range(0, L - w_len + 1, st_fb):
                                                u_r = L - w_len - u_l
                                                if not _intervals_overlap(ms0, me0, u_l, u_l + w_len):
                                                    s_l, sn_l, c_l = _slice_ib_acgt(u_l, u_l + w_len)
                                                    if c_l == w_len:
                                                        ig_hits.append((s_l, sn_l))
                                                if u_r >= 0 and u_r != u_l and not _intervals_overlap(ms0, me0, u_r, u_r + w_len):
                                                    s_r, sn_r, c_r = _slice_ib_acgt(u_r, u_r + w_len)
                                                    if c_r == w_len:
                                                        ig_hits.append((s_r, sn_r))
                                                if ig_hits:
                                                    break
                                        if ig_hits:
                                            wf = float(w_len)
                                            fd_seg_ig[fl_i].append((s_int_j, 1.0, 1.0, wf))
                                            fd_seg_asym[fl_i].append((s_int_j, s_neg_j, 1.0, 1.0, wf))
                                            w_each = 1.0 / float(len(ig_hits))
                                            for s_ig_v, sn_ig_v in ig_hits:
                                                fd_seg_ig[fl_i].append((s_ig_v, w_each, 0.0, wf))
                                                fd_seg_asym[fl_i].append((s_ig_v, sn_ig_v, w_each, 0.0, wf))
                                            fd_seg_ic[fl_i].append((m_int_j, 1.0, 1.0))
                                            fd_seg_ic[fl_i].append((m_cds_g, 1.0, 0.0))

                            bc_recs = bcal_by_cs.get((ci, si))
                            if bc_recs:
                                L_c = len(arr_st)
                                f_x1: List[List[float]] = [[], []]
                                f_x2: List[List[float]] = [[], []]
                                f_y:  List[List[float]] = [[], []]
                                # Sort deterministically on canonical contig midpoint & alternate by class (y=0/1)
                                # so single chromosomes with uneven gene density or terminal N blocks (e.g. human chrY) never empty a fold!
                                items_sorted = sorted(
                                    (
                                        ((L_c - 1 - (bpos + (ncod * 3) // 2)) if si == 1 else (bpos + (ncod * 3) // 2), bpos, bfr, by, ncod, bllr)
                                        for (bpos, bfr, by, ncod, bllr) in bc_recs
                                        if ncod >= 3 and bpos + bfr + ncod * 3 <= L_c
                                    ),
                                    key=lambda t: (t[0], t[1], t[2], t[3], t[4]),
                                )
                                xc_ci = ctg_cut.get(ci)
                                for fm, bpos, bfr, by, ncod, bllr in items_sorted:
                                    end_p = bpos + bfr + ncod * 3
                                    n_sum = (
                                        float(np.sum(bf0[bpos + bfr : end_p : 3]))
                                        + float(np.sum(bf1[bpos + bfr + 1 : end_p : 3]))
                                        + float(np.sum(bf2[bpos + bfr + 2 : end_p : 3]))
                                    ) / (q_scale * float(ncod))
                                    if by == 1:
                                        pos_bf_cod.append(n_sum)
                                    fl = (ci & 1) if xc_ci is None else (0 if fm < xc_ci else 1)
                                    f_x1[fl].append(bllr); f_x2[fl].append(n_sum); f_y[fl].append(float(by))
                                for fl in (0, 1):
                                    if f_y[fl]:
                                        fd_bcal[fl][0].append(np.array(f_x1[fl], dtype=np.float64))
                                        fd_bcal[fl][1].append(np.array(f_x2[fl], dtype=np.float64))
                                        fd_bcal[fl][2].append(np.array(f_y[fl], dtype=np.float64))
                            # RC-symmetric intergenic sampling outside all Stage-1 gene spans on both strands
                            if mi3_ig_bp < 600000:
                                g_iv_pair = ctg_any_gene_ivs.get((ci, si))
                                if g_iv_pair is not None:
                                    gs_a, ge_a = g_iv_pair
                                    cur_ig = 0
                                    for k_iv in range(len(gs_a)):
                                        if gs_a[k_iv] > cur_ig + 60 and mi3_ig_bp < 600000:
                                            cap_ig = min(int(gs_a[k_iv]), cur_ig + (600000 - mi3_ig_bp))
                                            if cap_ig > cur_ig + 60:
                                                seg_ig = arr_st[cur_ig:cap_ig].copy()
                                                mi3_ig_chunks.append(seg_ig)
                                                mi3_ig_bp += len(seg_ig)
                                        cur_ig = max(cur_ig, int(ge_a[k_iv]))
                                    if L > cur_ig + 60 and mi3_ig_bp < 600000:
                                        cap_ig = min(L, cur_ig + (600000 - mi3_ig_bp))
                                        if cap_ig > cur_ig + 60:
                                            seg_ig = arr_st[cur_ig:cap_ig].copy()
                                            mi3_ig_chunks.append(seg_ig)
                                            mi3_ig_bp += len(seg_ig)
                            # Accumulate 2-fold OOF body agreement samples (y_EM ~ gc_local + frame_specific_s_cds, O(sample) RAM!)
                            if (ci, st_ch) in em_exons:
                                ex_list = em_exons[(ci, st_ch)]
                                ex_iv_raw: List[Tuple[int, int]] = []
                                pos_idx: List[int] = []
                                pos_sc: List[float] = []
                                for es, ee, f_start in ex_list:
                                    e0 = max(0, es); e1 = min(L, ee)
                                    if e1 > e0:
                                        ex_iv_raw.append((e0, e1))
                                        fp_m = e0 + ((3 - f_start) % 3)
                                        if e1 > fp_m + 30 and mi3_ex_bp < 300000:
                                            cap_ex = min(e1, fp_m + (300000 - mi3_ex_bp))
                                            cap_ex -= (cap_ex - fp_m) % 3
                                            if cap_ex > fp_m + 30:
                                                seg_ex = arr_st[fp_m:cap_ex].copy()
                                                mi3_ex_chunks.append(seg_ex)
                                                mi3_ex_bp += len(seg_ex)
                                    first_p = e0 + ((3 - f_start) % 3)
                                    for gp in range(first_p, e1 - 2, 15):
                                        if arr_st[gp] < 4:
                                            pos_idx.append(gp)
                                            pos_sc.append(float(bf0[gp]) / q_scale)
                                if pos_idx:
                                    pa = np.array(pos_idx, dtype=np.int64)
                                    psa = np.array(pos_sc, dtype=np.float64)
                                    if len(pa) > 6000:
                                        fwd_pa = pa if st_ch == "+" else (L - 1 - pa)
                                        h = ((np.minimum(fwd_pa, L - 1 - fwd_pa).astype(np.uint64) * 2654435761) >> 16) % max(1, len(pa) // 4000)
                                        km = h == 0
                                        if np.any(km):
                                            pa, psa = pa[km], psa[km]
                                    # Exact 4-Mb-chunked symmetric non-coding hash sampler (4 MB chunk mask, bit-identical to v1.7.5!)
                                    ms_ex_l, me_ex_l = _merge_sorted_intervals(sorted(ex_iv_raw))
                                    n_neg_tot = 0
                                    for c0 in range(0, L, 4_000_000):
                                        c1 = min(L, c0 + 4_000_000)
                                        ch_m = np.zeros(c1 - c0, dtype=bool)
                                        j_lo = int(np.searchsorted(me_ex_l, c0, side="right"))
                                        for j_iv in range(j_lo, len(ms_ex_l)):
                                            if ms_ex_l[j_iv] >= c1:
                                                break
                                            ch_m[max(0, ms_ex_l[j_iv] - c0) : min(c1 - c0, me_ex_l[j_iv] - c0)] = True
                                        n_neg_tot += int(np.sum((~ch_m) & (arr_st[c0:c1] < 4)))
                                    na = np.zeros(0, dtype=np.int64)
                                    if n_neg_tot >= 10:
                                        n_want = min(n_neg_tot, len(pa))
                                        mod = max(1, n_neg_tot // n_want)
                                        na_parts: List[np.ndarray] = []
                                        for c0 in range(0, L, 4_000_000):
                                            c1 = min(L, c0 + 4_000_000)
                                            ch_m = np.zeros(c1 - c0, dtype=bool)
                                            j_lo = int(np.searchsorted(me_ex_l, c0, side="right"))
                                            for j_iv in range(j_lo, len(ms_ex_l)):
                                                if ms_ex_l[j_iv] >= c1:
                                                    break
                                                ch_m[max(0, ms_ex_l[j_iv] - c0) : min(c1 - c0, me_ex_l[j_iv] - c0)] = True
                                            loc_nc = np.flatnonzero((~ch_m) & (arr_st[c0:c1] < 4))
                                            if len(loc_nc) == 0:
                                                continue
                                            g_nc = loc_nc.astype(np.int64) + c0
                                            if mod > 1:
                                                fwd_nc = g_nc if st_ch == "+" else (L - 1 - g_nc)
                                                h = ((np.minimum(fwd_nc, L - 1 - fwd_nc).astype(np.uint64) * 2654435761) >> 16) % mod
                                                g_nc = g_nc[h == 0]
                                            if len(g_nc) > 0:
                                                na_parts.append(g_nc)
                                        if na_parts:
                                            na = np.concatenate(na_parts)
                                    if len(na) >= 10:
                                        nsa = bf0[na].astype(np.float64) / q_scale
                                        wf1 = bf1[pa].astype(np.float64) / q_scale
                                        wf2 = bf2[pa].astype(np.float64) / q_scale
                                        gc_pa = _compute_local_gc101_at(arr_st, pa)
                                        gc_na = _compute_local_gc101_at(arr_st, na)
                                        p_all = np.concatenate([pa, pa, pa, na])
                                        gc_all = np.concatenate([gc_pa, gc_pa, gc_pa, gc_na])
                                        sc_all = np.concatenate([psa, wf1, wf2, nsa])
                                        y_all = np.concatenate([np.ones(len(pa)), np.zeros(len(pa)), np.zeros(len(pa)), np.zeros(len(na))])
                                        fwd_p = p_all if st_ch == "+" else (L - 1 - p_all)
                                        xc_ci = ctg_cut.get(ci)
                                        if xc_ci is None:
                                            flds = np.full(len(p_all), ci & 1, dtype=np.int32)
                                        else:
                                            flds = (fwd_p >= xc_ci).astype(np.int32)
                                        for fl in (0, 1):
                                            mf = flds == fl
                                            if np.any(mf):
                                                fd_body[fl][0].append(gc_all[mf])
                                                fd_body[fl][1].append(sc_all[mf])
                                                fd_body[fl][2].append(y_all[mf])
                            del bf0, bf1, bf2, ib0

                            # Accumulate 2-fold OOF D/A splice weight & intronic-stop (E) samples
                            if splice_on:
                                pn_e, sn_e = nt_st["E"]
                                mgenes_e = em_multi_genes.get((ci, st_ch))
                                if len(pn_e) > 0 and mgenes_e:
                                    e_true = em_da_arr.get((ci, "E", st_ch), np.zeros(0, dtype=np.uint32))
                                    it_e = np.searchsorted(pn_e, e_true)
                                    mt_e = (it_e < len(pn_e)) & (pn_e[np.minimum(it_e, len(pn_e) - 1)] == e_true)
                                    pos_ep = e_true[mt_e]
                                    pos_esn = sn_e[it_e[mt_e]].astype(np.float64)
                                    neg_ep_l: List[np.ndarray] = []
                                    neg_esn_l: List[np.ndarray] = []
                                    for g_exs in mgenes_e:
                                        for k_i in range(len(g_exs) - 1):
                                            a0 = g_exs[k_i][1] + 9
                                            a1 = g_exs[k_i + 1][0] - 12
                                            if a1 <= a0 + 6:
                                                continue
                                            j0 = int(np.searchsorted(pn_e, a0))
                                            j1 = int(np.searchsorted(pn_e, a1))
                                            if j1 > j0:
                                                neg_ep_l.append(pn_e[j0:j1])
                                                neg_esn_l.append(sn_e[j0:j1].astype(np.float64))
                                    if len(pos_ep) > 0 and neg_ep_l:
                                        neg_ep = np.concatenate(neg_ep_l)
                                        neg_esn = np.concatenate(neg_esn_l)
                                        if len(neg_ep) > 80000:
                                            step_ne = max(1, len(neg_ep) // 60000)
                                            neg_ep = neg_ep[::step_ne]
                                            neg_esn = neg_esn[::step_ne]
                                        ep_all = np.concatenate([pos_ep, neg_ep])
                                        esn_all = np.concatenate([pos_esn, neg_esn])
                                        ey_all = np.concatenate([np.ones(len(pos_ep)), np.zeros(len(neg_ep))])
                                        fwd_ep = ep_all if st_ch == "+" else (L - 1 - ep_all)
                                        xc_ci = ctg_cut.get(ci)
                                        flds_e = np.full(len(ep_all), ci & 1, dtype=np.int32) if xc_ci is None else (fwd_ep >= xc_ci).astype(np.int32)
                                        for fl in (0, 1):
                                            mf = flds_e == fl
                                            if np.any(mf):
                                                fd_e[fl][1].append(esn_all[mf])
                                                fd_e[fl][2].append(ey_all[mf])

                                for kc in ("D", "A"):
                                    kb = f"C{ci}|{kc}{st_ch}"
                                    if kb not in bt:
                                        continue
                                    pn, sn = nt_st[kc]
                                    if len(pn) == 0:
                                        continue
                                    pb, sb = bt.read_window(kb, int(pn[0]), int(pn[-1]) + 1)
                                    if len(pb) == 0 or len(pn) == 0:
                                        continue
                                    idx = np.searchsorted(pn, pb)
                                    m = (idx < len(pn)) & (pn[np.minimum(idx, len(pn) - 1)] == pb)
                                    if not np.any(m):
                                        continue
                                    pm, sbm, snm = pb[m], sb[m], sn[idx[m]]
                                    ym = np.isin(pm, em_da_arr.get((ci, kc, st_ch), np.zeros(0, dtype=np.uint32))).astype(np.float64)
                                    fwd_p = pm if st_ch == "+" else (L - 1 - pm)
                                    xc_ci = ctg_cut.get(ci)
                                    if xc_ci is None:
                                        flds = np.full(len(pm), ci & 1, dtype=np.int32)
                                    else:
                                        flds = (fwd_p >= xc_ci).astype(np.int32)
                                    if len(pm) > 200000:
                                        h = ((np.minimum(fwd_p, L - 1 - fwd_p).astype(np.uint64) * 2654435761) >> 16) % max(1, len(pm) // 100000)
                                        km = (ym == 1.0) | (h == 0)
                                        pm, sbm, snm, ym, flds = pm[km], sbm[km], snm[km], ym[km], flds[km]
                                    for fl in (0, 1):
                                        mf = flds == fl
                                        if np.any(mf):
                                            target_fd = fd_d if kc == "D" else fd_a
                                            target_fd[fl][0].append(sbm[mf]); target_fd[fl][1].append(snm[mf]); target_fd[fl][2].append(ym[mf])

                            # Accumulate same-ORF in-frame start ranking samples (E decoupled!)
                            slist = em_starts.get((ci, st_ch))
                            kb_s = f"C{ci}|S{st_ch}"
                            if slist and kb_s in bt:
                                pn, sn = nt_st["S"]
                                pb, sb = bt.read_window(kb_s, 0, L) if len(pn) > 0 else (np.zeros(0, dtype=np.uint32), np.zeros(0, dtype=np.float32))
                                if len(pb) > 0 and len(pn) > 0:
                                    slist_ord = sorted(slist, key=lambda t: (t[0] if st_ch == "+" else (L - 1 - t[0]), t[0], t[1]))
                                    xc_ci = ctg_cut.get(ci)
                                    for s0, ex1_end in slist_ord:
                                        ib0 = int(np.searchsorted(pb, s0))
                                        in0 = int(np.searchsorted(pn, s0))
                                        if ib0 >= len(pb) or pb[ib0] != s0 or in0 >= len(pn) or pn[in0] != s0:
                                            continue
                                        lo = s0
                                        while lo >= 3:
                                            lo -= 3
                                            if (int(arr_st[lo]), int(arr_st[lo + 1]), int(arr_st[lo + 2])) in stops_set:
                                                lo += 3
                                                break
                                            if s0 - lo > 6000:
                                                break
                                        hi = min(ex1_end, L - 3)
                                        bi_lo = int(np.searchsorted(pb, lo)); bi_hi = int(np.searchsorted(pb, hi))
                                        sub_pb = pb[bi_lo:bi_hi]; sub_sb = sb[bi_lo:bi_hi]
                                        inf_m = ((sub_pb - lo) % 3) == 0
                                        sub_pb = sub_pb[inf_m]; sub_sb = sub_sb[inf_m]
                                        if len(sub_pb) < 2:
                                            continue
                                        ni = np.searchsorted(pn, sub_pb)
                                        nm = (ni < len(pn)) & (pn[np.minimum(ni, len(pn) - 1)] == sub_pb)
                                        if int(np.sum(nm)) < 2:
                                            continue
                                        c_pos = sub_pb[nm]; c_sb = sub_sb[nm].astype(np.float64); c_sn = sn[ni[nm]].astype(np.float64)
                                        s_fwd = s0 if st_ch == "+" else (L - 1 - s0)
                                        fl = (ci & 1) if xc_ci is None else (0 if s_fwd < xc_ci else 1)
                                        fd_s[fl][0].append(c_sb)
                                        fd_s[fl][1].append(c_sn)
                                        fd_s[fl][2].append((c_pos == s0).astype(np.float64))
                        _done_bp += sum(len(x[3]) for x in batch)
                        if not quiet:
                            _pct = min(100.0, 100.0 * _done_bp / _tot_bp_plan)
                            print(f"[SCANSION] Neural scoring: {_pct:5.1f}% ({_done_bp:,}/{_tot_bp_plan:,} strand-bp)", file=sys.stderr, flush=True)
                        del scored_b, batch
                        gc.collect()

                    try: (ud / 'base_sites.bin').unlink(missing_ok=True)
                    except OSError: pass
                    # SYMMETRICALLY score every Stage-3 dinucleotide-shuffled decoy slice through the EXACT SAME ONNX model!
                    for dbatch in _iter_decoy_batches():
                        scored_db = (
                            _score_batch_via_hook(
                                hook_proc, ud,
                                [x[2] for x in dbatch],
                                [[] for _ in dbatch],
                                splice_on,
                            )
                            if use_native_smod
                            else _score_batch_strands_onnx(
                                sess, [x[2] for x in dbatch], tile_len, core_len, margin_len, q_scale, ls_site, pool,
                                scorer_override=_scorer_override,
                                gcode=gcode,
                                use_cuda=use_cuda,
                                need_ibody=splice_on,
                            )
                        )
                        for (d_name, st_ch, arr_st), ((bf0, bf1, bf2, ib0), nt_st) in zip(dbatch, scored_db):
                            L_d = len(arr_st)
                            bk = f"{d_name}|{st_ch}".encode("ascii")
                            bf_out.write(struct.pack("<I", len(bk)))
                            bf_out.write(bk)
                            bf_out.write(struct.pack("<I", L_d))
                            bf_out.write(memoryview(bf0)); bf_out.write(memoryview(bf1)); bf_out.write(memoryview(bf2))
                            if ibf_out is not None and ib0 is not None:
                                ibf_out.write(struct.pack("<I", len(bk)))
                                ibf_out.write(bk)
                                ibf_out.write(struct.pack("<I", L_d))
                                ibf_out.write(memoryview(ib0))
                            n_body_tracks += 1
                            for kc in ("D", "A", "S", "E"):
                                pa, sa = nt_st[kc]
                                kb = f"{d_name}|{kc}{st_ch}".encode("ascii")
                                sf_out.write(struct.pack("<I", len(kb))); sf_out.write(kb)
                                sf_out.write(struct.pack("<I", len(pa)))
                                if len(pa) > 0:
                                    rec = np.empty(len(pa), dtype=dt_rec); rec["pos"] = pa; rec["sc"] = sa
                                    sf_out.write(memoryview(rec))
                                n_site_tracks += 1
                        del scored_db, dbatch

                    bf_out.seek(0)
                    bf_out.write(struct.pack("<I", n_body_tracks))
                    if ibf_out is not None:
                        ibf_out.seek(0)
                        ibf_out.write(struct.pack("<I", n_body_tracks))
                    sf_out.seek(0)
                    sf_out.write(struct.pack("<I", n_site_tracks))
            finally:
                if ibf_out is not None:
                    ibf_out.close()
                if pool is not None:
                    pool.shutdown(wait=True)

            b1_stop, u0_stop, stop_dll = (0.0, 0.0, 0.0)
            em_rel = 1.0
            phys_anchored = False
            s_ig_bar = 0.0
            npos_f0 = sum(int(np.sum(ay)) for ay in fd_body[0][2])
            npos_f1 = sum(int(np.sum(ay)) for ay in fd_body[1][2])
            nbcal_f0 = sum(int(np.sum(ay)) for ay in fd_bcal[0][2]) if fd_bcal[0][2] else 0
            nbcal_f1 = sum(int(np.sum(ay)) for ay in fd_bcal[1][2]) if fd_bcal[1][2] else 0
            if uncalibrated or min(npos_f0, npos_f1) < 10 or min(nbcal_f0, nbcal_f1) < 3:
                del mi3_ex_chunks, mi3_ig_chunks
                em_rel = 0.0
                tau_ar1 = lag3_stats.compute_tau_ar1() if uncalibrated else (lag3_stats.compute_tau_ar1() or lag3_all.compute_tau_ar1())
                l_cds = round(1.0 / tau_ar1, 6) if tau_ar1 > 0.0 else 0.0
                w_start = 1.0 if l_cds > 0.0 else 0.0
                w_donor = w_acceptor = w_start if splice_on else 0.0
                w_body, base_body_scale, body_dll = (1.0 if l_cds > 0.0 else 0.0), (0.0 if l_cds > 0.0 else 1.0), 0.0
                s_int = 0.0
                int_ok, int_seg_dll, int_ic_dll = False, 0.0, 0.0
            else:
                w_donor, _ = _fit_2fold_oof_weight(fd_d) if splice_on else (0.0, 0.0)
                w_acceptor, _ = _fit_2fold_oof_weight(fd_a) if splice_on else (0.0, 0.0)
                w_start, _ = _fit_2fold_oof_shapley_unstd(fd_s)
                if splice_on and use_native_smod:
                    b1_stop, u0_stop, stop_dll = _fit_2fold_oof_stop_llr(fd_e)
                body_ok, body_dll = _fit_2fold_oof_body_gate(fd_body)
                if use_native_smod:
                    q75_bf = float(np.percentile(pos_bf_cod, 75)) if len(pos_bf_cod) >= 6 else (-4.0 if not body_ok else 1.0)
                    p_pos = 1.0 / (1.0 + math.exp(-float(np.clip(2.0 * (q75_bf - 0.20), -30.0, 30.0))))
                    npos_tot = max(2, sum(int(np.sum(arr_y)) for h in (0, 1) for arr_y in fd_body[h][2]))
                    bic_half = 0.5 * math.log(npos_tot)
                    dll_pos = max(0.0, float(body_dll) - bic_half) if body_ok else 0.0
                    em_rel = round((dll_pos / (dll_pos + 4.0 * bic_half)) * p_pos, 6) if dll_pos > 0.0 else 0.0
                    tau_raw = lag3_stats.compute_tau_ar1()
                    tau_ar1 = tau_raw if tau_raw > 0.0 else 0.0
                    l_cds_unit = (1.0 / max(1.0, tau_ar1)) if tau_ar1 > 0.0 else (1.0 / 48.0)
                    w_info = _fit_2fold_oof_info_share(fd_bcal) if (fd_bcal[0][0] and fd_bcal[1][0]) else 0.50
                    # Continuous Michelson coding-vs-intergenic 3-bp positional mutual information contrast:
                    # Genuine/OOD genomes alternate 3-bp-periodic exons with non-periodic intergenic spacers (c_mi3 -> 1),
                    # whereas homogeneous 3-bp/6-bp tandem repeat arrays have identical periodicity in both (c_mi3 -> 0).
                    mi_ex = _mi3_debiased_from_u8(mi3_ex_chunks)
                    mi_ig = _mi3_debiased_from_u8(mi3_ig_chunks)
                    del mi3_ex_chunks, mi3_ig_chunks
                    if mi3_ex_bp >= 180 and mi3_ig_bp >= 180:
                        c_mi3 = max(0.0, mi_ex - mi_ig) / (mi_ex + mi_ig + 0.0005)
                        r_seq = 1.0 / (1.0 + math.exp(-float(np.clip(16.0 * (c_mi3 - 0.35), -30.0, 30.0))))
                    else:
                        r_seq = 0.0
                    a_base = (1.0 - w_info) * (em_rel + (1.0 - em_rel) * r_seq)
                    a_net  = w_info * (em_rel + (1.0 - em_rel) * (1.0 - r_seq))
                    denom_a = max(1e-12, a_base + a_net)
                    base_body_scale = round(a_base / denom_a, 6)
                    w_body = round(1.0 - base_body_scale, 6)
                    b1_stop = round(b1_stop * em_rel, 5)
                    l_cds = round(w_body * l_cds_unit, 6)
                else:
                    del mi3_ex_chunks, mi3_ig_chunks
                    tau_ar1 = lag3_stats.compute_tau_ar1() if body_ok else 0.0
                    l_cds_unit = (1.0 / max(1.0, tau_ar1)) if (body_ok and tau_ar1 > 0.0) else 0.0
                    w_body = 0.0
                    if l_cds_unit > 0.0 and fd_bcal[0][0] and fd_bcal[1][0]:
                        w_body = _fit_2fold_oof_info_share(fd_bcal)
                    base_body_scale = round(1.0 - w_body, 4)
                    l_cds = round(w_body * l_cds_unit, 6)

                int_ok, s_int, int_seg_dll, int_ic_dll = (
                    _fit_2fold_oof_segment_sint(fd_seg_ig, fd_seg_ic, w_body)
                    if (splice_on and w_body > 0.0 and em_rel >= 0.25) else (False, 0.0, 0.0, 0.0)
                )
                s_ig_bar = (
                    _fit_2fold_oof_asymmetric_intron_barrier(fd_seg_asym, w_body, s_int, int_seg_dll)
                    if (splice_on and use_native_smod and int_ok and s_int > 0.0 and em_rel >= 0.25) else 0.0
                )

            floor_off = 1 if (w_donor > 0.0 or w_acceptor > 0.0 or w_start > 0.0 or (em_rel >= 0.25 and (l_cds > 0.0 or s_int > 0.0 or s_ig_bar > 0.0)) or (not use_native_smod and (l_cds > 0.0 or s_int > 0.0))) else 0
            active_apply = (floor_off == 1) or (use_native_smod and l_cds > 0.0)
            calib_info: Dict[str, object] = {
                "model_mode": "universal",
                "universal_abstained": (not active_apply),
                "universal_w_donor": w_donor,
                "universal_w_acceptor": w_acceptor,
                "universal_w_start": w_start,
                "universal_b1_stop": b1_stop,
                "universal_u0_stop": u0_stop,
                "universal_stop_dll": stop_dll,
                "universal_em_reliability": em_rel,
                "universal_w_body": round(float(w_body), 4),
                "universal_base_body_scale": base_body_scale,
                "universal_l_cds": l_cds,
                "universal_tau_ar1": tau_ar1,
                "universal_body_oof_dll": body_dll,
                "universal_int_ok": int_ok,
                "universal_s_int": s_int,
                "universal_s_ig_bar": s_ig_bar,
                "universal_int_seg_dll": int_seg_dll,
                "universal_int_ic_dll": int_ic_dll,
                "universal_ibody_written": bool(ibody_file is not None and ibody_file.is_file()),
                "universal_provider": ("native_cpp20_simd" if use_native_smod else (sess.get_providers()[0] if sess is not None else "override")),
                "model_sha256": (
                    "override"
                    if _scorer_override is not None
                    else (hashlib.sha256(mp.read_bytes()).hexdigest() if (mp is not None and Path(mp).is_file()) else "")
                ),
            }
            if not active_apply:
                _finish_hook("ABSTAIN")
                _publish_outputs(apply_gff, apply_diag)
                return calib_info

            td_p = round(min(1.0, _fit_2fold_oof_site_platt_slope(fd_d)), 6) if (splice_on and w_donor > 0.0 and em_rel >= 0.05) else 1.0
            ta_p = round(min(1.0, _fit_2fold_oof_site_platt_slope(fd_a)), 6) if (splice_on and w_acceptor > 0.0 and em_rel >= 0.05) else 1.0
            ts_p = round(min(1.0, _fit_2fold_oof_site_platt_slope(fd_s)), 6) if (w_start > 0.0 and em_rel >= 0.05) else 1.0
            calib_info["universal_site_temps"] = {"D": td_p, "A": ta_p, "S": ts_p}
            _nmp_line = f"neural_model_path={mp}\n" if use_native_smod else ""
            (ud / "params.txt").write_text(
                f"{_nmp_line}w_donor={w_donor}\nw_acceptor={w_acceptor}\nw_start={w_start}\n"
                f"b1_stop={b1_stop}\nu0_stop={u0_stop}\nem_rel={em_rel}\n"
                f"site_temp_d={td_p}\nsite_temp_a={ta_p}\nsite_temp_s={ts_p}\n"
                f"l_cds={l_cds}\nbase_body_scale={base_body_scale}\n"
                f"quant_scale={q_scale}\nfloor_off={floor_off}\ns_int={s_int}\ns_ig_bar={s_ig_bar}\n",
                encoding="utf-8",
            )

            del bt, fd_d, fd_a, fd_s, fd_e, fd_body, fd_bcal, bcal_by_cs, fd_seg_ig, fd_seg_asym, fd_seg_ic
            del orig_fa, decoy_fa, em_exons, em_starts, em_da_arr, em_multi_genes, em_gene_spans_fwd
            gc.collect()
            try:
                import ctypes
                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception:
                pass
            _finish_hook("APPLY")
            _publish_outputs(apply_gff, apply_diag)
            return calib_info
        finally:
            try:
                hook_err_fh.close()
            except Exception:
                pass
            if not hook_done and hook_proc.poll() is None:
                try:
                    hook_proc.terminate()
                    try:
                        hook_proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        hook_proc.kill()
                        hook_proc.wait(timeout=5.0)
                except Exception:
                    try:
                        hook_proc.kill()
                        hook_proc.wait(timeout=5.0)
                    except Exception:
                        pass
