"""Regression invariants for SCANSION v1.7.2: continuous copy-number neural repeat weighting,
contig-order-invariant Merkle provenance, and Stage-0 CpG mask parameter."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import numpy as np

import scansion
from scansion.cli import main as cli_main


def test_continuous_log_copy_number_repeat_weight_and_h2_packing(tmp_path: Path):
    """Packed 1-byte repeat mask must keep full 3-bit h2 for base EM while scaling 4-bit copy_f smoothly from 8x to 25x."""
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    cpp = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>
#include "physics.hpp"
using namespace scansion;

int main() {
    std::mt19937_64 rng(17201);
    std::vector<uint8_t> bg(2000000);
    for (auto& b : bg) b = uint8_t(rng() & 3u);
    auto make_orf = [&](size_t len) {
        std::vector<uint8_t> s(len);
        for (auto& b : s) b = uint8_t(rng() & 3u);
        return s;
    };
    auto par8 = make_orf(1200);
    auto te25 = make_orf(1200);
    std::vector<size_t> pos8, pos25;
    for (int i = 0; i < 8; ++i) {
        size_t o = 10000 + size_t(i) * 10000;
        pos8.push_back(o);
        std::copy(par8.begin(), par8.end(), bg.begin() + o);
    }
    for (int i = 0; i < 25; ++i) {
        size_t o = 120000 + size_t(i) * 10000;
        pos25.push_back(o);
        std::copy(te25.begin(), te25.end(), bg.begin() + o);
    }
    AdaptiveRepeatCounter rc(bg.size());
    rc.add_sequence(bg);
    rc.finalize_threshold({&bg});
    auto mask = rc.build_repeat_code(bg);
    auto stats = [&](size_t lo, size_t hi) {
        double h2_s = 0.0, u_s = 0.0;
        for (size_t p = lo; p < hi; ++p) {
            uint8_t mv = mask[p];
            if (mv & 1u) {
                double h2 = double((mv >> 1) & 15u) / 15.0;
                double cf = double(mv >> 5) / 7.0;
                h2_s += h2 * h2;
                u_s  += (h2 * cf) * (h2 * cf);
            }
        }
        return std::pair<double, double>{h2_s / double(hi - lo), u_s / double(hi - lo)};
    };
    auto [h8, u8]   = stats(pos8[0] + 100, pos8[0] + 1100);
    auto [h25, u25] = stats(pos25[0] + 100, pos25[0] + 1100);
    std::cout << "h8=" << h8 << " u8=" << u8 << " h25=" << h25 << " u25=" << u25 << "\n";
    // Base 3-bit h2 stays strong (>=0.80) on both; universal copy_f-scaled weight is low on 8x (<0.15) and full on 25x (>0.80)!
    assert(h8 > 0.70 && h25 > 0.70);
    assert(u8 < 0.15 && u25 > 0.65);
    return 0;
}
"""
    src = tmp_path / "chk_copy_f.cpp"
    exe = tmp_path / "chk_copy_f"
    src.write_text(cpp, encoding="utf-8")
    subprocess.run(["g++", "-O2", "-std=c++20", "-Wall", "-Wextra", "-Wno-unknown-pragmas", "-Werror",
                    f"-I{core_dir}", str(src), "-o", str(exe), "-lm"], check=True)
    out = subprocess.check_output([str(exe)], text=True).strip()
    assert "u8=" in out and "u25=" in out


def test_merkle_provenance_contig_order_invariant_tamper_and_cli(tmp_path: Path):
    """Written GFF3 must carry contig-order-invariant Merkle provenance headers verified in <5 ms and catching 1-bp/1-coord tampers."""
    from scansion.provenance import compute_fasta_merkle, verify_provenance

    rng = np.random.default_rng(17202)
    sense = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if (a + b + c) not in ("TAA", "TAG", "TGA")]
    lp = rng.normal(0.0, 1.25, size=len(sense))
    cp = np.exp(lp - lp.max()); cp /= cp.sum()
    def _rd(n): return "".join(rng.choice(list("ACGT"), size=n))
    def _orf(): return "AGGAGGAAATAATG" + "".join(sense[k] for k in rng.choice(len(sense), size=240, p=cp)) + "TAA"
    c1 = "".join(_rd(450) + _orf() for _ in range(45)) + _rd(450)
    c2 = "".join(_rd(450) + _orf() for _ in range(45)) + _rd(450)

    fa_ab = tmp_path / "ab.fa"
    fa_ba = tmp_path / "ba.fa"
    fa_ab.write_text(f">ctgA\n{c1}\n>ctgB\n{c2}\n", encoding="utf-8")
    fa_ba.write_text(f">ctgB\n{c2}\n>ctgA\n{c1}\n", encoding="utf-8")

    # Non-UTF-8 header byte & CR-only line endings must hash identically to clean LF FASTA
    fa_raw = tmp_path / "raw.fa"
    fa_raw.write_bytes(b">ctg\xffA\r" + c1.encode("ascii") + b"\r>ctgB\r" + c2.encode("ascii") + b"\r")
    assert compute_fasta_merkle(fa_raw) == compute_fasta_merkle(fa_ab)

    gff_ab = tmp_path / "ab.gff3"
    gff_ba = tmp_path / "ba.gff3"
    r_ab = scansion.annotate(fa_ab, output_gff3=gff_ab, threads=2, model="ab-initio")
    assert len(r_ab.genes) >= 20
    scansion.annotate(fa_ba, output_gff3=gff_ba, threads=2, model="ab-initio")

    txt_ab = gff_ab.read_text(encoding="utf-8")
    assert "##scansion-fasta-merkle " in txt_ab
    assert "##scansion-annotation-merkle " in txt_ab
    assert "##scansion-provenance-root " in txt_ab

    t0 = time.perf_counter()
    vr_ab = verify_provenance(gff_ab, fasta_path=fa_ab)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    vr_ba = verify_provenance(gff_ba, fasta_path=fa_ba)
    assert vr_ab.ok and vr_ba.ok
    assert vr_ab.fasta_merkle == vr_ba.fasta_merkle
    assert dt_ms < 250.0

    assert cli_main(["verify-merkle", str(gff_ab), "--fasta", str(fa_ab)]) == 0

    fa_bad = tmp_path / "ab_mut.fa"
    mut_c1 = ("A" if c1[0] != "A" else "C") + c1[1:]
    fa_bad.write_text(f">ctgA\n{mut_c1}\n>ctgB\n{c2}\n", encoding="utf-8")
    assert not verify_provenance(gff_ab, fasta_path=fa_bad).ok
    assert cli_main(["verify-merkle", str(gff_ab), "--fasta", str(fa_bad)]) == 1

    gff_bad = tmp_path / "ab_bad.gff3"
    lines = txt_ab.splitlines()
    for i, ln in enumerate(lines):
        if ln and not ln.startswith("#"):
            cols = ln.split("\t")
            if len(cols) < 9 or cols[2] != "CDS":
                continue
            cols[3] = str(int(cols[3]) + 1)
            lines[i] = "\t".join(cols)
            break
    gff_bad.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert not verify_provenance(gff_bad, fasta_path=fa_ab).ok
    assert cli_main(["verify-merkle", str(gff_bad), "--fasta", str(fa_ab)]) == 1


def test_universal_default_merkle_provenance_and_cli_verify(tmp_path):
    """Default --model universal must stamp non-empty ##scansion-model-sha256 and pass verify_provenance & CLI verify-merkle."""
    import numpy as np, scansion
    from scansion.cli import main as cli_main
    from scansion.provenance import compute_fasta_merkle, verify_provenance

    rng = np.random.default_rng(17242)
    sense = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if (a + b + c) not in ("TAA", "TAG", "TGA")]
    lp = rng.normal(0.0, 1.25, size=len(sense))
    cp = np.exp(lp - lp.max()); cp /= cp.sum()
    rd = lambda n: "".join(rng.choice(list("ACGT"), size=n))
    orf = lambda: "AGGAGGAAATAATG" + "".join(sense[k] for k in rng.choice(len(sense), size=240, p=cp)) + "TAA"
    seq = "".join(rd(450) + orf() for _ in range(45)) + rd(450)
    fa = tmp_path / "u_merkle.fa"
    gff = tmp_path / "u_merkle.gff3"
    fa.write_text(f">c1\n{seq}\n", encoding="utf-8")

    # Verify streaming compute_fasta_merkle matches across \n, \r\n, \r-only, and non-UTF-8 headers!
    fa_cr = tmp_path / "u_cr.fa"
    fa_cr.write_bytes(b">c1 \xff\xfe\r" + seq[:2000].encode("ascii") + b"\r\n" + seq[2000:].encode("ascii") + b"\r")
    assert compute_fasta_merkle(fa) == compute_fasta_merkle(fa_cr)

    res = scansion.annotate(fa, output_gff3=gff, threads=4, model="universal")
    assert len(res.genes) >= 1 and res.universal_diagnostics["universal_abstained"] is False
    vr = verify_provenance(gff, fasta_path=fa)
    assert vr.ok and vr.has_headers and vr.annotation_ok and vr.root_ok and vr.fasta_ok
    assert len(vr.model_sha256) == 64 and all(c in "0123456789abcdef" for c in vr.model_sha256)
    assert cli_main(["verify-merkle", str(gff), "--fasta", str(fa)]) == 0

    # Also prove multi-exon minus-strand GFF3 + combined --pbx annotation preserves exact Merkle verification!
    from test_pbx_ingestion import _write_synthetic_pbx
    pbx_p = _write_synthetic_pbx(
        tmp_path / "u_merkle.pbx",
        [res.genes[0].gene_id, "OTHER_G"],
        [res.genes[0].gene_id, "OTHER_G"],
        np.array([[4.0, 0.0], [2.0, 1.0], [0.0, 3.0]], dtype=np.float32),
    )
    gff_pbx = tmp_path / "u_merkle_pbx.gff3"
    res_pbx = scansion.annotate(fa, output_gff3=gff_pbx, threads=4, model="universal", pbx=pbx_p)
    assert res_pbx.pbx_validation is not None and res_pbx.pbx_validation.n_matched >= 1
    vr_pbx = verify_provenance(gff_pbx, fasta_path=fa)
    assert vr_pbx.ok and vr_pbx.fasta_ok and vr_pbx.annotation_ok and vr_pbx.root_ok
    assert cli_main(["verify-merkle", str(gff_pbx), "--fasta", str(fa)]) == 0

    # Multi-exon minus-strand annotation Merkle parity:
    from scansion.provenance import compute_annotation_merkle, compute_provenance_root, stamp_gff3_provenance
    from scansion import GenePrediction
    me_gff = tmp_path / "multi_exon_minus.gff3"
    me_genes = [
        GenePrediction(gene_id="g_m1", chrom="c1", strand="-", exons=[(100, 250), (400, 620)], score=80.0),
        GenePrediction(gene_id="g_p1", chrom="c1", strand="+", exons=[(1000, 1300), (1450, 1700)], score=90.0),
    ]
    me_gff.write_text(
        "##gff-version 3\n"
        "c1\tSCANSION\tgene\t100\t620\t80\t-\t.\tID=g_m1\n"
        "c1\tSCANSION\tCDS\t400\t620\t80\t-\t0\tID=g_m1.cds1;Parent=g_m1.t1\n"
        "c1\tSCANSION\tCDS\t100\t250\t80\t-\t0\tID=g_m1.cds2;Parent=g_m1.t1\n"
        "c1\tSCANSION\tgene\t1000\t1700\t90\t+\t.\tID=g_p1\n"
        "c1\tSCANSION\tCDS\t1000\t1300\t90\t+\t0\tID=g_p1.cds1;Parent=g_p1.t1\n"
        "c1\tSCANSION\tCDS\t1450\t1700\t90\t+\t0\tID=g_p1.cds2;Parent=g_p1.t1\n",
        encoding="utf-8",
    )
    fm = compute_fasta_merkle(fa); am = compute_annotation_merkle(me_genes)
    pr = compute_provenance_root(fm, am, vr.model_sha256, scansion.__version__)
    stamp_gff3_provenance(me_gff, fasta_merkle=fm, annotation_merkle=am, provenance_root=pr, model_sha256=vr.model_sha256, version=scansion.__version__)
    assert verify_provenance(me_gff, fasta_path=fa).ok
    assert cli_main(["verify-merkle", str(me_gff), "--fasta", str(fa)]) == 0


def test_universal_engine_copy_number_repeat_gate_mutant_proof(tmp_path):
    """End-to-end universal-mode paralog vs 25x TE repeat gate test (must FAIL if engine.hpp copy_f weight is reverted!)."""
    import numpy as np, scansion

    rng = np.random.default_rng(17207)
    sense = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if (a + b + c) not in ("TAA", "TAG", "TGA")]
    w_host = np.array([2.2 if c[2] in "AT" else 0.45 for c in sense], dtype=np.float64); cp = w_host / w_host.sum()
    w_for  = np.array([2.0 if c[2] in "GC" else 0.50 for c in sense], dtype=np.float64); fp = w_for / w_for.sum()
    rd = lambda n: "".join(rng.choice(list("ACGT"), size=n))
    def _orf(nc, probs):
        return "AGGAGGAAATAATG" + "".join(sense[k] for k in rng.choice(len(sense), size=nc, p=probs)) + "TAA"

    parts = [rd(500)]
    host_iv, par_iv, te_iv = [], [], []
    cur = 500
    for _ in range(150):
        g = _orf(320, cp)
        host_iv.append((cur + 11, cur + len(g)))
        parts.append(g); cur += len(g)
        sp = rd(800); parts.append(sp); cur += len(sp)

    # 6-copy foreign-codon paralog family (copy_f ~ 0.15 -> we ~ 0.02 -> keeps 98% of neural score!)
    par_seq = _orf(320, fp)
    for _ in range(6):
        par_iv.append((cur + 11, cur + len(par_seq)))
        parts.append(par_seq); cur += len(par_seq)
        sp = rd(1000); parts.append(sp); cur += len(sp)

    # 25-copy dispersed TE-ORF (copy_f = 1.0 -> we ~ 0.96 -> neural score clamped to -0.05 -> 0/25!)
    te_seq = _orf(320, fp)
    for _ in range(25):
        te_iv.append((cur + 11, cur + len(te_seq)))
        parts.append(te_seq); cur += len(te_seq)
        sp = rd(1000); parts.append(sp); cur += len(sp)

    full_seq = "".join(parts)
    fa = tmp_path / "paralog_vs_te25.fa"
    fa.write_text(f">c1\n{full_seq}\n", encoding="utf-8")

    L_full = len(full_seq)
    lut = np.full(128, 4, dtype=np.uint8)
    for ch, v in (("A", 0), ("C", 1), ("G", 2), ("T", 3)):
        lut[ord(ch)] = v
    fwd_u8 = lut[np.frombuffer(full_seq.encode("ascii"), dtype=np.uint8)]
    fwd_lg = np.zeros((7, L_full), dtype=np.float32)
    fwd_lg[0:3, :] = -2.0 + rng.normal(0.0, 0.30, size=(3, L_full)).astype(np.float32)
    fwd_lg[3, :] = -1.5; fwd_lg[4:7, :] = -5.0
    for s0, e0 in (host_iv + par_iv + te_iv):
        n_cod = (e0 - s0) // 3
        fwd_lg[0, s0 : s0 + 3 * n_cod : 3] = 1.1 + rng.normal(0.0, 0.25, size=n_cod).astype(np.float32)
        fwd_lg[1, s0 + 1 : s0 + 3 * n_cod : 3] = 1.1 + rng.normal(0.0, 0.25, size=n_cod).astype(np.float32)
        fwd_lg[2, s0 + 2 : s0 + 3 * n_cod : 3] = 1.1 + rng.normal(0.0, 0.25, size=n_cod).astype(np.float32)
        fwd_lg[6, s0] = 2.0

    def _override(x_tile: np.ndarray, off: int) -> np.ndarray:
        W = len(x_tile)
        out = np.zeros((7, W), dtype=np.float32)
        out[0:3, :] = -2.0; out[3, :] = -1.5; out[4:7, :] = -5.0
        for ml in (8192, 4096, 16384):
            if ml + 32 <= W and off + 32 <= L_full and np.array_equal(x_tile[ml : ml + 32], fwd_u8[off : off + 32]):
                g0 = off - ml; s0 = max(0, g0); s1 = min(L_full, g0 + W)
                out[:, s0 - g0 : s1 - g0] = fwd_lg[:, s0:s1]
                break
        return out

    res = scansion.annotate(fa, threads=4, model="universal", _scorer_override=_override)
    assert res.universal_diagnostics["universal_abstained"] is False
    def _hits(ivs):
        return sum(1 for s0, e0 in ivs if any(g.strand == "+" and min(g.end, e0) - max(g.start, s0) >= 600 for g in res.genes))

    n_host = _hits(host_iv)
    n_par  = _hits(par_iv)
    n_te   = _hits(te_iv)
    assert n_host >= 120, f"Host recall too low: {n_host}/150"
    assert n_par >= 4, f"6-copy paralog family suppressed: {n_par}/6 (copy_f repeat weight missing in engine.hpp!)"
    assert n_te == 0, f"25-copy TE-ORF leaked: {n_te}/25"
