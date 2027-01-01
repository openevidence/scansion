"""Regression tests for v1.4.0 contracts, diagnostics, and core math invariants."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

import scansion


def _find_core_binary() -> Path:
    return Path(scansion.__file__).resolve().parent / "bin" / "scansion-core"

def _find_cxx() -> str:
    for cand in ("x86_64-conda-linux-gnu-g++", "g++", "clang++", "c++"):
        if shutil.which(cand):
            return cand
    raise RuntimeError("No C++20 compiler found")


def test_gff3_emits_matching_exon_and_cds_rows(tmp_path: Path):
    """write_gff3 must emit matching exon rows (phase '.') alongside every CDS row."""
    rng = np.random.default_rng(123)
    bases = np.array(list("ACGT"))
    good_codons = [
        "GCT", "GCC", "GAT", "GAC", "GAA", "GAG", "GGT", "GGC", "ATT", "ATC",
        "CTG", "AAA", "AAG", "TTC", "CCG", "CAG", "CGT", "CGC", "TCT", "ACC",
        "GTT", "GTC", "TAC", "AAC",
    ]
    seq_parts = []
    for _ in range(40):
        seq_parts.append("".join(rng.choice(bases, size=80)))
        cods = [good_codons[i] for i in rng.integers(0, len(good_codons), size=350)]
        seq_parts.append("ATG" + "".join(cods) + "TAA")
    fa = tmp_path / "syn.fa"
    fa.write_text(">syn1\n" + "".join(seq_parts) + "\n")
    gff = tmp_path / "syn.gff3"
    diag = tmp_path / "syn.diag.json"
    res = scansion.annotate(str(fa), str(gff), threads=2, model="ab-initio")
    assert len(res.genes) >= 10
    rows = [l.rstrip("\n").split("\t") for l in gff.read_text().splitlines() if l and not l.startswith("#")]
    ex_rows = [(r[0], r[3], r[4], r[6], r[7]) for r in rows if r[2] == "exon"]
    cds_rows = [(r[0], r[3], r[4], r[6], r[7]) for r in rows if r[2] == "CDS"]
    assert len(ex_rows) == len(cds_rows) and len(ex_rows) >= 10
    assert [(a, b, c, d) for a, b, c, d, _ in ex_rows] == [(a, b, c, d) for a, b, c, d, _ in cds_rows]
    assert all(ph == "." for _, _, _, _, ph in ex_rows)
    assert all(ph in ("0", "1", "2") for _, _, _, _, ph in cds_rows)

    core = _find_core_binary()
    subprocess.run([str(core), "-i", str(fa), "-o", str(gff), "--diag", str(diag), "-t", "2"], check=True)
    d = json.loads(diag.read_text())
    assert d["termination_reason"] == "ok"
    assert d["n_genes_final"] == len(res.genes)


def test_termination_reason_short_and_null_inputs(tmp_path: Path):
    """diag.json must report explicit termination_reason on short and pure-random null inputs."""
    core = _find_core_binary()

    short_fa = tmp_path / "short.fa"
    short_fa.write_text(">s\nACGTACGTACGT\n")
    short_diag = tmp_path / "short.diag.json"
    subprocess.run([str(core), "-i", str(short_fa), "-o", str(tmp_path / "s.gff3"), "--diag", str(short_diag), "-t", "1"], check=True)
    assert json.loads(short_diag.read_text())["termination_reason"] == "short_input"

    rng = np.random.default_rng(77)
    null_fa = tmp_path / "null.fa"
    null_seq = rng.choice(np.frombuffer(b"ACGT", dtype="S1"), size=200_000).tobytes().decode()
    null_fa.write_text(">n\n" + null_seq + "\n")
    null_diag = tmp_path / "null.diag.json"
    subprocess.run([str(core), "-i", str(null_fa), "-o", str(tmp_path / "n.gff3"), "--diag", str(null_diag), "-t", "2"], check=True)
    nd = json.loads(null_diag.read_text())
    assert nd["n_genes_final"] == 0
    assert nd["termination_reason"] == "below_stage0_oof_kraft"


def test_repeat_code_bit0_parity_and_rc_entropy_no_openmp(tmp_path: Path):
    """build_repeat_code bit 0 matches build_repeat_mask; dinuc_entropy_norm is RC-invariant and compiles without -fopenmp."""
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    src = tmp_path / "chk_rep.cpp"
    exe = tmp_path / "chk_rep"
    cpp = (
        "#include \"physics.hpp\"\n"
        "#include <cmath>\n#include <random>\n#include <vector>\n"
        "int main() {\n"
        "  std::mt19937 rng(42);\n"
        "  std::vector<uint8_t> seq(200000);\n"
        "  for (auto& b : seq) b = uint8_t(rng() & 3u);\n"
        "  std::vector<uint8_t> rep(400);\n"
        "  for (auto& b : rep) b = uint8_t(rng() & 3u);\n"
        "  for (int c = 0; c < 12; ++c) std::copy(rep.begin(), rep.end(), seq.begin() + c * 10000);\n"
        "  scansion::AdaptiveRepeatCounter rc(seq.size());\n"
        "  rc.add_sequence(seq);\n"
        "  std::vector<const std::vector<uint8_t>*> ptrs = {&seq};\n"
        "  rc.finalize_threshold(ptrs);\n"
        "  auto m = rc.build_repeat_mask(seq);\n"
        "  auto code = rc.build_repeat_code(seq);\n"
        "  if (m.size() != code.size()) return 1;\n"
        "  for (size_t i = 0; i < m.size(); ++i) if ((code[i] & 1u) != m[i]) return 2;\n"
        "  if (scansion::AdaptiveRepeatCounter::dinuc_entropy_norm(0ULL, 15) != 0.0f) return 3;\n"
        "  uint64_t km = 0, rkm = 0;\n"
        "  for (int i = 0; i < 15; ++i) { uint64_t b = rng() & 3ULL; km = (km << 2) | b; rkm |= (3ULL - b) << (2 * i); }\n"
        "  float h1 = scansion::AdaptiveRepeatCounter::dinuc_entropy_norm(km, 15);\n"
        "  float h2 = scansion::AdaptiveRepeatCounter::dinuc_entropy_norm(rkm, 15);\n"
        "  if (std::abs(h1 - h2) > 1e-6f || h1 < 0.0f || h1 > 1.0f) return 4;\n"
        "  return 0;\n"
        "}\n"
    )
    src.write_text(cpp)
    cxx = _find_cxx()
    subprocess.run([cxx, "-O2", "-std=c++20", "-Wall", "-Wextra", "-Wno-unknown-pragmas", "-Werror", f"-I{core_dir}", str(src), "-o", str(exe), "-lm"], check=True)
    subprocess.run([str(exe)], check=True)


def test_fb_mea_recovers_long_internal_and_initial_exons(tmp_path: Path):
    """FB-MEA must retain internal exons past the exon-length prior flat tail (>15 kb)."""
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    src = tmp_path / "chk_long_ex.cpp"
    exe = tmp_path / "chk_long_ex"
    src.write_text(
        '#include "engine.hpp"\n'
        "#include <cmath>\n#include <random>\n"
        "using namespace scansion;\n"
        "int main() {\n"
        "  for (size_t exlen_cod : {4000ul, 5334ul, 7000ul}) {\n"
        "    std::mt19937 rng(42);\n"
        "    std::vector<uint8_t> seq; GeneticCode gcode = GeneticCode::from_table(1);\n"
        "    auto rnd = [&](size_t n) { for (size_t i = 0; i < n; ++i) seq.push_back(uint8_t(rng() & 3)); };\n"
        "    auto sense = [&](size_t nc) { for (size_t i = 0; i < nc; ++i) { uint8_t c[3]; do { c[0]=rng()&3; c[1]=rng()&3; c[2]=rng()&3; } while (is_stop_codon(c[0],c[1],c[2],gcode)); seq.insert(seq.end(), c, c+3); } };\n"
        "    std::vector<std::pair<size_t,size_t>> ex; std::vector<size_t> ts;\n"
        "    rnd(303); size_t s0=seq.size(); seq.insert(seq.end(),{0,3,2}); sense(60); size_t e0=seq.size(); ex.push_back({s0,e0}); ts.push_back(s0);\n"
        "    ts.push_back(seq.size()); seq.insert(seq.end(),{2,3}); rnd(150); ts.push_back(seq.size()); seq.insert(seq.end(),{0,2});\n"
        "    size_t s1=seq.size(); sense(exlen_cod); size_t e1=seq.size(); ex.push_back({s1,e1});\n"
        "    ts.push_back(seq.size()); seq.insert(seq.end(),{2,3}); rnd(150); ts.push_back(seq.size()); seq.insert(seq.end(),{0,2});\n"
        "    size_t s2=seq.size(); sense(100); ts.push_back(seq.size()); seq.insert(seq.end(),{3,0,0}); size_t e2=seq.size(); ex.push_back({s2,e2});\n"
        "    rnd(600); size_t L=seq.size();\n"
        "    BoundarySuite bnd; bnd.reset(); StrandEvidence ev;\n"
        "    auto events = extract_sparse_events(seq, bnd, ev, true, false, false, gcode);\n"
        "    for (auto& e : events) if (e.kind==EV_START||e.kind==EV_STOP||e.kind==EV_DONOR||e.kind==EV_ACCEPTOR) { bool h=false; for (size_t p:ts) if (p==e.pos) h=true; e.bnd_score = h ? 6.0f : -2.5f; }\n"
        "    CodingModel::FramePrefixSums pref; pref.L=L;\n"
        "    for (int f=0; f<3; ++f) { size_t nc=(L>size_t(f)+2)?((L-f)/3):0; pref.pref[f].assign(nc+1,0.0); pref.stops[f].assign(nc+1,0); double acc=0; uint32_t st=0;\n"
        "      for (size_t k=0; k<nc; ++k) { size_t p=3*k+f; int c=codon_idx(seq.data(),p); if (c>=0 && is_stop_idx(c,gcode)) ++st; else { bool in=false; for (auto& [a,b]:ex) if (p>=a&&p+3<=b&&(p-a)%3==0) in=true; acc += in ? 0.4 : -0.3; } pref.pref[f][k+1]=acc; pref.stops[f][k+1]=st; } }\n"
        "    IntronModel im; im.enabled=true; im.update_norm(); im.log_gene_init=-5.0;\n"
        "    double zf=0, zb=0;\n"
        "    auto mea = decode_strand_fb_mea(\"c\", '+', seq, pref, im, ev, events, false, false, gcode, nullptr, nullptr, nullptr, &zf, &zb);\n"
        "    if (std::abs(zf - zb) > 1e-6) return 1;\n"
        "    if (mea.genes.size() != 1 || mea.genes[0].exons.size() != 3) return 2;\n"
        "    if (mea.genes[0].exons[1].first != s1 || mea.genes[0].exons[1].second != e1) return 3;\n"
        "  }\n"
        "  return 0;\n"
        "}\n"
    )
    cxx = _find_cxx()
    subprocess.run([cxx, "-O2", "-std=c++20", "-Wall", "-Wextra", "-Wno-unknown-pragmas", "-Werror", f"-I{core_dir}", str(src), "-o", str(exe), "-lm"], check=True)
    subprocess.run([str(exe)], check=True)


def test_fb_mea_lncrna_track_invariant_to_unsupported_background_donors(tmp_path: Path):
    """FB-MEA competing RNA-driven noncoding track must not accumulate mass across unrelated background donors."""
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    src = tmp_path / "chk_nc.cpp"
    exe = tmp_path / "chk_nc"
    src.write_text(
        '#include "engine.hpp"\n'
        "#include <cmath>\n#include <random>\n"
        "using namespace scansion;\n"
        "int main() {\n"
        "  double prev_zf = 0.0; int prev_calls = -1;\n"
        "  for (int bgkeep = 0; bgkeep < 2; ++bgkeep) {\n"
        "    std::mt19937 rng(42); std::vector<uint8_t> seq; GeneticCode gcode = GeneticCode::from_table(1);\n"
        "    auto rnd = [&](size_t n) { for (size_t i = 0; i < n; ++i) seq.push_back(uint8_t(rng() & 3)); };\n"
        "    auto sense = [&](size_t nc) { for (size_t i = 0; i < nc; ++i) { uint8_t c[3]; do { c[0]=rng()&3; c[1]=rng()&3; c[2]=rng()&3; } while (is_stop_codon(c[0],c[1],c[2],gcode)); seq.insert(seq.end(), c, c+3); } };\n"
        "    std::vector<std::pair<size_t,size_t>> ex; std::vector<size_t> ts;\n"
        "    rnd(120000); size_t s0=seq.size(); seq.insert(seq.end(),{0,3,2}); sense(40); size_t e0=seq.size(); ex.push_back({s0,e0}); ts.push_back(s0);\n"
        "    uint32_t d1=uint32_t(seq.size()); ts.push_back(d1); seq.insert(seq.end(),{2,3}); rnd(150); uint32_t a1=uint32_t(seq.size()); ts.push_back(a1); seq.insert(seq.end(),{0,2});\n"
        "    size_t s1=seq.size(); sense(45); size_t e1=seq.size(); ex.push_back({s1,e1});\n"
        "    uint32_t d2=uint32_t(seq.size()); ts.push_back(d2); seq.insert(seq.end(),{2,3}); rnd(150); uint32_t a2=uint32_t(seq.size()); ts.push_back(a2); seq.insert(seq.end(),{0,2});\n"
        "    size_t s2=seq.size(); sense(40); ts.push_back(seq.size()); seq.insert(seq.end(),{3,0,0}); size_t e2=seq.size(); ex.push_back({s2,e2});\n"
        "    rnd(120000); size_t L=seq.size();\n"
        "    BoundarySuite bnd; bnd.reset(); StrandEvidence ev;\n"
        "    ev.rna_juncs.push_back({d1,a1,10.f,8.0f}); ev.rna_juncs.push_back({d2,a2,10.f,8.0f}); ev.index_introns(L);\n"
        "    auto events = extract_sparse_events(seq, bnd, ev, true, false, false, gcode);\n"
        "    std::mt19937 r2(7);\n"
        "    for (auto& e : events) if (e.kind==EV_START||e.kind==EV_STOP||e.kind==EV_DONOR||e.kind==EV_ACCEPTOR) { bool h=false; for (size_t p:ts) if (p==e.pos) h=true; float bgv=float(-2.9+1.5*(r2()%1000)/1000.0); e.bnd_score = h ? 2.0f : ((e.kind==EV_DONOR && !bgkeep) ? -3.5f : bgv); }\n"
        "    CodingModel::FramePrefixSums pref; pref.L=L;\n"
        "    for (int f=0; f<3; ++f) { size_t nc=(L>size_t(f)+2)?((L-f)/3):0; pref.pref[f].assign(nc+1,0.0); pref.stops[f].assign(nc+1,0); double acc=0; uint32_t st=0;\n"
        "      for (size_t k=0; k<nc; ++k) { size_t p=3*k+f; int c=codon_idx(seq.data(),p); if (c>=0 && is_stop_idx(c,gcode)) ++st; else { bool in=false; for (auto& [a,b]:ex) if (p>=a&&p+3<=b&&(p-a)%3==0) in=true; acc += in ? 0.0 : -0.15; } pref.pref[f][k+1]=acc; pref.stops[f][k+1]=st; } }\n"
        "    IntronModel im; im.enabled=true; im.update_norm(); im.log_gene_init=-6.0;\n"
        "    double zf=0, zb=0;\n"
        "    auto mea = decode_strand_fb_mea(\"c\", '+', seq, pref, im, ev, events, false, false, gcode, nullptr, nullptr, nullptr, &zf, &zb);\n"
        "    if (std::abs(zf - zb) > 1e-6) return 1;\n"
        "    if (bgkeep == 0) { prev_zf = zf; prev_calls = int(mea.genes.size()); }\n"
        "    else if (std::abs(zf - prev_zf) > 1e-3 || int(mea.genes.size()) != prev_calls) return 2;\n"
        "  }\n"
        "  return 0;\n"
        "}\n"
    )
    cxx = _find_cxx()
    subprocess.run([cxx, "-O2", "-std=c++20", "-Wall", "-Wextra", "-Wno-unknown-pragmas", "-Werror", f"-I{core_dir}", str(src), "-o", str(exe), "-lm"], check=True)
    subprocess.run([str(exe)], check=True)


def test_fb_mea_recovers_long_initial_and_partial_5p_exons(tmp_path: Path):
    """FB-MEA must also retain >15 kb initial exons (with ATG) and 5'-partial exons (no ATG)."""
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    src = tmp_path / "chk_long_init.cpp"
    exe = tmp_path / "chk_long_init"
    src.write_text(
        '#include "engine.hpp"\n'
        "#include <cmath>\n#include <random>\n"
        "using namespace scansion;\n"
        "int main() {\n"
        "  for (int partial5 : {0, 1}) {\n"
        "    std::mt19937 rng(99 + partial5); std::vector<uint8_t> seq; GeneticCode gcode = GeneticCode::from_table(1);\n"
        "    auto rnd = [&](size_t n) { for (size_t i = 0; i < n; ++i) seq.push_back(uint8_t(rng() & 3)); };\n"
        "    auto sense = [&](size_t nc) { for (size_t i = 0; i < nc; ++i) { uint8_t c[3]; do { c[0]=rng()&3; c[1]=rng()&3; c[2]=rng()&3; } while (is_stop_codon(c[0],c[1],c[2],gcode)); seq.insert(seq.end(), c, c+3); } };\n"
        "    std::vector<size_t> ts; size_t s0 = 0;\n"
        "    if (!partial5) { rnd(303); s0 = seq.size(); seq.insert(seq.end(), {0,3,2}); ts.push_back(s0); }\n"
        "    sense(6000); size_t e0 = seq.size();\n"
        "    ts.push_back(e0); seq.insert(seq.end(), {2,3}); rnd(150); ts.push_back(seq.size()); seq.insert(seq.end(), {0,2});\n"
        "    size_t s1 = seq.size(); sense(100); ts.push_back(seq.size()); seq.insert(seq.end(), {3,0,0}); size_t e1 = seq.size();\n"
        "    rnd(600); size_t L = seq.size();\n"
        "    BoundarySuite bnd; bnd.reset(); StrandEvidence ev;\n"
        "    auto events = extract_sparse_events(seq, bnd, ev, true, false, false, gcode);\n"
        "    for (auto& e : events) if (e.kind==EV_START||e.kind==EV_STOP||e.kind==EV_DONOR||e.kind==EV_ACCEPTOR) { bool h=false; for (size_t p:ts) if (p==e.pos) h=true; e.bnd_score = h ? 6.0f : -2.5f; }\n"
        "    CodingModel::FramePrefixSums pref; pref.L = L;\n"
        "    for (int f=0; f<3; ++f) { size_t nc=(L>size_t(f)+2)?((L-f)/3):0; pref.pref[f].assign(nc+1,0.0); pref.stops[f].assign(nc+1,0); double acc=0; uint32_t st=0;\n"
        "      for (size_t k=0; k<nc; ++k) { size_t p=3*k+f; int c=codon_idx(seq.data(),p); if (c>=0 && is_stop_idx(c,gcode)) ++st; else { bool in=(p>=s0&&p+3<=e0&&(p-s0)%3==0)||(p>=s1&&p+3<=e1&&(p-s1)%3==0); acc += in ? 0.4 : -0.3; } pref.pref[f][k+1]=acc; pref.stops[f][k+1]=st; } }\n"
        "    IntronModel im; im.enabled=true; im.update_norm(); im.log_gene_init=-5.0;\n"
        "    double zf=0, zb=0;\n"
        "    auto mea = decode_strand_fb_mea(\"c\", '+', seq, pref, im, ev, events, partial5==1, false, gcode, nullptr, nullptr, nullptr, &zf, &zb);\n"
        "    if (std::abs(zf - zb) > 1e-6) return 1;\n"
        "    if (mea.genes.size() != 1 || mea.genes[0].exons.size() != 2) return 2;\n"
        "    if (mea.genes[0].exons[0].second != e0 || mea.genes[0].exons[1].first != s1) return 3;\n"
        "  }\n"
        "  static_assert(sizeof(DecodeTraceNode) <= 24, \"DecodeTraceNode must stay <= 24 bytes\");\n"
        "  return 0;\n"
        "}\n"
    )
    cxx = _find_cxx()
    subprocess.run([cxx, "-O2", "-std=c++20", "-Wall", "-Wextra", "-Wno-unknown-pragmas", "-Werror", f"-I{core_dir}", str(src), "-o", str(exe), "-lm"], check=True)
    subprocess.run([str(exe)], check=True)


def test_merged_rna_protein_intron_share_and_phase_minus1_protein(tmp_path: Path):
    """Merged RNA+protein intron retains exact RNA share in rna_evidence_nats; phase -1 protein-only has 0 RNA share."""
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    src = tmp_path / "chk_ev_share.cpp"
    exe = tmp_path / "chk_ev_share"
    src.write_text(
        '#include "engine.hpp"\n'
        "#include <cmath>\n#include <random>\n"
        "using namespace scansion;\n"
        "int main() {\n"
        "  for (int mode = 0; mode < 2; ++mode) {\n"
        "    std::mt19937 rng(7); std::vector<uint8_t> seq; GeneticCode gcode = GeneticCode::from_table(1);\n"
        "    auto rnd = [&](size_t n) { for (size_t i = 0; i < n; ++i) seq.push_back(uint8_t(rng() & 3)); };\n"
        "    auto sense = [&](size_t nc) { for (size_t i = 0; i < nc; ++i) { uint8_t c[3]; do { c[0]=rng()&3; c[1]=rng()&3; c[2]=rng()&3; } while (is_stop_codon(c[0],c[1],c[2],gcode)); seq.insert(seq.end(), c, c+3); } };\n"
        "    std::vector<size_t> ts;\n"
        "    rnd(300); size_t s0=seq.size(); seq.insert(seq.end(),{0,3,2}); sense(40); size_t e0=seq.size(); ts.push_back(s0);\n"
        "    uint32_t d1=uint32_t(e0); ts.push_back(d1); seq.insert(seq.end(),{2,3}); rnd(150); uint32_t a1=uint32_t(seq.size()); ts.push_back(a1); seq.insert(seq.end(),{0,2});\n"
        "    size_t s1=seq.size(); sense(40); ts.push_back(seq.size()); seq.insert(seq.end(),{3,0,0}); size_t e1=seq.size();\n"
        "    rnd(300); size_t L=seq.size();\n"
        "    BoundarySuite bnd; bnd.reset(); StrandEvidence ev;\n"
        "    if (mode == 0) { ev.rna_juncs.push_back({d1,a1,10.f,8.0f}); ev.prot_introns.push_back({d1,a1,0,5.0f}); }\n"
        "    else { ev.prot_introns.push_back({d1,a1,-1,5.0f}); }\n"
        "    ev.index_introns(L);\n"
        "    auto events = extract_sparse_events(seq, bnd, ev, true, false, false, gcode);\n"
        "    for (auto& e : events) if (e.kind==EV_START||e.kind==EV_STOP||e.kind==EV_DONOR||e.kind==EV_ACCEPTOR) { bool h=false; for (size_t p:ts) if (p==e.pos) h=true; e.bnd_score = h ? 6.0f : -2.5f; }\n"
        "    CodingModel::FramePrefixSums pref; pref.L=L;\n"
        "    for (int f=0; f<3; ++f) { size_t nc=(L>size_t(f)+2)?((L-f)/3):0; pref.pref[f].assign(nc+1,0.0); pref.stops[f].assign(nc+1,0); double acc=0; uint32_t st=0;\n"
        "      for (size_t k=0; k<nc; ++k) { size_t p=3*k+f; int c=codon_idx(seq.data(),p); if (c>=0 && is_stop_idx(c,gcode)) ++st; else { bool in=(p>=s0&&p+3<=e0&&(p-s0)%3==0)||(p>=s1&&p+3<=e1&&(p-s1)%3==0); acc += in ? 0.4 : -0.3; } pref.pref[f][k+1]=acc; pref.stops[f][k+1]=st; } }\n"
        "    IntronModel im; im.enabled=true; im.update_norm(); im.log_gene_init=-5.0;\n"
        "    auto vr = decode_strand_exact(\"c\", '+', seq, pref, bnd, im, ev, events, false, false, false, gcode, nullptr, nullptr);\n"
        "    auto mr = decode_strand_fb_mea(\"c\", '+', seq, pref, im, ev, events, false, false, gcode, nullptr, nullptr, nullptr);\n"
        "    double exp_ev = (mode == 0) ? 13.0 : 5.0;\n"
        "    double exp_rna = (mode == 0) ? 8.0 : 0.0;\n"
        "    for (const auto* r : {&vr, &mr}) {\n"
        "      if (r->genes.size() != 1) return 10 + mode;\n"
        "      if (std::abs(r->genes[0].evidence_nats - exp_ev) > 1e-4) return 20 + mode;\n"
        "      if (std::abs(r->genes[0].rna_evidence_nats - exp_rna) > 1e-4) return 30 + mode;\n"
        "    }\n"
        "  }\n"
        "  return 0;\n"
        "}\n"
    )
    cxx = _find_cxx()
    subprocess.run([cxx, "-O2", "-std=c++20", "-Wall", "-Wextra", "-Wno-unknown-pragmas", "-Werror", f"-I{core_dir}", str(src), "-o", str(exe), "-lm"], check=True)
    subprocess.run([str(exe)], check=True)


def test_evidence_only_and_coding_fdr_same_scale(tmp_path: Path):
    """FDR ranking statistic must match the active branch filter (stripped when has_global_coding, full in evidence-only fallback)."""
    import random
    core = _find_core_binary()
    stops = {"TAA", "TAG", "TGA"}
    sense_u = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if a + b + c not in stops]
    sense_b = [
        "GCT", "GAA", "CTG", "AAA", "GGT", "ATC", "CCG", "CGT", "TTC", "GAC",
        "GCA", "GAG", "GAT", "GCG", "GCC", "GTG", "ATT", "ACT", "ACG", "AAT",
    ]
    comp = {"A": "T", "C": "G", "G": "C", "T": "A"}
    rc = lambda s: "".join(comp[c] for c in reversed(s))

    for nm, ng, ne, ec, seed, pb, min_final, min_tau in [
        ("S1", 80, 4, 40, 101, 0.15, 50, 1.0),
        ("S2", 40, 3, 80, 102, 0.15, 35, 10.0),
        ("S9", 80, 4, 40, 109, 0.50, 70, 1.0),
    ]:
        rng = random.Random(seed)
        bg = lambda n: "".join(rng.choices("ACGT", weights=[0.31, 0.19, 0.19, 0.31], k=n))
        parts, pos, juncs = [bg(5000)], 5000, []
        for _ in range(ng):
            intr_local, gene = [], ""
            for e in range(ne):
                ex = "".join(rng.choice(sense_b if rng.random() < pb else sense_u) for _ in range(ec))
                if e == 0:
                    ex = "ATG" + ex[3:]
                if e == ne - 1:
                    ex = ex[:-3] + "TAA"
                gene += ex
                if e < ne - 1:
                    intr = "GTAAGT" + "".join(rng.choices("ACGT", weights=[0.35, 0.15, 0.15, 0.35], k=64)) + "TTTTTTTCAG"
                    intr_local.append((len(gene), len(gene) + len(intr)))
                    gene += intr
            g0, gl = pos, len(gene)
            if rng.random() < 0.5:
                parts.append(rc(gene))
                for s, e in intr_local:
                    juncs.append(("chr1", g0 + gl - e + 1, g0 + gl - s, "-", 20))
            else:
                parts.append(gene)
                for s, e in intr_local:
                    juncs.append(("chr1", g0 + s + 1, g0 + e, "+", 20))
            pos += gl
            parts.append(bg(5000))
            pos += 5000
        fa = tmp_path / f"{nm}.fa"
        jt = tmp_path / f"{nm}.junc.tsv"
        dj = tmp_path / f"{nm}.json"
        fa.write_text(">chr1\n" + "".join(parts) + "\n")
        jt.write_text("".join("\t".join(map(str, j)) + "\n" for j in juncs))
        subprocess.run([str(core), "-i", str(fa), "-o", str(tmp_path / f"{nm}.gff3"), "--rna", str(jt), "--diag", str(dj), "-t", "1"], check=True)
        d = json.loads(dj.read_text())
        assert d["n_genes_final"] >= min_final, f"{nm}: {d}"
        assert d["fdr_score_threshold"] >= min_tau, f"{nm}: {d}"


def test_tandem_sanov_kl_threshold_properties(tmp_path: Path):
    """tandem_q_threshold must satisfy exact Sanov/Chernoff KL equality and strict monotonicity."""
    import shutil
    import pytest
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    cxx = next((c for c in ("x86_64-conda-linux-gnu-g++", "g++", "clang++") if shutil.which(c)), None)
    if cxx is None:
        pytest.skip("no C++20 compiler found")
    src = tmp_path / "chk_sanov.cpp"
    exe = tmp_path / "chk_sanov"
    src.write_text(
        '#include "physics.hpp"\n'
        '#include <cmath>\n'
        '#include <iostream>\n'
        'int main() {\n'
        '  const double alpha = 1.0 / 18.0;\n'
        '  const double n_eff = (2.0 - alpha) / alpha;\n'
        '  const double target = std::log(12.0 * 1.0e5);\n'
        '  double prev = 0.0;\n'
        '  for (double pm : {0.25, 0.30, 0.40, 0.50, 0.65, 0.80, 0.90}) {\n'
        '    double q = double(scansion::tandem_q_threshold(float(pm), float(alpha), 12));\n'
        '    if (!(q > pm && q <= 0.9901 && (q < 0.989 ? q > prev : q >= prev))) {\n'
        '      std::cerr << "monotone fail pm=" << pm << " q=" << q << " prev=" << prev << "\\n";\n'
        '      return 1;\n'
        '    }\n'
        '    double kl = q * std::log(q / pm) + (1.0 - q) * std::log((1.0 - q) / (1.0 - pm));\n'
        '    if (q < 0.989 && std::abs(n_eff * kl - target) > 1e-2) {\n'
        '      std::cerr << "sanov kl fail pm=" << pm << " n_eff*kl=" << (n_eff * kl) << " target=" << target << "\\n";\n'
        '      return 1;\n'
        '    }\n'
        '    prev = q;\n'
        '  }\n'
        '  return 0;\n'
        '}\n'
    )
    subprocess.run(
        [cxx, "-O2", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", f"-I{core_dir}", str(src), "-o", str(exe), "-lm"],
        check=True,
    )
    res = subprocess.run([str(exe)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
