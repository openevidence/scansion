"""Tests for BackgroundModel::fit_cgi reverse-complement and contig-order invariance."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

import scansion


_INVARIANCE_CPP = (
    '#include "coding.hpp"\n'
    '#include <bit>\n'
    '#include <cmath>\n'
    '#include <iostream>\n'
    '#include <random>\n'
    '#include <vector>\n'
    'int main() {\n'
    '  std::mt19937_64 rng(2026);\n'
    '  auto make_seq = [&](size_t L, double base_gc) {\n'
    '    std::vector<uint8_t> s(L);\n'
    '    std::uniform_real_distribution<double> u(0.0, 1.0);\n'
    '    for (size_t i = 0; i < L; ++i) {\n'
    '      double g = ((i % 4096) < 420) ? 0.74 : base_gc;\n'
    '      double r = u(rng);\n'
    '      s[i] = (r < (1.0 - g) * 0.5) ? 0 : ((r < 1.0 - g) ? 3 : ((r < 1.0 - g * 0.5) ? 1 : 2));\n'
    '    }\n'
    '    return s;\n'
    '  };\n'
    '  auto s1 = make_seq(256 * 300 + 211, 0.36);\n'
    '  // Inject a sparse-N window (40 Ns, kept) and a dense-N window (120 Ns, rejected by acgt < 160)\n'
    '  for (size_t i = 0; i < 40; ++i) s1[256 * 10 + 20 + i] = 4;\n'
    '  for (size_t i = 0; i < 120; ++i) s1[256 * 11 + 10 + i] = 4;\n'
    '  auto s2 = make_seq(256 * 200 + 137, 0.42);\n'
    '  auto s3 = make_seq(256 * 150, 0.40);\n'
    '  // Exercise sh == 1, sh == 63, odd n_w (L % 256 == 0), equal-length pair, and short contig (< 256 bp)\n'
    '  auto s4 = make_seq(256 * 40 + 1, 0.39);\n'
    '  auto s5 = make_seq(256 * 40 + 63, 0.41);\n'
    '  auto s6 = make_seq(256 * 151, 0.37);\n'
    '  auto s7 = make_seq(256 * 151, 0.44);\n'
    '  auto s_short = make_seq(193, 0.48);\n'
    '  for (size_t i = 10; i < 30; ++i) s_short[i] = 4;\n'
    '  auto s1_rc = scansion::revcomp_seq(s1);\n'
    '  auto s2_rc = scansion::revcomp_seq(s2);\n'
    '  auto s3_rc = scansion::revcomp_seq(s3);\n'
    '  auto s4_rc = scansion::revcomp_seq(s4);\n'
    '  auto s5_rc = scansion::revcomp_seq(s5);\n'
    '  auto s6_rc = scansion::revcomp_seq(s6);\n'
    '  auto s7_rc = scansion::revcomp_seq(s7);\n'
    '  auto s_short_rc = scansion::revcomp_seq(s_short);\n'
    '  auto make_gc = [](size_t L, bool rev) {\n'
    '    scansion::LocalGCField f;\n'
    '    f.n_bins = 3;\n'
    '    f.gc_bin.resize(L);\n'
    '    for (size_t i = 0; i < L; ++i) {\n'
    '      size_t p = rev ? (L - 1 - i) : i;\n'
    '      uint8_t b = (p < L / 3) ? 0 : ((p < (2 * L) / 3) ? 1 : 2);\n'
    '      f.gc_bin[i] = b;\n'
    '    }\n'
    '    return f;\n'
    '  };\n'
    '  auto make_asym_mask = [](size_t L, bool rev) {\n'
    '    std::vector<uint64_t> m((L + 63) >> 6, 0ULL);\n'
    '    if (L > 2400) {\n'
    '      for (size_t p = 1000; p < 2400; ++p) {\n'
    '        size_t q = rev ? (L - 1 - p) : p;\n'
    '        m[q >> 6] |= (1ULL << (q & 63));\n'
    '      }\n'
    '    }\n'
    '    if (L > 900) {\n'
    '      for (size_t p = L - 900; p < L - 120; ++p) {\n'
    '        size_t q = rev ? (L - 1 - p) : p;\n'
    '        m[q >> 6] |= (1ULL << (q & 63));\n'
    '      }\n'
    '    } else if (L > 30) {\n'
    '      for (size_t p = 5; p < 25; ++p) {\n'
    '        size_t q = rev ? (L - 1 - p) : p;\n'
    '        m[q >> 6] |= (1ULL << (q & 63));\n'
    '      }\n'
    '    }\n'
    '    return m;\n'
    '  };\n'
    '  auto gc = scansion::GeneticCode::from_table(1);\n'
    '  auto run_cgi = [&](const scansion::BackgroundModel& base_bg,\n'
    '                     const std::vector<const std::vector<uint8_t>*>& ptrs,\n'
    '                     bool rev, bool with_mask, size_t cap) {\n'
    '    std::vector<scansion::LocalGCField> gcs;\n'
    '    std::vector<std::vector<uint64_t>> cm;\n'
    '    for (const auto* sp : ptrs) {\n'
    '      gcs.push_back(make_gc(sp->size(), rev));\n'
    '      cm.push_back(make_asym_mask(sp->size(), rev));\n'
    '    }\n'
    '    scansion::BackgroundModel bg = base_bg;\n'
    '    bg.fit_cgi(ptrs, gcs, with_mask ? &cm : nullptr, cap);\n'
    '    return bg;\n'
    '  };\n'
    '  // Fit base Markov background once so we isolate fit_cgi invariance bit-for-bit\n'
    '  std::vector<scansion::LocalGCField> gcs0;\n'
    '  std::vector<const std::vector<uint8_t>*> fwd_ptrs = {&s1, &s2, &s3, &s4, &s5, &s6, &s7, &s_short};\n'
    '  std::vector<const std::vector<uint8_t>*> rc_ptrs = {&s1_rc, &s2_rc, &s3_rc, &s4_rc, &s5_rc, &s6_rc, &s7_rc, &s_short_rc};\n'
    '  std::vector<const std::vector<uint8_t>*> sw_ptrs = {&s_short, &s7, &s5, &s3, &s1, &s6, &s4, &s2};\n'
    '  for (const auto* sp : fwd_ptrs) gcs0.push_back(make_gc(sp->size(), false));\n'
    '  scansion::BackgroundModel base_bg;\n'
    '  base_bg.fit(fwd_ptrs, gcs0, 3, gc);\n'
    '  auto max_diff = [](const scansion::BackgroundModel& a, const scansion::BackgroundModel& b) {\n'
    '    double d = 0.0;\n'
    '    if (a.cgi_enabled != b.cgi_enabled) return 999.0;\n'
    '    for (int k = 0; k < 2; ++k) {\n'
    '      if (std::isnan(a.cgi_pi[k]) || std::isnan(b.cgi_pi[k])) return 999.0;\n'
    '      d = std::max(d, std::abs(a.cgi_pi[k] - b.cgi_pi[k]));\n'
    '    }\n'
    '    if (a.cgi_llr.size() != b.cgi_llr.size()) return 999.0;\n'
    '    for (size_t g = 0; g < a.cgi_llr.size(); ++g)\n'
    '      for (int k = 0; k < 2; ++k)\n'
    '        for (int x = 0; x < 4; ++x)\n'
    '          for (int y = 0; y < 4; ++y) {\n'
    '            float va = a.cgi_llr[g][k][x][y], vb = b.cgi_llr[g][k][x][y];\n'
    '            if (std::isnan(va) || std::isnan(vb)) return 999.0;\n'
    '            d = std::max(d, double(std::abs(va - vb)));\n'
    '          }\n'
    '    return d;\n'
    '  };\n'
    '  for (size_t cap : {size_t(200000), size_t(300)}) {\n'
    '    for (bool wm : {false, true}) {\n'
    '      auto bg_o = run_cgi(base_bg, fwd_ptrs, false, wm, cap);\n'
    '      auto bg_r = run_cgi(base_bg, rc_ptrs, true, wm, cap);\n'
    '      auto bg_s = run_cgi(base_bg, sw_ptrs, false, wm, cap);\n'
    '      double d_rc = max_diff(bg_o, bg_r);\n'
    '      double d_sw = max_diff(bg_o, bg_s);\n'
    '      if (!bg_o.cgi_enabled || d_rc != 0.0 || d_sw != 0.0) {\n'
    '        std::cerr << "cap=" << cap << " wm=" << wm << " en=" << bg_o.cgi_enabled << " d_rc=" << d_rc << " d_sw=" << d_sw << "\\n";\n'
    '        return 1;\n'
    '      }\n'
    '    }\n'
    '  }\n'
    '  // Check unaligned 5-word popcount across shifts 0..63 against out-of-window decoy bits\n'
    '  // at the 96/97 masked-bit boundary (catches overcounting across word edges).\n'
    '  for (int sh = 0; sh < 64; ++sh) {\n'
    '    const size_t L = 322 + size_t(sh);\n'
    '    const size_t off1 = L - 256; // 66 + sh\n'
    '    for (bool extra : {false, true}) {\n'
    '      std::vector<std::vector<uint8_t>> seqs_v(180);\n'
    '      std::vector<const std::vector<uint8_t>*> ptrs_v(180);\n'
    '      std::vector<scansion::LocalGCField> gfs_v(180);\n'
    '      std::vector<std::vector<uint64_t>> cms_v(180);\n'
    '      for (size_t c = 0; c < 180; ++c) {\n'
    '        seqs_v[c].assign(L, 0);\n'
    '        for (size_t p = 0; p < L; ++p) {\n'
    '          if (c < 10) seqs_v[c][p] = uint8_t((p & 1) ? 2 : 1); // strong CGI (CpG)\n'
    '          else if (c < 30) seqs_v[c][p] = uint8_t((p & 1) ? 1 : 2);\n'
    '          else seqs_v[c][p] = uint8_t((p & 1) ? 3 : 0); // low GC background\n'
    '        }\n'
    '        ptrs_v[c] = &seqs_v[c];\n'
    '        gfs_v[c].n_bins = 1;\n'
    '        gfs_v[c].gc_bin.assign(L, 0);\n'
    '        std::vector<uint64_t> m(((L + 1) + 63) >> 6, 0ULL);\n'
    '        auto setb = [&](size_t idx) { m[idx >> 6] |= (1ULL << (idx & 63)); };\n'
    '        for (size_t p = 0; p < off1; ++p) setb(p);          // forces off0 rejected, tests off1-1 decoy\n'
    '        for (size_t p = 150; p < 244; ++p) setb(p);         // 94 interior bits inside both off0 and off1\n'
    '        setb(off1);                                         // exact first bit of off1 (word w0)\n'
    '        setb(off1 + 255);                                   // exact last bit of off1 (word w0+4 or w0+3)\n'
    '        setb(off1 + 256);                                   // decoy just past off1 (must be masked out)\n'
    '        if (extra) setb(off1 + 1);                          // flips masked from 96 (kept) to 97 (rejected)\n'
    '        cms_v[c] = std::move(m);\n'
    '      }\n'
    '      scansion::BackgroundModel b = base_bg;\n'
    '      b.n_bins = 1;\n'
    '      b.p1 = {base_bg.p1[0]};\n'
    '      b.fit_cgi(ptrs_v, gfs_v, &cms_v, 200000);\n'
    '      if (b.cgi_enabled != (!extra)) {\n'
    '        std::cerr << "popcount boundary failed sh=" << sh << " extra=" << extra << " en=" << b.cgi_enabled << "\\n";\n'
    '        return 1;\n'
    '      }\n'
    '    }\n'
    '  }\n'
    '  // Large fixture (total_k > 32768) exercises OpenMP scan at stride=1,2,3 (parallel EM E-step\n'
    '  // at stride=1,2 where NW >= 32768; stride=3 checks CHUNK_K non-divisor boundary alignment).\n'
    '  auto big = make_seq(256 * 34000 + 173, 0.38);\n'
    '  auto big_rc = scansion::revcomp_seq(big);\n'
    '  scansion::LocalGCField big_gf = make_gc(big.size(), false);\n'
    '  scansion::LocalGCField big_gf_rc = make_gc(big_rc.size(), true);\n'
    '  std::vector<std::vector<uint64_t>> big_cm = {make_asym_mask(big.size(), false)};\n'
    '  std::vector<std::vector<uint64_t>> big_cm_rc = {make_asym_mask(big_rc.size(), true)};\n'
    '  auto digest = [](const scansion::BackgroundModel& m) {\n'
    '    uint64_t h = 14695981039346656037ULL;\n'
    '    auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ULL; };\n'
    '    mix(uint64_t(m.cgi_enabled));\n'
    '    for (int k = 0; k < 2; ++k) mix(std::bit_cast<uint64_t>(m.cgi_pi[k]));\n'
    '    for (size_t g = 0; g < m.cgi_llr.size(); ++g)\n'
    '      for (int k = 0; k < 2; ++k)\n'
    '        for (int x = 0; x < 4; ++x)\n'
    '          for (int y = 0; y < 4; ++y)\n'
    '            mix(uint64_t(std::bit_cast<uint32_t>(m.cgi_llr[g][k][x][y])));\n'
    '    return h;\n'
    '  };\n'
    '  for (size_t cap : {size_t(200000), size_t(30000), size_t(20000)}) {\n'
    '    scansion::BackgroundModel bg_big = base_bg, bg_big_rc = base_bg;\n'
    '    bg_big.fit_cgi({&big}, {big_gf}, &big_cm, cap);\n'
    '    bg_big_rc.fit_cgi({&big_rc}, {big_gf_rc}, &big_cm_rc, cap);\n'
    '    if (!bg_big.cgi_enabled || max_diff(bg_big, bg_big_rc) != 0.0) {\n'
    '      std::cerr << "big RC mismatch cap=" << cap << " en=" << bg_big.cgi_enabled << " d=" << max_diff(bg_big, bg_big_rc) << "\\n";\n'
    '      return 1;\n'
    '    }\n'
    '    std::cout << std::hex << digest(bg_big) << "\\n";\n'
    '  }\n'
    '  return 0;\n'
    '}\n'
)


def _find_cxx() -> str:
    cxx = next((c for c in ("x86_64-conda-linux-gnu-g++", "g++", "clang++") if shutil.which(c)), None)
    if cxx is None:
        pytest.skip("no C++20 compiler found")
    return cxx


def _build_and_run_serial(tmp_path: Path, cxx: str) -> str:
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    src = tmp_path / "chk_cgi_invariance.cpp"
    exe = tmp_path / "chk_cgi_invariance"
    src.write_text(_INVARIANCE_CPP)
    base_flags = ["-O2", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-D_GLIBCXX_ASSERTIONS", f"-I{core_dir}", str(src)]
    subprocess.run([cxx, *base_flags, "-Wno-unknown-pragmas", "-o", str(exe), "-lm"], check=True)
    res_s = subprocess.run([str(exe)], capture_output=True, text=True)
    assert res_s.returncode == 0, f"serial failed:\n{res_s.stderr}"
    return res_s.stdout.strip()


def test_fit_cgi_bit_exact_rc_and_contig_order_invariance(tmp_path: Path):
    """fit_cgi must be bit-exact under RC and contig permutation at stride=1 and stride>1."""
    cxx = _find_cxx()
    out_serial = _build_and_run_serial(tmp_path, cxx)
    assert len(out_serial.splitlines()) == 3


def test_fit_cgi_openmp_matches_serial(tmp_path: Path):
    """4-thread OpenMP fit_cgi digests must match serial bit-for-bit when -fopenmp is supported."""
    cxx = _find_cxx()
    omp_probe_src = tmp_path / "omp_probe.cpp"
    omp_probe_exe = tmp_path / "omp_probe"
    omp_probe_src.write_text("#include <omp.h>\nint main() { return omp_get_max_threads() > 0 ? 0 : 1; }\n")
    omp_probe = subprocess.run(
        [cxx, "-std=c++20", "-fopenmp", str(omp_probe_src), "-o", str(omp_probe_exe)],
        capture_output=True,
        text=True,
    )
    if omp_probe.returncode != 0:
        pytest.skip("compiler does not support -fopenmp")

    out_serial = _build_and_run_serial(tmp_path, cxx)
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    src = tmp_path / "chk_cgi_invariance.cpp"
    exe_omp = tmp_path / "chk_cgi_invariance_omp"
    base_flags = ["-O2", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-D_GLIBCXX_ASSERTIONS", f"-I{core_dir}", str(src)]
    subprocess.run([cxx, *base_flags, "-fopenmp", "-o", str(exe_omp), "-lm"], check=True)
    env = dict(os.environ, OMP_NUM_THREADS="4")
    res_o = subprocess.run([str(exe_omp)], capture_output=True, text=True, env=env)
    assert res_o.returncode == 0, f"omp failed:\n{res_o.stderr}"
    assert res_o.stdout.strip() == out_serial, f"OpenMP mismatch: {res_o.stdout.strip()!r} vs {out_serial!r}"
