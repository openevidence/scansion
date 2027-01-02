"""SCANSION v2.1.1: strand and network concurrency follow from the thread count and the memory available, and never change
a result."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import scansion
from scansion.api import _locate_core_binary

CORE = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
CODONS = ["GCT", "GAA", "CTG", "AAA", "GGT", "TCC", "CAG", "ATC", "TTC", "GAC",
          "CCG", "GTG", "TAC", "AAC", "CGT", "ACC", "GCG", "GAT", "CTC", "AAG"]
GIB = 1 << 30


def _chromosome(n_bp: int, seed: int, every: int = 20_000) -> str:
    """Random DNA with one two-exon gene every `every` bases, alternating strands."""
    rng = np.random.default_rng(seed)
    seq = np.frombuffer(b"ACGT", dtype=np.uint8)[rng.integers(0, 4, size=n_bp)].copy()
    for i, at in enumerate(range(every // 2, n_bp - 6_000, every)):
        g = ("GCCACCATG" + "".join(rng.choice(CODONS, size=150)) + "GTAAGT" + "".join(rng.choice(list("ACGT"), size=60))
             + "CTAACTTTTTTTTCCTTTCAG" + "".join(rng.choice(CODONS, size=170)) + "TAA")
        if i % 2:
            g = g.translate(str.maketrans("ACGT", "TGCA"))[::-1]
        seq[at:at + len(g)] = np.frombuffer(g.encode(), dtype=np.uint8)
    return seq.tobytes().decode()


def _run_cpp(tmp_path: Path, name: str, body: str, *args: str) -> list[tuple[int, ...]]:
    cxx = shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no C++ compiler")
    src, exe = tmp_path / f"{name}.cpp", tmp_path / name
    src.write_text(f'#include "engine.hpp"\n#include <cstdio>\nusing namespace scansion;\nint main(int argc, char** argv) {{ (void)argc; (void)argv;\n{body}\n}}\n', encoding="utf-8")
    subprocess.run([cxx, "-O1", "-std=c++20", f"-I{CORE}", str(src), "-o", str(exe), "-lm", "-lpthread"], check=True)
    out = subprocess.run([str(exe), *args], capture_output=True, text=True, check=True).stdout
    return [tuple(map(int, ln.split())) for ln in out.splitlines()]


def test_stream_slots_follow_threads_and_memory(tmp_path: Path):
    """Eight threads hold four resident tiles in all, as the single chain of v2.1.0 did, but over both strands. More
    threads open more strands, and little memory closes them again."""
    got = _run_cpp(tmp_path, "slots", r"""
    const size_t G = size_t(1) << 30;
    for (auto [n, t, m] : {std::tuple<size_t, size_t, size_t>{2, 8, 64 * G}, {2, 60, 64 * G}, {46, 60, 64 * G}, {6, 32, 64 * G},
                           {46, 60, 2 * G}, {2, 1, 64 * G}, {2, 60, 0}, {0, 8, 0}}) {
        auto s = plan_stream_slots(n, t, m);
        std::printf("%zu %zu\n", s.strands, s.resident);
    }""")
    assert got == [(2, 2), (2, 8), (15, 2), (6, 2), (5, 2), (1, 2), (1, 2), (1, 2)]


def test_network_workers_follow_threads_jobs_and_memory(tmp_path: Path):
    got = _run_cpp(tmp_path, "workers", r"""
    const size_t G = size_t(1) << 30, W = 100000000;
    for (auto [t, j, m] : {std::tuple<size_t, size_t, size_t>{8, 64, 64 * G}, {60, 64, 64 * G}, {60, 5, 64 * G}, {60, 64, 2 * G}, {60, 64, 0}})
        std::printf("%d\n", plan_network_workers(t, j, m, W));""")
    assert got == [(8,), (23,), (5,), (5,), (1,)]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="cgroups")
def test_available_memory_is_the_tightest_of_system_and_cgroup_limits(tmp_path: Path):
    def tree(name: str, files: dict[str, str]) -> str:
        for rel, txt in files.items():
            p = tmp_path / name / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(txt)
        (tmp_path / name).mkdir(exist_ok=True)
        return str(tmp_path / name)

    mem = {"proc/meminfo": f"MemTotal: {64 * GIB // 1024} kB\nMemAvailable:   {50 * GIB // 1024} kB\n"}
    v2, v1 = "sys/fs/cgroup/", "sys/fs/cgroup/memory/"
    roots = [
        # no cgroup; v2 with the limit on the parent; v2 unlimited; v1; nothing readable
        tree("plain", mem),
        tree("v2", {**mem, "proc/self/cgroup": "0::/pod/app\n", v2 + "pod/app/memory.max": "max\n", v2 + "pod/app/memory.current": "1\n",
                    v2 + "pod/memory.max": f"{8 * GIB}\n", v2 + "pod/memory.current": f"{5 * GIB}\n",
                    v2 + "pod/memory.stat": f"anon 7\ninactive_file {GIB}\n"}),
        tree("v2max", {**mem, "proc/self/cgroup": "0::/\n", v2 + "memory.max": "max\n", v2 + "memory.current": "1\n"}),
        tree("v1", {**mem, "proc/self/cgroup": "5:cpu:/x\n4:memory:/j\n", v1 + "j/memory.limit_in_bytes": f"{6 * GIB}\n",
                    v1 + "j/memory.usage_in_bytes": f"{2 * GIB}\n", v1 + "j/memory.stat": "total_inactive_file 0\n"}),
        tree("none", {}),
    ]
    got = _run_cpp(tmp_path, "ram", r"""for (int i = 1; i < argc; ++i) std::printf("%zu\n", avail_ram_bytes(argv[i]));""", *roots)
    assert got == [(50 * GIB,), (4 * GIB,), (50 * GIB,), (4 * GIB,), (2 * GIB,)]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc")
def test_network_uses_the_default_thread_count_when_none_is_given(tmp_path: Path, monkeypatch):
    """Without --threads the network follows OpenMP's default. v2.1.0 always started 8 threads."""
    fa = tmp_path / "g.fa"
    fa.write_text(f">c\n{_chromosome(400_000, 2111, 5_000)}\n")
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    core, peak, stop = _locate_core_binary().resolve(), [0], threading.Event()

    def watch() -> None:
        while not stop.is_set():
            for p in Path("/proc").glob("[0-9]*"):
                try:
                    if os.readlink(p / "exe") == str(core) and str(tmp_path) in (p / "cmdline").read_text():
                        peak[0] = max(peak[0], len(os.listdir(p / "task")))
                except OSError:
                    pass
            time.sleep(0.01)

    th = threading.Thread(target=watch)
    th.start()
    try:
        scansion.annotate(fa, tmp_path / "g.gff3", model="universal", quiet=True)
    finally:
        stop.set()
        th.join()
    # A few threads of a finished team can still be exiting while the next one starts, so the peak may pass 3
    assert 3 <= peak[0] < 8


def test_long_chromosome_is_identical_at_every_thread_count(tmp_path: Path):
    """A 25 Mb chromosome decodes its two strands on one chain at 1 thread and side by side above."""
    fa = tmp_path / "chr.fa"
    fa.write_text(f">chr\n{_chromosome(25_000_000, 2112)}\n")
    shas = set()
    for t in ((1, 8, 16, 60) if (os.cpu_count() or 4) >= 16 else (1, 8, 16)):
        r = scansion.annotate(fa, tmp_path / f"{t}.gff3", model="ab-initio", threads=t, quiet=True)
        assert len(r.genes) >= 1000
        body = [ln for ln in (tmp_path / f"{t}.gff3").read_text().splitlines() if not ln.startswith("#")]
        shas.add(hashlib.sha256("\n".join(body).encode()).hexdigest())
    assert len(shas) == 1
