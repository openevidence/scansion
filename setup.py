import os
import shutil
import subprocess
import sys
from pathlib import Path
from setuptools import Distribution, setup
from setuptools.command.build_py import build_py as _build_py


class BinaryDistribution(Distribution):
    """Ensure wheels carrying the compiled native C++20 binary carry a platform tag (never py3-none-any)."""
    def has_ext_modules(self):
        return True


def _find_cxx() -> str:
    env_cxx = os.environ.get("CXX")
    if env_cxx and shutil.which(env_cxx):
        return env_cxx
    for cand in ("x86_64-conda-linux-gnu-g++", "g++", "clang++", "c++"):
        path = shutil.which(cand)
        if path:
            return path
    raise RuntimeError("No C++20 compiler found (tried $CXX, g++, clang++, c++).")


def _macos_omp_flags() -> list[str]:
    prefixes: list[Path] = []
    env_p = os.environ.get("OMP_PREFIX") or os.environ.get("LIBOMP_PREFIX")
    if env_p:
        prefixes.append(Path(env_p))
    brew = shutil.which("brew")
    if brew:
        r = subprocess.run([brew, "--prefix", "libomp"], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            prefixes.append(Path(r.stdout.strip()))
    prefixes.extend([Path("/opt/homebrew/opt/libomp"), Path("/usr/local/opt/libomp")])
    for p in prefixes:
        inc, lib = p / "include", p / "lib"
        if (inc / "omp.h").is_file() and lib.is_dir():
            return [
                "-Xpreprocessor", "-fopenmp",
                f"-I{inc}", f"-L{lib}", f"-Wl,-rpath,{lib}", "-lomp",
            ]
    return ["-Xpreprocessor", "-fopenmp", "-lomp"]


def _strip_binary(bin_path: Path) -> None:
    strip_exe = shutil.which("strip")
    if not strip_exe or not bin_path.is_file():
        return
    args = [strip_exe, "-x", str(bin_path)] if sys.platform == "darwin" else [strip_exe, "--strip-unneeded", str(bin_path)]
    subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def _compile_core(src_dir: Path, out_bin: Path) -> None:
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    cxx = _find_cxx()
    main_cpp = src_dir / "main.cpp"
    require_omp = os.environ.get("SCANSION_REQUIRE_OPENMP", "0") == "1"
    flags = ["-O3", "-std=c++20", "-Wall", "-Wextra"]
    if sys.platform.startswith("linux"):
        flags.extend(["-fPIE", "-pie"])
    if os.environ.get("SCANSION_NATIVE", "0") == "1":
        flags.append("-march=native")

    omp_attempts: list[list[str]] = []
    if sys.platform == "darwin":
        omp_attempts.append([cxx, *flags, *_macos_omp_flags(), str(main_cpp), "-o", str(out_bin), "-lm"])
    omp_attempts.append([cxx, *flags, "-fopenmp", str(main_cpp), "-o", str(out_bin), "-lm"])

    errs: list[str] = []
    for cmd_omp in omp_attempts:
        p = subprocess.run(cmd_omp, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if p.returncode == 0:
            _strip_binary(out_bin)
            return
        errs.append(p.stderr)

    if require_omp:
        raise RuntimeError("SCANSION_REQUIRE_OPENMP=1 set, but OpenMP compilation failed:\n" + "\n".join(errs))

    cmd_no_omp = [cxx, *flags, str(main_cpp), "-o", str(out_bin), "-lm"]
    p2 = subprocess.run(cmd_no_omp, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p2.returncode != 0:
        raise RuntimeError("Failed to compile scansion-core:\n" + "\n".join(errs) + "\n" + p2.stderr)
    _strip_binary(out_bin)


class BuildPyWithCore(_build_py):
    def run(self):
        super().run()
        src_core = Path(__file__).resolve().parent / "src" / "scansion" / "_core"
        build_bin = Path(self.build_lib) / "scansion" / "bin" / "scansion-core"
        _compile_core(src_core, build_bin)
        if getattr(self, "editable_mode", False):
            local_bin = Path(__file__).resolve().parent / "src" / "scansion" / "bin" / "scansion-core"
            local_bin.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(build_bin, local_bin)


setup(distclass=BinaryDistribution, cmdclass={"build_py": BuildPyWithCore})
