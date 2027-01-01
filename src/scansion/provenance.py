"""Content-addressed Merkle provenance headers and fast annotation/FASTA verification for SCANSION."""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .io import is_gzip_file, open_text_in, open_text_out

_RC_B = bytes.maketrans(b"ACGTURYSWKMBDHVNacgturyswkmbdhvn", b"TGCAAYRSWMKVHDBNtgcaayrswmkvhdbn")
_HDR_KEYS = (
    "##scansion-fasta-merkle",
    "##scansion-annotation-merkle",
    "##scansion-provenance-root",
    "##scansion-model-sha256",
)
_PRESERVED_PRAGMAS = ("##scansion-genetic-code", "##scansion-gcode")


@dataclass(frozen=True)
class ProvenanceCheckResult:
    ok: bool
    has_headers: bool
    annotation_ok: bool
    root_ok: bool
    fasta_ok: Optional[bool]
    fasta_merkle: str
    annotation_merkle: str
    provenance_root: str
    model_sha256: str
    detail: str = ""


def merkle_root(leaves: Sequence[bytes]) -> str:
    if not leaves:
        return hashlib.sha256(b"SCANSION_MERKLE_EMPTY_V1").hexdigest()
    lvl = sorted(leaves)
    while len(lvl) > 1:
        lvl = [
            hashlib.sha256(b"\x01" + lvl[i] + (lvl[i + 1] if i + 1 < len(lvl) else lvl[i])).digest()
            for i in range(0, len(lvl), 2)
        ]
    return lvl[0].hex()


def compute_fasta_merkle(fasta_path: str | Path) -> str:
    p = Path(fasta_path)
    if p.is_dir():
        raise IsADirectoryError(f"Expected FASTA file, got directory: {p}")
    if not p.is_file():
        raise FileNotFoundError(f"FASTA file not found: {p}")
    if str(p).lower().endswith(".gz") and p.stat().st_size > 0 and not is_gzip_file(p):
        raise ValueError(f"Invalid or corrupt gzip FASTA: {p}")
    leaves: List[bytes] = []
    chunks: List[bytes] = []
    in_rec = False
    _u2t = bytes(84 if (c in (85, 117)) else (c - 32 if 97 <= c <= 122 else c) for c in range(256))

    def _flush() -> None:
        if not in_rec:
            return
        raw_ba = bytearray()
        for ch_b in chunks:
            raw_ba.extend(ch_b.translate(_u2t))
        chunks.clear()
        hf = hashlib.sha256()
        for off in range(0, len(raw_ba), 4194304):
            hf.update(memoryview(raw_ba)[off : off + 4194304])
        df = hf.digest()
        hr = hashlib.sha256()
        for off in range(len(raw_ba), 0, -4194304):
            lo = max(0, off - 4194304)
            hr.update(bytes(memoryview(raw_ba)[lo:off]).translate(_RC_B)[::-1])
        dr = hr.digest()
        del raw_ba
        leaves.append(hashlib.sha256(b"SCANSION_CTG_V1\x00" + (df if df <= dr else dr)).digest())

    def _handle_line(line: bytes) -> None:
        nonlocal chunks, in_rec
        s = line.strip()
        if not s:
            return
        if s.startswith(b">"):
            _flush()
            chunks = []
            in_rec = True
        else:
            in_rec = True
            chunks.append(b"".join(s.split()))

    opener = gzip.open if is_gzip_file(p) else open
    rem = b""
    with opener(p, "rb") as fh:
        while True:
            blk = fh.read(1 << 20)
            if not blk:
                break
            buf = rem + blk
            if buf.endswith(b"\r"):
                rem = b"\r"
                buf = buf[:-1]
            else:
                rem = b""
            buf = buf.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            parts = buf.split(b"\n")
            rem = parts.pop() + rem
            for ln in parts:
                _handle_line(ln)
    if rem:
        for ln in rem.replace(b"\r\n", b"\n").replace(b"\r", b"\n").split(b"\n"):
            _handle_line(ln)
    _flush()
    return merkle_root(leaves)


def _ann_merkle_tuples(recs: Sequence[Tuple[str, str, Tuple[Tuple[int, int], ...]]]) -> str:
    return merkle_root([
        hashlib.sha256(
            b"SCANSION_GENE_V1\x00"
            + f"{ch}\t{st}\t{','.join(f'{s}-{e}' for s, e in exs)}".encode("utf-8", errors="surrogateescape")
        ).digest()
        for ch, st, exs in sorted(recs)
    ])


def _canonical_feature_leaf(cols: List[str]) -> bytes:
    """Hash all 9 GFF3 columns (chrom, source, ftype, start, end, score, strand, phase, sorted attributes)."""
    attrs = ";".join(sorted(tok.strip() for tok in cols[8].rstrip(";").split(";") if tok.strip()))
    canon = "\t".join([cols[0], cols[1], cols[2], cols[3], cols[4], cols[5], cols[6], cols[7], attrs])
    return hashlib.sha256(b"SCANSION_FEAT_V1\x00" + canon.encode("utf-8", errors="surrogateescape")).digest()


def compute_gff3_feature_merkle(lines: Sequence[str]) -> str:
    leaves: List[bytes] = []
    for ln in lines:
        if not ln or ln.startswith("#"):
            continue
        cols = ln.rstrip("\r\n").split("\t")
        if len(cols) >= 9:
            leaves.append(_canonical_feature_leaf(cols))
    return merkle_root(leaves)


def compute_integrity_sig(provenance_root: str, feature_merkle: str, gcode_tag: str = "") -> str:
    payload = f"{provenance_root}|{feature_merkle}|{gcode_tag}".encode("utf-8", errors="surrogateescape")
    return hashlib.sha256(b"SCANSION_INT_V1\x00" + payload).hexdigest()


def compute_annotation_merkle(genes: Sequence[object]) -> str:
    return _ann_merkle_tuples([
        (str(g.chrom), str(g.strand), tuple((int(s), int(e)) for s, e in g.exons))
        for g in genes
        if g.exons
    ])


def compute_provenance_root(fasta_merkle: str, annotation_merkle: str, model_sha256: str, version: str) -> str:
    return hashlib.sha256(
        b"SCANSION_PROV_V1\x00" + f"{fasta_merkle}|{annotation_merkle}|{model_sha256}|{version}".encode("ascii")
    ).hexdigest()


def stamp_gff3_provenance(
    gff3_path: str | Path,
    *,
    fasta_merkle: str,
    annotation_merkle: str,
    provenance_root: str,
    model_sha256: str,
    version: str,
) -> None:
    with open_text_in(gff3_path) as fh:
        raw_lines = fh.readlines()
    gcode_val = ""
    kept_lines: List[str] = []
    for ln in raw_lines:
        if ln.startswith(_PRESERVED_PRAGMAS):
            kept_lines.append(ln if ln.endswith("\n") else ln + "\n")
            kv = ln.strip().split(None, 1)
            if len(kv) == 2 and kv[0] == "##scansion-genetic-code":
                gcode_val = kv[1].strip()
        elif not ln.startswith("##scansion-"):
            kept_lines.append(ln)
    feat_merkle = compute_gff3_feature_merkle(kept_lines)
    int_sig = compute_integrity_sig(provenance_root, feat_merkle, gcode_val)
    hdr = [
        f"##scansion-version {version}\n",
        f"##scansion-fasta-merkle {fasta_merkle}\n",
        f"##scansion-annotation-merkle {annotation_merkle}\n",
        f"##scansion-feature-merkle {feat_merkle}\n",
        f"##scansion-provenance-root {provenance_root}\n",
        f"##scansion-integrity-sig {int_sig}\n",
        f"##scansion-model-sha256 {model_sha256}\n",
    ]
    out = (
        [kept_lines[0], *hdr, *kept_lines[1:]]
        if (kept_lines and kept_lines[0].startswith("##gff-version"))
        else ["##gff-version 3\n", *hdr, *kept_lines]
    )
    with open_text_out(gff3_path) as out_f:
        out_f.write("".join(out))


def refresh_gff3_feature_integrity(lines: List[str]) -> List[str]:
    """Update `##scansion-feature-merkle` & `##scansion-integrity-sig` in-place after authorized post-hoc `.pbx` attachment."""
    hdrs: Dict[str, str] = {}
    for ln in lines:
        if ln.startswith("##scansion-"):
            kv = ln.strip().split(None, 1)
            if len(kv) == 2:
                hdrs[kv[0]] = kv[1].strip()
    if "##scansion-provenance-root" not in hdrs:
        return lines
    feat_merkle = compute_gff3_feature_merkle(lines)
    int_sig = compute_integrity_sig(
        hdrs["##scansion-provenance-root"],
        feat_merkle,
        hdrs.get("##scansion-genetic-code", ""),
    )
    updated: List[str] = []
    saw_feat = False
    saw_sig = False
    for ln in lines:
        if ln.startswith("##scansion-feature-merkle "):
            updated.append(f"##scansion-feature-merkle {feat_merkle}\n")
            saw_feat = True
        elif ln.startswith("##scansion-integrity-sig "):
            updated.append(f"##scansion-integrity-sig {int_sig}\n")
            saw_sig = True
        else:
            updated.append(ln)
            if ln.startswith("##scansion-annotation-merkle ") and not saw_feat:
                updated.append(f"##scansion-feature-merkle {feat_merkle}\n")
                saw_feat = True
            elif ln.startswith("##scansion-provenance-root ") and not saw_sig:
                updated.append(f"##scansion-integrity-sig {int_sig}\n")
                saw_sig = True
    return updated


def verify_provenance(gff3_path: str | Path, fasta_path: Optional[str | Path] = None) -> ProvenanceCheckResult:
    hdrs: Dict[str, str] = {}
    cds_by_p: Dict[str, Tuple[str, str, List[Tuple[int, int]]]] = {}
    feat_leaves: List[bytes] = []
    try:
        with open_text_in(gff3_path) as fh:
            for ln in fh:
                if ln.startswith("##scansion-"):
                    kv = ln.strip().split(None, 1)
                    if len(kv) == 2:
                        hdrs[kv[0]] = kv[1].strip()
                elif ln and not ln.startswith("#"):
                    cols = ln.rstrip("\r\n").split("\t")
                    if len(cols) >= 9:
                        feat_leaves.append(_canonical_feature_leaf(cols))
                        if cols[2] == "CDS":
                            par = next((x[7:] for x in cols[8].split(";") if x.startswith("Parent=")), "")
                            if par:
                                rec = cds_by_p.get(par)
                                if rec is None:
                                    cds_by_p[par] = (cols[0], cols[6], [(int(cols[3]), int(cols[4]))])
                                else:
                                    rec[2].append((int(cols[3]), int(cols[4])))
    except ValueError as exc:
        return ProvenanceCheckResult(False, False, False, False, None, "", "", "", "", str(exc))

    if not all(k in hdrs for k in _HDR_KEYS):
        return ProvenanceCheckResult(False, False, False, False, None, "", "", "", "", "missing_merkle_headers")

    ver_parts = [int(p) for p in hdrs.get("##scansion-version", "").split(".")[:2] if p.isdigit()]
    require_v21_sig = (
        (len(ver_parts) >= 2 and (ver_parts[0], ver_parts[1]) >= (2, 1))
        or ("##scansion-feature-merkle" in hdrs)
        or ("##scansion-integrity-sig" in hdrs)
    )
    if require_v21_sig and not ("##scansion-feature-merkle" in hdrs and "##scansion-integrity-sig" in hdrs):
        return ProvenanceCheckResult(False, False, False, False, None, "", "", "", "", "missing_merkle_headers")

    ann_ok = (
        _ann_merkle_tuples([(ch, st, tuple(sorted(exs))) for ch, st, exs in cds_by_p.values()])
        == hdrs["##scansion-annotation-merkle"]
    )
    if require_v21_sig:
        obs_feat = merkle_root(feat_leaves)
        if obs_feat != hdrs["##scansion-feature-merkle"]:
            ann_ok = False
        exp_sig = compute_integrity_sig(
            hdrs["##scansion-provenance-root"],
            obs_feat,
            hdrs.get("##scansion-genetic-code", ""),
        )
        if exp_sig != hdrs["##scansion-integrity-sig"]:
            ann_ok = False

    root_ok = (
        compute_provenance_root(
            hdrs["##scansion-fasta-merkle"],
            hdrs["##scansion-annotation-merkle"],
            hdrs["##scansion-model-sha256"],
            hdrs.get("##scansion-version", ""),
        )
        == hdrs["##scansion-provenance-root"]
    )
    fasta_ok = (compute_fasta_merkle(fasta_path) == hdrs["##scansion-fasta-merkle"]) if fasta_path is not None else None
    ok = ann_ok and root_ok and (fasta_ok is not False)
    return ProvenanceCheckResult(
        ok,
        True,
        ann_ok,
        root_ok,
        fasta_ok,
        hdrs["##scansion-fasta-merkle"],
        hdrs["##scansion-annotation-merkle"],
        hdrs["##scansion-provenance-root"],
        hdrs["##scansion-model-sha256"],
        "ok" if ok else "merkle_mismatch",
    )
