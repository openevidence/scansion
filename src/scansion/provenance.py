"""Content-addressed Merkle provenance headers and fast annotation/FASTA verification for SCANSION."""
from __future__ import annotations
from dataclasses import dataclass
import gzip, hashlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_RC_B = bytes.maketrans(b"ACGTURYSWKMBDHVNacgturyswkmbdhvn", b"TGCAAYRSWMKVHDBNtgcaayrswmkvhdbn")
_HDR_KEYS = ("##scansion-fasta-merkle", "##scansion-annotation-merkle", "##scansion-provenance-root", "##scansion-model-sha256")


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
        lvl = [hashlib.sha256(b"\x01" + lvl[i] + (lvl[i + 1] if i + 1 < len(lvl) else lvl[i])).digest() for i in range(0, len(lvl), 2)]
    return lvl[0].hex()


def compute_fasta_merkle(fasta_path: str | Path) -> str:
    leaves: List[bytes] = []; chunks: List[bytes] = []; in_rec = False
    def _flush() -> None:
        if not in_rec: return
        raw = b"".join(chunks).upper().replace(b"U", b"T")
        df = hashlib.sha256(raw).digest(); dr = hashlib.sha256(raw.translate(_RC_B)[::-1]).digest()
        leaves.append(hashlib.sha256(b"SCANSION_CTG_V1\x00" + (df if df <= dr else dr)).digest())
    def _handle_line(line: bytes) -> None:
        nonlocal chunks, in_rec
        s = line.strip()
        if not s: return
        if s.startswith(b">"): _flush(); chunks = []; in_rec = True
        else: in_rec = True; chunks.append(b"".join(s.split()))
    opener = gzip.open if str(fasta_path).lower().endswith(".gz") else open
    rem = b""
    with opener(fasta_path, "rb") as fh:
        while True:
            blk = fh.read(1 << 20)
            if not blk: break
            buf = rem + blk
            # Avoid splitting a CRLF pair across chunk boundary
            if buf.endswith(b"\r"):
                rem = b"\r"; buf = buf[:-1]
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
        hashlib.sha256(b"SCANSION_GENE_V1\x00" + f"{ch}\t{st}\t{','.join(f'{s}-{e}' for s, e in exs)}".encode("utf-8", errors="surrogateescape")).digest()
        for ch, st, exs in sorted(recs)
    ])


def compute_annotation_merkle(genes: Sequence[object]) -> str:
    return _ann_merkle_tuples([(str(g.chrom), str(g.strand), tuple((int(s), int(e)) for s, e in g.exons)) for g in genes if g.exons])


def compute_provenance_root(fasta_merkle: str, annotation_merkle: str, model_sha256: str, version: str) -> str:
    return hashlib.sha256(b"SCANSION_PROV_V1\x00" + f"{fasta_merkle}|{annotation_merkle}|{model_sha256}|{version}".encode("ascii")).hexdigest()


def stamp_gff3_provenance(gff3_path: str | Path, *, fasta_merkle: str, annotation_merkle: str, provenance_root: str, model_sha256: str, version: str) -> None:
    p = Path(gff3_path)
    lines = [ln for ln in p.read_text(encoding="utf-8", errors="surrogateescape").splitlines(keepends=True) if not ln.startswith("##scansion-")]
    hdr = [f"##scansion-version {version}\n", f"##scansion-fasta-merkle {fasta_merkle}\n",
           f"##scansion-annotation-merkle {annotation_merkle}\n", f"##scansion-provenance-root {provenance_root}\n",
           f"##scansion-model-sha256 {model_sha256}\n"]
    out = ([lines[0], *hdr, *lines[1:]] if (lines and lines[0].startswith("##gff-version")) else ["##gff-version 3\n", *hdr, *lines])
    p.write_text("".join(out), encoding="utf-8", errors="surrogateescape")


def verify_provenance(gff3_path: str | Path, fasta_path: Optional[str | Path] = None) -> ProvenanceCheckResult:
    hdrs: Dict[str, str] = {}; cds_by_p: Dict[str, Tuple[str, str, List[Tuple[int, int]]]] = {}
    with open(gff3_path, "r", encoding="utf-8", errors="surrogateescape") as fh:
        for ln in fh:
            if ln.startswith("##scansion-"):
                kv = ln.strip().split(None, 1)
                if len(kv) == 2: hdrs[kv[0]] = kv[1].strip()
            elif ln and not ln.startswith("#"):
                cols = ln.rstrip("\r\n").split("\t")
                if len(cols) >= 9 and cols[2] == "CDS":
                    par = next((x[7:] for x in cols[8].split(";") if x.startswith("Parent=")), "")
                    if par:
                        rec = cds_by_p.get(par)
                        if rec is None: cds_by_p[par] = (cols[0], cols[6], [(int(cols[3]), int(cols[4]))])
                        else: rec[2].append((int(cols[3]), int(cols[4])))
    if not all(k in hdrs for k in _HDR_KEYS):
        return ProvenanceCheckResult(False, False, False, False, None, "", "", "", "", "missing_merkle_headers")
    ann_ok = (_ann_merkle_tuples([(ch, st, tuple(sorted(exs))) for ch, st, exs in cds_by_p.values()]) == hdrs["##scansion-annotation-merkle"])
    root_ok = (compute_provenance_root(hdrs["##scansion-fasta-merkle"], hdrs["##scansion-annotation-merkle"], hdrs["##scansion-model-sha256"], hdrs.get("##scansion-version", "")) == hdrs["##scansion-provenance-root"])
    fasta_ok = (compute_fasta_merkle(fasta_path) == hdrs["##scansion-fasta-merkle"]) if fasta_path is not None else None
    ok = ann_ok and root_ok and (fasta_ok is not False)
    return ProvenanceCheckResult(ok, True, ann_ok, root_ok, fasta_ok, hdrs["##scansion-fasta-merkle"], hdrs["##scansion-annotation-merkle"], hdrs["##scansion-provenance-root"], hdrs["##scansion-model-sha256"], "ok" if ok else "merkle_mismatch")
