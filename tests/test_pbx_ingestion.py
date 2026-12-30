"""Self-contained CI test suite for zero-dependency PBX1 v1 (.pbx) ingestion in SCANSION."""

from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import struct
import threading
import zlib
from pathlib import Path

import numpy as np
import pytest

import scansion
from scansion.cli import main as cli_main


def _shuffle(arr: np.ndarray) -> bytes:
    raw = np.ascontiguousarray(arr).view(np.uint8)
    w = arr.dtype.itemsize
    if w == 1:
        return raw.tobytes()
    return np.ascontiguousarray(raw.reshape(-1, w).T).tobytes()


def _write_synthetic_pbx(path: Path, gene_ids, gene_names, mat_dense: np.ndarray) -> Path:
    """Build a valid, CRC-32-verified PBX1 v1 file using only stdlib + numpy."""
    from scansion._pbx import CODEC_DEFLATE, HEADER_LENGTH, MAGIC, VERSION
    n_cells, n_genes = mat_dense.shape
    lut = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 10.0], dtype=np.float32)
    lut_map = {float(v): i for i, v in enumerate(lut)}

    # Encode deflate-raw gene shard (pure stdlib zlib, zero zstd!)
    sizes = np.zeros(n_genes, dtype=np.uint32)
    gaps_list, codes_list, esc_list = [], [], []
    prev_idx = 0
    for g in range(n_genes):
        col = mat_dense[:, g]
        nz = np.flatnonzero(col != 0)
        sizes[g] = len(nz)
        if len(nz):
            gaps = np.empty(len(nz), dtype=np.uint16)
            gaps[0] = (int(nz[0]) - prev_idx) & 0xFFFF
            if len(nz) > 1:
                gaps[1:] = np.diff(nz)
            prev_idx = int(nz[-1])
            gaps_list.append(gaps)
            for v in col[nz]:
                fv = float(v)
                if fv in lut_map:
                    codes_list.append(lut_map[fv])
                else:
                    codes_list.append(255)
                    esc_list.append(fv)
    all_gaps = np.concatenate(gaps_list) if gaps_list else np.zeros(0, dtype=np.uint16)
    all_codes = np.array(codes_list, dtype=np.uint8)
    all_esc = np.array(esc_list, dtype=np.float32)
    shard_raw = _shuffle(sizes) + _shuffle(all_gaps) + all_codes.tobytes() + (_shuffle(all_esc) if len(all_esc) else b"")
    co = zlib.compressobj(level=6, wbits=-15)
    shard_packed = co.compress(shard_raw) + co.flush()
    shard_crc = zlib.crc32(shard_packed) & 0xFFFFFFFF

    # Pack blocks: gene/id, gene/name, gene/detected
    data_chunks = []
    blocks = []
    off = 0

    def _add_block(name: str, raw_b: bytes, arr_spec: dict) -> None:
        nonlocal off
        cobj = zlib.compressobj(level=6, wbits=-15)
        pk = cobj.compress(raw_b) + cobj.flush()
        blocks.append({
            "name": name, "offset": off, "size": len(pk), "raw": len(raw_b),
            "codec": CODEC_DEFLATE, "crc": zlib.crc32(pk) & 0xFFFFFFFF,
            "arrays": [arr_spec],
        })
        data_chunks.append(pk)
        off += len(pk)

    gid_b = "\n".join(gene_ids).encode("utf-8")
    _add_block("gene/id", gid_b, {"name": "id", "dtype": "utf8", "shape": [n_genes], "at": 0, "bytes": len(gid_b)})
    gnm_b = "\n".join(gene_names).encode("utf-8")
    _add_block("gene/name", gnm_b, {"name": "name", "dtype": "utf8", "shape": [n_genes], "at": 0, "bytes": len(gnm_b)})
    det_arr = (mat_dense > 0).sum(axis=0).astype("<u4")
    det_b = det_arr.tobytes()
    _add_block("gene/detected", det_b, {"name": "detected", "dtype": "u32", "shape": [n_genes], "at": 0, "bytes": len(det_b)})

    shard_off = off
    data_chunks.append(shard_packed)
    off += len(shard_packed)

    directory = {
        "meta": {"title": "synthetic_ci_canary", "species": "test"},
        "blocks": blocks,
        "counts": {
            "dictionary": base64.b64encode(lut.tobytes()).decode("ascii"),
            "genes": {
                "start": [0, n_genes], "offset": [shard_off], "size": [len(shard_packed)],
                "raw": [len(shard_raw)], "values": [int(all_codes.size)],
                "index_width": 2, "codec": CODEC_DEFLATE, "crc": [shard_crc],
            },
        },
    }
    dir_raw = json.dumps(directory).encode("utf-8")
    cobj = zlib.compressobj(level=6, wbits=-15)
    dir_pk = cobj.compress(dir_raw) + cobj.flush()
    dir_crc = zlib.crc32(dir_pk) & 0xFFFFFFFF

    dir_off = HEADER_LENGTH
    data_off = dir_off + len(dir_pk)
    file_len = data_off + off
    hdr_wo_crc = struct.pack(
        "<8sHHIQIIIIIIQI",
        MAGIC, VERSION, 0, 0, n_cells, n_genes,
        dir_off, len(dir_pk), len(dir_raw), dir_crc,
        data_off, file_len, data_off,
    )
    hdr_crc = zlib.crc32(hdr_wo_crc) & 0xFFFFFFFF
    hdr = hdr_wo_crc + struct.pack("<I", hdr_crc)
    assert len(hdr) == HEADER_LENGTH
    path.write_bytes(hdr + dir_pk + b"".join(data_chunks))
    return path


def test_pbx_local_http_range_crc32_tamper_and_counts_parity(tmp_path: Path):
    """PBX1 v1 reader must verify CRC-32, match dense counts & gene/detected bit-exact, and stream over HTTP Range."""
    from scansion._pbx import PbxError, is_pbx_source
    from scansion.pbx import load_pbx_expression
    mat = np.array([
        [1.0, 0.0, 7.5, 0.0],
        [2.0, 0.0, 0.0, 5.0],
        [0.0, 0.0, 10.0, 1.0],
        [3.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 2.0, 12.25],
    ], dtype=np.float32)
    pbx_p = _write_synthetic_pbx(tmp_path / "toy.pbx", ["ENSG001", "ENSG002", "ENSG003", "ENSG004"], ["g1", "g2", "g3", "g4"], mat)
    assert is_pbx_source(pbx_p)

    # 1. Local path parity (counts, cells_expressed, escape float values, gene/detected)
    sm = load_pbx_expression(pbx_p)
    assert sm.n_cells == 5 and sm.n_genes == 4
    assert np.allclose(sm.counts, mat.sum(axis=0))
    assert np.array_equal(sm.cells_expressed, (mat > 0).sum(axis=0))
    assert sm.detected is not None and np.array_equal(sm.detected.astype(np.int64), sm.cells_expressed)

    # 2. HTTP Range URL streaming parity via local stdlib http.server
    raw_bytes = pbx_p.read_bytes()

    class _RangeHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            rng = self.headers.get("Range", "")
            if rng.startswith("bytes="):
                a, b = rng[6:].split("-")
                lo, hi = int(a), min(len(raw_bytes) - 1, int(b))
                chunk = raw_bytes[lo : hi + 1]
                self.send_response(206)
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw_bytes)))
                self.end_headers()
                self.wfile.write(raw_bytes)
        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), _RangeHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{srv.server_port}/toy.pbx"
        assert is_pbx_source(url)
        sm_url = load_pbx_expression(url)
        assert np.allclose(sm_url.counts, sm.counts)
        assert np.array_equal(sm_url.cells_expressed, sm.cells_expressed)
    finally:
        srv.shutdown()
        srv.server_close()

    # 3. CRC-32 tamper detection -> PbxError
    bad_p = tmp_path / "tampered.pbx"
    b = bytearray(raw_bytes)
    b[-5] ^= 0xFF
    bad_p.write_bytes(bytes(b))
    with pytest.raises(PbxError):
        load_pbx_expression(bad_p)


def test_pbx_annotate_gff3_predict_genes_cli_and_backward_compat(tmp_path: Path):
    """annotate_with_pbx, predict_genes(..., pbx=...), and CLI annotate-pbx/--pbx must preserve coordinates & backward compat."""
    from scansion.pbx import annotate_with_pbx
    mat = np.array([
        [2.0, 0.0, 5.0],
        [3.0, 0.0, 0.0],
        [1.0, 0.0, 10.0],
        [0.0, 0.0, 0.0],
    ], dtype=np.float32)
    pbx_p = _write_synthetic_pbx(tmp_path / "atlas.pbx", ["ID_A", "ID_B", "ID_C"], ["gene_0001", "gene_0002", "gene_0003"], mat)

    # Standalone GFF3 annotation via annotate_with_pbx & CLI annotate-pbx
    in_gff = tmp_path / "pred.gff3"
    in_gff.write_text(
        "##gff-version 3\n"
        "chr1\tSCANSION\tgene\t101\t900\t45.00\t+\t.\tID=gene_0001\n"
        "chr1\tSCANSION\tCDS\t101\t900\t45.00\t+\t0\tID=gene_0001.cds1;Parent=gene_0001.t1\n"
        "chr1\tSCANSION\tgene\t1201\t2000\t38.00\t-\t.\tID=gene_0002\n"
        "chr1\tSCANSION\tCDS\t1201\t2000\t38.00\t-\t0\tID=gene_0002.cds1;Parent=gene_0002.t1\n"
        "chr1\tSCANSION\tgene\t2501\t3300\t52.00\t+\t.\tID=custom_g3\n"
        "chr1\tSCANSION\tCDS\t2501\t3300\t52.00\t+\t0\tID=custom_g3.cds1;Parent=custom_g3.t1\n",
        encoding="utf-8",
    )
    out_gff = tmp_path / "pred_pbx.gff3"
    vr = annotate_with_pbx(in_gff, pbx_p, gene_id_map={"custom_g3": "ID_C"}, output_gff3=out_gff)
    assert vr.n_predicted == 3 and vr.n_matched == 3 and vr.n_expressed == 2
    txt = out_gff.read_text(encoding="utf-8")
    assert "ID=gene_0001;pbx_gene=gene_0001;pbx_counts=6;pbx_cells=3;pbx_frac=0.750000" in txt
    assert "ID=custom_g3;pbx_gene=gene_0003;pbx_counts=15;pbx_cells=2;pbx_frac=0.500000" in txt

    # CLI annotate-pbx roundtrip
    out_cli = tmp_path / "pred_cli.gff3"
    assert cli_main(["annotate-pbx", str(in_gff), "--pbx", str(pbx_p), "-o", str(out_cli)]) == 0
    assert "pbx_counts=6" in out_cli.read_text(encoding="utf-8")

    # predict_genes(..., pbx=...) & exact backward-compat with pbx=None (0 coordinate/score drift!)
    rng = np.random.default_rng(2109)
    sense = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if (a + b + c) not in ("TAA", "TAG", "TGA")]
    lp = rng.normal(0.0, 0.6, size=len(sense))
    cp = np.exp(lp - lp.max()); cp /= cp.sum()
    def _rd(n): return "".join(rng.choice(list("ACGT"), size=n))
    def _orf(): return "AGGAGGAAATAATG" + "".join(sense[k] for k in rng.choice(len(sense), size=260, p=cp)) + "TAA"
    host = "".join(_rd(500) + _orf() for _ in range(40)) + _rd(500)
    r_base = scansion.predict_genes({"ctg1": host}, threads=2, model="ab-initio")
    r_pbx  = scansion.predict_genes({"ctg1": host}, threads=2, model="ab-initio", pbx=pbx_p)
    assert r_base.pbx_validation is None
    assert r_pbx.pbx_validation is not None
    assert [(g.chrom, g.strand, g.exons, g.score) for g in r_base.genes] == [(g.chrom, g.strand, g.exons, g.score) for g in r_pbx.genes]


def test_pbx_hardening_oob_cells_zstd_http_case_and_gff_escaping(tmp_path: Path, monkeypatch):
    """Prove OOB uint32 gap -> PbxError, cells-only zstd without zstd -> PbxError, uppercase HTTP://, and GFF3 escaping + exact large count formatting."""
    import base64, http.server, json, struct, threading, zlib
    import scansion.pbx as pbx_mod
    from scansion._pbx import CODEC_DEFLATE, CODEC_ZSTD, HEADER_LENGTH, MAGIC, VERSION, PbxError

    def _pack_pbx_v1(out_p: Path, n_cells: int, gene_ids: list[str], gene_names: list[str], counts_dict: dict, payload_bytes: bytes = b"") -> Path:
        blocks = []; chunks = []; off = 0
        def _add(nm, raw_b, spec):
            nonlocal off
            co = zlib.compressobj(level=6, wbits=-15)
            pk = co.compress(raw_b) + co.flush()
            blocks.append({"name": nm, "offset": off, "size": len(pk), "raw": len(raw_b), "codec": CODEC_DEFLATE, "crc": zlib.crc32(pk) & 0xFFFFFFFF, "arrays": [spec]})
            chunks.append(pk); off += len(pk)
        gid_b = "\n".join(gene_ids).encode("utf-8")
        _add("gene/id", gid_b, {"name": "id", "dtype": "utf8", "shape": [len(gene_ids)], "at": 0, "bytes": len(gid_b)})
        gnm_b = "\n".join(gene_names).encode("utf-8")
        _add("gene/name", gnm_b, {"name": "name", "dtype": "utf8", "shape": [len(gene_names)], "at": 0, "bytes": len(gnm_b)})
        if payload_bytes:
            for k in ("genes", "cells"):
                if k in counts_dict: counts_dict[k]["offset"] = [off]
            chunks.append(payload_bytes); off += len(payload_bytes)
        dir_raw = json.dumps({"meta": {"title": "pbx_hardening"}, "blocks": blocks, "counts": counts_dict}).encode("utf-8")
        co = zlib.compressobj(level=6, wbits=-15)
        dir_pk = co.compress(dir_raw) + co.flush()
        dir_off = HEADER_LENGTH; data_off = dir_off + len(dir_pk); file_len = data_off + off
        hdr_wo = struct.pack("<8sHHIQIIIIIIQI", MAGIC, VERSION, 0, 0, n_cells, len(gene_ids),
                             dir_off, len(dir_pk), len(dir_raw), zlib.crc32(dir_pk) & 0xFFFFFFFF, data_off, file_len, data_off)
        out_p.write_bytes(hdr_wo + struct.pack("<I", zlib.crc32(hdr_wo) & 0xFFFFFFFF) + dir_pk + b"".join(chunks))
        return out_p

    # 1. Corrupt uint32 OOB gap (0xFFFFFFFF) in gene shard -> PbxError!
    lut = np.array([1.0], dtype="<f4")
    oob_raw = np.array([1, 0], dtype="<u4").tobytes() + np.array([0xFFFFFFFF], dtype="<u4").tobytes() + np.array([0], dtype="<u1").tobytes()
    co = zlib.compressobj(level=6, wbits=-15); oob_pk = co.compress(oob_raw) + co.flush()
    oob_p = _pack_pbx_v1(
        tmp_path / "oob.pbx", 4, ["G1", "G2"], ["g1", "g2"],
        {"dictionary": base64.b64encode(lut.tobytes()).decode("ascii"),
         "genes": {"start": [0, 2], "size": [len(oob_pk)], "raw": [len(oob_raw)], "values": [1],
                   "index_width": 4, "codec": CODEC_DEFLATE, "crc": [zlib.crc32(oob_pk) & 0xFFFFFFFF]}},
        oob_pk,
    )
    with pytest.raises(PbxError, match="Out-of-bounds"):
        pbx_mod.load_pbx_expression(oob_p)

    # 2. Cells-only zstd .pbx with _has_zstd()==False -> PbxError (NEVER silent all-zeros!)
    fake_zstd = b"\x28\xb5\x2f\xfd\x00\x00\x00\x00"
    cz_p = _pack_pbx_v1(
        tmp_path / "cells_zstd.pbx", 3, ["G1", "G2"], ["g1", "g2"],
        {"dictionary": base64.b64encode(lut.tobytes()).decode("ascii"),
         "cells": {"start": [0, 3], "size": [len(fake_zstd)], "raw": [16], "values": [1],
                   "index_width": 2, "codec": CODEC_ZSTD, "crc": [zlib.crc32(fake_zstd) & 0xFFFFFFFF]}},
        fake_zstd,
    )
    monkeypatch.setattr(pbx_mod, "_has_zstd", lambda: False)
    with pytest.raises(PbxError, match="zstd"):
        pbx_mod.load_pbx_expression(cz_p)

    # 3. Uppercase HTTP:// Range URL works!
    good_p = _write_synthetic_pbx(
        tmp_path / "good.pbx", ["ENSG001", "ENSG002", "ENSG003"], ["g1", "g2", "g3"],
        np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0], [2.0, 0.0, 1.0], [0.0, 0.0, 4.0]], dtype=np.float32),
    )
    class _RangeHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw): super().__init__(*a, directory=str(tmp_path), **kw)
        def do_GET(self):
            data = (tmp_path / self.path.lstrip("/")).read_bytes()
            rng_h = self.headers.get("Range")
            if rng_h and rng_h.startswith("bytes="):
                a, b = [int(x) for x in rng_h[6:].split("-")]
                chunk = data[a : b + 1]
                self.send_response(206); self.send_header("Content-Length", str(len(chunk))); self.end_headers(); self.wfile.write(chunk)
            else:
                self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
        def log_message(self, *a): pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True); th.start()
    try:
        sm_up = pbx_mod.load_pbx_expression(f"HTTP://127.0.0.1:{srv.server_port}/good.pbx")
        assert sm_up.n_cells == 4 and sm_up.n_genes == 3
    finally:
        srv.shutdown(); srv.server_close()

    # 4. GFF3 URL-escaping of ';'/'=' in pbx_gene AND exact fixed-point pbx_counts >= 100,000!
    big_p = _write_synthetic_pbx(
        tmp_path / "big_esc.pbx", ["G1", "G2"], ["foo;bar=1", "BIGGENE"],
        np.array([[123456.25, 0.0], [0.0, 5.0]], dtype=np.float32),
    )
    gff_in = tmp_path / "in.gff3"; gff_out = tmp_path / "out.gff3"
    gff_in.write_text("##gff-version 3\nc1\tSCANSION\tgene\t1\t300\t10\t+\t.\tID=G1\n", encoding="utf-8")
    res_v = pbx_mod.annotate_with_pbx(gff_in, big_p, output_gff3=gff_out)
    out_txt = gff_out.read_text(encoding="utf-8")
    assert res_v.n_matched == 1
    assert "pbx_gene=foo%3Bbar%3D1;" in out_txt
    assert "pbx_counts=123456.25;" in out_txt and "e+" not in out_txt.lower()

    # 5. Idempotent GFF3 re-annotation: running annotate_with_pbx twice produces exactly 1 occurrence of each pbx_* key!
    gff_out2 = tmp_path / "out2.gff3"
    pbx_mod.annotate_with_pbx(gff_out, big_p, output_gff3=gff_out2)
    out2_txt = gff_out2.read_text(encoding="utf-8")
    for key in ("pbx_gene=", "pbx_counts=", "pbx_cells=", "pbx_frac="):
        assert out2_txt.count(key) == 1, f"Duplicate {key} after double annotate_with_pbx"

    # 6. Malformed gene shard where sum(sizes) != len(vals) -> PbxError!
    bad_sz_raw = np.array([3, 0], dtype="<u4").tobytes() + np.array([0], dtype="<u4").tobytes() + np.array([0], dtype="<u1").tobytes()
    co2 = zlib.compressobj(level=6, wbits=-15); bad_sz_pk = co2.compress(bad_sz_raw) + co2.flush()
    bad_sz_p = _pack_pbx_v1(
        tmp_path / "bad_sz.pbx", 4, ["G1", "G2"], ["g1", "g2"],
        {"dictionary": base64.b64encode(lut.tobytes()).decode("ascii"),
         "genes": {"start": [0, 2], "size": [len(bad_sz_pk)], "raw": [len(bad_sz_raw)], "values": [1],
                   "index_width": 4, "codec": CODEC_DEFLATE, "crc": [zlib.crc32(bad_sz_pk) & 0xFFFFFFFF]}},
        bad_sz_pk,
    )
    with pytest.raises(PbxError, match="Malformed gene shard"):
        pbx_mod.load_pbx_expression(bad_sz_p)


def test_pbx_reannotation_strips_stale_attributes_from_unmatched_genes(tmp_path: Path):
    """Re-annotating a GFF3 with a second .pbx atlas strips stale pbx_* keys from genes absent in atlas 2."""
    from scansion.pbx import annotate_with_pbx

    clean_gff = tmp_path / "clean.gff3"
    clean_gff.write_text(
        "##gff-version 3\n"
        "chr1\tSCANSION\tgene\t101\t900\t50.0\t+\t.\tID=gA;Name=GeneA\n"
        "chr1\tSCANSION\tgene\t1201\t2000\t40.0\t+\t.\tID=gB;Name=GeneB\n",
        encoding="utf-8",
    )
    a1 = tmp_path / "atlas1.pbx"
    a2 = tmp_path / "atlas2.pbx"
    _write_synthetic_pbx(a1, ["gA", "gB"], ["GeneA", "GeneB"], np.array([[2, 3, 1, 0], [0, 0, 0, 0]], dtype=np.float32).T)
    _write_synthetic_pbx(a2, ["gB"], ["GeneB"], np.array([[1]], dtype=np.float32))

    gff_after_1 = tmp_path / "after1.gff3"
    gff_after_2 = tmp_path / "after2.gff3"
    gff_direct_2 = tmp_path / "direct2.gff3"

    annotate_with_pbx(clean_gff, a1, output_gff3=gff_after_1)
    assert "pbx_gene=GeneA;" in gff_after_1.read_text(encoding="utf-8")

    annotate_with_pbx(gff_after_1, a2, output_gff3=gff_after_2)
    annotate_with_pbx(clean_gff, a2, output_gff3=gff_direct_2)

    txt2 = gff_after_2.read_text(encoding="utf-8")
    row_a = [ln for ln in txt2.splitlines() if "ID=gA" in ln][0]
    row_b = [ln for ln in txt2.splitlines() if "ID=gB" in ln][0]
    for k in ("pbx_gene=", "pbx_counts=", "pbx_cells=", "pbx_frac="):
        assert k not in row_a, f"Stale {k} leaked onto unmatched gene A: {row_a}"
    assert "pbx_cells=1;pbx_frac=1.000000" in row_b
    assert txt2 == gff_direct_2.read_text(encoding="utf-8")


def test_pbx_prealloc_dos_all_four_bypasses_and_inmemory_ref_gff(tmp_path: Path, monkeypatch):
    """Reject forged size, CODEC_NONE inflation, invalid index_width, and forged cell chunks BEFORE np.empty."""
    import json, zlib
    from scansion._pbx import CODEC_NONE, HEADER, HEADER_LENGTH, PbxError, PbxReader
    from scansion.api import GenePrediction
    from scansion.pbx import annotate_with_pbx

    base_pbx = tmp_path / "base.pbx"
    _write_synthetic_pbx(base_pbx, ["g1", "g2"], ["ACTB", "GAPDH"], np.array([[3.0, 0.0], [1.0, 5.0]], dtype=np.float32))

    def _tamper(mut_fn, out_name: str) -> Path:
        raw = bytearray(base_pbx.read_bytes())
        hdr = list(HEADER.unpack(raw[:HEADER_LENGTH]))
        dir_off, dir_len = int(hdr[6]), int(hdr[7])
        data_off = int(hdr[10])
        d = json.loads(zlib.decompress(raw[dir_off : dir_off + dir_len], -15).decode("utf-8"))
        mut_fn(d)
        dir_json = json.dumps(d).encode("utf-8")
        co = zlib.compressobj(9, zlib.DEFLATED, -15)
        new_dir = co.compress(dir_json) + co.flush()
        tail_data = bytes(raw[data_off:])
        new_data_off = dir_off + len(new_dir)
        hdr[7] = len(new_dir)
        hdr[8] = len(dir_json)
        hdr[9] = zlib.crc32(new_dir) & 0xFFFFFFFF
        hdr[10] = new_data_off
        hdr[11] = new_data_off + len(tail_data)
        hdr[12] = new_data_off
        hdr_no_crc = HEADER.pack(*hdr[:-1], 0)[:-4]
        hdr[13] = zlib.crc32(hdr_no_crc) & 0xFFFFFFFF
        p = tmp_path / out_name
        p.write_bytes(HEADER.pack(*hdr) + bytes(raw[HEADER_LENGTH:dir_off]) + new_dir + tail_data)
        return p

    orig_empty = np.empty
    huge_allocs = []
    def _spy_empty(shape, *args, **kwargs):
        sz = int(shape) if isinstance(shape, (int, np.integer)) else int(np.prod(shape))
        if sz >= 10**6:
            huge_allocs.append(sz)
        return orig_empty(shape, *args, **kwargs)
    monkeypatch.setattr(np, "empty", _spy_empty)
    import sys, types
    if "scipy" not in sys.modules:
        try:
            import scipy.sparse  # noqa: F401
        except ImportError:
            sp_mod = types.ModuleType("scipy")
            sps_mod = types.ModuleType("scipy.sparse")
            sps_mod.csr_matrix = lambda *a, **k: (a, k)
            sps_mod.csc_matrix = lambda *a, **k: type("_C", (), {"tocsr": lambda self: (a, k)})()
            sp_mod.sparse = sps_mod
            monkeypatch.setitem(sys.modules, "scipy", sp_mod)
            monkeypatch.setitem(sys.modules, "scipy.sparse", sps_mod)

    # Bypass A: forged gene shard compressed size[0] = 10**8 (larger than file)
    pa = _tamper(lambda d: d["counts"]["genes"].update({"size": [10**8], "raw": [10**9], "values": [10**8]}), "byp_a.pbx")
    with PbxReader(pa) as r:
        with pytest.raises(PbxError):
            r.read_counts_csr(force_gene_fallback=True)
        with pytest.raises(PbxError):
            list(r.iter_gene_shards())

    # Bypass B: CODEC_NONE with raw_size >> comp_size
    pb = _tamper(lambda d: d["counts"]["genes"].update({"codec": CODEC_NONE, "raw": [10**8], "values": [10**7]}), "byp_b.pbx")
    with PbxReader(pb) as r:
        with pytest.raises(PbxError):
            r.read_counts_csr(force_gene_fallback=True)

    # Bypass C: negative/invalid index_width = -1
    pc = _tamper(lambda d: d["counts"]["genes"].update({"index_width": -1, "values": [10**7]}), "byp_c.pbx")
    with PbxReader(pc) as r:
        with pytest.raises(PbxError):
            r.read_counts_csr(force_gene_fallback=True)

    # Bypass D: forged cells chunk size[0] = 10**8 & values[0] = 10**7
    def _mut_cells(d):
        if "cells" not in d["counts"]:
            d["counts"]["cells"] = dict(d["counts"]["genes"])
            d["counts"]["cells"]["start"] = [0, 2]
        d["counts"]["cells"]["codec"] = CODEC_NONE
        d["counts"]["cells"]["size"] = [10**8]
        d["counts"]["cells"]["raw"] = [10**8]
        d["counts"]["cells"]["values"] = [10**7]
    pd = _tamper(_mut_cells, "byp_d.pbx")
    with PbxReader(pd) as r:
        with pytest.raises(PbxError):
            r.read_counts_csr()
    assert huge_allocs == [], f"np.empty attempted huge allocation before PbxError: {huge_allocs}"

    # In-memory GenePrediction list with reference_gff (gff3_path=None) maps cleanly!
    ref_gff = tmp_path / "ref_mem.gff3"
    ref_gff.write_text("##gff-version 3\nchr1\tRefSeq\tgene\t100\t900\t.\t+\t.\tID=r1;Name=ACTB\n", encoding="utf-8")
    preds = [GenePrediction(gene_id="scansion_g1", chrom="chr1", strand="+", exons=[(120, 880)], score=50.0)]
    pr = annotate_with_pbx(preds, base_pbx, reference_gff=ref_gff)
    assert pr.n_matched == 1 and pr.matched_genes["scansion_g1"]["pbx_gene"] == "ACTB"


def test_pbx_refseq_gene_priority_over_nm_mrna_and_zstd_rle_and_truncated_deflate(tmp_path: Path):
    """RefSeq gene/gene_name beats NM_* mRNA Name; Zstd 32768x RLE valid; truncated deflate raises PbxError."""
    import zlib
    from scansion._pbx import CODEC_DEFLATE, CODEC_ZSTD, PbxError, _check_shard_bounds, _decompress
    from scansion.pbx import map_genes_by_reference_gff

    ref = tmp_path / "refseq.gff3"
    ref.write_text(
        "##gff-version 3\n"
        "chr19\tBestRefSeq\tmRNA\t1000\t5000\t.\t+\t.\tID=rna-NM_001005240.1;Parent=gene-OR4F17;Name=NM_001005240.1;gene=OR4F17\n"
        "chr19\tBestRefSeq\tgene\t1000\t5000\t.\t+\t.\tID=gene-OR4F17;Name=OR4F17;gene=OR4F17\n"
        "chr19\tBestRefSeq\tmRNA\t10000\t15000\t.\t-\t.\tID=rna-NM_002819.5;Parent=gene-PTBP1;Name=NM_002819.5;gene=PTBP1\n"
        "chr19\tBestRefSeq\tgene\t10000\t15000\t.\t-\t.\tID=gene-PTBP1;Name=PTBP1;gene=PTBP1\n"
        "chr19\tBestRefSeq\tmRNA\t20000\t26000\t.\t+\t.\tID=rna-NM_000546.6;Name=NM_000546.6;gene=TP53\n",
        encoding="utf-8",
    )
    pred = tmp_path / "pred.gff3"
    pred.write_text(
        "##gff-version 3\n"
        "chr19\tSCANSION\tgene\t1050\t4950\t.\t+\t.\tID=scansion_g1\n"
        "chr19\tSCANSION\tgene\t10000\t15000\t.\t-\t.\tID=scansion_g2\n"
        "chr19\tSCANSION\tgene\t20100\t25900\t.\t+\t.\tID=scansion_g3\n",
        encoding="utf-8",
    )
    mp = map_genes_by_reference_gff(pred, ref)
    assert mp == {"scansion_g1": "OR4F17", "scansion_g2": "PTBP1", "scansion_g3": "TP53"}, mp

    _check_shard_bounds(rows=30_000, nnz=0, width=2, raw_i=120_000, comp_i=20, offset_i=0,
                        data_offset=64, max_file_bytes=1024, codec=CODEC_ZSTD, label="sparse_zstd")
    with pytest.raises(PbxError):
        _check_shard_bounds(rows=100, nnz=0, width=2, raw_i=20 * 32768 + 1, comp_i=20, offset_i=0,
                            data_offset=64, max_file_bytes=1024, codec=CODEC_ZSTD, label="bomb_zstd")

    co = zlib.compressobj(level=6, wbits=-15)
    raw = b"ACGT" * 500
    full_z = co.compress(raw) + co.flush()
    trunc_z = full_z[:-4]
    with pytest.raises(PbxError):
        _decompress(trunc_z, CODEC_DEFLATE, len(raw))
