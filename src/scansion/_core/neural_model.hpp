#pragma once
#include "simd_layers.hpp"
#include "fine_1bp_net.hpp"

namespace scansion {

struct NeuralWorkspace {
    std::vector<float> hs;
    std::vector<float> strip_h1;
    std::vector<float> buf_a, buf_b, buf_c;
    std::vector<float> pt_h, pt_ctx;
};

struct ScansionNeuralModel {
    int isa_mode = 0;
    bool loaded = false;

    // Stage A: SCOUT-12 fast stride-12 desert filter
    std::vector<float> scout_tri; // [4 * 125 * 64]
    std::vector<float> scout_gc;  // [3 * 64]
    PyramidCNextLayer scout_b[5];
    std::vector<float> scout_norm_w;
    PackedLinear scout_head; // [64 -> 1]

    // Stage B: 1-bp VNNI / SIMD dilated-convolution trunk (`Fine1bpNet`)
    Fine1bpNet fine_net;

    // Stage C: Transcript-level translated protein & 5'-context verifier (`ProteinTranscriptNet`)
    bool has_pt = false;
    std::vector<float> pt_lut, pt_norm_w;
    PackedLinear pt_pos_proj;
    PyramidCNextLayer pt_b[4];
    std::vector<float> pt_ctx_base, pt_ctx_gc, pt_ctx_pos, pt_ctx_norm_w;
    PyramidCNextLayer pt_cb[2];
    PackedLinear pt_fc1, pt_fc2;

    static ScansionNeuralModel load(const std::string& path) {
        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) throw std::runtime_error("ScansionNeuralModel: cannot open " + path);
        auto rd = [&](void* dst, size_t nb) {
            if (std::fread(dst, 1, nb, fp) != nb) { std::fclose(fp); throw std::runtime_error("Truncated " + path); }
        };
        char magic[8];
        rd(magic, 8);
        const bool is_v1 = (std::memcmp(magic, "SCND0001", 8) == 0);
        const bool is_v2 = (std::memcmp(magic, "SCND0002", 8) == 0);
        if (!is_v1 && !is_v2) { std::fclose(fp); throw std::runtime_error("Invalid magic in " + path); }
        uint32_t nt = 0; rd(&nt, 4);
        std::unordered_map<std::string, std::vector<float>> T;
        for (uint32_t i = 0; i < nt; ++i) {
            uint32_t nlen = 0, ndim = 0; uint8_t qfl = 0;
            rd(&nlen, 4); rd(&ndim, 4);
            if (is_v2) rd(&qfl, 1);
            std::string nm(nlen, '\0'); rd(nm.data(), nlen);
            std::vector<uint32_t> sh(ndim); rd(sh.data(), 4 * size_t(ndim));
            size_t nel = 1; for (uint32_t d : sh) nel *= size_t(d);
            std::vector<float> v(nel);
            if (qfl == 0) {
                rd(v.data(), nel * sizeof(float));
            } else {
                const size_t cols = sh.empty() ? 1 : size_t(sh.back());
                const size_t rows = nel / cols;
                std::vector<float> sc(rows); std::vector<int8_t> qv(nel);
                rd(sc.data(), rows * sizeof(float)); rd(qv.data(), nel);
                for (size_t r = 0; r < rows; ++r) {
                    const float s = sc[r];
                    const int8_t* qr = qv.data() + r * cols;
                    float* vr = v.data() + r * cols;
                    for (size_t c = 0; c < cols; ++c) vr[c] = float(qr[c]) * s;
                }
            }
            T.emplace(std::move(nm), std::move(v));
        }
        std::fclose(fp);

        auto get = [&](const std::string& k) -> const std::vector<float>& {
            auto it = T.find(k);
            if (it == T.end()) throw std::runtime_error("Missing tensor " + k);
            return it->second;
        };
        auto load_cn = [&](PyramidCNextLayer& dst, const std::string& p, int C, int dil) {
            dst.C = C; dst.dil = dil;
            dst.norm_w = get(p + ".norm.w"); dst.dw_w = get(p + ".dw.w"); dst.dw_b = get(p + ".dw.b");
            dst.gamma  = get(p + ".gamma");
            dst.pw1.init(get(p + ".pw1.w").data(), get(p + ".pw1.b").data(), C, 2 * C);
            dst.pw2.init(get(p + ".pw2.w").data(), get(p + ".pw2.b").data(), 2 * C, C);
        };

        ScansionNeuralModel m;
        m.isa_mode = detail_simd::detect_isa_mode();
        m.scout_tri = get("scout_tri");
        m.scout_gc  = get("scout_gc");
        const int sc_d[5] = {1, 3, 9, 27, 54};
        for (int i = 0; i < 5; ++i) load_cn(m.scout_b[i], "scout_b" + std::to_string(i), 64, sc_d[i]);
        m.scout_norm_w = get("scout_norm.w");
        m.scout_head.init(get("scout_head.w").data(), get("scout_head.b").data(), 64, 1);

        if (T.find("pt_lut") != T.end()) {
            m.pt_lut = get("pt_lut");
            m.pt_pos_proj.init(get("pt_pos_proj.w").data(), get("pt_pos_proj.b").data(), 4, 80);
            const int pd[4] = {1, 2, 4, 8};
            for (int i = 0; i < 4; ++i) load_cn(m.pt_b[i], "pt_b" + std::to_string(i), 80, pd[i]);
            m.pt_norm_w = get("pt_norm.w");
            m.pt_ctx_base = get("pt_ctx_base"); m.pt_ctx_gc = get("pt_ctx_gc"); m.pt_ctx_pos = get("pt_ctx_pos");
            load_cn(m.pt_cb[0], "pt_cb0", 32, 1);
            load_cn(m.pt_cb[1], "pt_cb1", 32, 2);
            m.pt_ctx_norm_w = get("pt_ctx_norm.w");
            m.pt_fc1.init(get("pt_fc1.w").data(), get("pt_fc1.b").data(), 448, 128);
            m.pt_fc2.init(get("pt_fc2.w").data(), get("pt_fc2.b").data(), 128, 2);
            m.has_pt = true;
        }
        if (!m.fine_net.init_from_tensors(T, m.isa_mode)) {
            throw std::runtime_error("ScansionNeuralModel: missing Fine1bpNet tensors in " + path);
        }
        m.loaded = true;
        return m;
    }

    inline void run_cnext(float* x, int M, const PyramidCNextLayer& l, NeuralWorkspace& ws) const {
        const int C = l.C;
        const int halo = 4 * l.dil;
        constexpr int S = 2400;
        const size_t max_p = size_t(S + 2 * halo) * size_t(C);
        if (ws.buf_a.size() < max_p) ws.buf_a.resize(max_p);
        if (ws.buf_b.size() < size_t(S) * size_t(C) * 2) ws.buf_b.resize(size_t(S) * size_t(C) * 2);
        if (ws.buf_c.size() < max_p) ws.buf_c.resize(max_p);

        std::vector<float> left_halo(size_t(halo) * size_t(C), 0.0f);
        std::vector<float> next_halo(size_t(halo) * size_t(C), 0.0f);
        for (int s = 0; s < M; s += S) {
            const int s_end = std::min(M, s + S);
            const int slen = s_end - s;
            const int lh = std::min(s, halo);
            const int rh = std::min(M - s_end, halo);
            const int plen = lh + slen + rh;

            if (s_end < M) {
                const int keep_n = std::min(s_end, halo);
                const int from_prev = keep_n - std::min(slen, keep_n);
                if (from_prev > 0) {
                    std::memcpy(next_halo.data(), left_halo.data() + size_t(lh - from_prev) * size_t(C), size_t(from_prev) * size_t(C) * sizeof(float));
                }
                const int from_cur = keep_n - from_prev;
                std::memcpy(next_halo.data() + size_t(from_prev) * size_t(C), x + size_t(s_end - from_cur) * size_t(C), size_t(from_cur) * size_t(C) * sizeof(float));
            }

            if (ws.strip_h1.size() < size_t(plen) * size_t(C)) ws.strip_h1.resize(size_t(plen) * size_t(C));
            if (lh > 0) std::memcpy(ws.strip_h1.data(), left_halo.data(), size_t(lh) * size_t(C) * sizeof(float));
            std::memcpy(ws.strip_h1.data() + size_t(lh) * size_t(C), x + size_t(s) * size_t(C), size_t(slen + rh) * size_t(C) * sizeof(float));
            left_halo.swap(next_halo);

            detail_simd::rmsnorm_forward(ws.strip_h1.data(), l.norm_w.data(), plen, C, ws.buf_a.data(), isa_mode);
            detail_simd::dwconv1d_forward(ws.buf_a.data(), l.dw_w.data(), l.dw_b.data(), plen, C, 9, l.dil, ws.buf_c.data(), isa_mode);
            float* dw_sub = ws.buf_c.data() + size_t(lh) * size_t(C);

            detail_simd::linear_forward(dw_sub, slen, l.pw1, ws.buf_b.data(), isa_mode);
            detail_simd::silu_inplace(ws.buf_b.data(), size_t(slen) * size_t(C) * 2, isa_mode);
            detail_simd::linear_forward(ws.buf_b.data(), slen, l.pw2, ws.buf_a.data(), isa_mode);
            detail_simd::fmadd_gamma_inplace(x + size_t(s) * size_t(C), ws.buf_a.data(), l.gamma.data(), slen, C, isa_mode);
        }
    }

    void forward_scout(const uint8_t* seq, int L, int gcode_table, NeuralWorkspace& ws, float* scout_out) const {
        if (!loaded || L <= 0 || (L % 96) != 0) throw std::runtime_error("forward_scout invalid L");
        const int gc_idx = (gcode_table == 4) ? 1 : ((gcode_table == 6) ? 2 : 0);
        const float* gc_b = &scout_gc[size_t(gc_idx) * 64];
        const int L12 = L / 12;
        ws.hs.resize(size_t(L12) * 64);

        for (int u = 0; u < L12; ++u) {
            const uint8_t* p = seq + size_t(u) * 12;
            const int t0 = int(std::min<uint8_t>(p[0], 4))*25 + int(std::min<uint8_t>(p[1], 4))*5 + int(std::min<uint8_t>(p[2], 4));
            const int t1 = int(std::min<uint8_t>(p[3], 4))*25 + int(std::min<uint8_t>(p[4], 4))*5 + int(std::min<uint8_t>(p[5], 4));
            const int t2 = int(std::min<uint8_t>(p[6], 4))*25 + int(std::min<uint8_t>(p[7], 4))*5 + int(std::min<uint8_t>(p[8], 4));
            const int t3 = int(std::min<uint8_t>(p[9], 4))*25 + int(std::min<uint8_t>(p[10], 4))*5 + int(std::min<uint8_t>(p[11], 4));
            const float* e0 = &scout_tri[(0 * 125 + size_t(t0)) * 64];
            const float* e1 = &scout_tri[(1 * 125 + size_t(t1)) * 64];
            const float* e2 = &scout_tri[(2 * 125 + size_t(t2)) * 64];
            const float* e3 = &scout_tri[(3 * 125 + size_t(t3)) * 64];
            float* dst = &ws.hs[size_t(u) * 64];
            for (int c = 0; c < 64; ++c) dst[c] = e0[c] + e1[c] + e2[c] + e3[c] + gc_b[c];
        }
        for (int i = 0; i < 5; ++i) run_cnext(ws.hs.data(), L12, scout_b[i], ws);
        if (ws.buf_a.size() < size_t(L12) * 64) ws.buf_a.resize(size_t(L12) * 64);
        detail_simd::rmsnorm_forward(ws.hs.data(), scout_norm_w.data(), L12, 64, ws.buf_a.data(), isa_mode);
        detail_simd::linear_forward(ws.buf_a.data(), L12, scout_head, scout_out, isa_mode);
    }

    void forward_protein(const int32_t* cod_ids, const float* pos_feat, int M,
                         const uint8_t* ctx96, int gcode_table, NeuralWorkspace& ws, float out2[2]) const {
        if (!has_pt) { out2[0] = 0.0f; out2[1] = 0.0f; return; }
        const int gci = (gcode_table == 4) ? 1 : ((gcode_table == 6) ? 2 : 0);
        ws.pt_h.resize(size_t(M) * 80);
        if (ws.buf_b.size() < size_t(M) * 80) ws.buf_b.resize(size_t(M) * 80);
        detail_simd::linear_forward(pos_feat, M, pt_pos_proj, ws.buf_b.data(), isa_mode);
        const float* lut_g = &pt_lut[size_t(gci) * 65 * 80];
        for (int u = 0; u < M; ++u) {
            const int cid = std::clamp(int(cod_ids[u]), 0, 64);
            const float* emb = lut_g + size_t(cid) * 80;
            const float* pf  = ws.buf_b.data() + size_t(u) * 80;
            float* dst = ws.pt_h.data() + size_t(u) * 80;
            for (int c = 0; c < 80; ++c) dst[c] = emb[c] + pf[c];
        }
        for (int i = 0; i < 4; ++i) run_cnext(ws.pt_h.data(), M, pt_b[i], ws);
        if (ws.buf_a.size() < size_t(M) * 80) ws.buf_a.resize(size_t(M) * 80);
        detail_simd::rmsnorm_forward(ws.pt_h.data(), pt_norm_w.data(), M, 80, ws.buf_a.data(), isa_mode);

        float feat[448];
        std::fill(feat, feat + 448, 0.0f);
        for (int c = 0; c < 80; ++c) feat[80 + c] = -1e30f;
        float wn_sum = 0.0f, wc_sum = 0.0f;
        for (int u = 0; u < M; ++u) {
            const float* row = ws.buf_a.data() + size_t(u) * 80;
            const float wn = pos_feat[size_t(u) * 4 + 0];
            const float wc = pos_feat[size_t(u) * 4 + 1];
            wn_sum += wn; wc_sum += wc;
            for (int c = 0; c < 80; ++c) {
                const float v = row[c];
                feat[c] += v;
                if (v > feat[80 + c]) feat[80 + c] = v;
                feat[160 + c] += v * wn;
                feat[240 + c] += v * wc;
            }
        }
        const float inv_m  = 1.0f / float(std::max(1, M));
        const float inv_wn = 1.0f / std::max(wn_sum, 1e-4f);
        const float inv_wc = 1.0f / std::max(wc_sum, 1e-4f);
        for (int c = 0; c < 80; ++c) {
            feat[c] *= inv_m;
            feat[160 + c] *= inv_wn;
            feat[240 + c] *= inv_wc;
        }

        ws.pt_ctx.resize(96u * 32u);
        const float* c_gc = &pt_ctx_gc[size_t(gci) * 32];
        for (int t = 0; t < 96; ++t) {
            const int b = int(std::min<uint8_t>(ctx96[t], 4));
            const float* vb = &pt_ctx_base[size_t(b) * 32];
            const float* vp = &pt_ctx_pos[size_t(t) * 32];
            float* dst = &ws.pt_ctx[size_t(t) * 32];
            for (int c = 0; c < 32; ++c) dst[c] = vb[c] + c_gc[c] + vp[c];
        }
        run_cnext(ws.pt_ctx.data(), 96, pt_cb[0], ws);
        run_cnext(ws.pt_ctx.data(), 96, pt_cb[1], ws);
        if (ws.buf_a.size() < 96u * 32u) ws.buf_a.resize(96u * 32u);
        detail_simd::rmsnorm_forward(ws.pt_ctx.data(), pt_ctx_norm_w.data(), 96, 32, ws.buf_a.data(), isa_mode);
        for (int seg = 0; seg < 4; ++seg) {
            float* dst = feat + 320 + seg * 32;
            for (int t = 0; t < 24; ++t) {
                const float* row = ws.buf_a.data() + size_t(seg * 24 + t) * 32;
                for (int c = 0; c < 32; ++c) dst[c] += row[c] * (1.0f / 24.0f);
            }
        }

        float hid[128];
        detail_simd::linear_forward(feat, 1, pt_fc1, hid, isa_mode);
        detail_simd::silu_inplace(hid, 128, isa_mode);
        detail_simd::linear_forward(hid, 1, pt_fc2, out2, isa_mode);
    }

    // Score a 5'->3' strand-coordinate transcript directly from forward contig `fwd_seq` (`init_ph` = GFF3 initial phase 0/1/2)
    void score_transcript_from_fwd(const std::vector<uint8_t>& fwd_seq, bool is_m, size_t win_off,
                                   const std::vector<std::pair<uint32_t, uint32_t>>& strand_exons,
                                   uint8_t init_ph, int gcode_table, NeuralWorkspace& ws, float out2[2]) const {
        out2[0] = -10.0f; out2[1] = 0.0f;
        if (!has_pt || strand_exons.empty()) return;
        const size_t full_L = fwd_seq.size();
        auto get_strand_b = [&](int64_t sp) noexcept -> uint8_t {
            const int64_t gp = int64_t(win_off) + sp;
            if (gp < 0 || gp >= int64_t(full_L)) return 4;
            if (!is_m) return fwd_seq[size_t(gp)];
            const uint8_t b = fwd_seq[full_L - 1 - size_t(gp)];
            return (b < 4) ? uint8_t(3 - b) : uint8_t(4);
        };
        size_t tot_bp = 0;
        for (const auto& [s, e] : strand_exons) if (e > s) tot_bp += (e - s);
        const size_t ph_skip = size_t(init_ph % 3);
        if (tot_bp <= ph_skip) return;
        const int Nc = int((tot_bp - ph_skip) / 3);
        if (Nc < 4) return;

        std::vector<uint8_t> raw_cds;
        raw_cds.reserve(tot_bp);
        std::vector<float> jmask(size_t(Nc), 0.0f);
        size_t cur_bp = 0;
        for (size_t k = 0; k < strand_exons.size(); ++k) {
            const auto [s, e] = strand_exons[k];
            if (e <= s) continue;
            if (k > 0 && cur_bp > ph_skip) {
                const int jcod = std::min(Nc - 1, int((cur_bp - ph_skip - 1) / 3));
                jmask[size_t(jcod)] = 1.0f;
            }
            for (uint32_t p = s; p < e; ++p) raw_cds.push_back(get_strand_b(int64_t(p)));
            cur_bp += (e - s);
        }
        const uint8_t* cds = raw_cds.data() + ph_skip;

        constexpr int MAX_C = 1536;
        const int M = std::min(Nc, MAX_C);
        std::vector<int32_t> cod(static_cast<size_t>(M), 0);
        std::vector<float> pf(static_cast<size_t>(M) * 4, 0.0f);
        auto get_cod = [&](int ci) noexcept -> int32_t {
            const uint8_t b0 = cds[size_t(3 * ci)], b1 = cds[size_t(3 * ci + 1)], b2 = cds[size_t(3 * ci + 2)];
            return (b0 < 4 && b1 < 4 && b2 < 4) ? int32_t((b0 << 4) | (b1 << 2) | b2) : 64;
        };
        if (Nc <= MAX_C) {
            for (int u = 0; u < M; ++u) {
                cod[size_t(u)] = get_cod(u);
                pf[size_t(u) * 4 + 2] = jmask[size_t(u)];
            }
        } else {
            const int half = MAX_C / 2;
            for (int u = 0; u < half; ++u) {
                cod[size_t(u)] = get_cod(u);
                pf[size_t(u) * 4 + 2] = jmask[size_t(u)];
                const int src = Nc - half + u;
                cod[size_t(half + u)] = get_cod(src);
                pf[size_t(half + u) * 4 + 2] = jmask[size_t(src)];
            }
        }
        const float len_f = float(std::log1p(double(Nc)) / 8.0);
        for (int u = 0; u < M; ++u) {
            pf[size_t(u) * 4 + 0] = std::exp(-float(u) / 12.0f);
            pf[size_t(u) * 4 + 1] = std::exp(-float(M - 1 - u) / 12.0f);
            pf[size_t(u) * 4 + 3] = len_f;
        }

        uint8_t ctx96[96];
        const int64_t p0 = int64_t(strand_exons.front().first);
        for (int t = 0; t < 96; ++t) ctx96[t] = get_strand_b(p0 - 48 + t);
        forward_protein(cod.data(), pf.data(), M, ctx96, gcode_table, ws, out2);
    }
};

} // namespace scansion
