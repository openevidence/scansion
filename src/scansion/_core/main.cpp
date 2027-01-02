#include "engine.hpp"
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

using namespace scansion;

static inline bool is_fasta_ws(unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\v' || c == '\f' || c == '\r';
}


static std::vector<ContigInput> read_fasta(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open FASTA: " + path);
    std::vector<ContigInput> out;
    std::unordered_set<std::string> seen_names;
    std::string line, cur_name;
    std::vector<uint8_t> cur_seq, cur_soft;
    bool cur_has_soft = false;
    bool file_has_upper = false;
    auto flush_contig = [&]() {
        if (cur_name.empty()) return;
        std::string uname = cur_name;
        int dup_idx = 2;
        while (seen_names.count(uname) > 0) {
            uname = cur_name + "_dup" + std::to_string(dup_idx++);
        }
        seen_names.insert(uname);
        if (cur_seq.size() > 4294966272ULL) {
            throw std::runtime_error("Contig '" + uname + "' exceeds 4.29 Gb (uint32_t coordinate limit): " + std::to_string(cur_seq.size()) + " bp");
        }
        ContigInput c;
        c.name = uname;
        cur_seq.shrink_to_fit();
        c.seq = std::move(cur_seq);
        if (cur_has_soft) {
            cur_soft.shrink_to_fit();
            c.softmask_bits = std::move(cur_soft);
        }
        cur_seq.clear();
        cur_soft.clear();
        cur_has_soft = false;
        out.push_back(std::move(c));
    };
    auto process_line = [&]() {
        if (line.empty()) return;
        if (line[0] == '>') {
            flush_contig();
            size_t p = 1;
            while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
            size_t sp = line.find_first_of(" \t", p);
            cur_name = (p < line.size()) ? line.substr(p, sp == std::string::npos ? std::string::npos : sp - p)
                                         : ("contig_" + std::to_string(out.size() + 1));
        } else {
            bool any_base = false;
            for (char ch : line) {
                const unsigned char uch = static_cast<unsigned char>(ch);
                if (is_fasta_ws(uch)) continue;
                if (!any_base) {
                    if (cur_name.empty()) cur_name = "contig_1";
                    any_base = true;
                }
                const size_t pos = cur_seq.size();
                cur_seq.push_back(encode_base(ch));
                if (is_softmasked_base(ch)) {
                    if (!cur_has_soft) {
                        cur_has_soft = true;
                        cur_soft.assign((pos >> 3) + 1, 0);
                    } else if ((pos >> 3) >= cur_soft.size()) {
                        cur_soft.resize((pos >> 3) + 1, 0);
                    }
                    cur_soft[pos >> 3] |= uint8_t(1u << (pos & 7));
                } else if (ch == 'A' || ch == 'C' || ch == 'G' || ch == 'T' || ch == 'U') {
                    file_has_upper = true;
                }
            }
            if (cur_has_soft) {
                const size_t need_sb = (cur_seq.size() + 7) / 8;
                if (cur_soft.size() < need_sb) cur_soft.resize(need_sb, 0);
            }
        }
    };
    // Split on LF or CR; empty lines are ignored by process_line(), so CRLF
    // requires no cross-buffer state.
    std::vector<char> buf(1 << 16);
    while (in) {
        in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const std::streamsize n = in.gcount();
        if (n <= 0) break;
        const size_t len = static_cast<size_t>(n);
        for (size_t z = 0; z < len; ++z) {
            if (buf[z] == '\0') throw std::runtime_error("Binary NUL byte in FASTA input: " + path);
        }
        size_t i = 0;
        while (i < len) {
            const size_t start = i;
            while (i < len && buf[i] != '\n' && buf[i] != '\r') ++i;
            line.append(buf.data() + start, i - start);
            if (i == len) break;
            ++i;
            process_line();
            line.clear();
        }
    }
    if (in.bad()) throw std::runtime_error("Error reading FASTA: " + path);
    if (!line.empty()) process_line();
    flush_contig();
    if (!file_has_upper) {
        for (auto& c : out) { std::vector<uint8_t>().swap(c.softmask_bits); }
    }
    release_os_heap();
    return out;
}

static std::string extract_gtf_attr(std::string_view attrs, std::string_view key) {
    for (size_t pos = 0; pos < attrs.size(); ) {
        while (pos < attrs.size() && (attrs[pos] == ' ' || attrs[pos] == '\t' || attrs[pos] == ';')) ++pos;
        size_t ke = pos;
        while (ke < attrs.size() && attrs[ke] != ' ' && attrs[ke] != '\t' && attrs[ke] != ';') ++ke;
        size_t vb = ke;
        while (vb < attrs.size() && (attrs[vb] == ' ' || attrs[vb] == '\t')) ++vb;
        if (vb < attrs.size() && attrs[vb] == '"') {
            size_t ve = attrs.find('"', vb + 1);
            if (ve == std::string_view::npos) break;
            if (attrs.substr(pos, ke - pos) == key) return std::string(attrs.substr(vb + 1, ve - vb - 1));
            pos = attrs.find(';', ve + 1);
        } else {
            pos = attrs.find(';', vb);
        }
        if (pos == std::string_view::npos) break;
        ++pos;
    }
    return {};
}

static std::string extract_gff3_attr(std::string_view attrs, std::string_view key) {
    for (size_t pos = 0; pos < attrs.size(); ) {
        while (pos < attrs.size() && (attrs[pos] == ' ' || attrs[pos] == '\t' || attrs[pos] == ';')) ++pos;
        size_t semi = attrs.find(';', pos), end = (semi == std::string_view::npos) ? attrs.size() : semi;
        size_t eq = attrs.find('=', pos);
        if (eq != std::string_view::npos && eq < end && attrs.substr(pos, eq - pos) == key)
            return std::string(attrs.substr(eq + 1, end - eq - 1));
        if (semi == std::string_view::npos) break;
        pos = semi + 1;
    }
    return {};
}

static std::string locus_group_key(size_t ci, char st, const std::string& id) {
    return std::to_string(ci) + '\0' + st + '\0' + id;
}

static bool has_gff_or_gtf_ext(const std::string& path) {
    auto dot = path.rfind('.');
    if (dot == std::string::npos) return false;
    std::string ext = path.substr(dot);
    for (char& ch : ext) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return (ext == ".gtf" || ext == ".gff" || ext == ".gff3");
}

static void load_rna_evidence(const std::string& path, std::vector<ContigInput>& contigs) {
    std::unordered_map<std::string, size_t> idx;
    for (size_t i = 0; i < contigs.size(); ++i) idx[contigs[i].name] = i;

    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open RNA evidence: " + path);
    bool is_gtf = has_gff_or_gtf_ext(path);

    if (!is_gtf) {
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            std::string chrom, col3;
            int64_t s1 = 0, e1 = 0;
            float cnt = 2.0f;
            if (!(iss >> chrom >> s1 >> e1 >> col3)) continue;
            std::string strand = col3;
            if (col3 == "1" || col3 == "2") {
                // STAR SJ.out.tab format: chrom, s1, e1, strand(1=+,2=-), motif, annot, uniq, multi, overhang
                strand = (col3 == "1") ? "+" : "-";
                int motif = 0, annot = 0;
                float u_cnt = 0.0f, m_cnt = 0.0f;
                if (iss >> motif >> annot >> u_cnt >> m_cnt) cnt = u_cnt + 0.5f * m_cnt;
                else cnt = 0.0f;
            } else {
                float parsed_cnt = 0.0f;
                if (iss >> parsed_cnt) cnt = parsed_cnt;
            }
            if (!(cnt > 0.0f)) continue;
            auto it = idx.find(chrom);
            if (it == idx.end()) continue;
            size_t ci = it->second;
            int64_t L = int64_t(contigs[ci].seq.size());
            if (s1 < 1 || e1 > L || e1 <= s1 + 10) continue;
            if (strand == "+") {
                contigs[ci].ev_plus.rna_juncs.push_back({uint32_t(s1 - 1), uint32_t(e1 - 2), cnt, 0.0f});
            } else if (strand == "-") {
                int64_t rc_don = L - e1;
                int64_t rc_acc = L - s1 - 1;
                if (rc_don >= 0 && rc_acc >= rc_don + 10 && rc_acc + 2 <= L) {
                    contigs[ci].ev_minus.rna_juncs.push_back({uint32_t(rc_don), uint32_t(rc_acc), cnt, 0.0f});
                }
            }
        }
    } else {
        struct ExonRec { uint32_t s, e; };
        std::unordered_map<std::string, std::tuple<size_t, char, float, std::vector<ExonRec>>> tx_map;
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            std::vector<std::string> cols;
            size_t p = 0;
            while (true) {
                size_t q = line.find('\t', p);
                if (q == std::string::npos) { cols.push_back(line.substr(p)); break; }
                cols.push_back(line.substr(p, q - p));
                p = q + 1;
            }
            if (cols.size() < 9 || cols[2] != "exon") continue;
            auto it = idx.find(cols[0]);
            if (it == idx.end()) continue;
            char st = cols[6].empty() ? '+' : cols[6][0];
            if (st != '+' && st != '-') continue;
            int64_t s1 = 0, e1 = 0;
            try {
                s1 = std::stoll(cols[3]);
                e1 = std::stoll(cols[4]);
            } catch (...) { continue; }
            int64_t L = int64_t(contigs[it->second].seq.size());
            if (s1 < 1 || e1 < s1 || s1 > L) continue;
            e1 = std::min(e1, L);
            uint32_t s = uint32_t(s1 - 1), e = uint32_t(e1);
            std::string tid = extract_gtf_attr(cols[8], "transcript_id");
            if (tid.empty()) {
                tid = extract_gff3_attr(cols[8], "Parent");
                if (size_t c = tid.find(','); c != std::string::npos) tid.resize(c);
            }
            if (tid.empty()) continue;
            float cov = 2.0f;
            if (std::string cs = extract_gtf_attr(cols[8], "cov"); !cs.empty()) {
                try { cov = std::max(1.0f, std::stof(cs)); } catch (...) {}
            }
            auto& rec = tx_map[locus_group_key(it->second, st, tid)];
            if (std::get<3>(rec).empty()) {
                std::get<0>(rec) = it->second;
                std::get<1>(rec) = st;
                std::get<2>(rec) = cov;
            }
            std::get<3>(rec).push_back({s, e});
        }
        for (auto& [tid, rec] : tx_map) {
            auto& [ci, st, cov, exs] = rec;
            size_t L = contigs[ci].seq.size();
            std::sort(exs.begin(), exs.end(), [](const ExonRec& a, const ExonRec& b) { return a.s < b.s; });
            auto& ev = (st == '+') ? contigs[ci].ev_plus : contigs[ci].ev_minus;
            for (const auto& ex : exs) {
                if (st == '+') {
                    uint32_t hi = std::min<uint32_t>(ex.e, uint32_t(L));
                    if (hi > ex.s) ev.rna_exons.push_back({ex.s, hi, cov});
                } else {
                    uint32_t rs = uint32_t(L - std::min<uint32_t>(ex.e, uint32_t(L)));
                    uint32_t re = uint32_t(L - std::min<uint32_t>(ex.s, uint32_t(L)));
                    if (re > rs) ev.rna_exons.push_back({rs, re, cov});
                }
            }
            for (size_t k = 0; k + 1 < exs.size(); ++k) {
                if (exs[k + 1].s <= exs[k].e + 10) continue;
                if (st == '+') {
                    if (exs[k + 1].s >= 2 && exs[k + 1].s <= L) {
                        ev.rna_juncs.push_back({exs[k].e, exs[k + 1].s - 2, cov, 0.0f});
                    }
                } else {
                    if (exs[k + 1].s <= L && exs[k].e + 2 <= L) {
                        uint32_t rc_don = uint32_t(L - exs[k + 1].s);
                        uint32_t rc_acc = uint32_t(L - exs[k].e - 2);
                        if (rc_acc >= rc_don + 10 && rc_acc + 2 <= L) {
                            ev.rna_juncs.push_back({rc_don, rc_acc, cov, 0.0f});
                        }
                    }
                }
            }
        }
    }
}

static void load_protein_evidence(const std::string& path, std::vector<ContigInput>& contigs) {
    std::unordered_map<std::string, size_t> idx;
    for (size_t i = 0; i < contigs.size(); ++i) idx[contigs[i].name] = i;

    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open protein evidence: " + path);
    bool is_gff = has_gff_or_gtf_ext(path);

    if (is_gff) {
        struct CdsRec { uint32_t s, e; int phase; float ident; };
        std::unordered_map<std::string, std::tuple<size_t, char, std::vector<CdsRec>>> m_map;
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            std::vector<std::string> cols;
            size_t p = 0;
            while (true) {
                size_t q = line.find('\t', p);
                if (q == std::string::npos) { cols.push_back(line.substr(p)); break; }
                cols.push_back(line.substr(p, q - p));
                p = q + 1;
            }
            if (cols.size() < 9 || cols[2] != "CDS") continue;
            auto it = idx.find(cols[0]);
            if (it == idx.end()) continue;
            char st = cols[6].empty() ? '+' : cols[6][0];
            if (st != '+' && st != '-') continue;
            int64_t s1 = 0, e1 = 0;
            try {
                s1 = std::stoll(cols[3]);
                e1 = std::stoll(cols[4]);
            } catch (...) { continue; }
            int64_t L = int64_t(contigs[it->second].seq.size());
            if (s1 < 1 || e1 < s1 || s1 > L) continue;
            e1 = std::min(e1, L); // strict clamp to contig end (prevents OOB reads!)
            uint32_t s = uint32_t(s1 - 1), e = uint32_t(e1);
            int ph = (cols[7] == "1") ? 1 : ((cols[7] == "2") ? 2 : 0);
            float ident = 0.70f;
            if (std::string is = extract_gff3_attr(cols[8], "Identity"); !is.empty()) {
                try { float v = std::stof(is); if (v > 1.0f) v *= 0.01f; ident = std::clamp(v, 0.20f, 0.99f); } catch (...) {}
            }
            std::string pid = extract_gff3_attr(cols[8], "Parent");
            if (size_t c = pid.find(','); c != std::string::npos) pid.resize(c);
            if (pid.empty()) continue;
            auto& rec = m_map[locus_group_key(it->second, st, pid)];
            if (std::get<2>(rec).empty()) { std::get<0>(rec) = it->second; std::get<1>(rec) = st; }
            std::get<2>(rec).push_back({s, e, ph, ident});
        }
        for (auto& [pid, rec] : m_map) {
            auto& [ci, st, cds] = rec;
            size_t L = contigs[ci].seq.size();
            auto& ev = (st == '+') ? contigs[ci].ev_plus : contigs[ci].ev_minus;
            std::sort(cds.begin(), cds.end(), [](const CdsRec& a, const CdsRec& b) { return a.s < b.s; });
            std::vector<CdsRec> scds;
            if (st == '+') {
                scds = cds;
            } else {
                for (auto rit = cds.rbegin(); rit != cds.rend(); ++rit) {
                    if (rit->e <= L && rit->s < rit->e) {
                        scds.push_back({uint32_t(L - rit->e), uint32_t(L - rit->s), rit->phase, rit->ident});
                    }
                }
            }
            if (scds.size() >= 2) {
                bool all_zero = true, any_non3 = false;
                uint64_t tot_cds = 0;
                for (const auto& c : scds) {
                    if (c.phase != 0) all_zero = false;
                    const uint64_t cl = (c.e > c.s) ? uint64_t(c.e - c.s) : 0;
                    if ((cl % 3) != 0) any_non3 = true;
                    tot_cds += cl;
                }
                if (all_zero && any_non3 && (tot_cds % 3) == 0) {
                    uint64_t cum = 0;
                    for (auto& c : scds) {
                        c.phase = int((3 - (cum % 3)) % 3);
                        if (c.e > c.s) cum += uint64_t(c.e - c.s);
                    }
                }
            }
            for (size_t k = 0; k < scds.size(); ++k) {
                const auto& c = scds[k];
                // Empirical identity-scaled per-codon homology score (conservative 0.65x MI damping)
                float p_id = std::clamp(c.ident, 0.25f, 0.96f);
                float mi_nats = p_id * std::log(p_id / 0.05f) + (1.0f - p_id) * std::log((1.0f - p_id) / 0.95f);
                float per_cod = std::clamp(0.65f * mi_nats, 0.2f, 1.8f);
                uint32_t s_al = c.s + uint32_t(c.phase);
                if (c.e <= L && c.e > s_al + 3) {
                    ev.prot_blocks.push_back({s_al, c.e, int(s_al % 3), per_cod});
                }
                if (k + 1 < scds.size() && scds[k + 1].s > c.e + 12 && scds[k + 1].s <= L) {
                    int next_rem = scds[k + 1].phase;
                    int don_phase = (3 - next_rem) % 3;
                    float jbf = std::clamp(6.0f + 10.0f * p_id, 8.0f, 16.0f);
                    ev.prot_introns.push_back({c.e, scds[k + 1].s - 2, don_phase, jbf});
                }
            }
        }
    } else {
        // BLAST6 / PARALLAX TSV format: auto-detects tblastn (sseqid=contig) vs blastx (qseqid=contig)!
        struct Hsp { uint32_t s, e; int qs, qe; float pid, per_cod; };
        std::unordered_map<std::string, std::vector<Hsp>> grouped;
        std::unordered_map<std::string, std::pair<size_t, bool>> group_meta;
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            std::string col0, col1;
            double pident = 0.0, evalue = 1.0, bitscore = 0.0;
            int alen = 0, mism = 0, gap = 0;
            int64_t q0 = 0, q1 = 0, s0 = 0, s1 = 0;
            if (!(iss >> col0 >> col1 >> pident >> alen >> mism >> gap >> q0 >> q1 >> s0 >> s1 >> evalue >> bitscore)) continue;
            if (evalue > 1e-4 || alen < 10) continue;

            // Auto-detect column orientation (tblastn: col1 is contig; blastx/PARALLAX: col0 is contig!)
            size_t ci = 0;
            std::string prot_id, contig_id;
            int64_t gs = 0, ge = 0, ps = 0, pe = 0;
            auto it1 = idx.find(col1);
            auto it0 = idx.find(col0);
            if (it1 != idx.end()) {
                ci = it1->second; prot_id = col0; contig_id = col1;
                gs = s0; ge = s1; ps = q0; pe = q1;
            } else if (it0 != idx.end()) {
                ci = it0->second; prot_id = col1; contig_id = col0;
                gs = q0; ge = q1; ps = s0; pe = s1;
            } else {
                continue;
            }

            int64_t L = int64_t(contigs[ci].seq.size());
            if (gs < 1 || ge < 1 || gs > L || ge > L) continue;
            bool is_m = (gs > ge);
            int64_t s = is_m ? (L - gs) : (gs - 1);
            int64_t e = is_m ? (L - ge + 1) : ge;
            if (s < 0 || e > L || e <= s + 3) continue;

            float p_id = std::clamp(float(pident / 100.0), 0.25f, 0.96f);
            float mi_nats = p_id * std::log(p_id / 0.05f) + (1.0f - p_id) * std::log((1.0f - p_id) / 0.95f);
            float per_cod = std::clamp(0.65f * mi_nats, 0.2f, 1.8f);
            auto& ev = is_m ? contigs[ci].ev_minus : contigs[ci].ev_plus;
            ev.prot_blocks.push_back({uint32_t(s), uint32_t(e), int(s % 3), per_cod});

            std::string gkey = prot_id + "|" + contig_id + (is_m ? "|-" : "|+");
            grouped[gkey].push_back({uint32_t(s), uint32_t(e), int(std::min(ps, pe)), int(std::max(ps, pe)), p_id, per_cod});
            group_meta[gkey] = {ci, is_m};
        }
        for (auto& [gkey, hsps] : grouped) {
            if (hsps.size() < 2) continue;
            auto [ci, is_m] = group_meta[gkey];
            const auto& fwd = contigs[ci].seq;
            size_t L = fwd.size();
            auto base_at = [&](size_t p) -> uint8_t { return is_m ? comp_base(fwd[L - 1 - p]) : fwd[p]; };
            auto& ev = is_m ? contigs[ci].ev_minus : contigs[ci].ev_plus;
            std::sort(hsps.begin(), hsps.end(), [](const Hsp& a, const Hsp& b) { return a.s < b.s; });
            for (size_t k = 0; k + 1 < hsps.size(); ++k) {
                const auto& h1 = hsps[k];
                const auto& h2 = hsps[k + 1];
                if (h2.s <= h1.e + 20 || h2.s > h1.e + 300000) continue;
                if (h2.qs + 15 < h1.qe || h2.qs > h1.qe + 25) continue;
                int64_t best_d = -1, best_a = -1;
                int best_ph = 0;
                float best_sc = -1e9f;
                int f1 = int(h1.s % 3), f2 = int(h2.s % 3);
                for (int dd = -12; dd <= 12; ++dd) {
                    int64_t dp = int64_t(h1.e) + dd;
                    if (dp < 3 || dp + 6 >= int64_t(L)) continue;
                    uint8_t b0 = base_at(size_t(dp)), b1 = base_at(size_t(dp + 1));
                    bool is_gt = (b0 == 2 && b1 == 3);
                    bool is_gc = (b0 == 2 && b1 == 1);
                    if (!is_gt && !is_gc) continue;
                    uint8_t dwin[9];
                    for (int u = 0; u < 9; ++u) dwin[u] = base_at(size_t(dp - 3 + u));
                    float u1a = u1_duplex_affinity(dwin, 9, 3);
                    int ph = intron_phase_at_donor(size_t(dp), f1);
                    for (int da = -12; da <= 12; ++da) {
                        int64_t ap = int64_t(h2.s) - 2 + da;
                        if (ap <= dp + 20 || ap + 4 >= int64_t(L)) continue;
                        if (base_at(size_t(ap)) != 0 || base_at(size_t(ap + 1)) != 2) continue;
                        if (exon_frame_after_intron(size_t(ap + 2), ph) != f2) continue;
                        float sc = (is_gt ? 2.0f : 0.0f) - 0.25f * float(std::abs(dd) + std::abs(da)) + 0.4f * u1a;
                        if (sc > best_sc) { best_sc = sc; best_d = dp; best_a = ap; best_ph = ph; }
                    }
                }
                if (best_d >= 0) {
                    float pid = 0.5f * (h1.pid + h2.pid);
                    float jbf = std::clamp(6.0f + 10.0f * pid, 8.0f, 16.0f);
                    ev.prot_introns.push_back({uint32_t(best_d), uint32_t(best_a), best_ph, jbf});
                }
            }
        }
    }
}

static void write_gff3(
    const std::string& path,
    const std::vector<PredictedGene>& genes,
    const std::vector<ContigInput>& contigs,
    int gcode_id = 1
) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot open output GFF3: " + path);
    out << "##gff-version 3\n";
    for (const auto& c : contigs) {
        if (!c.seq.empty()) {
            out << "##sequence-region " << c.name << " 1 " << c.seq.size() << "\n";
        }
    }
    out << "# SCANSION zero-retrain gene predictions\n";
    out << "##scansion-genetic-code " << gcode_id << "\n";
    for (size_t i = 0; i < genes.size(); ++i) {
        const auto& g = genes[i];
        if (g.exons.empty()) continue;
        uint32_t gs = g.exons.front().first + 1;
        uint32_t ge = g.exons.back().second;
        for (const auto& iso : g.alt_isoforms) {
            if (!iso.exons.empty()) {
                gs = std::min(gs, iso.exons.front().first + 1);
                ge = std::max(ge, iso.exons.back().second);
            }
        }
        std::string gid = "scansion_g" + std::to_string(i + 1);
        auto make_ptag = [&](bool p5, bool p3, uint32_t s1, uint32_t e1) {
            std::string pt;
            if (p5 || p3) {
                pt = ";partial=true";
                const bool open_left  = (g.strand == '+') ? p5 : p3;
                const bool open_right = (g.strand == '+') ? p3 : p5;
                if (open_left)  pt += ";start_range=.," + std::to_string(s1);
                if (open_right) pt += ";end_range=" + std::to_string(e1) + ",.";
            }
            return pt;
        };
        // Derive gene-level partial boundaries strictly from the isoform(s) owning gs / ge
        bool g_open_left = false, g_open_right = false;
        auto upd_g_open = [&](uint32_t ts, uint32_t te, bool p5, bool p3) {
            const bool ol = (g.strand == '+') ? p5 : p3;
            const bool or_ = (g.strand == '+') ? p3 : p5;
            if (ts == gs && ol) g_open_left = true;
            if (te == ge && or_) g_open_right = true;
        };
        upd_g_open(g.exons.front().first + 1, g.exons.back().second, g.partial_5p, g.partial_3p);
        for (const auto& iso : g.alt_isoforms) {
            if (!iso.exons.empty()) upd_g_open(iso.exons.front().first + 1, iso.exons.back().second, iso.partial_5p, iso.partial_3p);
        }
        const bool gp5_eff = (g.strand == '+') ? g_open_left : g_open_right;
        const bool gp3_eff = (g.strand == '+') ? g_open_right : g_open_left;
        std::string gptag = make_ptag(gp5_eff, gp3_eff, gs, ge);
        out << g.chrom << "\tSCANSION\tgene\t" << gs << "\t" << ge << "\t"
            << std::fixed << std::setprecision(2) << g.score_nats << "\t" << g.strand << "\t.\t"
            << "ID=" << gid << gptag << "\n";

        auto emit_tx = [&](const std::string& tid, const std::vector<std::pair<uint32_t, uint32_t>>& exs,
                           double sc, bool p5, bool p3, uint8_t iph) {
            if (exs.empty()) return;
            uint32_t ts = exs.front().first + 1;
            uint32_t te = exs.back().second;
            std::string tptag = make_ptag(p5, p3, ts, te);
            out << g.chrom << "\tSCANSION\tmRNA\t" << ts << "\t" << te << "\t"
                << std::fixed << std::setprecision(2) << sc << "\t" << g.strand << "\t.\t"
                << "ID=" << tid << ";Parent=" << gid << tptag << "\n";
            std::vector<int> phases(exs.size(), 0);
            if (g.strand == '+') {
                size_t cum = (3 - (iph % 3)) % 3;
                for (size_t k = 0; k < exs.size(); ++k) {
                    phases[k] = int((3 - (cum % 3)) % 3);
                    cum += (exs[k].second - exs[k].first);
                }
            } else {
                size_t cum = (3 - (iph % 3)) % 3;
                for (size_t k = exs.size(); k-- > 0;) {
                    phases[k] = int((3 - (cum % 3)) % 3);
                    cum += (exs[k].second - exs[k].first);
                }
            }
            for (size_t k = 0; k < exs.size(); ++k) {
                out << g.chrom << "\tSCANSION\texon\t" << (exs[k].first + 1) << "\t" << exs[k].second << "\t"
                    << std::fixed << std::setprecision(2) << sc << "\t" << g.strand << "\t.\t"
                    << "ID=" << tid << ".exon" << (k + 1) << ";Parent=" << tid << "\n";
                out << g.chrom << "\tSCANSION\tCDS\t" << (exs[k].first + 1) << "\t" << exs[k].second << "\t"
                    << std::fixed << std::setprecision(2) << sc << "\t" << g.strand << "\t" << phases[k] << "\t"
                    << "ID=" << tid << ".cds;Parent=" << tid << "\n";
            }
        };
        emit_tx(gid + ".t1", g.exons, g.score_nats, g.partial_5p, g.partial_3p, g.init_phase);
        for (size_t m = 0; m < g.alt_isoforms.size(); ++m) {
            const auto& iso = g.alt_isoforms[m];
            emit_tx(gid + ".t" + std::to_string(m + 2), iso.exons, iso.score_nats, iso.partial_5p, iso.partial_3p, iso.init_phase);
        }
    }
}

int main(int argc, char** argv) {
    try {
        std::string fa_path, out_path, rna_path, prot_path, diag_path;
        EngineConfig cfg;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--version" || a == "-V") {
#ifdef _OPENMP
                const int omp_on = 1, max_t = omp_get_max_threads();
#else
                const int omp_on = 0, max_t = 1;
#endif
                std::cout << "scansion-core 2.1.1 omp=" << omp_on << " max_threads=" << max_t << "\n";
                return 0;
            }
            if (a == "-i" && i + 1 < argc) fa_path = argv[++i];
            else if (a == "-o" && i + 1 < argc) out_path = argv[++i];
            else if (a == "--rna" && i + 1 < argc) rna_path = argv[++i];
            else if (a == "--proteins" && i + 1 < argc) prot_path = argv[++i];
            else if (a == "--diag" && i + 1 < argc) diag_path = argv[++i];
            else if (a == "--universal-plan" && i + 1 < argc) cfg.universal_plan_dir = argv[++i];
            else if (a == "--universal-apply" && i + 1 < argc) cfg.universal_apply_dir = argv[++i];
            else if (a == "--universal-hook" && i + 1 < argc) cfg.universal_hook_dir = argv[++i];
            else if ((a == "--neural-model" || a == "--pyramid-model") && i + 1 < argc) cfg.neural_model_path = argv[++i];
            else if (a == "--fdr" && i + 1 < argc) cfg.fdr_q = std::stod(argv[++i]);
            else if (a == "-t" && i + 1 < argc) {
                int tv = std::stoi(argv[++i]);
                if (tv <= 0) {
                    std::cerr << "Invalid -t value (expected >= 1): " << tv << "\n";
                    return 2;
                }
                cfg.threads = tv;
            }
            else if (a == "--seed" && i + 1 < argc) cfg.seed = std::stoull(argv[++i]);
            else if (a == "--no-partial") cfg.allow_partial = false;
            else if (a == "--gcode" && i + 1 < argc) {
                std::string gv = argv[++i];
                if (gv == "auto") cfg.gcode_table = 0;
                else if (gv == "1" || gv == "4" || gv == "6" || gv == "11") cfg.gcode_table = std::stoi(gv);
                else {
                    std::cerr << "Invalid --gcode value (supported: auto, 1, 4, 6, 11): " << gv << "\n";
                    return 2;
                }
            }
            else {
                std::cerr << "Unknown or incomplete argument: " << a << "\n";
                return 2;
            }
        }
        if (fa_path.empty() || out_path.empty()) {
            std::cerr << "Usage: scansion-core -i <genome.fa> -o <out.gff3> [--rna <gtf|junc.tsv>] [--proteins <blast6.tsv|spliced.gff3>] [--fdr 0.05] [-t threads] [--seed u64] [--diag diag.json]\n";
            return 2;
        }
        if (!std::isfinite(cfg.fdr_q) || !(cfg.fdr_q > 0.0 && cfg.fdr_q <= 1.0)) {
            std::cerr << "Invalid --fdr value (expected in (0, 1]): " << cfg.fdr_q << "\n";
            return 2;
        }

#ifdef _OPENMP
        bound_freed_memory((cfg.threads > 0) ? cfg.threads : omp_get_max_threads());
#endif
        auto contigs = read_fasta(fa_path);
        if (!rna_path.empty()) load_rna_evidence(rna_path, contigs);
        if (!prot_path.empty()) load_protein_evidence(prot_path, contigs);

        auto res = run_scansion(contigs, cfg);
        write_gff3(out_path, res.genes, contigs, res.diag.genetic_code);

        const auto& d = res.diag;
        std::cerr << "[SCANSION] bp=" << d.total_bp
                  << " GC=" << std::fixed << std::setprecision(1) << (100.0 * d.mean_gc) << "%"
                  << " bins=" << d.gc_bins
                  << " gcode=" << d.genetic_code
                  << " splice=" << (d.splicing_enabled ? "ON" : "OFF")
                  << " rbs=" << (d.rbs_enabled ? "ON" : "OFF")
                  << " ov=" << (d.operon_overlap_enabled ? "ON" : "OFF")
                  << " seeds=" << d.n_stage0_seeds
                  << " em=" << d.em_iters_run
                  << " intMed=" << int(d.intron_median_bp)
                  << " raw=" << d.n_genes_raw
                  << " decoy=" << d.n_genes_decoy
                  << " tau=" << std::setprecision(2) << d.fdr_score_threshold
                  << " final=" << d.n_genes_final
                  << " wall=" << std::setprecision(2) << d.wall_sec << "s\n";

        if (!diag_path.empty()) {
            std::ofstream dj(diag_path);
            dj << "{\n"
               << "  \"total_bp\": " << d.total_bp << ",\n"
               << "  \"mean_gc\": " << d.mean_gc << ",\n"
               << "  \"gc_bins\": " << d.gc_bins << ",\n"
               << "  \"genetic_code\": " << d.genetic_code << ",\n"
               << "  \"splicing_enabled\": " << (d.splicing_enabled ? "true" : "false") << ",\n"
               << "  \"rbs_enabled\": " << (d.rbs_enabled ? "true" : "false") << ",\n"
               << "  \"operon_overlap_enabled\": " << (d.operon_overlap_enabled ? "true" : "false") << ",\n"
               << "  \"alt_starts_enabled\": " << (d.alt_starts_enabled ? "true" : "false") << ",\n"
               << "  \"n_stage0_seeds\": " << d.n_stage0_seeds << ",\n"
               << "  \"n_stage0_exon_seeds\": " << d.n_stage0_exon_seeds << ",\n"
               << "  \"em_iters_run\": " << d.em_iters_run << ",\n"
               << "  \"intron_median_bp\": " << d.intron_median_bp << ",\n"
               << "  \"n_genes_raw\": " << d.n_genes_raw << ",\n"
               << "  \"n_genes_decoy\": " << d.n_genes_decoy << ",\n"
               << "  \"fdr_score_threshold\": " << d.fdr_score_threshold << ",\n"
               << "  \"n_genes_final\": " << d.n_genes_final << ",\n"
               << "  \"wall_sec\": " << d.wall_sec << ",\n"
               << "  \"termination_reason\": \"" << d.termination_reason << "\"\n"
               << "}\n";
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[SCANSION ERROR] " << ex.what() << "\n";
        return 1;
    }
}
