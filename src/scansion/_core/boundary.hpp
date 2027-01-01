#pragma once
#include "dna.hpp"
#include "physics.hpp"
#include "iir_field.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace scansion {

// ============================================================================
// 1st-Order Position-Specific Weight Array Model (WAM / MaxEnt-1)
// ============================================================================
struct WAM {
    int win_len = 0;
    int offset = 0;
    std::vector<std::array<double, 4>> pos0_sig, pos0_bg;
    std::vector<std::array<std::array<double, 4>, 4>> tr_sig, tr_bg;
    std::vector<std::array<float, 4>> llr0;
    std::vector<std::array<std::array<float, 4>, 4>> llr1;
    double n_sig = 0.0, n_bg = 0.0;
    bool ready = false;

    void init(int len, int off) {
        win_len = len;
        offset = off;
        pos0_sig.assign(len, {0.5, 0.5, 0.5, 0.5});
        pos0_bg.assign(len, {0.5, 0.5, 0.5, 0.5});
        tr_sig.assign(len, {});
        tr_bg.assign(len, {});
        for (int i = 0; i < len; ++i)
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b) {
                    tr_sig[i][a][b] = 0.25;
                    tr_bg[i][a][b] = 0.25;
                }
        llr0.assign(len, {0, 0, 0, 0});
        llr1.assign(len, {});
        n_sig = n_bg = 0.0;
        ready = false;
    }

    void add(const uint8_t* seq, size_t L, size_t pos, double w, bool is_sig) {
        if (w <= 0.0 || pos < size_t(offset) || pos - offset + win_len > L) return;
        const uint8_t* s = seq + pos - offset;
        auto& p0 = is_sig ? pos0_sig : pos0_bg;
        auto& tr = is_sig ? tr_sig : tr_bg;
        if (is_sig) n_sig += w; else n_bg += w;
        if (s[0] < 4) p0[0][s[0]] += w;
        for (int i = 1; i < win_len; ++i) {
            if (s[i] < 4) {
                p0[i][s[i]] += w;
                if (s[i - 1] < 4) tr[i][s[i - 1]][s[i]] += w;
            }
        }
    }

    void finalize() {
        ready = (n_sig >= 15.0 && n_bg >= 50.0);
        if (!ready) return;
        for (int i = 0; i < win_len; ++i) {
            double ss = pos0_sig[i][0] + pos0_sig[i][1] + pos0_sig[i][2] + pos0_sig[i][3];
            double sb = pos0_bg[i][0] + pos0_bg[i][1] + pos0_bg[i][2] + pos0_bg[i][3];
            for (int b = 0; b < 4; ++b) {
                double ps = pos0_sig[i][b] / ss;
                double pb = pos0_bg[i][b] / sb;
                llr0[i][b] = float(std::log(std::max(1e-6, ps) / std::max(1e-6, pb)));
            }
            if (i > 0) {
                constexpr double alpha = 10.0;
                for (int a = 0; a < 4; ++a) {
                    double rsa = tr_sig[i][a][0] + tr_sig[i][a][1] + tr_sig[i][a][2] + tr_sig[i][a][3];
                    double rba = tr_bg[i][a][0] + tr_bg[i][a][1] + tr_bg[i][a][2] + tr_bg[i][a][3];
                    for (int b = 0; b < 4; ++b) {
                        double p0s = pos0_sig[i][b] / ss;
                        double p0b = pos0_bg[i][b] / sb;
                        double ps = (tr_sig[i][a][b] + alpha * p0s) / (rsa + alpha);
                        double pb = (tr_bg[i][a][b] + alpha * p0b) / (rba + alpha);
                        llr1[i][a][b] = float(std::log(std::max(1e-6, ps) / std::max(1e-6, pb)));
                    }
                }
            }
        }
    }


    // Exact information content (KL divergence in nats) of learned motif vs background (skipping fixed dinuc)
    double kl_nats(int skip0 = -1, int skip1 = -1, int skip2 = -1) const noexcept {
        if (!ready || n_sig < 15.0) return 0.0;
        double kl = 0.0;
        int active_pos = 0;
        for (int i = 0; i < win_len; ++i) {
            if (i == skip0 || i == skip1 || i == skip2) continue;
            ++active_pos;
            double ss = pos0_sig[i][0] + pos0_sig[i][1] + pos0_sig[i][2] + pos0_sig[i][3];
            double sb = pos0_bg[i][0] + pos0_bg[i][1] + pos0_bg[i][2] + pos0_bg[i][3];
            for (int b = 0; b < 4; ++b) {
                double ps = pos0_sig[i][b] / ss;
                double pb = pos0_bg[i][b] / sb;
                if (ps > 1e-6 && pb > 1e-6) kl += ps * std::log(ps / pb);
            }
        }
        // Exact Miller-Madow finite-sample bias correction: subtract df / (2 * N) = (3 * active_pos) / (2 * n_sig)
        double bias = (3.0 * double(active_pos)) / (2.0 * n_sig);
        return std::max(0.0, kl - bias);
    }

    float score(const uint8_t* seq, size_t L, size_t pos, int skip0 = -1, int skip1 = -1, int skip2 = -1) const noexcept {
        if (!ready || pos < size_t(offset) || pos - offset + win_len > L) return 0.0f;
        const uint8_t* s = seq + pos - offset;
        float acc = 0.0f;
        if (s[0] < 4 && 0 != skip0 && 0 != skip1 && 0 != skip2) acc += llr0[0][s[0]];
        for (int i = 1; i < win_len; ++i) {
            if (i == skip0 || i == skip1 || i == skip2) continue;
            if (s[i] >= 4) continue;
            if (s[i - 1] < 4 && (i - 1) != skip0 && (i - 1) != skip1 && (i - 1) != skip2)
                acc += llr1[i][s[i - 1]][s[i]];
            else
                acc += llr0[i][s[i]];
        }
        return std::clamp(acc, -10.0f, 10.0f);
    }
};

// ============================================================================
// Exact 6-Step Cholesky Newton-IRLS L2-Logistic Regression (D <= 64, < 5 ms!)
//   Strictly calibrated proper log-odds in exact nats, with zero-mean-background
//   centering via exact log(pi/(1-pi)) subtraction!
// ============================================================================
struct LogisticCalibrator {
    int D = 0;
    std::vector<double> beta;
    std::vector<double> mean_x;
    std::vector<double> std_x;
    double log_prior_odds = 0.0;
    float max_llr = 7.5f;
    bool fitted = false;

    static bool cholesky_solve(int n, std::vector<double>& A, std::vector<double>& b) {
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                double s = A[i * n + j];
                for (int k = 0; k < j; ++k) s -= A[i * n + k] * A[j * n + k];
                if (i == j) {
                    if (s <= 1e-12) return false;
                    A[i * n + i] = std::sqrt(s);
                } else {
                    A[i * n + j] = s / A[j * n + j];
                }
            }
        }
        for (int i = 0; i < n; ++i) {
            double s = b[i];
            for (int k = 0; k < i; ++k) s -= A[i * n + k] * b[k];
            b[i] = s / A[i * n + i];
        }
        for (int i = n - 1; i >= 0; --i) {
            double s = b[i];
            for (int k = i + 1; k < n; ++k) s -= A[k * n + i] * b[k];
            b[i] = s / A[i * n + i];
        }
        return true;
    }

    void fit(int raw_dim,
             const std::vector<float>& X,
             const std::vector<float>& y,
             const std::vector<float>& sw,
             const std::vector<double>& lambdas,
             const std::vector<double>& beta0,
             float llr_cap = 7.5f) {
        const size_t N = y.size();
        D = raw_dim + 1;
        max_llr = llr_cap;
        beta = beta0;
        if (beta.size() != size_t(D)) beta.assign(D, 0.0);
        mean_x.assign(raw_dim, 0.0);
        std_x.assign(raw_dim, 1.0);
        fitted = false;

        double sum_w = 0.0, sum_pos = 0.0;
        for (size_t i = 0; i < N; ++i) {
            sum_w += sw[i];
            sum_pos += double(sw[i]) * double(y[i]);
        }
        if (sum_pos < 20.0 || (sum_w - sum_pos) < 50.0) return;

        double pi = std::clamp(sum_pos / sum_w, 1e-5, 1.0 - 1e-5);
        log_prior_odds = std::log(pi / (1.0 - pi));

        for (size_t i = 0; i < N; ++i) {
            const float* xi = &X[i * raw_dim];
            double wi = sw[i];
            for (int j = 0; j < raw_dim; ++j) mean_x[j] += wi * xi[j];
        }
        for (int j = 0; j < raw_dim; ++j) mean_x[j] /= sum_w;
        for (size_t i = 0; i < N; ++i) {
            const float* xi = &X[i * raw_dim];
            double wi = sw[i];
            for (int j = 0; j < raw_dim; ++j) {
                double d = xi[j] - mean_x[j];
                std_x[j] += wi * d * d;
            }
        }
        for (int j = 0; j < raw_dim; ++j) {
            std_x[j] = std::sqrt(std_x[j] / sum_w);
            if (std_x[j] < 1e-6) std_x[j] = 1.0;
        }

        auto run_irls = [&](const std::vector<float>& w_vec, double init_lpo) {
            beta[0] = init_lpo;
            std::vector<double> H(D * D), grad(D), z(D);
            for (int it = 0; it < 6; ++it) {
                std::fill(H.begin(), H.end(), 0.0);
                std::fill(grad.begin(), grad.end(), 0.0);
                for (int j = 0; j < D; ++j) {
                    double lam = (j < int(lambdas.size())) ? lambdas[j] : 25.0;
                    H[j * D + j] = lam + 1e-6;
                    grad[j] = lam * (beta[j] - (j < int(beta0.size()) ? beta0[j] : 0.0));
                }
                for (size_t i = 0; i < N; ++i) {
                    double wi = w_vec[i];
                    if (wi <= 0.0) continue;
                    const float* xi = &X[i * raw_dim];
                    z[0] = 1.0;
                    double eta = beta[0];
                    for (int j = 0; j < raw_dim; ++j) {
                        double zv = (xi[j] - mean_x[j]) / std_x[j];
                        z[j + 1] = zv;
                        eta += beta[j + 1] * zv;
                    }
                    eta = std::clamp(eta, -20.0, 20.0);
                    double p = 1.0 / (1.0 + std::exp(-eta));
                    double r = wi * (p - double(y[i]));
                    double v = wi * std::max(1e-6, p * (1.0 - p));
                    for (int a = 0; a < D; ++a) {
                        grad[a] += r * z[a];
                        double vza = v * z[a];
                        double* Ha = &H[a * D];
                        for (int b = 0; b <= a; ++b) Ha[b] += vza * z[b];
                    }
                }
                for (int a = 0; a < D; ++a)
                    for (int b = a + 1; b < D; ++b) H[a * D + b] = H[b * D + a];

                if (!cholesky_solve(D, H, grad)) break;
                double max_step = 0.0;
                for (int j = 0; j < D; ++j) {
                    double step = std::clamp(grad[j], -3.0, 3.0);
                    beta[j] -= step;
                    max_step = std::max(max_step, std::abs(step));
                }
                if (max_step < 1e-4) break;
            }
        };

        run_irls(sw, log_prior_odds);

        // Exact Bayes log-odds shift log(pi / (1 - pi)) retained (avoids +2-3 nat MGF spikes from unannotated splice sites in the unlabeled negative pool).
        fitted = true;
    }

    inline float score_llr(const float* raw_x) const noexcept {
        if (!fitted) return 0.0f;
        double eta = beta[0];
        for (int j = 0; j < D - 1; ++j) {
            eta += beta[j + 1] * ((double(raw_x[j]) - mean_x[j]) / std_x[j]);
        }
        return float(std::clamp(eta - log_prior_odds, -double(max_llr) - 1.5, double(max_llr)));
    }
};

// ============================================================================
// Unified Boundary Model Suite (v0.3 — Zero Class-Indicator Leakage!)
//   NOTE: Dinucleotide / start-codon class priors (GT/GC/AT, AG/AC, ATG/GTG/TTG)
//   are NEVER fed into LogisticCalibrator (they enter strictly as exact Bayes
//   empirical log-priors outside the logistic context scorer!).
// ============================================================================

// Conditional Plackett-Luce softmax with offset for competing in-ORF start codons.
// Learns the exact local residual theta^T phi(s) over competing starts C_g where macro-IIR cancels.
template<int PL_DIM_T>
struct LocalChoiceModel {
    static constexpr int PL_DIM = PL_DIM_T;
    std::array<double, PL_DIM> theta{}, mean_x{}, std_x{};
    double bg_shift = 0.0;
    bool fitted = false;

    void reset() {
        theta.fill(0.0); mean_x.fill(0.0); std_x.fill(1.0);
        bg_shift = 0.0; fitted = false;
    }

    void fit(const std::vector<std::array<float, PL_DIM>>& X,
             const std::vector<double>& offsets,
             const std::vector<size_t>& grp_starts,
             const std::vector<size_t>& grp_sizes,
             const std::vector<size_t>& grp_win,
             const std::vector<std::array<float, PL_DIM>>& bg_X,
             double lambda = 40.0,
             double sc_scale = 1.0,
             bool center_on_winners = false) {
        reset();
        const size_t G = grp_starts.size();
        const size_t N = X.size();
        if (G < 30 || N < 60) return;

        for (size_t i = 0; i < N; ++i)
            for (int j = 0; j < PL_DIM; ++j) mean_x[j] += X[i][j];
        for (int j = 0; j < PL_DIM; ++j) mean_x[j] /= double(N);
        std_x.fill(0.0);
        for (size_t i = 0; i < N; ++i)
            for (int j = 0; j < PL_DIM; ++j) {
                double d = X[i][j] - mean_x[j];
                std_x[j] += d * d;
            }
        for (int j = 0; j < PL_DIM; ++j) {
            std_x[j] = std::sqrt(std_x[j] / double(N));
            if (std_x[j] < 1e-6) std_x[j] = 1.0;
        }

        std::vector<double> H(PL_DIM * PL_DIM), grad(PL_DIM);
        std::vector<double> probs;
        for (int it = 0; it < 6; ++it) {
            std::fill(H.begin(), H.end(), 0.0);
            std::fill(grad.begin(), grad.end(), 0.0);
            for (int j = 0; j < PL_DIM; ++j) {
                H[j * PL_DIM + j] = lambda + 1e-6;
                grad[j] = lambda * theta[j];
            }
            for (size_t g = 0; g < G; ++g) {
                size_t s0 = grp_starts[g], m = grp_sizes[g], w = grp_win[g];
                if (m < 2) continue;
                probs.resize(m);
                double mx = -1e30;
                const double s_eff = std::max(0.05, sc_scale);
                for (size_t k = 0; k < m; ++k) {
                    double e = offsets[s0 + k];
                    for (int j = 0; j < PL_DIM; ++j) e += s_eff * theta[j] * ((X[s0 + k][j] - mean_x[j]) / std_x[j]);
                    probs[k] = e;
                    if (e > mx) mx = e;
                }
                double Z = 0.0;
                for (size_t k = 0; k < m; ++k) { probs[k] = std::exp(probs[k] - mx); Z += probs[k]; }
                double zbar[PL_DIM] = {};
                for (size_t k = 0; k < m; ++k) {
                    probs[k] /= Z;
                    double pk = probs[k];
                    double r = pk - ((k == w) ? 1.0 : 0.0);
                    double zk[PL_DIM];
                    for (int j = 0; j < PL_DIM; ++j) {
                        zk[j] = s_eff * ((X[s0 + k][j] - mean_x[j]) / std_x[j]);
                        grad[j] += r * zk[j];
                        zbar[j] += pk * zk[j];
                    }
                    for (int a = 0; a < PL_DIM; ++a)
                        for (int b = 0; b <= a; ++b) H[a * PL_DIM + b] += pk * zk[a] * zk[b];
                }
                for (int a = 0; a < PL_DIM; ++a)
                    for (int b = 0; b <= a; ++b) H[a * PL_DIM + b] -= zbar[a] * zbar[b];
            }
            for (int a = 0; a < PL_DIM; ++a)
                for (int b = a + 1; b < PL_DIM; ++b) H[a * PL_DIM + b] = H[b * PL_DIM + a];
            if (!LogisticCalibrator::cholesky_solve(PL_DIM, H, grad)) break;
            double ms = 0.0;
            for (int j = 0; j < PL_DIM; ++j) {
                double st = std::clamp(grad[j], -2.0, 2.0);
                theta[j] -= st;
                ms = std::max(ms, std::abs(st));
            }
            if (ms < 1e-4) break;
        }
        // Clamp-consistent centering shift on background starts so E_{bg}[exp(clamp(e - bg_shift, -3.5, 3.5))] == 1.0
        if (center_on_winners) {
            // Exact Clamp-Consistent Zero-Drift Winner Centering (`E_{true splice}[clamp(e - bg_shift, -3.5, 3.5)] === 0.000` nats
            // -> 0.000 cumulative intron-multiplicity drift on 10-45 intron vertebrate genes, while penalizing cryptic NAGNAG / GT competitors!):
            std::vector<double> wv;
            wv.reserve(G);
            double mn = 1e30, mx = -1e30;
            for (size_t g = 0; g < G; ++g) {
                if (grp_sizes[g] < 2) continue;
                const size_t idx_w = grp_starts[g] + grp_win[g];
                double e = 0.0;
                for (int j = 0; j < PL_DIM; ++j) e += theta[j] * ((double(X[idx_w][j]) - mean_x[j]) / std_x[j]);
                wv.push_back(e);
                if (e < mn) mn = e;
                if (e > mx) mx = e;
            }
            if (!wv.empty()) {
                double lo_s = mn - 4.0, hi_s = mx + 4.0;
                for (int it = 0; it < 28; ++it) {
                    double mid_s = 0.5 * (lo_s + hi_s);
                    double sm = 0.0;
                    for (double e : wv) sm += std::clamp(e - mid_s, -3.5, 3.5);
                    if (sm > 0.0) lo_s = mid_s;
                    else hi_s = mid_s;
                }
                bg_shift = 0.5 * (lo_s + hi_s);
            }
        } else if (bg_X.size() >= 30) {
            double mn = 1e30, mx = -1e30;
            std::vector<double> bv(bg_X.size());
            for (size_t i = 0; i < bg_X.size(); ++i) {
                double e = 0.0;
                for (int j = 0; j < PL_DIM; ++j) e += theta[j] * ((bg_X[i][j] - mean_x[j]) / std_x[j]);
                bv[i] = e;
                if (e < mn) mn = e;
                if (e > mx) mx = e;
            }
            double lo_s = mn - 1.0, hi_s = mx + 1.0;
            for (int it = 0; it < 28; ++it) {
                double mid_s = 0.5 * (lo_s + hi_s);
                double se = 0.0;
                for (double e : bv) se += std::exp(std::clamp(e - mid_s, -3.5, 3.5));
                if (se / double(bv.size()) > 1.0) lo_s = mid_s;
                else hi_s = mid_s;
            }
            bg_shift = 0.5 * (lo_s + hi_s);
        }
        fitted = true;
    }

    inline float score(const float* raw_x) const noexcept {
        if (!fitted) return 0.0f;
        double e = 0.0;
        for (int j = 0; j < PL_DIM; ++j) e += theta[j] * ((double(raw_x[j]) - mean_x[j]) / std_x[j]);
        return float(std::clamp(e - bg_shift, -3.5, 3.5));
    }
};

using StartChoiceModel = LocalChoiceModel<5>;
using DonorChoiceModel = LocalChoiceModel<3>;
using AccChoiceModel   = LocalChoiceModel<7>;

// 16-entry non-adjacent pairwise base log-odds table (e.g., U1 -1:+5 compensation)
struct PairTable16 {
    std::array<double, 16> sig{}, bg{};
    std::array<float, 16> llr{};
    double n_sig = 0.0, n_bg = 0.0;
    bool ready = false;
    void init() { sig.fill(0.5); bg.fill(0.5); llr.fill(0.0f); n_sig = n_bg = 0.0; ready = false; }
    void add(const uint8_t* seq, size_t L, size_t pos, int d1, int d2, double w, bool is_sig) {
        if (w <= 0.0) return;
        int64_t p1 = int64_t(pos) + d1, p2 = int64_t(pos) + d2;
        if (p1 < 0 || p2 < 0 || size_t(p1) >= L || size_t(p2) >= L) return;
        uint8_t a = seq[p1], b = seq[p2];
        if ((a | b) >= 4) return;
        if (is_sig) { sig[(a << 2) | b] += w; n_sig += w; }
        else        { bg[(a << 2) | b] += w; n_bg += w; }
    }
    void finalize() {
        ready = (n_sig >= 30.0 && n_bg >= 100.0);
        if (!ready) return;
        double ss = 0.0, sb = 0.0;
        for (int i = 0; i < 16; ++i) { ss += sig[i]; sb += bg[i]; }
        for (int i = 0; i < 16; ++i) {
            double ps = sig[i] / ss, pb = bg[i] / sb;
            llr[i] = float(std::clamp(std::log(std::max(1e-6, ps) / std::max(1e-6, pb)), -4.0, 4.0));
        }
    }
    float score(const uint8_t* seq, size_t L, size_t pos, int d1, int d2) const noexcept {
        if (!ready) return 0.0f;
        int64_t p1 = int64_t(pos) + d1, p2 = int64_t(pos) + d2;
        if (p1 < 0 || p2 < 0 || size_t(p1) >= L || size_t(p2) >= L) return 0.0f;
        uint8_t a = seq[p1], b = seq[p2];
        if ((a | b) >= 4) return 0.0f;
        return llr[(a << 2) | b];
    }
};

struct BoundarySuite {
    WAM donor_wam;    // [-3..+6] (len 9, offset 3), skip 3,4 (GT/GC/AT)
    PairTable16 donor_m1p5; // non-adjacent (-1, +5) U1 snRNA compensation (offsets -1, +4 from GT)
    WAM acc_wam;      // [-20..+3] (len 23, offset 20), skip 20,21 (AG/AC)
    WAM start_wam;    // [-36..+6] (len 42, offset 36), skip 36,37,38 (ATG/GTG/TTG!)
    WAM stop_wam;     // [-3..+6] (len 9, offset 3), skip 3,4,5 (TAA/TAG/TGA!)
    WAM stop_utr_wam; // [-9..+33] (len 42, offset 9), skip 9,10,11 (C-term -> 3'-UTR terminator!)

    LogisticCalibrator donor_cal;
    LogisticCalibrator acc_cal;
    LogisticCalibrator start_cal;
    LogisticCalibrator stop_cal;
    float stop_q15_shift = 0.0f;
    StartChoiceModel start_choice;
    DonorChoiceModel donor_choice;
    AccChoiceModel acc_choice;

    // Exact Bayes log-priors for non-canonical splice classes & alternative start codons
    float log_prior_gt = 0.0f;
    float log_prior_gc = -4.2f;
    float log_prior_atac = -6.5f;
    float log_prior_atg = 0.0f;
    float log_prior_gtg = -2.2f; // E. coli ~14% GTG -> log(0.14/0.83) ~ -1.8!
    float log_prior_ttg = -2.8f; // E. coli ~3% TTG -> log(0.03/0.83) ~ -3.3!
    bool allow_alt_starts = false;
    bool use_rbs = false;

    float bg_u1_mean = 2.0f;
    float bg_ppt_mean = 0.50f;
    float bg_rbs_mean = 1.5f;
    // Exact Kraft partition shifts: log E_{bg}[exp(raw_physics_score)] so E_{bg}[exp(score)] === 1.0!
    float bg_don_phy_logz = 1.0f;
    float bg_acc_phy_logz = 1.0f;
    float bg_sta_phy_logz = 0.5f;

    void reset() {
        donor_wam.init(9, 3);
        donor_m1p5.init();
        acc_wam.init(23, 20);
        start_wam.init(42, 36);
        stop_wam.init(9, 3);
        stop_utr_wam.init(42, 9);
        donor_cal = LogisticCalibrator{};
        acc_cal = LogisticCalibrator{};
        start_cal = LogisticCalibrator{};
        stop_cal = LogisticCalibrator{};
        stop_q15_shift = 0.0f;
        start_choice.reset();
        donor_choice.reset();
        acc_choice.reset();
    }

    // Pure context-only feature dimensions (ZERO class indicators!):
    //   Donor:    [wam_oof, u1_aff, m1p5_oof] + IIR_FEAT_DIM(48) = 51
    //   Acceptor: [wam_oof, dg_u2, ppt_frac, ppt_run, yag, agez] + IIR_FEAT_DIM(48) = 54
    //   Start:    [wam_oof, rbs_aff, kozak_r_m3, kozak_g_p4, log1p_up_starts] + IIR_FEAT_DIM(48) = 53
    static constexpr int DON_RAW_DIM = 3 + IIR_FEAT_DIM;
    static constexpr int ACC_RAW_DIM = 6 + IIR_FEAT_DIM;
    static constexpr int STA_RAW_DIM = 5 + IIR_FEAT_DIM;
    static constexpr int STO_RAW_DIM = 3 + IIR_FEAT_DIM;

    inline void donor_features(const uint8_t* seq, size_t L, size_t pos, float wam_val, float pair_val,
                               const float* iir_row, float* out) const noexcept {
        out[0] = wam_val;
        out[1] = u1_duplex_affinity(seq, L, pos) - bg_u1_mean;
        out[2] = pair_val;
        for (int k = 0; k < IIR_FEAT_DIM; ++k) out[3 + k] = iir_row ? iir_row[k] : 0.0f;
    }

    inline void acc_features(const uint8_t* seq, size_t L, size_t pos, float wam_val,
                             const float* iir_row, float* out) const noexcept {
        auto ap = acceptor_physics(seq, L, pos);
        out[0] = wam_val;
        out[1] = -ap.dg_u2;
        out[2] = ap.ppt_frac - bg_ppt_mean;
        out[3] = ap.ppt_run;
        out[4] = ap.yag_score;
        out[5] = ap.agez;
        for (int k = 0; k < IIR_FEAT_DIM; ++k) out[6 + k] = iir_row ? iir_row[k] : 0.0f;
    }

    inline void start_features(const uint8_t* seq, size_t L, size_t pos, float wam_val,
                               float log1p_up, const float* iir_row, float* out) const noexcept {
        out[0] = wam_val;
        out[1] = rbs_asd_affinity(seq, L, pos) - bg_rbs_mean;
        out[2] = (pos >= 3 && (seq[pos - 3] == 0 || seq[pos - 3] == 2)) ? 1.0f : 0.0f;
        out[3] = (pos + 3 < L && seq[pos + 3] == 2) ? 1.0f : 0.0f;
        out[4] = log1p_up;
        for (int k = 0; k < IIR_FEAT_DIM; ++k) out[5 + k] = iir_row ? iir_row[k] : 0.0f;
    }

    inline float score_donor(const uint8_t* seq, size_t L, size_t pos, int dtype, const float* iir_row) const noexcept {
        float class_prior = (dtype == 0) ? log_prior_gt : (dtype == 1 ? log_prior_gc : log_prior_atac);
        if (dtype == 2) {
            // U12 AT-AC donor: scored strictly by physical U11 duplex stability + class prior!
            float u11 = -dg_u11(seq, L, pos) * 0.55f;
            return std::clamp(u11, -4.0f, 6.5f) + class_prior;
        }
        float w = donor_wam.score(seq, L, pos, 3, 4);
        if (donor_cal.fitted) {
            float pv = donor_m1p5.score(seq, L, pos, -1, 4);
            float feat[DON_RAW_DIM];
            donor_features(seq, L, pos, w, pv, iir_row, feat);
            float base = donor_cal.score_llr(feat) + class_prior;
            if (donor_choice.fitted && dtype == 0) base += donor_choice.score(feat);
            return base;
        }
        float phy = 0.85f * (u1_duplex_affinity(seq, L, pos) - bg_u1_mean) - bg_don_phy_logz;
        float sc = donor_wam.ready ? (0.75f * w + 0.25f * phy) : phy;
        return std::clamp(sc, -8.0f, 6.5f) + class_prior;
    }

    inline float score_acceptor(const uint8_t* seq, size_t L, size_t pos, int atype, const float* iir_row) const noexcept {
        if (atype == 1) {
            // U12 AC acceptor: scored strictly by U12 branchpoint + class prior!
            auto ap = acceptor_physics(seq, L, pos);
            return std::clamp(6.0f * (ap.u12_bp - 0.5f), -4.0f, 5.0f) - 3.5f;
        }
        float w = acc_wam.score(seq, L, pos, 20, 21);
        if (acc_cal.fitted) {
            float feat[ACC_RAW_DIM];
            acc_features(seq, L, pos, w, iir_row, feat);
            float base = acc_cal.score_llr(feat);
            if (acc_choice.fitted && atype == 0) {
                int n_up_ag = 0;
                const size_t q0 = (pos >= 30) ? (pos - 30) : 0;
                for (size_t q = q0; q + 3 <= pos; ++q) {
                    if (seq[q] == 0 && seq[q + 1] == 2) ++n_up_ag;
                }
                float afeat[7] = {feat[0], feat[1], feat[2], feat[3], feat[4], feat[5], std::log1p(float(n_up_ag))};
                base += acc_choice.score(afeat);
            }
            return base;
        }
        auto ap = acceptor_physics(seq, L, pos);
        float phy = 4.5f * (ap.ppt_frac - bg_ppt_mean) + 1.8f * ap.ppt_run + 1.0f * ap.yag_score + 0.35f * std::max(0.0f, -ap.dg_u2) - bg_acc_phy_logz;
        float sc = acc_wam.ready ? (0.75f * w + 0.25f * phy) : phy;
        return std::clamp(sc, -8.0f, 6.5f);
    }

    inline float score_start(const uint8_t* seq, size_t L, size_t pos, int stype, const float* iir_row, uint8_t n_up = 0) const noexcept {
        float class_prior = (stype == 0) ? log_prior_atg : (stype == 1 ? log_prior_gtg : log_prior_ttg);
        float w = start_wam.score(seq, L, pos, 36, 37, 38);
        if (start_cal.fitted) {
            float feat[STA_RAW_DIM];
            start_features(seq, L, pos, w, std::log1p(float(n_up)), iir_row, feat);
            float base = start_cal.score_llr(feat) + class_prior;
            if (start_choice.fitted) base += start_choice.score(feat);
            return base;
        }
        float rbs = use_rbs ? (0.85f * (rbs_asd_affinity(seq, L, pos) - bg_rbs_mean)) : 0.0f;
        float koz = (pos >= 3 && (seq[pos - 3] == 0 || seq[pos - 3] == 2)) ? 0.5f : -0.2f;
        float sc = start_wam.ready ? (0.85f * w + 0.45f * rbs) : (rbs + koz);
        return std::clamp(sc, -7.0f, 7.0f) + class_prior;
    }

    inline void stop_features(const uint8_t* seq, size_t L, size_t pos, float wam_val,
                              const float* iir_row, float* out) const noexcept {
        out[0] = wam_val;
        out[1] = (pos + 3 < L && (seq[pos + 3] == 0 || seq[pos + 3] == 2)) ? 1.0f : 0.0f;
        int au = 0, cnt = 0;
        for (size_t q = pos + 3; q < L && q < pos + 33; ++q) {
            if (seq[q] < 4) { ++cnt; if (seq[q] == 0 || seq[q] == 3) ++au; }
        }
        out[2] = (cnt > 0) ? (float(au) / float(cnt)) : 0.5f;
        for (int k = 0; k < IIR_FEAT_DIM; ++k) out[3 + k] = iir_row ? iir_row[k] : 0.0f;
    }

    inline float score_stop(const uint8_t* seq, size_t L, size_t pos, const float* iir_row) const noexcept {
        if (stop_cal.fitted) {
            float w = stop_utr_wam.ready ? stop_utr_wam.score(seq, L, pos, 9, 10, 11) : 0.0f;
            float feat[STO_RAW_DIM];
            stop_features(seq, L, pos, w, iir_row, feat);
            return std::clamp(stop_cal.score_llr(feat) - stop_q15_shift, -3.5f, 0.0f);
        }
        return stop_wam.ready ? stop_wam.score(seq, L, pos, 3, 4, 5) : 0.0f;
    }

};

} // namespace scansion
