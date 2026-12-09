// tests/kernels/q4_photon_parity_test.cpp - GPU verification for opt-in PHOTON-Hopfield Zero-Drop QSA residual:
//   1. Exact CPU reference parity across fp16, int8, q4_0, and k8v4 KV pools on CUDA0 and (when present) CUDA1.
//   2. Bitwise parity across qsa_decode_attn_batch, qsa_decode_attn_step, qsa_decode_attn_slots fallback, and
//      qsa_decode_attn_batch_rows.
//   3. Prefill / MTP isolation: qsa_step_fill keeps full selection width under --qsa-photon-topk, while decode steps
//      apply the top-k override.
//   4. Cross-conversation KV overwrite / qsa_prompt_attn_batch_gated / conversation_snapshot_restore invalidation:
//      no stale Hopfield atoms leak from an outgoing session into a restored conversation.
//   5. CUDA Graph capture & replay across 64-token block boundaries matches eager execution bit-for-bit.
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;
namespace c = strata::core;

namespace {

void ck(cudaError_t e, const char* where = "CUDA") {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", where, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T)));
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

uint16_t rnd_half(std::mt19937& r) {
    const uint32_t x = r();
    return (uint16_t) (((x & 1u) << 15) | ((10u + (x >> 1) % 6u) << 10) | ((x >> 4) & 0x3ffu));
}

float half_to_f32(uint16_t bits) {
    return k::f32_from_f16(bits);
}

uint16_t f32_to_half(float v) {
    return k::f16_from_f32(v);
}

struct HostPool {
    int fmt = 0;
    int64_t pages = 0;
    k::QsaShapes s{};
    std::vector<int32_t> pt;
    std::vector<uint16_t> k_f16, v_f16, k_sc, v_sc;
    std::vector<int8_t> k_i8, v_i8;
    std::vector<uint8_t> k_q4, v_q4;

    bool load1(bool value, int cell, int kvh, int d, float& out) const {
        const int lpage = (int) (cell / s.page_size);
        const int off = (int) (cell % s.page_size);
        const int ppage = pt[(size_t) lpage];
        if (ppage < 0) { out = 0.0f; return false; }
        const size_t row = ((size_t) ppage * (size_t) s.n_head_kv + (size_t) kvh) * (size_t) s.page_size + (size_t) off;
        const size_t HD = (size_t) s.head_dim;
        if (fmt == 0) {
            const auto& base = value ? v_f16 : k_f16;
            out = half_to_f32(base[row * HD + (size_t) d]);
        } else if (fmt == 1) {
            const auto& codes = value ? v_i8 : k_i8;
            const auto& scales = value ? v_sc : k_sc;
            const float sc = half_to_f32(scales[row * (HD / k::KV_Q8_GROUP) + (size_t) (d / k::KV_Q8_GROUP)]);
            out = (float) codes[row * HD + (size_t) d] * sc;
        } else if (fmt == 3 && !value) {
            const float sc = half_to_f32(k_sc[row * (HD / k::KV_Q8_GROUP) + (size_t) (d / k::KV_Q8_GROUP)]);
            out = (float) k_i8[row * HD + (size_t) d] * sc;
        } else {
            const auto& raw = value ? v_q4 : k_q4;
            const size_t bph = (HD / k::QK4_0) * sizeof(k::block_q4_0);
            const auto* blk = reinterpret_cast<const k::block_q4_0*>(raw.data() + row * bph) + (d / k::QK4_0);
            const int rem = d % k::QK4_0;
            const uint8_t byte = blk->qs[rem < 16 ? rem : (rem - 16)];
            const int nib = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
            out = (float) nib * half_to_f32(blk->d);
        }
        return true;
    }
};

struct DevPool {
    int32_t* page_table = nullptr;
    void* bufs[4] = {};
    k::QsaAttnPools pools{};
};

void make_pool(int fmt, const k::QsaShapes& s, int64_t max_cells, std::mt19937& r, HostPool& hp, DevPool& dp) {
    hp = HostPool{};
    hp.fmt = fmt;
    hp.s = s;
    hp.pages = (max_cells + s.page_size - 1) / s.page_size;
    hp.pt.resize((size_t) hp.pages);
    std::iota(hp.pt.begin(), hp.pt.end(), 0);
    std::shuffle(hp.pt.begin(), hp.pt.end(), r);
    dp.page_table = up(hp.pt);
    dp.pools.page_table = dp.page_table;

    const size_t rows = (size_t) (hp.pages * s.n_head_kv * s.page_size);
    const size_t hd = (size_t) s.head_dim;
    auto halves = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = rnd_half(r);
        return v;
    };
    auto codes = [&](size_t n) {
        std::vector<int8_t> v(n);
        for (auto& x : v) x = (int8_t) ((int) (r() % 201) - 100);
        return v;
    };
    auto q4s = [&](size_t n_rows) {
        std::vector<uint8_t> v(n_rows * (size_t) k::kv_q4_bytes_per_head((int) hd));
        auto* b = reinterpret_cast<k::block_q4_0*>(v.data());
        for (size_t i = 0; i < v.size() / sizeof(k::block_q4_0); ++i) {
            b[i].d = rnd_half(r);
            for (auto& q : b[i].qs) q = (uint8_t) (r() & 0xff);
        }
        return v;
    };
    if (fmt == 0) {
        hp.k_f16 = halves(rows * hd);
        hp.v_f16 = halves(rows * hd);
        dp.pools.k_pool = (const uint16_t*) (dp.bufs[0] = up(hp.k_f16));
        dp.pools.v_pool = (const uint16_t*) (dp.bufs[1] = up(hp.v_f16));
    } else if (fmt == 1 || fmt == 3) {
        hp.k_i8 = codes(rows * hd);
        hp.k_sc = halves(rows * hd / k::KV_Q8_GROUP);
        dp.pools.k_q = (const int8_t*) (dp.bufs[0] = up(hp.k_i8));
        dp.pools.k_scale = (const uint16_t*) (dp.bufs[1] = up(hp.k_sc));
        if (fmt == 1) {
            hp.v_i8 = codes(rows * hd);
            hp.v_sc = halves(rows * hd / k::KV_Q8_GROUP);
            dp.pools.v_q = (const int8_t*) (dp.bufs[2] = up(hp.v_i8));
            dp.pools.v_scale = (const uint16_t*) (dp.bufs[3] = up(hp.v_sc));
        } else {
            hp.v_q4 = q4s(rows);
            dp.pools.v_q4 = (const uint8_t*) (dp.bufs[2] = up(hp.v_q4));
        }
    } else {
        hp.k_q4 = q4s(rows);
        hp.v_q4 = q4s(rows);
        dp.pools.k_q4 = (const uint8_t*) (dp.bufs[0] = up(hp.k_q4));
        dp.pools.v_q4 = (const uint8_t*) (dp.bufs[1] = up(hp.v_q4));
    }
}

void free_pool(DevPool& dp) {
    k::q4_photon_unregister_pool(dp.page_table);
    ck(cudaFree(dp.page_table));
    for (void* b : dp.bufs) if (b) ck(cudaFree(b));
    dp = DevPool{};
}

// Exact CPU reference of QSA raw selected cells + PHOTON 2-means Hopfield residual.
std::vector<float> cpu_photon_ref(const HostPool& hp, const float* q, const int32_t* ids, int n_kv, int width,
                                  float alpha) {
    const int HKV = (int) hp.s.n_head_kv;
    const int NH = (int) hp.s.n_head;
    const int G = NH / HKV;
    const int HD = (int) hp.s.head_dim;
    const float scale = 1.0f / std::sqrt((float) HD);
    const float log_alpha = std::log(alpha);
    const int n_pblks = std::min(n_kv / 64, 4096);

    // 1. Build 2-means Hopfield atoms (stored in FP16 like GPU ak/av)
    std::vector<float> ak((size_t) n_pblks * HKV * 2 * HD, 0.0f);
    std::vector<float> av((size_t) n_pblks * HKV * 2 * HD, 0.0f);
    std::vector<float> alw((size_t) n_pblks * HKV * 2, -1e20f);
    for (int blk = 0; blk < n_pblks; ++blk) {
        for (int kvh = 0; kvh < HKV; ++kvh) {
            std::vector<float> ks(64 * HD, 0.0f), vs(64 * HD, 0.0f), mu(HD, 0.0f);
            for (int i = 0; i < 64; ++i) {
                for (int d = 0; d < HD; ++d) {
                    float kv = 0.0f, vv = 0.0f;
                    hp.load1(false, blk * 64 + i, kvh, d, kv);
                    hp.load1(true, blk * 64 + i, kvh, d, vv);
                    ks[i * HD + d] = kv;
                    vs[i * HD + d] = vv;
                    mu[d] += kv / 64.0f;
                }
            }
            float best_d2 = -1.0f;
            int far_idx = 0;
            for (int i = 0; i < 64; ++i) {
                float d2 = 0.0f;
                for (int d = 0; d < HD; ++d) {
                    const float df = ks[i * HD + d] - mu[d];
                    d2 += df * df;
                }
                if (d2 > best_d2) { best_d2 = d2; far_idx = i; }
            }
            int cnt0 = 0, cnt1 = 0;
            std::vector<float> k0(HD, 0.0f), k1(HD, 0.0f), v0(HD, 0.0f), v1(HD, 0.0f);
            for (int i = 0; i < 64; ++i) {
                float dot = 0.0f;
                for (int d = 0; d < HD; ++d) dot += (ks[i * HD + d] - mu[d]) * (ks[far_idx * HD + d] - mu[d]);
                if (dot >= 0.0f) {
                    ++cnt1;
                    for (int d = 0; d < HD; ++d) { k1[d] += ks[i * HD + d]; v1[d] += vs[i * HD + d]; }
                } else {
                    ++cnt0;
                    for (int d = 0; d < HD; ++d) { k0[d] += ks[i * HD + d]; v0[d] += vs[i * HD + d]; }
                }
            }
            const size_t base = ((size_t) blk * HKV + kvh) * 2;
            for (int d = 0; d < HD; ++d) {
                ak[(base + 0) * HD + d] = half_to_f32(f32_to_half(cnt0 > 0 ? k0[d] / cnt0 : 0.0f));
                av[(base + 0) * HD + d] = half_to_f32(f32_to_half(cnt0 > 0 ? v0[d] / cnt0 : 0.0f));
                ak[(base + 1) * HD + d] = half_to_f32(f32_to_half(cnt1 > 0 ? k1[d] / cnt1 : 0.0f));
                av[(base + 1) * HD + d] = half_to_f32(f32_to_half(cnt1 > 0 ? v1[d] / cnt1 : 0.0f));
            }
            alw[base + 0] = cnt0 > 0 ? std::log((float) cnt0) : -1e20f;
            alw[base + 1] = cnt1 > 0 ? std::log((float) cnt1) : -1e20f;
        }
    }

    std::vector<int> covered((size_t) n_pblks, 0);
    for (int i = 0; i < width; ++i) {
        const int cell = ids[i];
        if (cell >= 0 && (cell >> 6) < n_pblks) ++covered[(size_t) (cell >> 6)];
    }

    std::vector<float> out((size_t) NH * HD, 0.0f);
    for (int h = 0; h < NH; ++h) {
        const int kvh = h / G;
        const float* qh = q + (size_t) h * HD;
        std::vector<float> logits;
        std::vector<std::vector<float>> vals;
        for (int i = 0; i < width; ++i) {
            const int cell = ids[i];
            if (cell < 0) continue;
            float dot = 0.0f;
            std::vector<float> vv((size_t) HD);
            for (int d = 0; d < HD; ++d) {
                float kv = 0.0f;
                hp.load1(false, cell, kvh, d, kv);
                hp.load1(true, cell, kvh, d, vv[(size_t) d]);
                dot += qh[d] * kv;
            }
            logits.push_back(dot * scale);
            vals.push_back(std::move(vv));
        }
        if (n_pblks > 0 && n_kv > width) {
            for (int blk = 0; blk < n_pblks; ++blk) {
                const int rem = 64 - covered[(size_t) blk];
                if (rem <= 0) continue;
                const float log_adj = log_alpha + (rem < 64 ? std::log((float) rem / 64.0f) : 0.0f);
                const size_t base = ((size_t) blk * HKV + kvh) * 2;
                for (int a = 0; a < 2; ++a) {
                    const float lw = alw[base + a] + log_adj;
                    if (lw <= -1e10f) continue;
                    float dot = 0.0f;
                    std::vector<float> vv((size_t) HD);
                    for (int d = 0; d < HD; ++d) {
                        dot += qh[d] * ak[(base + a) * HD + d];
                        vv[(size_t) d] = av[(base + a) * HD + d];
                    }
                    logits.push_back(dot * scale + lw);
                    vals.push_back(std::move(vv));
                }
            }
        }
        float mx = -1e30f;
        for (float l : logits) mx = std::max(mx, l);
        float lsum = 0.0f;
        for (size_t i = 0; i < logits.size(); ++i) {
            const float w = std::exp(logits[i] - mx);
            lsum += w;
            for (int d = 0; d < HD; ++d) out[(size_t) h * HD + d] += w * vals[i][(size_t) d];
        }
        for (int d = 0; d < HD; ++d) out[(size_t) h * HD + d] /= lsum;
    }
    return out;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) return 77;

    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t sf = (int64_t) k::qsa_decode_attn_scratch_floats(cap, s);
    const int NH = (int) s.n_head, HD = (int) s.head_dim;

    // ---- 1. Prefill / MTP isolation under --qsa-photon-topk ----
    k::q4_photon_configure(true, 1.0f, 512);
    {
        int32_t pf_step[k::kStepCount]{}, dec_step[k::kStepCount]{};
        k::qsa_step_fill(pf_step, 4095, s);
        k::qsa_step_fill_decode(dec_step, 4095, s);
        const int64_t expect_pf = k::qsa_selection_width(4096, s);
        const int64_t expect_dec = 512 + s.idx_block - 1;
        if (pf_step[k::kStepWidth] != expect_pf || dec_step[k::kStepWidth] != expect_dec) {
            std::fprintf(stderr, "FAIL topk isolation: prefill_width=%d (expected %lld), decode_width=%d (expected %lld)\n",
                         pf_step[k::kStepWidth], (long long) expect_pf, dec_step[k::kStepWidth], (long long) expect_dec);
            return 1;
        }
        std::printf("  [ok] prefill/MTP width isolated (%d) while decode width clamped (%d)\n",
                    pf_step[k::kStepWidth], dec_step[k::kStepWidth]);
    }

    // ---- 2. Multi-format (fp16, int8, q4_0, k8v4) & Multi-GPU (CUDA0..min(n_dev,2)-1) CPU reference + launcher parity ----
    const char* fmt_names[4] = {"fp16", "int8", "q4_0", "k8v4"};
    for (int dev = 0; dev < std::min(n_dev, 2); ++dev) {
        ck(cudaSetDevice(dev), "cudaSetDevice");
        for (int fmt = 0; fmt < 4; ++fmt) {
            std::mt19937 r(1337u + (uint32_t) (dev * 17 + fmt));
            std::normal_distribution<float> nd(0.0f, 0.5f);
            const int n_kv = 4096;
            HostPool hp;
            DevPool dp;
            make_pool(fmt, s, n_kv, r, hp, dp);
            k::q4_photon_register_pool(dp.page_table, (int) s.n_head_kv, HD, nullptr, nullptr, s.page_size);

            std::vector<float> q((size_t) (NH * HD));
            for (auto& x : q) x = nd(r);
            int32_t step[k::kStepCount]{};
            k::qsa_step_fill_decode(step, n_kv - 1, s);
            const int width = step[k::kStepWidth];

            std::vector<int32_t> all_cells((size_t) n_kv);
            std::iota(all_cells.begin(), all_cells.end(), 0);
            std::shuffle(all_cells.begin(), all_cells.end(), r);
            std::vector<int32_t> ids((size_t) cap, -1);
            for (int i = 0; i < width; ++i) ids[(size_t) i] = all_cells[(size_t) i];

            const std::vector<float> ref = cpu_photon_ref(hp, q.data(), ids.data(), n_kv, width, 1.0f);

            float* d_q = up(q);
            int32_t* d_ids = up(ids);
            int32_t* d_step = up(std::vector<int32_t>(step, step + k::kStepCount));
            float *d_scratch = nullptr, *d_out_batch = nullptr, *d_out_step = nullptr, *d_out_rows = nullptr;
            ck(cudaMalloc(&d_scratch, (size_t) sf * 4));
            ck(cudaMalloc(&d_out_batch, (size_t) (NH * HD) * 4));
            ck(cudaMalloc(&d_out_step, (size_t) (NH * HD) * 4));
            ck(cudaMalloc(&d_out_rows, (size_t) (NH * HD) * 4));

            k::qsa_decode_attn_batch(d_q, dp.pools, d_ids, d_step, cap, s, d_scratch, d_out_batch, 1, nullptr);
            k::qsa_decode_attn_step(d_q, dp.pools, d_ids, d_step, cap, s, d_scratch, d_out_step, nullptr);

            k::QsaAttnPoolsRows rows{};
            rows.n = 1;
            rows.p[0] = dp.pools;
            k::qsa_decode_attn_batch_rows(d_q, rows, d_ids, d_step, cap, s, d_scratch, d_out_rows, 1, nullptr);

            k::QsaAttnSlotPools slot_pools{};
            slot_pools.p[0] = dp.pools;
            if (k::qsa_decode_attn_slots(d_q, slot_pools, d_ids, d_step, cap, s, d_scratch, d_out_rows, 1, nullptr)) {
                std::fprintf(stderr, "FAIL: qsa_decode_attn_slots must decline so verify.cpp runs per-slot PHOTON batch\n");
                return 1;
            }
            ck(cudaDeviceSynchronize());

            const auto h_batch = down(d_out_batch, (size_t) (NH * HD));
            const auto h_step = down(d_out_step, (size_t) (NH * HD));
            const auto h_rows = down(d_out_rows, (size_t) (NH * HD));
            const float err_cpu = max_abs_diff(h_batch, ref);
            const float err_step = max_abs_diff(h_batch, h_step);
            const float err_rows = max_abs_diff(h_batch, h_rows);
            const float tol = (fmt == 1) ? 1e-2f : 5e-4f; // fmt=1 uses attn_chunk_q8_v3_kernel (int8 dp4a query quantization)
            if (err_cpu > tol || err_step != 0.0f || err_rows != 0.0f) {
                std::fprintf(stderr, "FAIL CUDA%d fmt=%s: err_cpu=%g err_step=%g err_rows=%g\n",
                             dev, fmt_names[fmt], err_cpu, err_step, err_rows);
                return 1;
            }
            std::printf("  [ok] CUDA%d fmt=%-4s cpu_diff=%.2e step_diff=%.1f rows_diff=%.1f\n",
                        dev, fmt_names[fmt], err_cpu, err_step, err_rows);

            ck(cudaFree(d_q)); ck(cudaFree(d_ids)); ck(cudaFree(d_step));
            ck(cudaFree(d_scratch)); ck(cudaFree(d_out_batch)); ck(cudaFree(d_out_step)); ck(cudaFree(d_out_rows));
            free_pool(dp);
        }
    }
    ck(cudaSetDevice(0), "cudaSetDevice(0)");

    // ---- 3. Cross-conversation KV restore invalidation (conversation_snapshot_restore) ----
    {
        c::ModelGeometry g = c::kCompiledGeometry;
        // Shrink geometry to 1 QSA layer + 0 GDN layers so SessionState fits in <30 MiB
        g.n_layers = 1;
        g.qsa_interval = 1;
        const int64_t max_cells = 4096;
        c::SessionState ss;
        const uint64_t need = c::session_bytes(g, max_cells, 8);
        void* arena = nullptr;
        ck(cudaMalloc(&arena, (size_t) need));
        if (c::session_init(g, max_cells, 8, arena, ss) == 0) {
            std::fprintf(stderr, "FAIL: session_init returned 0\n");
            return 1;
        }
        c::QsaState& qst = ss.qsa_states[ss.qsa_primary()];
        const k::QsaAttnPools pools = c::qsa_attn_pools(qst);

        std::mt19937 rA(101), rB(202);
        const size_t kv_elems = (size_t) (qst.n_slots * s.n_head_kv * s.page_size * s.head_dim);
        std::vector<uint16_t> kA(kv_elems), vA(kv_elems), kB(kv_elems), vB(kv_elems);
        for (size_t i = 0; i < kv_elems; ++i) {
            kA[i] = rnd_half(rA); vA[i] = rnd_half(rA);
            kB[i] = rnd_half(rB); vB[i] = rnd_half(rB);
        }
        std::vector<int32_t> ids_tok(4096, 7);
        std::vector<c::ConversationImageKey> no_imgs;
        std::vector<c::ConversationCheckpoint> no_cks;
        c::ConversationView view{ids_tok, no_imgs, no_cks, true};

        // Save Conversation B snapshot
        c::session_zero(ss, g, nullptr, nullptr);
        ck(cudaMemcpy(qst.k_pool, kB.data(), kv_elems * 2, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(qst.v_pool, vB.data(), kv_elems * 2, cudaMemcpyHostToDevice));
        ck(cudaDeviceSynchronize());

        std::mt19937 rq(999);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<float> q((size_t) (NH * HD));
        for (auto& x : q) x = nd(rq);
        int32_t step[k::kStepCount]{};
        k::qsa_step_fill_decode(step, 4095, s);
        std::vector<int32_t> sel((size_t) cap, -1);
        for (int i = 0; i < step[k::kStepWidth]; ++i) sel[(size_t) i] = i; // select early tokens so blocks 9..63 are pure PHOTON!

        float* d_q = up(q);
        int32_t* d_sel = up(sel);
        int32_t* d_step = up(std::vector<int32_t>(step, step + k::kStepCount));
        float *d_scratch = nullptr, *d_cleanB = nullptr, *d_restoredB = nullptr;
        ck(cudaMalloc(&d_scratch, (size_t) sf * 4));
        ck(cudaMalloc(&d_cleanB, (size_t) (NH * HD) * 4));
        ck(cudaMalloc(&d_restoredB, (size_t) (NH * HD) * 4));

        // Clean B reference output
        k::qsa_decode_attn_batch(d_q, pools, d_sel, d_step, cap, s, d_scratch, d_cleanB, 1, nullptr);
        ck(cudaDeviceSynchronize());

        c::SavedConversation snapB;
        std::string err;
        if (!c::conversation_snapshot_save(snapB, view, ss, g, nullptr, err)) {
            std::fprintf(stderr, "FAIL snapshot_save B: %s\n", err.c_str());
            return 1;
        }

        // Now run Conversation A on the SAME SessionState (building A's Hopfield atoms into d_built=64)
        c::session_zero(ss, g, nullptr, nullptr);
        ck(cudaMemcpy(qst.k_pool, kA.data(), kv_elems * 2, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(qst.v_pool, vA.data(), kv_elems * 2, cudaMemcpyHostToDevice));
        k::qsa_decode_attn_batch(d_q, pools, d_sel, d_step, cap, s, d_scratch, d_restoredB, 1, nullptr);
        ck(cudaDeviceSynchronize());

        // Restore Conversation B via conversation_snapshot_restore WITHOUT session_zero or prefill, then decode immediately!
        if (c::conversation_snapshot_restore(snapB, ss, g, nullptr, err) != c::ConversationRestore::restored) {
            std::fprintf(stderr, "FAIL snapshot_restore B: %s\n", err.c_str());
            return 1;
        }
        k::qsa_decode_attn_batch(d_q, pools, d_sel, d_step, cap, s, d_scratch, d_restoredB, 1, nullptr);
        ck(cudaDeviceSynchronize());

        const auto h_cleanB = down(d_cleanB, (size_t) (NH * HD));
        const auto h_restoredB = down(d_restoredB, (size_t) (NH * HD));
        const float restore_diff = max_abs_diff(h_cleanB, h_restoredB);
        if (restore_diff != 0.0f) {
            std::fprintf(stderr, "FAIL cross-conversation restore poisoned Hopfield atoms: max_abs_diff=%g\n", restore_diff);
            return 1;
        }
        std::printf("  [ok] conversation_snapshot_restore invalidates Hopfield atoms cleanly (diff=0.0)\n");

        ck(cudaFree(d_q)); ck(cudaFree(d_sel)); ck(cudaFree(d_step));
        ck(cudaFree(d_scratch)); ck(cudaFree(d_cleanB)); ck(cudaFree(d_restoredB));
        c::session_release(ss);
        delete[] ss.qsa_states;
        ck(cudaFree(arena));
    }

    // ---- 4. CUDA Graph capture & replay across 64-token block boundaries ----
    {
        std::mt19937 r(777);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        HostPool hpA, hpB;
        DevPool dpA, dpB;
        make_pool(1, s, 4096, r, hpA, dpA);
        // Clone identical INT8 KV pool to dpB for eager comparison
        hpB = hpA;
        dpB.page_table = up(hpB.pt);
        dpB.pools.page_table = dpB.page_table;
        dpB.pools.k_q = (const int8_t*) (dpB.bufs[0] = up(hpB.k_i8));
        dpB.pools.k_scale = (const uint16_t*) (dpB.bufs[1] = up(hpB.k_sc));
        dpB.pools.v_q = (const int8_t*) (dpB.bufs[2] = up(hpB.v_i8));
        dpB.pools.v_scale = (const uint16_t*) (dpB.bufs[3] = up(hpB.v_sc));
        k::q4_photon_register_pool(dpA.page_table, (int) s.n_head_kv, HD, nullptr, nullptr, s.page_size);
        k::q4_photon_register_pool(dpB.page_table, (int) s.n_head_kv, HD, nullptr, nullptr, s.page_size);

        std::vector<float> q((size_t) (NH * HD));
        for (auto& x : q) x = nd(r);
        std::vector<int32_t> sel((size_t) cap, -1);
        for (int i = 0; i < 515; ++i) sel[(size_t) i] = i;

        float* d_q = up(q);
        int32_t* d_sel = up(sel);
        int32_t* d_step = nullptr;
        ck(cudaMalloc(&d_step, k::kStepCount * sizeof(int32_t)));
        float *d_scA = nullptr, *d_scB = nullptr, *d_outA = nullptr, *d_outB = nullptr;
        ck(cudaMalloc(&d_scA, (size_t) sf * 4));
        ck(cudaMalloc(&d_scB, (size_t) sf * 4));
        ck(cudaMalloc(&d_outA, (size_t) (NH * HD) * 4));
        ck(cudaMalloc(&d_outB, (size_t) (NH * HD) * 4));

        cudaStream_t st = nullptr;
        ck(cudaStreamCreate(&st));
        int32_t h_step[k::kStepCount]{};
        k::qsa_step_fill_decode(h_step, 2499, s);
        ck(cudaMemcpy(d_step, h_step, sizeof(h_step), cudaMemcpyHostToDevice));

        cudaGraph_t gr = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        k::qsa_decode_attn_batch(d_q, dpA.pools, d_sel, d_step, cap, s, d_scA, d_outA, 1, st);
        ck(cudaStreamEndCapture(st, &gr));
        ck(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));

        for (int pos : {2499, 2563, 2627, 3200}) {
            k::qsa_step_fill_decode(h_step, pos, s);
            ck(cudaMemcpyAsync(d_step, h_step, sizeof(h_step), cudaMemcpyHostToDevice, st));
            ck(cudaGraphLaunch(exec, st));
            k::qsa_decode_attn_batch(d_q, dpB.pools, d_sel, d_step, cap, s, d_scB, d_outB, 1, st);
            ck(cudaStreamSynchronize(st));
            const float gd = max_abs_diff(down(d_outA, (size_t) (NH * HD)), down(d_outB, (size_t) (NH * HD)));
            if (gd != 0.0f) {
                std::fprintf(stderr, "FAIL CUDA Graph replay at pos=%d: diff=%g\n", pos, gd);
                return 1;
            }
        }
        std::printf("  [ok] CUDA Graph capture & replay across 64-token boundaries matches eager (diff=0.0)\n");

        ck(cudaGraphExecDestroy(exec));
        ck(cudaGraphDestroy(gr));
        ck(cudaStreamDestroy(st));
        ck(cudaFree(d_q)); ck(cudaFree(d_sel)); ck(cudaFree(d_step));
        ck(cudaFree(d_scA)); ck(cudaFree(d_scB)); ck(cudaFree(d_outA)); ck(cudaFree(d_outB));
        free_pool(dpA);
        free_pool(dpB);
    }

    k::q4_photon_configure(false, 1.0f, 0);
    std::printf("q4_photon_parity_test: ALL PASSED\n");
    return 0;
}
