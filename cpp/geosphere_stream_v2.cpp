// Bare-Metal Lock-Free Spin-Barrier Pool + AVX2 Q4_0-LS x Q8_0 (_mm256_maddubs_epi16) Streaming Engine v2 (GSP8).
//
// Upgrades over geosphere_stream.cpp (v1 = 520 B/s @ 8.3M):
//   1. Lock-free sense-reversing atomic SpinBarrier + persistent std::thread pool (eliminates Windows libgomp
//      barrier sleep overhead that regressed 4T-8T scaling).
//   2. True integer AVX2 Q4_0-LS x Q8_0 GEMV via _mm256_maddubs_epi16 + _mm256_madd_epi16 (unpacks each
//      32-weight nibble block ONCE across both k=2 Kronecker axes, 0 int16 overflow).
//   3. Supports FP32 (qmode=0), Q4_0-LS 4-bit (qmode=1), and Q2_LS 2-bit symmetric {-3,-1,+1,+3} (qmode=2).
//   4. Parallel H-head update with 2-pass fused AVX2 chi scan + fused w_o/w_lag1 + fused w_gv/SiLU.
//   5. Persistent Living Memory: --save-brain / --load-brain (exact bit-identical continuity of hist + chi +
//      optional online fast-weight readout adaptation via --online-lr on CPU, 0 MB VRAM).
//
// Compile (MSYS2 UCRT64 GCC 16.2.0):
//   g++ -O3 -march=native -mavx2 -mfma -pthread -std=c++20 -static -Wall -Wextra geosphere_stream_v2.cpp -o geosphere_stream_v2.exe

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

struct SpinBarrier {
    int n_threads = 1;
    alignas(64) std::atomic<int> arrived{0};
    alignas(64) std::atomic<int> sense{0};

    void reset(int n) {
        n_threads = std::max(1, n);
        arrived.store(0, std::memory_order_relaxed);
        sense.store(0, std::memory_order_relaxed);
    }

    inline void wait(int& local_sense) {
        if (n_threads <= 1) return;
        local_sense ^= 1;
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == n_threads - 1) {
            arrived.store(0, std::memory_order_relaxed);
            sense.store(local_sense, std::memory_order_release);
        } else {
            while (sense.load(std::memory_order_acquire) != local_sense) {
                _mm_pause();
            }
        }
    }
};

static inline void split_range(int total, int tid, int nthreads, int& beg, int& end) {
    int base = total / nthreads;
    int rem = total % nthreads;
    beg = tid * base + std::min(tid, rem);
    end = beg + base + (tid < rem ? 1 : 0);
}

static inline float f16_to_f32_fast(uint16_t h) {
#ifdef __F16C__
    return _cvtsh_ss(h);
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    int32_t  exp  = static_cast<int32_t>((h >> 10) & 0x1Fu);
    uint32_t mant = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            int32_t fexp = exp + 112;
            f = sign | (static_cast<uint32_t>(std::max<int32_t>(fexp, 0)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | (static_cast<uint32_t>(exp + 112) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
#endif
}

static inline float sigmoidf_fast(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float siluf_fast(float x) { return x / (1.0f + std::exp(-x)); }

static inline float hsum256(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

static inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static inline float dot_avx2(const float* a, const float* b, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    float res = hsum256(acc);
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
}

// Sub-Block-32 Q8_0 quantized activation vector for AVX2 _mm256_maddubs_epi16
struct Q8Vec {
    int nb = 0;
    std::vector<int8_t> q;
    std::vector<float> s;
    std::vector<int32_t> bias8;
    std::vector<int32_t> bias3;

    void init(int max_len) {
        nb = (max_len + 31) / 32;
        q.assign(static_cast<size_t>(nb) * 32, 0);
        s.assign(nb, 0.0f);
        bias8.assign(nb, 0);
        bias3.assign(nb, 0);
    }

    inline void quantize_from(const float* x, int len) {
        const int blocks = (len + 31) / 32;
        const __m256 sign_mask = _mm256_set1_ps(-0.0f);
        const __m256 vmin = _mm256_set1_ps(-127.0f);
        const __m256 vmax = _mm256_set1_ps(127.0f);
        for (int b = 0; b < blocks; ++b) {
            const int base = b * 32;
            const int lim = std::min(32, len - base);
            float amax = 0.0f;
            if (lim == 32) {
                __m256 m0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + base));
                __m256 m1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + base + 8));
                __m256 m2 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + base + 16));
                __m256 m3 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + base + 24));
                __m256 mv = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
                __m128 h = _mm_max_ps(_mm256_castps256_ps128(mv), _mm256_extractf128_ps(mv, 1));
                h = _mm_max_ps(h, _mm_movehl_ps(h, h));
                h = _mm_max_ss(h, _mm_shuffle_ps(h, h, 1));
                amax = _mm_cvtss_f32(h);
            } else {
                for (int j = 0; j < lim; ++j) {
                    float a = std::fabs(x[base + j]);
                    if (a > amax) amax = a;
                }
            }
            if (amax < 1e-12f) {
                s[b] = 0.0f; bias8[b] = 0; bias3[b] = 0;
                std::memset(q.data() + base, 0, 32);
                continue;
            }
            const float sc = amax / 127.0f;
            const float inv = 127.0f / amax;
            s[b] = sc;
            int8_t* dst = q.data() + base;
            int32_t sum_q = 0;
            if (lim == 32) {
                const __m256 vinv = _mm256_set1_ps(inv);
                __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps(_mm256_loadu_ps(x + base), vinv))));
                __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps(_mm256_loadu_ps(x + base + 8), vinv))));
                __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps(_mm256_loadu_ps(x + base + 16), vinv))));
                __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps(_mm256_loadu_ps(x + base + 24), vinv))));
                sum_q = hsum256_epi32(_mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)));
                // Pack 4 x 8 int32 -> 32 x int8 preserving exact lane order [0..31]
                __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
                __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
                __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
                __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm_packs_epi16(p0, p1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16), _mm_packs_epi16(p2, p3));
            } else {
                for (int j = 0; j < lim; ++j) {
                    int32_t v = std::clamp(static_cast<int32_t>(std::nearbyintf(x[base + j] * inv)), -127, 127);
                    dst[j] = static_cast<int8_t>(v);
                    sum_q += v;
                }
                for (int j = lim; j < 32; ++j) dst[j] = 0;
            }
            bias8[b] = 8 * sum_q;
            bias3[b] = 3 * sum_q;
        }
    }
};

struct WeightMat {
    int rows = 0, cols = 0, nb_row = 0, qmode = 0;
    std::vector<float> fp32;
    std::vector<uint16_t> scales_f16;
    std::vector<uint8_t> packed;

    bool read(std::ifstream& f, int r, int c, int q_flag) {
        qmode = q_flag;
        if (q_flag == 0) {
            rows = r; cols = c; nb_row = 0;
            fp32.resize(static_cast<size_t>(r) * c);
            return static_cast<bool>(f.read(reinterpret_cast<char*>(fp32.data()), fp32.size() * sizeof(float)));
        }
        uint32_t rr = 0, cc = 0, nb = 0;
        if (!f.read(reinterpret_cast<char*>(&rr), 4)) return false;
        if (!f.read(reinterpret_cast<char*>(&cc), 4)) return false;
        if (!f.read(reinterpret_cast<char*>(&nb), 4)) return false;
        if (static_cast<int>(rr) != r || static_cast<int>(cc) != c || nb == 0) return false;
        rows = static_cast<int>(rr); cols = static_cast<int>(cc); nb_row = static_cast<int>(nb);
        const size_t total_blk = static_cast<size_t>(rows) * nb_row;
        const size_t bytes_per_blk = (q_flag == 1) ? 16 : 8;
        scales_f16.resize(total_blk);
        packed.resize(total_blk * bytes_per_blk);
        if (!f.read(reinterpret_cast<char*>(scales_f16.data()), total_blk * 2)) return false;
        if (!f.read(reinterpret_cast<char*>(packed.data()), total_blk * bytes_per_blk)) return false;
        return true;
    }

    size_t live_bytes() const {
        if (qmode == 0) return fp32.size() * sizeof(float);
        return scales_f16.size() * sizeof(uint16_t) + packed.size();
    }

    inline void unpack_row_to(int r, float* dst) const {
        if (qmode == 0) {
            std::memcpy(dst, fp32.data() + static_cast<size_t>(r) * cols, static_cast<size_t>(cols) * sizeof(float));
            return;
        }
        const size_t base_blk = static_cast<size_t>(r) * nb_row;
        if (qmode == 1) {
            for (int b = 0; b < nb_row; ++b) {
                const float sc = f16_to_f32_fast(scales_f16[base_blk + b]);
                const uint8_t* p = packed.data() + (base_blk + b) * 16;
                const int c0 = b * 32;
                for (int j = 0; j < 16; ++j) {
                    if (c0 + j < cols) dst[c0 + j] = static_cast<float>(int(p[j] & 0x0Fu) - 8) * sc;
                    if (c0 + 16 + j < cols) dst[c0 + 16 + j] = static_cast<float>(int(p[j] >> 4) - 8) * sc;
                }
            }
        } else if (qmode == 2) {
            for (int b = 0; b < nb_row; ++b) {
                const float sc = f16_to_f32_fast(scales_f16[base_blk + b]);
                const uint8_t* p = packed.data() + (base_blk + b) * 8;
                const int c0 = b * 32;
                for (int j = 0; j < 8; ++j) {
                    uint8_t byte = p[j];
                    for (int s = 0; s < 4; ++s) {
                        int idx = c0 + s * 8 + j;
                        if (idx < cols) dst[idx] = static_cast<float>(2 * ((byte >> (2 * s)) & 0x03) - 3) * sc;
                    }
                }
            }
        } else {
            // qmode == 3: 1.58-bit ternary {-1, 0, +1}, packed as u = q + 1 in {0, 1, 2}
            for (int b = 0; b < nb_row; ++b) {
                const float sc = f16_to_f32_fast(scales_f16[base_blk + b]);
                const uint8_t* p = packed.data() + (base_blk + b) * 8;
                const int c0 = b * 32;
                for (int j = 0; j < 8; ++j) {
                    uint8_t byte = p[j];
                    for (int s = 0; s < 4; ++s) {
                        int idx = c0 + s * 8 + j;
                        if (idx < cols) dst[idx] = static_cast<float>(static_cast<int>((byte >> (2 * s)) & 0x03) - 1) * sc;
                    }
                }
            }
        }
    }
};

static inline int32_t dot32_ternary_q8_avx2(const __m256i u8, const __m256i sx) {
    // Multiply-free 1.58-bit dot product: vpsignb ({-1,0,+1} * int8) + sign-bit flip + vpsadbw
    const __m256i one8 = _mm256_set1_epi8(1);
    const __m256i sign128 = _mm256_set1_epi8(static_cast<char>(0x80));
    const __m256i zero = _mm256_setzero_si256();
    const __m256i w8 = _mm256_sub_epi8(u8, one8);
    const __m256i prod8 = _mm256_sign_epi8(sx, w8);
    const __m256i sad = _mm256_sad_epu8(_mm256_xor_si256(prod8, sign128), zero);
    const __m128i s128 = _mm_add_epi64(_mm256_castsi256_si128(sad), _mm256_extracti128_si256(sad, 1));
    const int64_t total = _mm_cvtsi128_si64(s128) + _mm_extract_epi64(s128, 1);
    return static_cast<int32_t>(total - 4096);
}

static inline float dot_row_q8_avx2(const WeightMat& W, int r, const Q8Vec& qx) {
    const size_t base_blk = static_cast<size_t>(r) * W.nb_row;
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc = 0.0f;
    if (W.qmode == 1) {
        const __m128i mask_lo = _mm_set1_epi8(0x0F);
        const uint8_t* p_row = W.packed.data() + base_blk * 16;
        const uint16_t* s_row = W.scales_f16.data() + base_blk;
        for (int b = 0; b < W.nb_row; ++b) {
            const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p_row + b * 16));
            const __m256i u8 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo), _mm_and_si128(bytes, mask_lo));
            const __m256i sx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx.q.data() + b * 32));
            const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u8, sx), ones16);
            acc += (f16_to_f32_fast(s_row[b]) * qx.s[b]) * static_cast<float>(hsum256_epi32(p32) - qx.bias8[b]);
        }
        return acc;
    }
    const __m128i mask2 = _mm_set1_epi8(0x03);
    const uint8_t* p_row = W.packed.data() + base_blk * 8;
    const uint16_t* s_row = W.scales_f16.data() + base_blk;
    if (W.qmode == 3) {
        for (int b = 0; b < W.nb_row; ++b) {
            const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p_row + b * 8));
            const __m256i u8 = _mm256_set_m128i(
                _mm_unpacklo_epi64(_mm_and_si128(_mm_srli_epi16(raw8, 4), mask2), _mm_and_si128(_mm_srli_epi16(raw8, 6), mask2)),
                _mm_unpacklo_epi64(_mm_and_si128(raw8, mask2), _mm_and_si128(_mm_srli_epi16(raw8, 2), mask2)));
            const __m256i sx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx.q.data() + b * 32));
            acc += (f16_to_f32_fast(s_row[b]) * qx.s[b]) * static_cast<float>(dot32_ternary_q8_avx2(u8, sx));
        }
        return acc;
    }
    for (int b = 0; b < W.nb_row; ++b) {
        const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p_row + b * 8));
        const __m256i u8 = _mm256_set_m128i(
            _mm_unpacklo_epi64(_mm_and_si128(_mm_srli_epi16(raw8, 4), mask2), _mm_and_si128(_mm_srli_epi16(raw8, 6), mask2)),
            _mm_unpacklo_epi64(_mm_and_si128(raw8, mask2), _mm_and_si128(_mm_srli_epi16(raw8, 2), mask2)));
        const __m256i sx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx.q.data() + b * 32));
        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u8, sx), ones16);
        acc += (f16_to_f32_fast(s_row[b]) * qx.s[b]) * static_cast<float>(2 * hsum256_epi32(p32) - qx.bias3[b]);
    }
    return acc;
}

static inline void dot_row_kron2_q8_avx2(
    const WeightMat& W, int r, const Q8Vec& q0, const Q8Vec& q1, float& out0, float& out1
) {
    const size_t base_blk = static_cast<size_t>(r) * W.nb_row;
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (W.qmode == 1) {
        const __m128i mask_lo = _mm_set1_epi8(0x0F);
        const uint8_t* p_row = W.packed.data() + base_blk * 16;
        const uint16_t* s_row = W.scales_f16.data() + base_blk;
        for (int b = 0; b < W.nb_row; ++b) {
            const float wsc = f16_to_f32_fast(s_row[b]);
            const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p_row + b * 16));
            const __m256i u8 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo), _mm_and_si128(bytes, mask_lo));
            const __m256i sx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0.q.data() + b * 32));
            const __m256i sx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1.q.data() + b * 32));
            const __m256i p32_0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u8, sx0), ones16);
            const __m256i p32_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u8, sx1), ones16);
            const __m256i t1 = _mm256_hadd_epi32(p32_0, p32_1);
            const __m256i t2 = _mm256_hadd_epi32(t1, t1);
            const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(t2), _mm256_extracti128_si256(t2, 1));
            acc0 += (wsc * q0.s[b]) * static_cast<float>(_mm_cvtsi128_si32(s128) - q0.bias8[b]);
            acc1 += (wsc * q1.s[b]) * static_cast<float>(_mm_extract_epi32(s128, 1) - q1.bias8[b]);
        }
        out0 = acc0; out1 = acc1;
        return;
    }
    const __m128i mask2 = _mm_set1_epi8(0x03);
    const uint8_t* p_row = W.packed.data() + base_blk * 8;
    const uint16_t* s_row = W.scales_f16.data() + base_blk;
    if (W.qmode == 3) {
        for (int b = 0; b < W.nb_row; ++b) {
            const float wsc = f16_to_f32_fast(s_row[b]);
            const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p_row + b * 8));
            const __m256i u8 = _mm256_set_m128i(
                _mm_unpacklo_epi64(_mm_and_si128(_mm_srli_epi16(raw8, 4), mask2), _mm_and_si128(_mm_srli_epi16(raw8, 6), mask2)),
                _mm_unpacklo_epi64(_mm_and_si128(raw8, mask2), _mm_and_si128(_mm_srli_epi16(raw8, 2), mask2)));
            const __m256i sx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0.q.data() + b * 32));
            const __m256i sx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1.q.data() + b * 32));
            acc0 += (wsc * q0.s[b]) * static_cast<float>(dot32_ternary_q8_avx2(u8, sx0));
            acc1 += (wsc * q1.s[b]) * static_cast<float>(dot32_ternary_q8_avx2(u8, sx1));
        }
        out0 = acc0; out1 = acc1;
        return;
    }
    for (int b = 0; b < W.nb_row; ++b) {
        const float wsc = f16_to_f32_fast(s_row[b]);
        const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p_row + b * 8));
        const __m256i u8 = _mm256_set_m128i(
            _mm_unpacklo_epi64(_mm_and_si128(_mm_srli_epi16(raw8, 4), mask2), _mm_and_si128(_mm_srli_epi16(raw8, 6), mask2)),
            _mm_unpacklo_epi64(_mm_and_si128(raw8, mask2), _mm_and_si128(_mm_srli_epi16(raw8, 2), mask2)));
        const __m256i sx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0.q.data() + b * 32));
        const __m256i sx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1.q.data() + b * 32));
        const __m256i p32_0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u8, sx0), ones16);
        const __m256i p32_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u8, sx1), ones16);
        const __m256i t1 = _mm256_hadd_epi32(p32_0, p32_1);
        const __m256i t2 = _mm256_hadd_epi32(t1, t1);
        const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(t2), _mm256_extracti128_si256(t2, 1));
        acc0 += (wsc * q0.s[b]) * static_cast<float>(2 * _mm_cvtsi128_si32(s128) - q0.bias3[b]);
        acc1 += (wsc * q1.s[b]) * static_cast<float>(2 * _mm_extract_epi32(s128, 1) - q1.bias3[b]);
    }
    out0 = acc0; out1 = acc1;
}

static inline float dot_row_fp32act_avx2(const WeightMat& W, int r, const float* x_pad) {
    if (W.qmode == 0) return dot_avx2(W.fp32.data() + static_cast<size_t>(r) * W.cols, x_pad, W.cols);
    const size_t base_blk = static_cast<size_t>(r) * W.nb_row;
    if (W.qmode == 1) {
        const __m128i mask_lo = _mm_set1_epi8(0x0F);
        const __m256i bias8 = _mm256_set1_epi32(8);
        __m256 total = _mm256_setzero_ps();
        for (int b = 0; b < W.nb_row; ++b) {
            const float sc = f16_to_f32_fast(W.scales_f16[base_blk + b]);
            const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(W.packed.data() + (base_blk + b) * 16));
            const __m128i qlo8 = _mm_and_si128(bytes, mask_lo);
            const __m128i qhi8 = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo);
            const float* xb = x_pad + b * 32;
            __m256 blk = _mm256_setzero_ps();
            blk = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(qlo8), bias8)), _mm256_loadu_ps(xb), blk);
            blk = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(qlo8, 8)), bias8)), _mm256_loadu_ps(xb + 8), blk);
            blk = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(qhi8), bias8)), _mm256_loadu_ps(xb + 16), blk);
            blk = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(qhi8, 8)), bias8)), _mm256_loadu_ps(xb + 24), blk);
            total = _mm256_fmadd_ps(blk, _mm256_set1_ps(sc), total);
        }
        return hsum256(total);
    }
    float acc = 0.0f;
    for (int b = 0; b < W.nb_row; ++b) {
        const float sc = f16_to_f32_fast(W.scales_f16[base_blk + b]);
        const uint8_t* p = W.packed.data() + (base_blk + b) * 8;
        const float* xb = x_pad + b * 32;
        float blk = 0.0f;
        for (int j = 0; j < 8; ++j) {
            uint8_t byte = p[j];
            if (W.qmode == 3) {
                for (int s = 0; s < 4; ++s) blk += static_cast<float>(static_cast<int>((byte >> (2 * s)) & 3) - 1) * xb[s * 8 + j];
            } else {
                for (int s = 0; s < 4; ++s) blk += static_cast<float>(2 * ((byte >> (2 * s)) & 3) - 3) * xb[s * 8 + j];
            }
        }
        acc += sc * blk;
    }
    return acc;
}

static inline void dot_row_kron2_fp32act_avx2(
    const WeightMat& W, int r, const float* x0_pad, const float* x1_pad, float& out0, float& out1
) {
    if (W.qmode == 0) {
        const int C = W.cols;
        const float* row = W.fp32.data() + static_cast<size_t>(r) * C;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= C; i += 8) {
            __m256 wr = _mm256_loadu_ps(row + i);
            a0 = _mm256_fmadd_ps(wr, _mm256_loadu_ps(x0_pad + i), a0);
            a1 = _mm256_fmadd_ps(wr, _mm256_loadu_ps(x1_pad + i), a1);
        }
        float s0 = hsum256(a0), s1 = hsum256(a1);
        for (; i < C; ++i) { s0 += row[i] * x0_pad[i]; s1 += row[i] * x1_pad[i]; }
        out0 = s0; out1 = s1;
        return;
    }
    if (W.qmode == 1) {
        const __m128i mask_lo = _mm_set1_epi8(0x0F);
        const __m256i bias8 = _mm256_set1_epi32(8);
        const size_t base_blk = static_cast<size_t>(r) * W.nb_row;
        __m256 t0 = _mm256_setzero_ps(), t1 = _mm256_setzero_ps();
        for (int b = 0; b < W.nb_row; ++b) {
            const __m256 vsc = _mm256_set1_ps(f16_to_f32_fast(W.scales_f16[base_blk + b]));
            const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(W.packed.data() + (base_blk + b) * 16));
            const __m128i qlo8 = _mm_and_si128(bytes, mask_lo);
            const __m128i qhi8 = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo);
            const float* xb0 = x0_pad + b * 32;
            const float* xb1 = x1_pad + b * 32;
            __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
            __m256 w0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(qlo8), bias8));
            b0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb0), b0); b1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb1), b1);
            __m256 w1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(qlo8, 8)), bias8));
            b0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb0 + 8), b0); b1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb1 + 8), b1);
            __m256 w2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(qhi8), bias8));
            b0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb0 + 16), b0); b1 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb1 + 16), b1);
            __m256 w3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(qhi8, 8)), bias8));
            b0 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb0 + 24), b0); b1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb1 + 24), b1);
            t0 = _mm256_fmadd_ps(b0, vsc, t0); t1 = _mm256_fmadd_ps(b1, vsc, t1);
        }
        out0 = hsum256(t0); out1 = hsum256(t1);
        return;
    }
    out0 = dot_row_fp32act_avx2(W, r, x0_pad);
    out1 = dot_row_fp32act_avx2(W, r, x1_pad);
}

struct BlockWeights {
    std::vector<float> n1_w, n2_w; // TDK1 RMSNorm weights
    std::vector<float> conv_taps;
    WeightMat w_qkv, w_o, w_lag1;
    std::vector<float> beta_w, beta_b, eta_w, eta_b;
    std::vector<float> eta_hop;
    WeightMat w_gv, w_ff_o;
    std::vector<float> ff_bias;
    std::vector<float> eta_ffn;
};

struct GeoSphereModel {
    int arch = 0; // 0 = GSP8 (GeoSphere-k2, 0-Norm), 1 = TDK1 (TrueDense-k1, RMSNorm)
    int qmode = 0, V = 0, C = 0, K = 0, H = 0, L = 0, d_sphere = 0, d_ff = 0, conv_k = 0;
    int D = 0, G = 0, Dh = 0, n_spheres = 0;
    float rms_scale = 1.0f;
    WeightMat tok_emb, head;
    std::vector<float> norm_w; // TDK1 final RMSNorm weight
    std::vector<float> head_bias;
    std::vector<BlockWeights> blocks;

    static bool read_f32(std::ifstream& f, std::vector<float>& v, size_t n) {
        v.resize(n);
        return static_cast<bool>(f.read(reinterpret_cast<char*>(v.data()), n * sizeof(float)));
    }

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        int hdr[10];
        if (!f.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) return false;
        if (hdr[0] == 0x47535038) {
            arch = 0;
        } else if (hdr[0] == 0x314B4454) {
            arch = 1;
        } else {
            std::cerr << "Bad magic\n"; return false;
        }
        qmode = hdr[1]; V = hdr[2]; C = hdr[3]; K = hdr[4]; H = hdr[5];
        L = hdr[6]; d_sphere = hdr[7]; d_ff = hdr[8]; conv_k = hdr[9];
        if (qmode < 0 || qmode > 3 || V <= 0 || C <= 0 || H <= 0 || L <= 0 || d_ff <= 0 || conv_k != 4) return false;
        if (arch == 0) {
            if (K != 2 || d_sphere < 2 || C % H != 0 || (C * K) % d_sphere != 0) return false;
            D = C * K; G = C / H; Dh = G * K; n_spheres = D / d_sphere;
            rms_scale = std::sqrt(static_cast<float>(d_sphere));
        } else {
            if (K != 1 || C % H != 0) return false;
            D = C; G = C / H; Dh = G; n_spheres = 1; d_sphere = 1;
            rms_scale = 1.0f;
        }
        // Keep tiny 256-row vocab matrices in Q4_0-LS for Q1.58-LS (qmode=3) models (BitNet convention)
        const int emb_q = (qmode == 3) ? 1 : qmode;
        if (!tok_emb.read(f, V, D, emb_q)) return false;
        if (arch == 1 && !read_f32(f, norm_w, D)) return false;
        if (!head.read(f, V, D, emb_q)) return false;
        if (!read_f32(f, head_bias, V)) return false;
        blocks.resize(L);
        for (int l = 0; l < L; ++l) {
            auto& b = blocks[l];
            if (arch == 1 && !read_f32(f, b.n1_w, D)) return false;
            if (!read_f32(f, b.conv_taps, static_cast<size_t>(conv_k - 1) * D)) return false;
            if (!b.w_qkv.read(f, 3 * C, C, qmode)) return false;
            if (!b.w_o.read(f, C, C, qmode)) return false;
            if (!b.w_lag1.read(f, C, C, qmode)) return false;
            if (!read_f32(f, b.beta_w, static_cast<size_t>(H) * D)) return false;
            if (!read_f32(f, b.beta_b, H)) return false;
            if (!read_f32(f, b.eta_w, static_cast<size_t>(H) * D)) return false;
            if (!read_f32(f, b.eta_b, H)) return false;
            if (arch == 0 && !read_f32(f, b.eta_hop, n_spheres)) return false;
            if (arch == 1 && !read_f32(f, b.n2_w, D)) return false;
            if (!b.w_gv.read(f, 2 * d_ff, C, qmode)) return false;
            if (!b.w_ff_o.read(f, C, d_ff, qmode)) return false;
            if (!read_f32(f, b.ff_bias, static_cast<size_t>(K) * d_ff)) return false;
            if (arch == 0 && !read_f32(f, b.eta_ffn, n_spheres)) return false;
        }
        return true;
    }

    size_t live_weight_bytes() const {
        size_t tot = tok_emb.live_bytes() + head.live_bytes() + (head_bias.size() + norm_w.size()) * 4;
        for (const auto& b : blocks) {
            tot += b.w_qkv.live_bytes() + b.w_o.live_bytes() + b.w_lag1.live_bytes() + b.w_gv.live_bytes() + b.w_ff_o.live_bytes();
            tot += (b.n1_w.size() + b.n2_w.size() + b.conv_taps.size() + b.beta_w.size() + b.beta_b.size()
                    + b.eta_w.size() + b.eta_b.size() + b.eta_hop.size() + b.ff_bias.size() + b.eta_ffn.size()) * 4;
        }
        return tot;
    }
};

static inline bool all_finite(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

struct BrainState {
    struct LayerState {
        std::vector<float> hist;
        std::vector<float> chi;
    };
    uint64_t bytes_seen = 0;
    std::vector<LayerState> ls;
    bool has_online_delta = false;
    float head_delta_scale = 1.0f;
    std::vector<float> head_delta;
    std::vector<float> bias_delta;
    std::vector<float> probs_buf;
    bool has_prev_pred = false;
    std::vector<float> last_flat;
    std::vector<float> last_logits;

    void init(const GeoSphereModel& m, bool enable_online_delta = false) {
        bytes_seen = 0;
        ls.resize(m.L);
        for (int l = 0; l < m.L; ++l) {
            ls[l].hist.assign(static_cast<size_t>(m.conv_k - 1) * m.D, 0.0f);
            ls[l].chi.assign(static_cast<size_t>(m.H) * m.Dh * m.Dh, 0.0f);
        }
        has_online_delta = enable_online_delta;
        head_delta_scale = 1.0f;
        probs_buf.assign(m.V, 0.0f);
        has_prev_pred = false;
        last_flat.clear();
        last_logits.clear();
        if (enable_online_delta) {
            head_delta.assign(static_cast<size_t>(m.V) * m.D, 0.0f);
            bias_delta.assign(m.V, 0.0f);
        } else {
            head_delta.clear(); bias_delta.clear();
        }
    }

    void record_pred(const float* flat, const float* logits, int D, int V) {
        last_flat.assign(flat, flat + D);
        last_logits.assign(logits, logits + V);
        has_prev_pred = true;
    }

    size_t state_bytes() const {
        size_t tot = (head_delta.size() + bias_delta.size() + last_flat.size() + last_logits.size()) * sizeof(float);
        for (const auto& s : ls) tot += (s.hist.size() + s.chi.size()) * sizeof(float);
        return tot;
    }

    bool save(const std::string& path, const GeoSphereModel& m) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        const int32_t flags = (has_online_delta ? 1 : 0) | (has_prev_pred ? 2 : 0);
        int32_t hdr[10] = {0x42524E33, m.V, m.L, m.C, m.K, m.H, m.Dh, m.d_sphere, m.conv_k, flags};
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        f.write(reinterpret_cast<const char*>(&bytes_seen), sizeof(bytes_seen));
        for (int l = 0; l < m.L; ++l) {
            f.write(reinterpret_cast<const char*>(ls[l].hist.data()), ls[l].hist.size() * sizeof(float));
            f.write(reinterpret_cast<const char*>(ls[l].chi.data()), ls[l].chi.size() * sizeof(float));
        }
        if (has_online_delta) {
            f.write(reinterpret_cast<const char*>(&head_delta_scale), sizeof(head_delta_scale));
            f.write(reinterpret_cast<const char*>(head_delta.data()), head_delta.size() * sizeof(float));
            f.write(reinterpret_cast<const char*>(bias_delta.data()), bias_delta.size() * sizeof(float));
        }
        if (has_prev_pred) {
            f.write(reinterpret_cast<const char*>(last_flat.data()), last_flat.size() * sizeof(float));
            f.write(reinterpret_cast<const char*>(last_logits.data()), last_logits.size() * sizeof(float));
        }
        return static_cast<bool>(f);
    }

    bool load(const std::string& path, const GeoSphereModel& m) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        int32_t magic = 0;
        if (!f.read(reinterpret_cast<char*>(&magic), 4)) return false;
        if (magic != 0x42524E33) return false;
        int32_t hdr[9];
        if (!f.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) return false;
        if (hdr[0] != m.V || hdr[1] != m.L || hdr[2] != m.C || hdr[3] != m.K ||
            hdr[4] != m.H || hdr[5] != m.Dh || hdr[6] != m.d_sphere || hdr[7] != m.conv_k) return false;
        const int32_t flags = hdr[8];
        if ((flags & ~3) != 0) return false;
        init(m, (flags & 1) != 0);
        if (!f.read(reinterpret_cast<char*>(&bytes_seen), sizeof(bytes_seen))) return false;
        for (int l = 0; l < m.L; ++l) {
            if (!f.read(reinterpret_cast<char*>(ls[l].hist.data()), ls[l].hist.size() * sizeof(float))) return false;
            if (!f.read(reinterpret_cast<char*>(ls[l].chi.data()), ls[l].chi.size() * sizeof(float))) return false;
            if (!all_finite(ls[l].hist) || !all_finite(ls[l].chi)) return false;
        }
        if (has_online_delta) {
            if (!f.read(reinterpret_cast<char*>(&head_delta_scale), sizeof(head_delta_scale))) return false;
            if (!std::isfinite(head_delta_scale) || head_delta_scale <= 0.0f) return false;
            if (!f.read(reinterpret_cast<char*>(head_delta.data()), head_delta.size() * sizeof(float))) return false;
            if (!f.read(reinterpret_cast<char*>(bias_delta.data()), bias_delta.size() * sizeof(float))) return false;
            if (!all_finite(head_delta) || !all_finite(bias_delta)) return false;
        }
        if ((flags & 2) != 0) {
            last_flat.resize(m.D);
            last_logits.resize(m.V);
            if (!f.read(reinterpret_cast<char*>(last_flat.data()), last_flat.size() * sizeof(float))) return false;
            if (!f.read(reinterpret_cast<char*>(last_logits.data()), last_logits.size() * sizeof(float))) return false;
            if (!all_finite(last_flat) || !all_finite(last_logits)) return false;
            has_prev_pred = true;
        }
        if (f.peek() != std::ifstream::traits_type::eof()) return false;
        return true;
    }

    void online_adapt_step(const float* flat, const float* logits, uint8_t target_tok, int V, int D, float lr) {
        if (!has_online_delta || lr <= 0.0f) return;
        if (static_cast<int>(probs_buf.size()) < V) probs_buf.resize(V);
        float mx = logits[0];
        for (int v = 1; v < V; ++v) if (logits[v] > mx) mx = logits[v];
        float sum = 0.0f;
        for (int v = 0; v < V; ++v) { probs_buf[v] = std::exp(logits[v] - mx); sum += probs_buf[v]; }
        const float inv_sum = 1.0f / sum;
        const float inv_d = 1.0f / static_cast<float>(D);
        // Exact global L2 weight decay on ALL V rows in O(1) via lazy scalar scale (zero stale-row pollution)
        const float wd = 0.9998f;
        head_delta_scale *= wd;
        if (head_delta_scale < 1e-3f) {
            for (float& x : head_delta) x *= head_delta_scale;
            head_delta_scale = 1.0f;
        }
        const float inv_scale = 1.0f / head_delta_scale;
        for (int v = 0; v < V; ++v) {
            float err = probs_buf[v] * inv_sum - (v == static_cast<int>(target_tok) ? 1.0f : 0.0f);
            bias_delta[v] = bias_delta[v] * wd - lr * err * 0.25f;
            if (std::fabs(err) < 1e-4f) continue;
            float step = (-lr * err * inv_d) * inv_scale;
            float* row = head_delta.data() + static_cast<size_t>(v) * D;
            __m256 vs = _mm256_set1_ps(step);
            int i = 0;
            for (; i + 8 <= D; i += 8) {
                _mm256_storeu_ps(row + i, _mm256_fmadd_ps(vs, _mm256_loadu_ps(flat + i), _mm256_loadu_ps(row + i)));
            }
            for (; i < D; ++i) row[i] += step * flat[i];
        }
    }
};

struct Scratch {
    std::vector<float> m, x_pad0, x_pad1, mt, qkv0, qkv1, opad0, opad1, u1;
    std::vector<float> ff_pad0, ff_pad1, u2, hpad0, hpad1, flat_pad;
    Q8Vec qx0, qx1, qh0, qh1, qo0, qo1, qf0, qf1, qflat;
    std::vector<float> qh_all, kh_all, vh_all;

    void init(const GeoSphereModel& m_) {
        const int Cpad = ((m_.C + 31) / 32) * 32;
        const int Dpad = ((m_.D + 31) / 32) * 32;
        const int Fpad = ((m_.d_ff + 31) / 32) * 32;
        m.resize(m_.D);
        x_pad0.assign(Cpad, 0.0f); x_pad1.assign(Cpad, 0.0f);
        hpad0.assign(Cpad, 0.0f);  hpad1.assign(Cpad, 0.0f);
        mt.resize(m_.D);
        qkv0.resize(3 * m_.C); qkv1.resize(3 * m_.C);
        opad0.assign(Cpad, 0.0f); opad1.assign(Cpad, 0.0f);
        u1.resize(m_.D);
        ff_pad0.assign(Fpad, 0.0f); ff_pad1.assign(Fpad, 0.0f);
        u2.resize(m_.D);
        flat_pad.assign(Dpad, 0.0f);
        qx0.init(Cpad); qx1.init(Cpad); qh0.init(Cpad); qh1.init(Cpad);
        qo0.init(Cpad); qo1.init(Cpad); qf0.init(Fpad); qf1.init(Fpad); qflat.init(Dpad);
        qh_all.resize(static_cast<size_t>(m_.H) * m_.Dh);
        kh_all.resize(static_cast<size_t>(m_.H) * m_.Dh);
        vh_all.resize(static_cast<size_t>(m_.H) * m_.Dh);
    }
};

static inline void geodesic_sphere_step(float* m, const float* u, const float* eta, int n_spheres, int d_sphere, float inv_rms) {
    for (int s = 0; s < n_spheres; ++s) {
        float* ms = m + s * d_sphere;
        const float* us = u + s * d_sphere;
        float dot = 0.0f;
        for (int i = 0; i < d_sphere; ++i) dot += ms[i] * (us[i] * inv_rms);
        float eu2 = 0.0f;
        for (int i = 0; i < d_sphere; ++i) {
            float up = us[i] * inv_rms - dot * ms[i];
            float eu = eta[s] * up;
            eu2 += eu * eu;
        }
        float scale = 0.5f / (1.0f + 0.25f * std::sqrt(eu2));
        float w2 = 0.0f;
        for (int i = 0; i < d_sphere; ++i) {
            float up = us[i] * inv_rms - dot * ms[i];
            float w = scale * eta[s] * up;
            w2 += w * w;
        }
        float c0 = (1.0f - w2) / (1.0f + w2);
        float c1 = 2.0f / (1.0f + w2);
        for (int i = 0; i < d_sphere; ++i) {
            float up = us[i] * inv_rms - dot * ms[i];
            float w = scale * eta[s] * up;
            ms[i] = c0 * ms[i] + c1 * w;
        }
    }
}

static inline void rmsnorm_to(const float* src, const float* w, float* dst, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += src[i] * src[i];
    float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + 1e-6f);
    for (int i = 0; i < n; ++i) dst[i] = src[i] * inv * w[i];
}

// 64-byte sliding-window empirical Shannon entropy H0 gate for online_adapt_step
struct EntropyGate {
    static constexpr int W = 64;
    uint8_t ring[W]{};
    int counts[256]{};
    int pos = 0;
    int fill = 0;
    uint64_t skipped = 0;

    void reset() { std::memset(counts, 0, sizeof(counts)); pos = 0; fill = 0; skipped = 0; }

    double push_and_entropy(uint8_t b) {
        if (fill == W) {
            counts[ring[pos]]--;
        } else {
            fill++;
        }
        ring[pos] = b;
        counts[b]++;
        pos = (pos + 1) & (W - 1);
        double h = 0.0;
        const double inv = 1.0 / static_cast<double>(fill);
        for (int i = 0; i < 256; ++i) {
            if (counts[i] > 0) {
                double p = static_cast<double>(counts[i]) * inv;
                h -= p * std::log2(p);
            }
        }
        return h;
    }

    bool should_skip(uint8_t b, float gate_bpb) {
        double h = push_and_entropy(b);
        if (gate_bpb > 0.0f && fill >= W && h >= static_cast<double>(gate_bpb)) {
            skipped++;
            return true;
        }
        return false;
    }
};

// Execute ONE streaming byte step cooperatively across threads [0..nthreads-1] using lock-free SpinBarrier!
static inline void step_stream_worker(
    const GeoSphereModel& model,
    BrainState& st,
    Scratch& sc,
    uint8_t tok,
    float* logits_out,
    bool use_q8_act,
    int tid,
    int nthreads,
    SpinBarrier& bar,
    int& sense
) {
    const int C = model.C, H = model.H, G = model.G, Dh = model.Dh, D = model.D, df = model.d_ff;
    const float rms = model.rms_scale;
    const float inv_rms = 1.0f / rms;
    const bool q8_fast = use_q8_act && (model.qmode != 0);
    const bool is_tdk1 = (model.arch == 1);
    int beg = 0, end = 0;

    // 1. Token embedding lookup (normalized onto spheres for GSP8, raw for TDK1)
    if (tid == 0) {
        model.tok_emb.unpack_row_to(static_cast<int>(tok), sc.m.data());
        if (!is_tdk1) {
            for (int s = 0; s < model.n_spheres; ++s) {
                float* ms = sc.m.data() + s * model.d_sphere;
                float n2 = 0.0f;
                for (int i = 0; i < model.d_sphere; ++i) n2 += ms[i] * ms[i];
                float invn = 1.0f / std::max(std::sqrt(n2), 1e-6f);
                for (int i = 0; i < model.d_sphere; ++i) ms[i] *= invn;
            }
        }
        st.bytes_seen++;
    }

    for (int l = 0; l < model.L; ++l) {
        const auto& b = model.blocks[l];
        auto& ls = st.ls[l];

        if (tid == 0) {
            if (is_tdk1) {
                rmsnorm_to(sc.m.data(), b.n1_w.data(), sc.x_pad0.data(), D);
                for (int i = 0; i < D; ++i) {
                    float v = sc.x_pad0[i];
                    v += b.conv_taps[i] * ls.hist[i];
                    v += b.conv_taps[D + i] * ls.hist[D + i];
                    v += b.conv_taps[2 * D + i] * ls.hist[2 * D + i];
                    sc.mt[i] = v;
                    sc.hpad0[i] = ls.hist[i];
                }
                // Update hist with normalized h_t (matches CleanKroneckerBlock: h = self.n1(x))
                std::memmove(ls.hist.data() + D, ls.hist.data(), static_cast<size_t>(model.conv_k - 2) * D * sizeof(float));
                std::memcpy(ls.hist.data(), sc.x_pad0.data(), static_cast<size_t>(D) * sizeof(float));
                std::memcpy(sc.x_pad0.data(), sc.mt.data(), static_cast<size_t>(D) * sizeof(float));
                if (q8_fast) {
                    sc.qx0.quantize_from(sc.x_pad0.data(), C);
                    sc.qh0.quantize_from(sc.hpad0.data(), C);
                }
            } else {
                for (int i = 0; i < D; ++i) {
                    float v = sc.m[i] * rms;
                    v += b.conv_taps[i] * (ls.hist[i] * rms);
                    v += b.conv_taps[D + i] * (ls.hist[D + i] * rms);
                    v += b.conv_taps[2 * D + i] * (ls.hist[2 * D + i] * rms);
                    sc.mt[i] = v;
                }
                for (int i = 0; i < C; ++i) {
                    sc.x_pad0[i] = sc.mt[i];
                    sc.x_pad1[i] = sc.mt[C + i];
                    sc.hpad0[i] = ls.hist[i] * rms;
                    sc.hpad1[i] = ls.hist[C + i] * rms;
                }
                if (q8_fast) {
                    sc.qx0.quantize_from(sc.x_pad0.data(), C);
                    sc.qx1.quantize_from(sc.x_pad1.data(), C);
                    sc.qh0.quantize_from(sc.hpad0.data(), C);
                    sc.qh1.quantize_from(sc.hpad1.data(), C);
                }
            }
        }
        bar.wait(sense);

        // Parallel w_qkv (3*C rows)
        split_range(3 * C, tid, nthreads, beg, end);
        for (int r = beg; r < end; ++r) {
            if (is_tdk1) {
                sc.qkv0[r] = q8_fast ? dot_row_q8_avx2(b.w_qkv, r, sc.qx0)
                                     : dot_row_fp32act_avx2(b.w_qkv, r, sc.x_pad0.data());
            } else {
                if (q8_fast) dot_row_kron2_q8_avx2(b.w_qkv, r, sc.qx0, sc.qx1, sc.qkv0[r], sc.qkv1[r]);
                else dot_row_kron2_fp32act_avx2(b.w_qkv, r, sc.x_pad0.data(), sc.x_pad1.data(), sc.qkv0[r], sc.qkv1[r]);
            }
        }
        bar.wait(sense);

        // Parallel H-head 2-pass fused AVX2 chi update
        split_range(H, tid, nthreads, beg, end);
        for (int h = beg; h < end; ++h) {
            float beta = std::clamp(sigmoidf_fast(b.beta_b[h] + dot_avx2(b.beta_w.data() + static_cast<size_t>(h) * D, sc.mt.data(), D)), 0.05f, 0.999f);
            float eta  = std::clamp(2.0f * sigmoidf_fast(b.eta_b[h] + dot_avx2(b.eta_w.data() + static_cast<size_t>(h) * D, sc.mt.data(), D)), 0.01f, 1.99f);
            float* qh = sc.qh_all.data() + static_cast<size_t>(h) * Dh;
            float* kh = sc.kh_all.data() + static_cast<size_t>(h) * Dh;
            float* vh = sc.vh_all.data() + static_cast<size_t>(h) * Dh;
            float qn2 = 0.0f, kn2 = 0.0f;
            if (is_tdk1) {
                for (int g = 0; g < G; ++g) {
                    int ci = h * G + g;
                    qh[g] = sc.qkv0[ci]; kh[g] = sc.qkv0[C + ci]; vh[g] = sc.qkv0[2 * C + ci];
                    qn2 += qh[g] * qh[g]; kn2 += kh[g] * kh[g];
                }
            } else {
                for (int g = 0; g < G; ++g) {
                    int ci = h * G + g;
                    qh[g] = sc.qkv0[ci]; qh[G + g] = sc.qkv1[ci];
                    kh[g] = sc.qkv0[C + ci]; kh[G + g] = sc.qkv1[C + ci];
                    vh[g] = sc.qkv0[2 * C + ci]; vh[G + g] = sc.qkv1[2 * C + ci];
                    qn2 += qh[g] * qh[g] + qh[G + g] * qh[G + g];
                    kn2 += kh[g] * kh[g] + kh[G + g] * kh[G + g];
                }
            }
            float qinv = 1.0f / std::max(std::sqrt(qn2), 1e-6f);
            float kinv = 1.0f / std::max(std::sqrt(kn2), 1e-6f);
            for (int d = 0; d < Dh; ++d) { qh[d] *= qinv; kh[d] *= kinv; }

            float* chi = ls.chi.data() + static_cast<size_t>(h) * Dh * Dh;
            const __m256 vbeta = _mm256_set1_ps(beta);
            for (int r = 0; r < Dh; ++r) {
                float* row = chi + r * Dh;
                float pred = beta * dot_avx2(row, kh, Dh);
                float ur = eta * (vh[r] - pred);
                const __m256 vur = _mm256_set1_ps(ur);
                __m256 oacc = _mm256_setzero_ps();
                int c = 0;
                for (; c + 8 <= Dh; c += 8) {
                    __m256 rv = _mm256_fmadd_ps(vbeta, _mm256_loadu_ps(row + c), _mm256_mul_ps(vur, _mm256_loadu_ps(kh + c)));
                    _mm256_storeu_ps(row + c, rv);
                    oacc = _mm256_fmadd_ps(rv, _mm256_loadu_ps(qh + c), oacc);
                }
                float oh_r = hsum256(oacc);
                for (; c < Dh; ++c) {
                    float rv = beta * row[c] + ur * kh[c];
                    row[c] = rv;
                    oh_r += rv * qh[c];
                }
                if (is_tdk1) {
                    sc.opad0[h * G + r] = oh_r;
                } else {
                    int g = (r < G) ? r : (r - G);
                    int ci = h * G + g;
                    if (r < G) sc.opad0[ci] = oh_r;
                    else sc.opad1[ci] = oh_r;
                }
            }
        }
        bar.wait(sense);

        if (tid == 0 && q8_fast) {
            sc.qo0.quantize_from(sc.opad0.data(), C);
            if (!is_tdk1) sc.qo1.quantize_from(sc.opad1.data(), C);
        }
        if (q8_fast) bar.wait(sense);

        // Fused parallel w_o + w_lag1 (C rows)
        split_range(C, tid, nthreads, beg, end);
        for (int r = beg; r < end; ++r) {
            if (is_tdk1) {
                float o0 = q8_fast ? dot_row_q8_avx2(b.w_o, r, sc.qo0) : dot_row_fp32act_avx2(b.w_o, r, sc.opad0.data());
                float l0 = q8_fast ? dot_row_q8_avx2(b.w_lag1, r, sc.qh0) : dot_row_fp32act_avx2(b.w_lag1, r, sc.hpad0.data());
                sc.u1[r] = o0 + l0;
            } else {
                float o0, o1, l0, l1;
                if (q8_fast) {
                    dot_row_kron2_q8_avx2(b.w_o, r, sc.qo0, sc.qo1, o0, o1);
                    dot_row_kron2_q8_avx2(b.w_lag1, r, sc.qh0, sc.qh1, l0, l1);
                } else {
                    dot_row_kron2_fp32act_avx2(b.w_o, r, sc.opad0.data(), sc.opad1.data(), o0, o1);
                    dot_row_kron2_fp32act_avx2(b.w_lag1, r, sc.hpad0.data(), sc.hpad1.data(), l0, l1);
                }
                sc.u1[r] = o0 + l0;
                sc.u1[C + r] = o1 + l1;
            }
        }
        bar.wait(sense);

        if (tid == 0) {
            if (is_tdk1) {
                for (int i = 0; i < D; ++i) sc.m[i] += sc.u1[i];
                rmsnorm_to(sc.m.data(), b.n2_w.data(), sc.x_pad0.data(), D);
                if (q8_fast) sc.qx0.quantize_from(sc.x_pad0.data(), C);
            } else {
                std::memmove(ls.hist.data() + D, ls.hist.data(), static_cast<size_t>(model.conv_k - 2) * D * sizeof(float));
                std::memcpy(ls.hist.data(), sc.m.data(), static_cast<size_t>(D) * sizeof(float));
                geodesic_sphere_step(sc.m.data(), sc.u1.data(), b.eta_hop.data(), model.n_spheres, model.d_sphere, inv_rms);
                for (int i = 0; i < C; ++i) {
                    sc.x_pad0[i] = sc.m[i] * rms;
                    sc.x_pad1[i] = sc.m[C + i] * rms;
                }
                if (q8_fast) {
                    sc.qx0.quantize_from(sc.x_pad0.data(), C);
                    sc.qx1.quantize_from(sc.x_pad1.data(), C);
                }
            }
        }
        bar.wait(sense);

        // Fused parallel w_gv + SwiGLU (df rows)
        split_range(df, tid, nthreads, beg, end);
        for (int j = beg; j < end; ++j) {
            if (is_tdk1) {
                float g0 = q8_fast ? dot_row_q8_avx2(b.w_gv, j, sc.qx0) : dot_row_fp32act_avx2(b.w_gv, j, sc.x_pad0.data());
                float v0 = q8_fast ? dot_row_q8_avx2(b.w_gv, df + j, sc.qx0) : dot_row_fp32act_avx2(b.w_gv, df + j, sc.x_pad0.data());
                sc.ff_pad0[j] = siluf_fast(g0 + b.ff_bias[j]) * v0;
            } else {
                float g0, g1, v0, v1;
                if (q8_fast) {
                    dot_row_kron2_q8_avx2(b.w_gv, j, sc.qx0, sc.qx1, g0, g1);
                    dot_row_kron2_q8_avx2(b.w_gv, df + j, sc.qx0, sc.qx1, v0, v1);
                } else {
                    dot_row_kron2_fp32act_avx2(b.w_gv, j, sc.x_pad0.data(), sc.x_pad1.data(), g0, g1);
                    dot_row_kron2_fp32act_avx2(b.w_gv, df + j, sc.x_pad0.data(), sc.x_pad1.data(), v0, v1);
                }
                sc.ff_pad0[j] = siluf_fast(g0 + b.ff_bias[j]) * v0;
                sc.ff_pad1[j] = siluf_fast(g1 + b.ff_bias[df + j]) * v1;
            }
        }
        bar.wait(sense);

        if (tid == 0 && q8_fast) {
            sc.qf0.quantize_from(sc.ff_pad0.data(), df);
            if (!is_tdk1) sc.qf1.quantize_from(sc.ff_pad1.data(), df);
        }
        if (q8_fast) bar.wait(sense);

        // Parallel w_ff_o (C rows)
        split_range(C, tid, nthreads, beg, end);
        for (int r = beg; r < end; ++r) {
            if (is_tdk1) {
                sc.u2[r] = q8_fast ? dot_row_q8_avx2(b.w_ff_o, r, sc.qf0) : dot_row_fp32act_avx2(b.w_ff_o, r, sc.ff_pad0.data());
            } else {
                if (q8_fast) dot_row_kron2_q8_avx2(b.w_ff_o, r, sc.qf0, sc.qf1, sc.u2[r], sc.u2[C + r]);
                else dot_row_kron2_fp32act_avx2(b.w_ff_o, r, sc.ff_pad0.data(), sc.ff_pad1.data(), sc.u2[r], sc.u2[C + r]);
            }
        }
        bar.wait(sense);

        if (tid == 0) {
            if (is_tdk1) {
                for (int i = 0; i < D; ++i) sc.m[i] += sc.u2[i];
            } else {
                geodesic_sphere_step(sc.m.data(), sc.u2.data(), b.eta_ffn.data(), model.n_spheres, model.d_sphere, inv_rms);
            }
        }
    }

    // 3. Final readout head
    if (tid == 0) {
        if (is_tdk1) rmsnorm_to(sc.m.data(), model.norm_w.data(), sc.flat_pad.data(), D);
        else for (int i = 0; i < D; ++i) sc.flat_pad[i] = sc.m[i] * rms;
        if (q8_fast) sc.qflat.quantize_from(sc.flat_pad.data(), D);
    }
    bar.wait(sense);

    split_range(model.V, tid, nthreads, beg, end);
    for (int v = beg; v < end; ++v) {
        float lg = (q8_fast ? dot_row_q8_avx2(model.head, v, sc.qflat)
                            : dot_row_fp32act_avx2(model.head, v, sc.flat_pad.data()))
                   + model.head_bias[v];
        if (st.has_online_delta) {
            lg += st.head_delta_scale * dot_avx2(st.head_delta.data() + static_cast<size_t>(v) * D, sc.flat_pad.data(), D) + st.bias_delta[v];
        }
        logits_out[v] = lg;
    }
    bar.wait(sense);
}

template <typename BodyFn>
static void run_parallel_pool(int nthreads, SpinBarrier& bar, BodyFn&& body) {
    bar.reset(nthreads);
    if (nthreads <= 1) {
        int s = 0;
        body(0, s);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(nthreads - 1);
    for (int t = 1; t < nthreads; ++t) {
        pool.emplace_back([&, t]() {
            int s = 0;
            body(t, s);
        });
    }
    int s0 = 0;
    body(0, s0);
    for (auto& th : pool) th.join();
}

static int sample_top_p(const float* logits, int V, float temp, float top_p, std::mt19937& rng) {
    if (temp <= 1e-4f) {
        int best = 0;
        for (int v = 1; v < V; ++v) if (logits[v] > logits[best]) best = v;
        return best;
    }
    float mx = logits[0];
    for (int v = 1; v < V; ++v) if (logits[v] > mx) mx = logits[v];
    std::vector<std::pair<float, int>> items(V);
    float sum = 0.0f;
    for (int v = 0; v < V; ++v) { float p = std::exp((logits[v] - mx) / temp); items[v] = {p, v}; sum += p; }
    for (auto& it : items) it.first /= sum;
    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
    float cum = 0.0f; size_t keep = 0;
    for (; keep < items.size(); ++keep) { cum += items[keep].first; if (cum >= top_p) { keep++; break; } }
    keep = std::max<size_t>(keep, 1);
    float ksum = 0.0f;
    for (size_t i = 0; i < keep; ++i) ksum += items[i].first;
    std::uniform_real_distribution<float> dist(0.0f, ksum);
    float r = dist(rng), acc = 0.0f;
    for (size_t i = 0; i < keep; ++i) { acc += items[i].first; if (r <= acc) return items[i].second; }
    return items[0].second;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: geosphere_stream_v2 <model.bin> [ref.bin] [--threads N] [--fp32-act] [--bench N]\n"
                  << "       [--eval-bpb file n] [--online-lr lr] [--noise-gate-bpb thresh] [--load-brain path]\n"
                  << "       [--save-brain path] [--ingest-text text] [--gen prompt n temp top_p]\n";
        return 1;
    }
    std::string model_path = argv[1];
    std::string ref_path, eval_file, gen_prompt, load_brain, save_brain, ingest_text;
    int threads = 4, n_bench = 512, eval_n = 16383, gen_n = 0;
    float gen_temp = 0.7f, gen_top_p = 0.9f, online_lr = 0.0f, noise_gate_bpb = 0.0f;
    bool use_q8_act = true;

    int i = 2;
    if (i < argc && argv[i][0] != '-') ref_path = argv[i++];
    while (i < argc) {
        std::string flag = argv[i++];
        if (flag == "--threads" && i < argc) threads = std::max(1, std::atoi(argv[i++]));
        else if (flag == "--fp32-act") use_q8_act = false;
        else if (flag == "--bench" && i < argc) n_bench = std::max(0, std::atoi(argv[i++]));
        else if (flag == "--online-lr" && i < argc) online_lr = static_cast<float>(std::atof(argv[i++]));
        else if (flag == "--noise-gate-bpb" && i < argc) noise_gate_bpb = static_cast<float>(std::atof(argv[i++]));
        else if (flag == "--load-brain" && i < argc) load_brain = argv[i++];
        else if (flag == "--save-brain" && i < argc) save_brain = argv[i++];
        else if (flag == "--ingest-text" && i < argc) ingest_text = argv[i++];
        else if (flag == "--eval-bpb" && i + 1 < argc) { eval_file = argv[i++]; eval_n = std::max(1, std::atoi(argv[i++])); }
        else if (flag == "--gen" && i + 3 < argc) {
            gen_prompt = argv[i++]; gen_n = std::max(0, std::atoi(argv[i++]));
            gen_temp = static_cast<float>(std::atof(argv[i++])); gen_top_p = static_cast<float>(std::atof(argv[i++]));
        } else { std::cerr << "Unknown/incomplete flag: " << flag << "\n"; return 1; }
    }

    GeoSphereModel model;
    if (!model.load(model_path)) { std::cerr << "Failed to load " << model_path << "\n"; return 1; }
    BrainState st;
    if (!load_brain.empty()) {
        if (!st.load(load_brain, model)) { std::cerr << "Failed to load brain: " << load_brain << "\n"; return 1; }
        if (online_lr > 0.0f && !st.has_online_delta) {
            st.has_online_delta = true;
            st.head_delta.assign(static_cast<size_t>(model.V) * model.D, 0.0f);
            st.bias_delta.assign(model.V, 0.0f);
        }
    } else {
        st.init(model, online_lr > 0.0f);
    }
    Scratch sc; sc.init(model);
    SpinBarrier bar;
    std::vector<float> logits(model.V);

    const char* mode_str = (model.qmode == 0) ? "EXACT FP32"
        : (model.qmode == 1 ? (use_q8_act ? "AVX2 Q4_0-LS x Q8_0 (maddubs)" : "AVX2 Q4_0-LS x FP32")
        : (model.qmode == 2 ? (use_q8_act ? "AVX2 Q2_LS x Q8_0 (maddubs)" : "AVX2 Q2_LS x FP32")
                            : (use_q8_act ? "AVX2 Q1.58-LS x Q8_0 (0-mul sign+sad)" : "AVX2 Q1.58-LS x FP32")));
    const char* arch_str = (model.arch == 0) ? "GSP8" : "TDK1";
    std::printf(
        "Loaded %s | arch=%s mode=%s | L=%d C=%d k=%d H=%d d_s=%d d_ff=%d | threads=%d | live_weight_RAM=%.2f KiB | brain_state=%.2f KiB (seen=%llu B)\n",
        model_path.c_str(), arch_str, mode_str, model.L, model.C, model.K, model.H, model.d_sphere, model.d_ff, threads,
        double(model.live_weight_bytes()) / 1024.0, double(st.state_bytes()) / 1024.0,
        static_cast<unsigned long long>(st.bytes_seen)
    );
    EntropyGate egate;

    if (!ingest_text.empty()) {
        egate.reset();
        run_parallel_pool(threads, bar, [&](int tid, int& sense) {
            for (size_t k = 0; k < ingest_text.size(); ++k) {
                uint8_t bk = static_cast<uint8_t>(ingest_text[k]);
                if (tid == 0 && online_lr > 0.0f && st.has_prev_pred) {
                    if (!egate.should_skip(bk, noise_gate_bpb)) {
                        st.online_adapt_step(st.last_flat.data(), st.last_logits.data(), bk, model.V, model.D, online_lr);
                    }
                }
                if (online_lr > 0.0f) bar.wait(sense);
                step_stream_worker(model, st, sc, bk, logits.data(), use_q8_act, tid, threads, bar, sense);
                if (tid == 0) {
                    st.record_pred(sc.flat_pad.data(), logits.data(), model.D, model.V);
                }
                bar.wait(sense);
            }
        });
        int best = 0;
        for (int v = 1; v < model.V; ++v) if (logits[v] > logits[best]) best = v;
        std::printf("Ingested %zu bytes (total_seen=%llu B, noise_skipped=%llu) | last_top1=%d | last_logit0=%.6f | last_logit65=%.6f\n",
                    ingest_text.size(), static_cast<unsigned long long>(st.bytes_seen),
                    static_cast<unsigned long long>(egate.skipped), best, logits[0], logits[65]);
    }

    if (!ref_path.empty()) {
        std::ifstream rf(ref_path, std::ios::binary);
        if (!rf) { std::cerr << "Failed to open ref: " << ref_path << "\n"; return 1; }
        int32_t Lref = 0;
        if (!rf.read(reinterpret_cast<char*>(&Lref), 4) || Lref <= 0 || Lref > 1000000) {
            std::cerr << "Malformed ref header: " << ref_path << "\n";
            return 1;
        }
        std::vector<uint8_t> seq(static_cast<size_t>(Lref));
        std::vector<float> ref_lg(static_cast<size_t>(Lref) * model.V);
        if (!rf.read(reinterpret_cast<char*>(seq.data()), seq.size()) ||
            !rf.read(reinterpret_cast<char*>(ref_lg.data()), ref_lg.size() * sizeof(float)) ||
            !all_finite(ref_lg)) {
            std::cerr << "Truncated or corrupted ref payload: " << ref_path << "\n";
            return 1;
        }

        st.init(model, false);
        float max_err = 0.0f, sum_err = 0.0f;
        int top1 = 0;
        run_parallel_pool(threads, bar, [&](int tid, int& sense) {
            for (int t = 0; t < Lref; ++t) {
                step_stream_worker(model, st, sc, seq[t], logits.data(), use_q8_act, tid, threads, bar, sense);
                if (tid == 0) {
                    const float* rr = ref_lg.data() + static_cast<size_t>(t) * model.V;
                    int pc = 0, pr = 0;
                    for (int v = 0; v < model.V; ++v) {
                        float e = std::fabs(logits[v] - rr[v]);
                        if (e > max_err) max_err = e;
                        sum_err += e;
                        if (logits[v] > logits[pc]) pc = v;
                        if (rr[v] > rr[pr]) pr = v;
                    }
                    if (pc == pr) top1++;
                }
                bar.wait(sense);
            }
        });
        std::printf("Parity vs %s (%d bytes): max_err=%.2e | mean_err=%.2e | top1=%d/%d\n",
                    ref_path.c_str(), Lref, max_err, sum_err / float(Lref * model.V), top1, Lref);
    }

    if (!eval_file.empty()) {
        std::ifstream ef(eval_file, std::ios::binary);
        if (!ef) { std::cerr << "Failed to open eval file: " << eval_file << "\n"; return 1; }
        std::vector<uint8_t> data(eval_n + 1);
        ef.read(reinterpret_cast<char*>(data.data()), eval_n + 1);
        int got = static_cast<int>(ef.gcount()) - 1;
        if (got <= 0) { std::cerr << "Eval file too short\n"; return 1; }
        if (load_brain.empty()) st.init(model, online_lr > 0.0f);
        st.has_prev_pred = false;
        st.last_flat.clear();
        st.last_logits.clear();

        egate.reset();
        auto t0 = std::chrono::high_resolution_clock::now();
        double nll = 0.0, nll_first = 0.0, nll_last = 0.0;
        int qtr = std::max(1, got / 4);
        run_parallel_pool(threads, bar, [&](int tid, int& sense) {
            for (int t = 0; t < got; ++t) {
                step_stream_worker(model, st, sc, data[t], logits.data(), use_q8_act, tid, threads, bar, sense);
                if (tid == 0) {
                    float mx = logits[0];
                    for (int v = 1; v < model.V; ++v) if (logits[v] > mx) mx = logits[v];
                    double denom = 0.0;
                    for (int v = 0; v < model.V; ++v) denom += std::exp(double(logits[v] - mx));
                    double step_nll = -(double(logits[data[t + 1]] - mx) - std::log(denom));
                    nll += step_nll;
                    if (t < qtr) nll_first += step_nll;
                    if (t >= got - qtr) nll_last += step_nll;
                    if (online_lr > 0.0f && !egate.should_skip(data[t + 1], noise_gate_bpb)) {
                        st.online_adapt_step(sc.flat_pad.data(), logits.data(), data[t + 1], model.V, model.D, online_lr);
                    }
                }
                if (online_lr > 0.0f) bar.wait(sense);
            }
        });
        auto t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        double bpb = (nll / double(got)) / std::log(2.0);
        double bpb_first = (nll_first / double(qtr)) / std::log(2.0);
        double bpb_last = (nll_last / double(qtr)) / std::log(2.0);
        std::printf("Continuous Eval (%d bytes, online_lr=%.4f, noise_gate=%.2f, noise_skipped=%llu, 0 MB VRAM): bpb=%.4f (first25%%=%.4f -> last25%%=%.4f, d=%+.4f) | %.1f B/s (%.3f ms/byte)\n",
                    got, online_lr, noise_gate_bpb, static_cast<unsigned long long>(egate.skipped),
                    bpb, bpb_first, bpb_last, bpb_last - bpb_first,
                    double(got) / sec, sec * 1000.0 / double(got));
    }

    if (n_bench > 0 && eval_file.empty() && gen_n == 0 && ingest_text.empty()) {
        st.init(model, false);
        std::chrono::high_resolution_clock::time_point t0, t1;
        uint8_t cur = 'T';
        run_parallel_pool(threads, bar, [&](int tid, int& sense) {
            for (int k = 0; k < 16; ++k) {
                step_stream_worker(model, st, sc, static_cast<uint8_t>('a'), logits.data(), use_q8_act, tid, threads, bar, sense);
            }
            if (tid == 0) t0 = std::chrono::high_resolution_clock::now();
            bar.wait(sense);
            for (int k = 0; k < n_bench; ++k) {
                step_stream_worker(model, st, sc, cur, logits.data(), use_q8_act, tid, threads, bar, sense);
                if (tid == 0) {
                    int best = 0;
                    for (int v = 1; v < model.V; ++v) if (logits[v] > logits[best]) best = v;
                    cur = static_cast<uint8_t>(best);
                }
                bar.wait(sense);
            }
            if (tid == 0) t1 = std::chrono::high_resolution_clock::now();
        });
        double sec = std::chrono::duration<double>(t1 - t0).count();
        std::printf("Throughput (%dT spin-pool, %d B, 0 MB VRAM): %.1f B/s (%.3f ms/byte)\n",
                    threads, n_bench, double(n_bench) / sec, sec * 1000.0 / double(n_bench));
    }

    if (gen_n > 0) {
        if (gen_prompt.empty() && load_brain.empty() && ingest_text.empty()) gen_prompt = "Once upon a time, ";
        if (load_brain.empty() && ingest_text.empty()) st.init(model, online_lr > 0.0f);
        if (gen_prompt.empty() && st.has_prev_pred && static_cast<int>(st.last_logits.size()) == model.V) {
            std::memcpy(logits.data(), st.last_logits.data(), static_cast<size_t>(model.V) * sizeof(float));
        } else if (gen_prompt.empty()) {
            gen_prompt = "Once upon a time, ";
        }
        std::mt19937 rng(123);
        std::string out = gen_prompt;
        std::chrono::high_resolution_clock::time_point t0, t1;
        int next_tok = ' ';
        run_parallel_pool(threads, bar, [&](int tid, int& sense) {
            for (size_t k = 0; k < gen_prompt.size(); ++k) {
                step_stream_worker(model, st, sc, static_cast<uint8_t>(gen_prompt[k]), logits.data(), use_q8_act, tid, threads, bar, sense);
            }
            if (tid == 0) t0 = std::chrono::high_resolution_clock::now();
            bar.wait(sense);
            for (int k = 0; k < gen_n; ++k) {
                if (tid == 0) {
                    next_tok = sample_top_p(logits.data(), model.V, gen_temp, gen_top_p, rng);
                    char ch = ((next_tok >= 32 && next_tok < 127) || next_tok == '\n') ? char(next_tok) : '.';
                    out.push_back(ch);
                }
                bar.wait(sense);
                step_stream_worker(model, st, sc, static_cast<uint8_t>(next_tok), logits.data(), use_q8_act, tid, threads, bar, sense);
            }
            if (tid == 0) t1 = std::chrono::high_resolution_clock::now();
        });
        double sec = std::chrono::duration<double>(t1 - t0).count();
        std::printf("Sample (%d B, temp=%.2f, top_p=%.2f, %.1f B/s):\n---\n%s\n---\n",
                    gen_n, gen_temp, gen_top_p, double(gen_n) / sec, out.c_str());
    }

    if (!save_brain.empty()) {
        if (!st.save(save_brain, model)) { std::cerr << "Failed to save brain: " << save_brain << "\n"; return 1; }
        std::printf("Saved living brain state to %s (%.2f KiB, bytes_seen=%llu)\n",
                    save_brain.c_str(), double(st.state_bytes()) / 1024.0, static_cast<unsigned long long>(st.bytes_seen));
    }
    return 0;
}
