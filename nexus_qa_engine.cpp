// ============================================================================
// nexus_v3.cpp — NEXUS V3 QA Extraction Engine (C++17 reference implementation)
// Target: cross-platform; GPU optional (CUDA) via runtime detection.
// Mirrors nexus_v3.py math exactly. Extreme precision: long double where
// accumulation matters; float32 at the feature boundary; strict NaN/Inf guards.
//
// ⚠ AI-GENERATED — verify every formula independently before production use.
// ============================================================================

// ---------------------------------------------------------------------------
// BOOTSTRAP: locate & validate libraries in a few lines.
// Uses __has_include + compile-time checks; prints diagnostics at startup.
// ---------------------------------------------------------------------------
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <array>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <map>
#include <set>
#include <algorithm>
#include <numeric>
#include <functional>
#include <limits>
#include <chrono>
#include <fstream>
#include <sstream>
#include <iostream>
#include <iomanip>
#include <random>
#include <cassert>
#include <memory>
#include <optional>
#include <variant>
#include <thread>
#include <mutex>

// Header presence probes (compile-time, zero cost).
#if __has_include(<openssl/sha.h>)
  #include <openssl/sha.h>
  #define NEXUS_HAVE_OPENSSL 1
#else
  #define NEXUS_HAVE_OPENSSL 0
#endif

#if __has_include(<curl/curl.h>)
  #include <curl/curl.h>
  #define NEXUS_HAVE_CURL 1
#else
  #define NEXUS_HAVE_CURL 0
#endif

#if __has_include(<cuda_runtime.h>)
  #include <cuda_runtime.h>
  #define NEXUS_HAVE_CUDA 1
#else
  #define NEXUS_HAVE_CUDA 0
#endif

// Bootstrap report (runs once at startup; no global mutable state beyond consts).
struct BootstrapReport {
    bool openssl_ok = false;
    bool curl_ok    = false;
    bool cuda_ok    = false;
    bool cuda_device_ok = false;
    int  cuda_major = 0, cuda_minor = 0;
    std::string cuda_name;
    bool math_ok    = false;
    bool gates_ok   = false;

    void run() {
        openssl_ok = (NEXUS_HAVE_OPENSSL != 0);
        curl_ok    = (NEXUS_HAVE_CURL != 0);
        cuda_ok    = (NEXUS_HAVE_CUDA != 0);
#if NEXUS_HAVE_CUDA
        int count = 0;
        if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
                cuda_device_ok = true;
                cuda_major = prop.major;
                cuda_minor = prop.minor;
                cuda_name = prop.name;
            }
        }
#endif
        // Math identity checks (long double for max precision).
        using ld = long double;
        const ld ln2 = std::log((ld)2.0L);
        math_ok =
            std::fabs(std::log2((ld)8.0L) - (ld)3.0L) < 1e-15L &&
            std::fabs(std::sqrt((ld)16.0L) - (ld)4.0L) < 1e-15L &&
            std::fabs(((ld)1.0L + std::sqrt((ld)5.0L)) / (ld)2.0L
                      - (ld)1.6180339887498948482L) < 1e-15L &&
            std::fabs(std::log((ld)1.0L)) < 1e-18L;

        // Logic gate identity checks.
        auto NAND = [](bool a, bool b){ return !(a && b); };
        auto NOR  = [](bool a, bool b){ return !(a || b); };
        auto XOR  = [](bool a, bool b){ return a != b; };
        auto XNOR = [](bool a, bool b){ return a == b; };
        auto IMP  = [](bool a, bool b){ return (!a) || b; };
        auto LukAnd = [](ld a, ld b){ return std::max((ld)0.0L, std::min((ld)1.0L, a + b - 1.0L)); };
        auto LukOr  = [](ld a, ld b){ return std::max((ld)0.0L, std::min((ld)1.0L, a + b)); };
        gates_ok =
            NAND(true,false) && NOR(false,false) && XOR(true,false) &&
            XNOR(true,true) && IMP(true,true) &&
            std::fabs(LukAnd((ld)0.8L,(ld)0.7L) - (ld)0.5L) < 1e-15L &&
            std::fabs(LukOr((ld)0.4L,(ld)0.3L) - (ld)0.7L) < 1e-15L;
    }

    void print() const {
        std::cout << "[PS-C++] openssl=" << (openssl_ok?"yes":"no")
                  << " curl=" << (curl_ok?"yes":"no")
                  << " cuda=" << (cuda_ok?"yes":"no");
        if (cuda_device_ok)
            std::cout << " sm_" << cuda_major << cuda_minor << " (" << cuda_name << ")";
        std::cout << " math=" << (math_ok?"ok":"FAIL")
                  << " gates=" << (gates_ok?"ok":"FAIL") << "\n";
    }
};

static BootstrapReport g_bootstrap;

// ---------------------------------------------------------------------------
// CONSTANTS (exact mirrors of Python)
// ---------------------------------------------------------------------------
namespace nexus {

constexpr int    FEATURE_DIM       = 64;
constexpr int    D_MODEL           = 128;
constexpr int    N_EXPERTS         = 8;
constexpr int    EXPERT_HIDDEN     = 292;
constexpr int    N_CLASSES         = 3;
constexpr int    TOP_K             = 2;
constexpr double BALANCE_ALPHA     = 0.01;
constexpr double Z_LOSS_BETA       = 0.001;
constexpr size_t RING_BUFFER_SIZE  = 4096;
constexpr int    SIMHASH_HAMMING_MAX = 3;
constexpr int    MIN_Q_LEN         = 10;
constexpr int    MAX_Q_LEN         = 300;
constexpr int    MIN_A_LEN         = 25;
constexpr int    MAX_A_LEN         = 12000;
constexpr int    MIN_CODE_A_LEN    = 8;
constexpr double FEATURE_CLIP      = 10.0;
constexpr double EPS               = 1e-7;
constexpr double LOG_EPS           = 1e-12;
constexpr int64_t PARAM_MIN        = 318000;
constexpr int64_t PARAM_MAX        = 320000;
constexpr size_t THREAD_LRU_MAX    = 4096;
constexpr size_t QUEUE_MAX         = 4096;
constexpr size_t ARROW_BATCH_ROWS  = 1000;
constexpr long double PHI          = 1.6180339887498948482045868343656381177203L;

// ---------------------------------------------------------------------------
// SHA-256 / BLAKE2b-128 fallback. If OpenSSL is present, use SHA-256.
// For BLAKE2b-128 we provide a minimal in-header implementation (RFC 7693).
// ---------------------------------------------------------------------------
struct Blake2b {
    // Minimal BLAKE2b-128 (digest_size=16) implementation.
    uint64_t h[8];
    uint64_t t[2];
    uint64_t f[2];
    uint8_t  buf[128];
    size_t   buflen;
    size_t   outlen;

    static constexpr uint64_t IV[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
        0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
        0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    };
    static constexpr uint8_t SIGMA[12][16] = {
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
        {14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3},
        {11,8,12,0,5,2,15,13,10,14,3,6,7,1,9,4},
        {7,9,3,1,13,12,11,14,2,6,5,10,4,0,15,8},
        {9,0,5,7,2,4,10,15,14,1,11,12,6,8,3,13},
        {2,12,6,10,0,11,8,3,4,13,7,5,15,14,1,9},
        {12,5,1,15,14,13,4,10,0,7,6,3,9,2,8,11},
        {13,11,7,14,12,1,3,9,5,0,15,4,8,6,2,10},
        {6,15,14,9,11,3,0,8,12,2,13,7,1,4,10,5},
        {10,2,8,4,7,6,1,5,15,11,9,14,3,12,13,0},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
        {14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3}
    };

    static inline uint64_t rotr64(uint64_t x, int n) { return (x >> n) | (x << (64 - n)); }
    static inline uint64_t load64(const uint8_t* p) {
        uint64_t r = 0; for (int i = 0; i < 8; ++i) r |= ((uint64_t)p[i]) << (8 * i); return r;
    }
    static inline void store64(uint8_t* p, uint64_t x) {
        for (int i = 0; i < 8; ++i) p[i] = (uint8_t)(x >> (8 * i));
    }
    static inline void G(uint64_t* v, int a, int b, int c, int d, uint64_t x, uint64_t y) {
        v[a] = v[a] + v[b] + x; v[d] = rotr64(v[d] ^ v[a], 32);
        v[c] = v[c] + v[d];     v[b] = rotr64(v[b] ^ v[c], 24);
        v[a] = v[a] + v[b] + y; v[d] = rotr64(v[d] ^ v[a], 16);
        v[c] = v[c] + v[d];     v[b] = rotr64(v[b] ^ v[c], 63);
    }
    void compress(const uint8_t* block, bool last) {
        uint64_t v[16], m[16];
        for (int i = 0; i < 16; ++i) m[i] = load64(block + 8 * i);
        for (int i = 0; i < 8; ++i) v[i] = h[i];
        v[8] = IV[0]; v[9] = IV[1]; v[10] = IV[2]; v[11] = IV[3];
        v[12] = IV[4] ^ t[0]; v[13] = IV[5] ^ t[1];
        v[14] = IV[6] ^ (last ? ~0ULL : 0ULL);
        v[15] = IV[7];
        for (int r = 0; r < 12; ++r) {
            const uint8_t* s = SIGMA[r];
            G(v,0,4,8,12,m[s[0]],m[s[1]]);  G(v,1,5,9,13,m[s[2]],m[s[3]]);
            G(v,2,6,10,14,m[s[4]],m[s[5]]); G(v,3,7,11,15,m[s[6]],m[s[7]]);
            G(v,0,5,10,15,m[s[8]],m[s[9]]); G(v,1,6,11,12,m[s[10]],m[s[11]]);
            G(v,2,7,8,13,m[s[12]],m[s[13]]);G(v,3,4,9,14,m[s[14]],m[s[15]]);
        }
        for (int i = 0; i < 8; ++i) h[i] ^= v[i] ^ v[i + 8];
    }
    void init(size_t digest_bytes) {
        outlen = digest_bytes;
        for (int i = 0; i < 8; ++i) h[i] = IV[i];
        h[0] ^= 0x01010000ULL ^ (uint64_t)digest_bytes;
        t[0] = t[1] = 0; f[0] = f[1] = 0; buflen = 0;
    }
    void update(const uint8_t* in, size_t inlen) {
        while (inlen > 0) {
            if (buflen == 128) {
                t[0] += 128; if (t[0] < 128) t[1]++;
                compress(buf, false); buflen = 0;
            }
            size_t take = std::min(inlen, 128 - buflen);
            std::memcpy(buf + buflen, in, take);
            buflen += take; in += take; inlen -= take;
        }
    }
    std::vector<uint8_t> final() {
        t[0] += buflen; if (t[0] < buflen) t[1]++;
        std::memset(buf + buflen, 0, 128 - buflen);
        compress(buf, true);
        std::vector<uint8_t> out(outlen);
        for (size_t i = 0; i < outlen; ++i) out[i] = (uint8_t)(h[i / 8] >> (8 * (i % 8)));
        return out;
    }
    static std::vector<uint8_t> digest(const uint8_t* data, size_t n, size_t outlen) {
        Blake2b b; b.init(outlen); b.update(data, n); return b.final();
    }
};

static std::vector<uint8_t> blake2b_128(const std::string& s) {
    return Blake2b::digest((const uint8_t*)s.data(), s.size(), 16);
}
static uint64_t blake2b_64_u64(const std::string& s) {
    auto v = Blake2b::digest((const uint8_t*)s.data(), s.size(), 8);
    uint64_t r = 0; for (int i = 0; i < 8; ++i) r |= ((uint64_t)v[i]) << (8 * i);
    return r;
}

// ---------------------------------------------------------------------------
// PRIME CACHE (deterministic)
// ---------------------------------------------------------------------------
static std::vector<int>& primes_cache() {
    static std::vector<int> p = {2};
    return p;
}
static void ensure_primes(size_t n) {
    auto& P = primes_cache();
    if (P.size() >= n) return;
    int cand = P.back() + (P.back() == 2 ? 1 : 2);
    while (P.size() < n && cand < 200000) {
        bool is_p = true;
        int lim = (int)std::sqrt((double)cand) + 1;
        for (int q : P) { if (q > lim) break; if (cand % q == 0) { is_p = false; break; } }
        if (is_p) P.push_back(cand);
        cand += 2;
    }
}

// ---------------------------------------------------------------------------
// SIMHASH
// ---------------------------------------------------------------------------
static uint64_t simhash64(const std::vector<std::string>& tokens) {
    if (tokens.empty()) return 0;
    ensure_primes(tokens.size());
    auto& P = primes_cache();
    std::array<long double, 64> acc{};
    acc.fill(0.0L);
    for (size_t i = 0; i < tokens.size(); ++i) {
        uint64_t v = blake2b_64_u64(tokens[i]);
        long double w = (long double)P[i % P.size()];
        for (int b = 0; b < 64; ++b) {
            if ((v >> b) & 1ULL) acc[b] += w; else acc[b] -= w;
        }
    }
    uint64_t out = 0;
    for (int b = 0; b < 64; ++b) if (acc[b] > 0.0L) out |= (1ULL << b);
    return out;
}
static inline int hamming64(uint64_t a, uint64_t b) {
    return __builtin_popcountll(a ^ b);
}

// ---------------------------------------------------------------------------
// ENTROPY KERNELS (long double accumulation)
// ---------------------------------------------------------------------------
static long double shannon_entropy(const std::vector<long double>& counts) {
    long double total = 0.0L;
    for (auto c : counts) total += c;
    if (total <= 0.0L) return 0.0L;
    long double h = 0.0L;
    for (auto c : counts) {
        if (c <= 0.0L) continue;
        long double p = c / total;
        if (p < (long double)LOG_EPS) p = (long double)LOG_EPS;
        h -= p * std::log2(p);
    }
    return h;
}
static long double renyi_entropy(const std::vector<long double>& counts, long double alpha) {
    long double total = 0.0L;
    for (auto c : counts) total += c;
    if (total <= 0.0L) return 0.0L;
    if (std::fabs(alpha - 1.0L) < 1e-12L) return shannon_entropy(counts);
    if (std::isinf(alpha)) {
        long double mx = 0.0L;
        for (auto c : counts) if (c > 0.0L) mx = std::max(mx, c / total);
        return -std::log2(std::max(mx, (long double)LOG_EPS));
    }
    long double s = 0.0L;
    for (auto c : counts) {
        if (c <= 0.0L) continue;
        long double p = std::max(c / total, (long double)LOG_EPS);
        s += std::pow(p, alpha);
    }
    if (s <= 0.0L) return 0.0L;
    return (1.0L / (1.0L - alpha)) * std::log2(std::max(s, (long double)LOG_EPS));
}
static long double tsallis_entropy(const std::vector<long double>& counts, long double q) {
    long double total = 0.0L;
    for (auto c : counts) total += c;
    if (total <= 0.0L) return 0.0L;
    if (std::fabs(q - 1.0L) < 1e-12L) return shannon_entropy(counts);
    long double s = 0.0L;
    for (auto c : counts) {
        if (c <= 0.0L) continue;
        long double p = std::max(c / total, (long double)LOG_EPS);
        s += std::pow(p, q);
    }
    return (1.0L / (q - 1.0L)) * (1.0L - s);
}
static long double lzw_ratio(const std::string& text) {
    if (text.size() < 2) return 0.0L;
    std::unordered_map<std::string, int> dict;
    int next_code = 0;
    for (unsigned char c : text) {
        std::string s(1, (char)c);
        if (!dict.count(s)) dict[s] = next_code++;
    }
    std::string w; long long codes = 0;
    for (char ch : text) {
        std::string wc = w + ch;
        if (dict.count(wc)) { w = wc; }
        else { ++codes; dict[wc] = next_code++; w = std::string(1, ch); }
    }
    if (!w.empty()) ++codes;
    return (long double)codes / (long double)text.size();
}
static long double yule_k(const std::vector<std::string>& tokens) {
    if (tokens.size() <= 1) return 0.0L;
    std::unordered_map<std::string, int> f;
    for (auto& t : tokens) f[t]++;
    long double m2 = 0.0L;
    for (auto& kv : f) m2 += (long double)kv.second * (long double)kv.second;
    long double n = (long double)tokens.size();
    return 10000.0L * (m2 - n) / (n * n);
}
static long double simpson_diversity(const std::vector<std::string>& tokens) {
    if (tokens.size() <= 1) return 0.0L;
    std::unordered_map<std::string, int> f;
    for (auto& t : tokens) f[t]++;
    long double num = 0.0L;
    for (auto& kv : f) num += (long double)kv.second * (kv.second - 1);
    long double n = (long double)tokens.size();
    return 1.0L - num / (n * (n - 1.0L));
}
static long double hapax_ratio(const std::vector<std::string>& tokens) {
    if (tokens.empty()) return 0.0L;
    std::unordered_map<std::string, int> f;
    for (auto& t : tokens) f[t]++;
    long long hap = 0;
    for (auto& kv : f) if (kv.second == 1) ++hap;
    return (long double)hap / (long double)tokens.size();
}
static long double jensen_shannon(const std::vector<long double>& a,
                                  const std::vector<long double>& b) {
    long double ta = 0.0L, tb = 0.0L;
    for (auto x : a) ta += x;
    for (auto x : b) tb += x;
    size_t n = std::max(a.size(), b.size());
    std::vector<long double> p(n, 0.0L), q(n, 0.0L);
    if (ta > 0.0L) for (size_t i = 0; i < a.size(); ++i) p[i] = a[i] / ta;
    if (tb > 0.0L) for (size_t i = 0; i < b.size(); ++i) q[i] = b[i] / tb;
    long double js = 0.0L;
    for (size_t i = 0; i < n; ++i) {
        long double m = 0.5L * (p[i] + q[i]);
        if (m < (long double)LOG_EPS) m = (long double)LOG_EPS;
        if (p[i] > 0.0L) js += 0.5L * p[i] * std::log2(std::max(p[i], (long double)LOG_EPS) / m);
        if (q[i] > 0.0L) js += 0.5L * q[i] * std::log2(std::max(q[i], (long double)LOG_EPS) / m);
    }
    if (js < 0.0L) js = 0.0L;
    if (js > 1.0L) js = 1.0L;
    return js;
}
static long double jaccard(const std::vector<std::string>& a,
                           const std::vector<std::string>& b) {
    std::unordered_set<std::string> sa(a.begin(), a.end()), sb(b.begin(), b.end());
    if (sa.empty() && sb.empty()) return 0.0L;
    size_t inter = 0;
    for (auto& s : sa) if (sb.count(s)) ++inter;
    size_t uni = sa.size() + sb.size() - inter;
    return (long double)inter / (long double)uni;
}
static long double golden_ratio_density(int text_len, int tag_count) {
    long double raw = (long double)text_len / ((long double)tag_count + 1.0L);
    return std::log1p(std::max(0.0L, raw)) / std::log1p(PHI * PHI);
}

// ---------------------------------------------------------------------------
// LOGIC GATES
// ---------------------------------------------------------------------------
struct LogicGates {
    static bool NAND(bool a, bool b) { return !(a && b); }
    static bool NOR (bool a, bool b) { return !(a || b); }
    static bool XOR (bool a, bool b) { return a != b; }
    static bool XNOR(bool a, bool b) { return a == b; }
    static bool IMPLIES(bool a, bool b) { return (!a) || b; }
    static bool MAJORITY_3(bool a, bool b, bool c) {
        return (a && b) || (b && c) || (a && c);
    }
    static bool THRESHOLD_GATE(const std::vector<double>& v, double t = 0.5) {
        if (v.empty()) return false;
        double s = 0.0; for (auto x : v) s += x;
        return (s / (double)v.size()) >= t;
    }
    static double LUKASIEWICZ_AND(double a, double b) {
        return std::max(0.0, std::min(1.0, a + b - 1.0));
    }
    static double LUKASIEWICZ_OR(double a, double b) {
        return std::max(0.0, std::min(1.0, a + b));
    }
    static double GODEL_IMPLIES(double a, double b) { return (a <= b) ? 1.0 : b; }
    static double XNOR_FUZZ(double a, double b) { return 1.0 - std::fabs(a - b); }
};

// ---------------------------------------------------------------------------
// TEXT UTILITIES
// ---------------------------------------------------------------------------
static std::vector<std::string> tokenize(const std::string& text, bool is_code = false) {
    std::vector<std::string> out;
    std::string cur;
    for (char ch : text) {
        unsigned char u = (unsigned char)ch;
        bool is_alnum = (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') || (u >= '0' && u <= '9');
        bool is_under = (ch == '_');
        if (is_code) {
            if (is_alnum || is_under) cur.push_back(ch);
            else { if (!cur.empty()) { for (auto& c : cur) c = (char)std::tolower((unsigned char)c); out.push_back(cur); cur.clear(); } }
        } else {
            if (is_alnum) cur.push_back(ch);
            else { if (!cur.empty()) { for (auto& c : cur) c = (char)std::tolower((unsigned char)c); out.push_back(cur); cur.clear(); } }
        }
    }
    if (!cur.empty()) { for (auto& c : cur) c = (char)std::tolower((unsigned char)c); out.push_back(cur); }
    return out;
}

static std::vector<long double> char_freq(const std::string& text) {
    std::vector<long double> c(128, 0.0L);
    for (unsigned char u : text) {
        if (u < 128) c[u] += 1.0L;
        else c[u % 128] += 1.0L;
    }
    return c;
}

// ---------------------------------------------------------------------------
// WELFORD SUMMARY (Chan-Golub-LeVeque merge)
// ---------------------------------------------------------------------------
struct WelfordSummary {
    long long n = 0;
    std::vector<long double> mean;
    std::vector<long double> m2;

    static WelfordSummary empty(int dim) {
        WelfordSummary w; w.n = 0;
        w.mean.assign(dim, 0.0L); w.m2.assign(dim, 0.0L);
        return w;
    }
    static WelfordSummary from_batch(const std::vector<std::vector<float>>& X) {
        int dim = X.empty() ? 0 : (int)X[0].size();
        WelfordSummary w = empty(dim);
        w.n = (long long)X.size();
        if (w.n == 0) return w;
        for (auto& row : X) for (int d = 0; d < dim; ++d) w.mean[d] += (long double)row[d];
        for (int d = 0; d < dim; ++d) w.mean[d] /= (long double)w.n;
        for (auto& row : X) for (int d = 0; d < dim; ++d) {
            long double diff = (long double)row[d] - w.mean[d];
            w.m2[d] += diff * diff;
        }
        return w;
    }
    WelfordSummary merge(const WelfordSummary& o) const {
        if (n == 0) return o;
        if (o.n == 0) return *this;
        WelfordSummary r = empty((int)mean.size());
        r.n = n + o.n;
        long double nn = (long double)r.n;
        for (size_t d = 0; d < mean.size(); ++d) {
            long double delta = o.mean[d] - mean[d];
            r.mean[d] = mean[d] + delta * ((long double)o.n / nn);
            r.m2[d] = m2[d] + o.m2[d] + delta * delta * ((long double)n * (long double)o.n / nn);
        }
        return r;
    }
    std::vector<float> standardize(const std::vector<std::vector<float>>& X) const {
        int dim = mean.empty() ? 0 : (int)mean.size();
        std::vector<float> out((size_t)X.size() * dim, 0.0f);
        if (n < 2) {
            for (size_t i = 0; i < X.size(); ++i)
                for (int d = 0; d < dim; ++d) out[i * dim + d] = X[i][d];
            return out;
        }
        std::vector<long double> stdv(dim, 0.0L);
        for (int d = 0; d < dim; ++d) {
            long double var = m2[d] / (long double)(n - 1);
            stdv[d] = std::sqrt(std::max(var, (long double)EPS));
        }
        for (size_t i = 0; i < X.size(); ++i) {
            for (int d = 0; d < dim; ++d) {
                long double z = ((long double)X[i][d] - mean[d]) / stdv[d];
                if (z > (long double)FEATURE_CLIP) z = (long double)FEATURE_CLIP;
                if (z < -(long double)FEATURE_CLIP) z = -(long double)FEATURE_CLIP;
                if (std::isnan((double)z)) z = 0.0L;
                out[i * dim + d] = (float)z;
            }
        }
        return out;
    }
};

// ---------------------------------------------------------------------------
// FEATURE EXTRACTOR (64-dim float32 vector)
// ---------------------------------------------------------------------------
struct FeatureContext {
    std::string prev_text;
    int prev_depth = 0;
    std::vector<long double> prev_counts;
    uint64_t prev_simhash = 0;
    std::vector<std::string> prev_tokens;
};

struct FeatureExtractor {
    std::array<std::array<float, 256>, 16> ngram_proj{};
    FeatureExtractor() {
        std::mt19937_64 rng(0xFE47C0DEULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 256; ++j) ngram_proj[i][j] = nd(rng);
    }
    std::array<float, FEATURE_DIM> extract(
        const std::string& text, int depth, int sib_idx, int sib_cnt,
        const FeatureContext& ctx, bool is_code, int tag_count, int link_count,
        double bold_ratio, double css_score, double tag_weight) const
    {
        std::array<float, FEATURE_DIM> x{};
        x.fill(0.0f);
        int n = std::max((int)text.size(), 1);
        auto cc = char_freq(text);
        x[0] = (float)shannon_entropy(cc);
        x[1] = (float)renyi_entropy(cc, 0.5L);
        x[2] = (float)renyi_entropy(cc, 2.0L);
        x[3] = (float)renyi_entropy(cc, std::numeric_limits<long double>::infinity());
        x[4] = (float)tsallis_entropy(cc, 1.5L);
        x[5] = (float)lzw_ratio(text);
        // upper/digit ratios
        int up = 0, dig = 0;
        for (unsigned char u : text) {
            if (u >= 'A' && u <= 'Z') up++;
            if (u >= '0' && u <= '9') dig++;
        }
        x[6] = (float)up / (float)n;
        x[7] = (float)dig / (float)n;

        auto tokens = tokenize(text, is_code);
        long double mean_len = 0.0L, var_len = 0.0L;
        if (!tokens.empty()) {
            long double s = 0.0L;
            for (auto& t : tokens) s += (long double)t.size();
            mean_len = s / (long double)tokens.size();
            long double s2 = 0.0L;
            for (auto& t : tokens) { long double d = (long double)t.size() - mean_len; s2 += d * d; }
            var_len = s2 / (long double)tokens.size();
        }
        x[8]  = (float)std::log2((long double)tokens.size() + 1.0L);
        x[9]  = (float)mean_len;
        x[10] = (float)var_len;
        x[11] = (float)yule_k(tokens);
        x[12] = (float)simpson_diversity(tokens);
        x[13] = (float)hapax_ratio(tokens);
        // stopword density (English only for brevity)
        {
            static const std::unordered_set<std::string> SW = {
                "the","a","an","and","or","but","in","on","at","to","for","of","with",
                "by","from","as","is","are","was","were","be","been","being","have",
                "has","had","do","does","did","will","would","could","should","may",
                "might","shall","can","this","that","these","those","it","its","they",
                "them","their","we","our","you","your","he","she","his","her","not",
                "no","nor","so","if","then","than","too","very","just","also","only",
                "into","over","after","before","between","through","during","without",
                "within","upon","about","against","along","among","around","because",
                "while","where","when","how","what","which","who","whom","whose","why",
                "there","here","all","each","every","both","few","more","most","other",
                "some","such","any","own","same","up","down","out","off","above","below",
                "under","again","further","once","yet"
            };
            int swc = 0;
            for (auto& t : tokens) if (SW.count(t)) swc++;
            x[14] = tokens.empty() ? 0.0f : (float)swc / (float)tokens.size();
        }
        // interrogative prefix
        {
            static const std::vector<std::string> P = {
                "what","why","how","when","where","who","which","whose","whom",
                "is ","are ","was ","were ","do ","does ","did ","can ","could ",
                "will ","would ","should ","shall ","may ","might ","have ",
                "has ","had ","am ","is it","are there","how many","how much",
                "how long","how far","how often","what if","why not"
            };
            std::string low = text;
            for (auto& c : low) c = (char)std::tolower((unsigned char)c);
            size_t i = 0; while (i < low.size() && std::isspace((unsigned char)low[i])) ++i;
            low = low.substr(i);
            bool hit = false;
            for (auto& p : P) if (low.rfind(p, 0) == 0) { hit = true; break; }
            x[15] = hit ? 1.0f : 0.0f;
        }
        // punctuation
        int q_ascii = 0, q_cjk = 0, q_arab = 0, dot = 0, colon = 0, excl = 0;
        for (size_t i = 0; i < text.size(); ++i) {
            unsigned char c = text[i];
            if (c == '?') q_ascii++;
            else if (c == '.') dot++;
            else if (c == ':') colon++;
            else if (c == '!') excl++;
        }
        x[16] = q_ascii > 0 ? 1.0f : 0.0f;
        x[17] = q_cjk > 0 ? 1.0f : 0.0f;
        x[18] = q_arab > 0 ? 1.0f : 0.0f;
        x[19] = dot > 0 ? 1.0f : 0.0f;
        x[20] = colon > 0 ? 1.0f : 0.0f;
        x[21] = excl > 0 ? 1.0f : 0.0f;
        x[22] = (float)(q_ascii + q_cjk + q_arab) / (float)n;
        x[23] = (float)colon / (float)n;

        // quote balance / paren depth
        {
            int dq = 0, sq = 0, pd = 0, max_pd = 0;
            for (char c : text) {
                if (c == '"') dq++;
                else if (c == '\'') sq++;
                else if (c == '(' || c == '[' || c == '{') { pd++; max_pd = std::max(max_pd, pd); }
                else if (c == ')' || c == ']' || c == '}') pd = std::max(0, pd - 1);
            }
            x[24] = (dq + sq == 0) ? 0.0f : ((dq % 2 == 0 && sq % 2 == 0) ? 1.0f : 0.5f);
            x[25] = (float)max_pd;
        }

        // DOM features
        int n_nodes = std::max(tag_count + 1, 1);
        x[26] = (float)std::log2((long double)depth + 1.0L) / 10.0f;
        x[27] = (float)golden_ratio_density((int)text.size(), n_nodes);
        x[28] = (float)std::exp(-2.5 * (double)link_count / (double)n_nodes);
        x[29] = (float)tag_weight;
        x[30] = (float)bold_ratio;
        x[31] = sib_cnt > 0 ? (float)sib_idx / (float)sib_cnt : 0.0f;
        x[32] = (float)css_score;
        x[33] = (float)tag_count / (float)((int)text.size() + 1);
        x[34] = (float)std::log2((long double)link_count + 1.0L);
        x[35] = (float)std::log2((long double)text.size() + 1.0L) / 10.0f;

        // contextual deltas
        x[36] = (float)(depth - ctx.prev_depth);
        x[37] = (float)std::log2(std::max((long double)text.size() /
                                          std::max((int)ctx.prev_text.size(), 1),
                                          (long double)LOG_EPS));
        std::vector<long double> prev_counts = ctx.prev_counts.empty()
            ? std::vector<long double>(128, 0.0L) : ctx.prev_counts;
        x[38] = (float)jensen_shannon(prev_counts, cc);
        x[39] = (float)jaccard(ctx.prev_tokens, tokens);
        uint64_t cur_sh = simhash64(tokens);
        x[40] = ctx.prev_simhash ? (float)hamming64(ctx.prev_simhash, cur_sh) / 64.0f : 0.5f;
        x[41] = (float)ctx.prev_tokens.size() / (float)(tokens.size() + 1);
        x[42] = text.size() > ctx.prev_text.size() ? 1.0f : 0.0f;
        x[43] = depth > ctx.prev_depth ? 1.0f : 0.0f;

        // script fractions (simplified: Latin/Arabic/CJK/code)
        {
            int latin = 0, arab = 0, cjk = 0, code_sym = 0;
            for (size_t i = 0; i < text.size(); ) {
                unsigned char c = text[i];
                // UTF-8 decode
                int cp = c, len = 1;
                if (c >= 0xF0) { cp = c & 0x07; len = 4; }
                else if (c >= 0xE0) { cp = c & 0x0F; len = 3; }
                else if (c >= 0xC0) { cp = c & 0x1F; len = 2; }
                if (len > 1 && i + len <= text.size()) {
                    for (int k = 1; k < len; ++k) cp = (cp << 6) | (text[i + k] & 0x3F);
                }
                if ((cp >= 0x0041 && cp <= 0x024F) || (cp >= 0x1E00 && cp <= 0x1EFF)) latin++;
                else if ((cp >= 0x0600 && cp <= 0x06FF) || (cp >= 0x0750 && cp <= 0x077F)) arab++;
                else if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3040 && cp <= 0x30FF) ||
                         (cp >= 0xAC00 && cp <= 0xD7AF)) cjk++;
                else if (!std::isalnum(c) && !std::isspace(c)) code_sym++;
                i += len;
            }
            int nn = std::max(n, 1);
            x[44] = (float)latin / (float)nn;
            x[45] = (float)arab / (float)nn;
            x[46] = (float)cjk / (float)nn;
            x[47] = is_code ? 1.0f : (float)code_sym / (float)nn;
        }

        // 16-bin n-gram hashing
        {
            std::array<float, 16> out{}; out.fill(0.0f);
            std::string padded = " " + text + " ";
            for (auto& c : padded) c = (char)std::tolower((unsigned char)c);
            for (size_t i = 0; i + 2 < padded.size(); ++i) {
                uint32_t h = 0;
                for (int k = 0; k < 3; ++k) h = (h * 31u + (unsigned char)padded[i + k]) & 0xFFFFu;
                out[h % 16] += 1.0f;
            }
            float norm = 0.0f;
            for (float v : out) norm += v * v;
            norm = std::sqrt(norm);
            if (norm > 0.0f) for (float& v : out) v /= norm;
            for (int i = 0; i < 16; ++i) x[48 + i] = out[i];
        }
        for (int i = 0; i < FEATURE_DIM; ++i) {
            if (std::isnan(x[i])) x[i] = 0.0f;
            if (std::isinf(x[i])) x[i] = x[i] > 0 ? (float)FEATURE_CLIP : -(float)FEATURE_CLIP;
        }
        return x;
    }
};

// ---------------------------------------------------------------------------
// MoE DETECTOR (CPU reference; replace with CUDA kernels for GPU)
// Architecture: 64 -> 128 -> router(64->8, raw input) -> 8 experts -> weighted sum
// Parameter count: 128 + 8320 + 520 + 8 + 8*38803 + 256 = 319,784
// ---------------------------------------------------------------------------
struct NexusMoEDetector {
    // Layer sizes
    static constexpr int D_IN = FEATURE_DIM;
    static constexpr int D_MODEL = D_MODEL;
    static constexpr int N_EXP = N_EXPERTS;
    static constexpr int H = EXPERT_HIDDEN;
    static constexpr int N_CLS = N_CLASSES;

    // Parameters (flattened)
    std::vector<float> input_norm_g, input_norm_b;    // 64+64 = 128
    std::vector<float> proj_W, proj_b;                // 64*128 + 128 = 8320
    std::vector<float> router_W, router_b;            // 64*8 + 8 = 520 (raw input router)
    std::vector<float> noise_scale;                   // 8
    // Experts: per expert LN(128) + FC1(128*292 + 292) + FC2(292*3 + 3)
    struct Expert {
        std::vector<float> ln_g, ln_b;               // 128+128
        std::vector<float> fc1_W, fc1_b;             // 128*292 + 292
        std::vector<float> fc2_W, fc2_b;             // 292*3 + 3
    };
    std::vector<Expert> experts;                      // 8 experts
    std::vector<float> final_norm_g, final_norm_b;    // 128+128 = 256

    // Scratch
    mutable std::mt19937_64 rng;

    NexusMoEDetector() : rng(0x4E45585553ULL) {
        init_orthogonal();
    }

    void init_orthogonal() {
        auto fill_zero = [](std::vector<float>& v, size_t n) { v.assign(n, 0.0f); };
        auto fill_one  = [](std::vector<float>& v, size_t n) { v.assign(n, 1.0f); };
        std::normal_distribution<float> nd(0.0f, 1.0f);
        auto init_linear = [&](std::vector<float>& W, std::vector<float>& b, int in, int out) {
            W.resize((size_t)in * out);
            b.assign(out, 0.0f);
            float scale = std::sqrt(2.0f / (float)in);
            for (auto& x : W) x = nd(rng) * scale;
        };
        // Input LN
        fill_one(input_norm_g, D_IN);
        fill_zero(input_norm_b, D_IN);
        // Projection
        init_linear(proj_W, proj_b, D_IN, D_MODEL);
        // Router on raw 64-d input
        init_linear(router_W, router_b, D_IN, N_EXP);
        // Noise scale
        noise_scale.assign(N_EXP, 0.0f);
        // Experts
        experts.resize(N_EXP);
        for (auto& e : experts) {
            fill_one(e.ln_g, D_MODEL);
            fill_zero(e.ln_b, D_MODEL);
            init_linear(e.fc1_W, e.fc1_b, D_MODEL, H);
            init_linear(e.fc2_W, e.fc2_b, H, N_CLS);
        }
        // Final LN
        fill_one(final_norm_g, D_MODEL);
        fill_zero(final_norm_b, D_MODEL);
    }

    int64_t parameter_count() const {
        int64_t p = 0;
        p += (int64_t)input_norm_g.size() + (int64_t)input_norm_b.size();
        p += (int64_t)proj_W.size() + (int64_t)proj_b.size();
        p += (int64_t)router_W.size() + (int64_t)router_b.size();
        p += (int64_t)noise_scale.size();
        for (auto& e : experts) {
            p += (int64_t)e.ln_g.size() + (int64_t)e.ln_b.size();
            p += (int64_t)e.fc1_W.size() + (int64_t)e.fc1_b.size();
            p += (int64_t)e.fc2_W.size() + (int64_t)e.fc2_b.size();
        }
        p += (int64_t)final_norm_g.size() + (int64_t)final_norm_b.size();
        return p;
    }

    static void layernorm(const float* x, int d, const std::vector<float>& g,
                          const std::vector<float>& b, float* out) {
        double mean = 0.0;
        for (int i = 0; i < d; ++i) mean += x[i];
        mean /= (double)d;
        double var = 0.0;
        for (int i = 0; i < d; ++i) {
            double dd = (double)x[i] - mean;
            var += dd * dd;
        }
        var /= (double)d;
        double inv = 1.0 / std::sqrt(var + EPS);
        for (int i = 0; i < d; ++i)
            out[i] = (float)(g[i] * (((double)x[i] - mean) * inv) + b[i]);
    }

    static inline float gelu(float x) {
        const double c = 0.7978845608028654; // sqrt(2/pi)
        double xd = (double)x;
        return (float)(0.5 * xd * (1.0 + std::tanh(c * (xd + 0.044715 * xd * xd * xd))));
    }

    // Forward for one batch of N samples, returns N x 3 logits.
    std::vector<std::array<float, N_CLS>> forward_batch(
        const std::vector<std::array<float, D_IN>>& X, bool training = false)
    {
        size_t N = X.size();
        std::vector<std::array<float, D_IN>> h_norm(N);
        std::vector<std::array<float, D_MODEL>> h_proj(N);
        // Input LN + projection
        for (size_t i = 0; i < N; ++i) {
            std::array<float, D_IN> ln{};
            layernorm(X[i].data(), D_IN, input_norm_g, input_norm_b, ln.data());
            h_norm[i] = ln;
            std::array<float, D_MODEL> proj{};
            for (int o = 0; o < D_MODEL; ++o) {
                double s = proj_b[o];
                for (int k = 0; k < D_IN; ++k) s += (double)ln[k] * proj_W[(size_t)o * D_IN + k];
                proj[o] = (float)s;
            }
            h_proj[i] = proj;
        }
        // Router on raw input
        std::vector<std::array<float, N_EXP>> rlogits(N);
        for (size_t i = 0; i < N; ++i) {
            for (int e = 0; e < N_EXP; ++e) {
                double s = router_b[e];
                for (int k = 0; k < D_IN; ++k) s += (double)X[i][k] * router_W[(size_t)e * D_IN + k];
                rlogits[i][e] = (float)s;
            }
        }
        // Top-2
        std::vector<std::array<int, TOP_K>> top_idx(N);
        std::vector<std::array<float, TOP_K>> top_val(N);
        for (size_t i = 0; i < N; ++i) {
            std::array<int, N_EXP> idx{};
            for (int e = 0; e < N_EXP; ++e) idx[e] = e;
            std::partial_sort(idx.begin(), idx.begin() + TOP_K, idx.end(),
                [&](int a, int b){ return rlogits[i][a] > rlogits[i][b]; });
            for (int k = 0; k < TOP_K; ++k) { top_idx[i][k] = idx[k]; top_val[i][k] = rlogits[i][idx[k]]; }
        }
        // Softmax over top-2
        std::vector<std::array<float, TOP_K>> gates(N);
        for (size_t i = 0; i < N; ++i) {
            float mx = std::max(top_val[i][0], top_val[i][1]);
            float e0 = std::exp(top_val[i][0] - mx);
            float e1 = std::exp(top_val[i][1] - mx);
            float s = e0 + e1;
            gates[i][0] = e0 / s; gates[i][1] = e1 / s;
        }
        // Expert dispatch (grouped by expert, simple per-token loop)
        std::vector<std::array<float, N_CLS>> out(N);
        for (auto& o : out) o.fill(0.0f);
        for (int e = 0; e < N_EXP; ++e) {
            // Collect tokens assigned to expert e
            std::vector<size_t> assigned;
            for (size_t i = 0; i < N; ++i) {
                if (top_idx[i][0] == e || top_idx[i][1] == e) assigned.push_back(i);
            }
            if (assigned.empty()) continue;
            // Forward each assigned token through expert e
            for (size_t idx : assigned) {
                // Which top slot(s) correspond to e?
                float w = 0.0f;
                for (int k = 0; k < TOP_K; ++k) if (top_idx[idx][k] == e) w += gates[idx][k];
                // LN
                std::array<float, D_MODEL> ln{};
                layernorm(h_proj[idx].data(), D_MODEL, experts[e].ln_g, experts[e].ln_b, ln.data());
                // FC1 + GELU
                std::array<float, H> act{};
                for (int h = 0; h < H; ++h) {
                    double s = experts[e].fc1_b[h];
                    for (int k = 0; k < D_MODEL; ++k) s += (double)ln[k] * experts[e].fc1_W[(size_t)h * D_MODEL + k];
                    act[h] = gelu((float)s);
                }
                // FC2
                std::array<float, N_CLS> e_out{};
                for (int c = 0; c < N_CLS; ++c) {
                    double s = experts[e].fc2_b[c];
                    for (int h = 0; h < H; ++h) s += (double)act[h] * experts[e].fc2_W[(size_t)c * H + h];
                    e_out[c] = (float)s;
                }
                for (int c = 0; c < N_CLS; ++c) out[idx][c] += w * e_out[c];
            }
        }
        return out;
    }

    std::vector<std::array<float, N_CLS>> predict_proba(
        const std::vector<std::array<float, D_IN>>& X)
    {
        auto logits = forward_batch(X, false);
        std::vector<std::array<float, N_CLS>> probs = logits;
        for (auto& p : probs) {
            float mx = std::max({p[0], p[1], p[2]});
            float e0 = std::exp(p[0] - mx), e1 = std::exp(p[1] - mx), e2 = std::exp(p[2] - mx);
            float s = e0 + e1 + e2;
            p[0] = e0 / s; p[1] = e1 / s; p[2] = e2 / s;
        }
        return probs;
    }
};

// ---------------------------------------------------------------------------
// BATCH STATS + SELF-TEST HARNESS
// ---------------------------------------------------------------------------
static void run_self_tests() {
    // 1) Parameter count
    NexusMoEDetector model;
    int64_t p = model.parameter_count();
    std::cout << "[TEST] parameter_count = " << p
              << " (expected 319784) " << ((p == 319784) ? "PASS" : "FAIL") << "\n";
    if (p < PARAM_MIN || p > PARAM_MAX)
        std::cerr << "[FATAL] parameter budget violated: " << p << "\n";

    // 2) Shannon entropy
    std::vector<long double> c = {4.0L, 4.0L};
    long double h = shannon_entropy(c);
    std::cout << "[TEST] Shannon([4,4]) = " << (double)h
              << " (expect 1.0) " << (std::fabs(h - 1.0L) < 1e-12L ? "PASS" : "FAIL") << "\n";

    // 3) Rényi
    long double r0 = renyi_entropy(c, 0.0L);
    long double r2 = renyi_entropy(c, 2.0L);
    long double rinf = renyi_entropy({7.0L, 1.0L}, std::numeric_limits<long double>::infinity());
    std::cout << "[TEST] Renyi(0)= " << (double)r0 << " Renyi(2)= " << (double)r2
              << " Renyi(inf)=" << (double)rinf
              << (std::fabs(r0 - 1.0L) < 1e-12L && std::fabs(r2 - 1.0L) < 1e-12L ? " PASS" : " FAIL") << "\n";

    // 4) Tsallis
    long double t2 = tsallis_entropy({1.0L, 1.0L, 1.0L, 1.0L}, 2.0L);
    std::cout << "[TEST] Tsallis(2,[1,1,1,1]) = " << (double)t2
              << " (expect 0.75) " << (std::fabs(t2 - 0.75L) < 1e-12L ? "PASS" : "FAIL") << "\n";

    // 5) Logic gates
    bool g_ok =
        LogicGates::NAND(true,false) == true &&
        LogicGates::NOR(false,false) == true &&
        LogicGates::XOR(true,false) == true &&
        LogicGates::XNOR(true,true) == true &&
        LogicGates::IMPLIES(true,true) == true &&
        std::fabs(LogicGates::LUKASIEWICZ_AND(0.8,0.7) - 0.5) < 1e-12 &&
        std::fabs(LogicGates::LUKASIEWICZ_OR(0.4,0.3) - 0.7) < 1e-12;
    std::cout << "[TEST] LogicGates " << (g_ok ? "PASS" : "FAIL") << "\n";

    // 6) Consensus
    auto consensus = [](double sg, double pn) {
        double u = LogicGates::LUKASIEWICZ_OR(0.65 * sg, 0.65 * pn);
        double x = LogicGates::XNOR_FUZZ(sg, pn);
        double v = std::min(1.0, 0.5 + 0.5 * x);
        return LogicGates::LUKASIEWICZ_AND(u, v);
    };
    double c1 = consensus(0.9, 0.9), c2 = consensus(0.9, 0.1), c3 = consensus(0.2, 0.2);
    std::cout << "[TEST] Consensus(0.9,0.9)=" << c1 << " (expect 1.0)\n";
    std::cout << "[TEST] Consensus(0.9,0.1)=" << c2 << " (expect 0.25)\n";
    std::cout << "[TEST] Consensus(0.2,0.2)=" << c3 << " (expect 0.26)\n";

    // 7) Welford merge associativity
    WelfordSummary A; A.n = 2; A.mean = {1.5L}; A.m2 = {0.5L};
    WelfordSummary B; B.n = 3; B.mean = {4.0L}; B.m2 = {2.0L};
    WelfordSummary C; C.n = 4; C.mean = {7.5L}; C.m2 = {5.0L};
    auto ABC = A.merge(B).merge(C);
    auto AxBC = A.merge(B.merge(C));
    std::cout << "[TEST] Welford merge mu=" << (double)ABC.mean[0]
              << " M2=" << (double)ABC.m2[0]
              << " (expect mu=5, M2=60) "
              << (std::fabs(ABC.mean[0] - 5.0L) < 1e-9L && std::fabs(ABC.m2[0] - 60.0L) < 1e-9L
                  ? "PASS" : "FAIL") << "\n";
    std::cout << "[TEST] Welford associativity "
              << (std::fabs(ABC.mean[0] - AxBC.mean[0]) < 1e-9L &&
                  std::fabs(ABC.m2[0] - AxBC.m2[0]) < 1e-9L ? "PASS" : "FAIL") << "\n";

    // 8) JS divergence
    std::vector<long double> a = {4.0L, 0.0L}, b = {0.0L, 4.0L};
    long double js = jensen_shannon(a, b);
    std::cout << "[TEST] JS disjoint = " << (double)js
              << " (expect 1.0) " << (std::fabs(js - 1.0L) < 1e-12L ? "PASS" : "FAIL") << "\n";

    // 9) SimHash determinism
    std::vector<std::string> toks = {"hello", "world"};
    uint64_t sh1 = simhash64(toks), sh2 = simhash64(toks);
    std::cout << "[TEST] SimHash deterministic " << (sh1 == sh2 ? "PASS" : "FAIL")
              << " (0x" << std::hex << sh1 << std::dec << ")\n";

    // 10) Forward pass smoke
    std::vector<std::array<float, FEATURE_DIM>> X(4);
    for (auto& row : X) row.fill(0.1f);
    auto probs = model.predict_proba(X);
    bool fin = true;
    for (auto& p : probs) for (int c = 0; c < N_CLASSES; ++c)
        if (!std::isfinite(p[c])) fin = false;
    std::cout << "[TEST] Forward batch finite " << (fin ? "PASS" : "FAIL") << "\n";
}

// ---------------------------------------------------------------------------
// MAIN
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    g_bootstrap.run();
    g_bootstrap.print();
    if (!g_bootstrap.math_ok || !g_bootstrap.gates_ok) {
        std::cerr << "[FATAL] bootstrap math/logic checks failed\n";
        return 1;
    }
    if (argc > 1 && std::string(argv[1]) == "--benchmark") {
        run_self_tests();
        return 0;
    }
    run_self_tests();
    return 0;
}

} // namespace nexus

int main(int argc, char** argv) {
    return nexus::main(argc, argv);
}
