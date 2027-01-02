#include "anf/quant_engine.hpp"
#include "anf/quant_cache.hpp"
#include "anf/diagnostics.hpp"
#include "anf/npy_npz.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>

namespace anf {

namespace {

std::string to_lower(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

std::string trim_str(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

bool wildcard_match(const std::string& pat, const std::string& str) {
    size_t p = 0, s = 0, star = std::string::npos, match = 0;
    while (s < str.size()) {
        if (p < pat.size() && (pat[p] == '?' || pat[p] == str[s])) {
            ++p;
            ++s;
        } else if (p < pat.size() && pat[p] == '*') {
            star = p++;
            match = s;
        } else if (star != std::string::npos) {
            p = star + 1;
            s = ++match;
        } else {
            return false;
        }
    }
    while (p < pat.size() && pat[p] == '*') ++p;
    return p == pat.size();
}

void emit_q_progress(const EventCallback& cb,
                     const std::string& stage,
                     int pct,
                     const std::string& msg_key,
                     const std::string& detail = "") {
    if (!cb) return;
    JsonValue p = JsonValue::object();
    p.set("stage", stage);
    p.set("percent", pct);
    p.set("i18n_key", msg_key);
    if (!detail.empty()) {
        p.set("message", detail);
    }
    cb("progress", p);
}

thread_local bool g_in_ooc_worker = false;

struct ScopedOOCWorker {
    bool prev;
    ScopedOOCWorker() : prev(g_in_ooc_worker) { g_in_ooc_worker = true; }
    ~ScopedOOCWorker() { g_in_ooc_worker = prev; }
};

bool is_ooc_enabled(const QuantConfig& cfg) {
    if (!cfg.ooc_parallel) return false;
    const char* env_ooc = std::getenv("ANF_OOC");
    if (env_ooc && env_ooc[0] != '\0') {
        std::string v = to_lower(trim_str(env_ooc));
        if (v == "0" || v == "false" || v == "off" || v == "no") {
            return false;
        }
    }
    return true;
}

int parse_env_clamped_int(const char* name, int fallback, int lo, int hi) {
    const char* env = std::getenv(name);
    if (!env || env[0] == '\0') return fallback;
    char* end = nullptr;
    long parsed = std::strtol(env, &end, 10);
    if (end == env || *end != '\0') return fallback;
    if (parsed < lo) return lo;
    if (parsed > hi) return hi;
    return static_cast<int>(parsed);
}

uint64_t get_ooc_mem_budget_bytes(const QuantConfig& cfg) {
    if (cfg.ooc_mem_mb >= 64 && cfg.ooc_mem_mb <= 8192) {
        return static_cast<uint64_t>(cfg.ooc_mem_mb) * 1024ULL * 1024ULL;
    }
    int mb = parse_env_clamped_int("ANF_OOC_MEM_MB", 512, 64, 8192);
    return static_cast<uint64_t>(mb) * 1024ULL * 1024ULL;
}

// Persistent zero-dependency C++17 row-parallel pool.
// Every output row/pixel computes independently in the exact same accumulation order
// as single-threaded execution, guaranteeing 0.000E+000 bit-exact determinism.
class ConvThreadPool {
public:
    static ConvThreadPool& instance() {
        static ConvThreadPool pool;
        return pool;
    }

    int thread_count() const { return num_threads_; }

    void parallel_for_rows(int rows, uint64_t est_macs, const std::function<void(int, int)>& fn) {
        if (g_in_ooc_worker || num_threads_ <= 1 || rows < 4 || est_macs < 200000ULL) {
            fn(0, rows);
            return;
        }
        int chunks = std::min(num_threads_, rows);
        if (chunks <= 1) {
            fn(0, rows);
            return;
        }

        std::lock_guard<std::mutex> api_lk(api_mu_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            current_fn_ = &fn;
            total_rows_ = rows;
            chunks_ = chunks;
            remaining_ = chunks - 1;
            first_err_ = nullptr;
            ++epoch_;
        }
        cv_start_.notify_all();

        // Execute the last chunk on the caller thread.
        int r0 = (chunks - 1) * rows / chunks;
        int r1 = rows;
        try {
            fn(r0, r1);
        } catch (...) {
            std::lock_guard<std::mutex> elk(err_mu_);
            if (!first_err_) first_err_ = std::current_exception();
        }

        std::exception_ptr err;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() { return remaining_ == 0; });
            current_fn_ = nullptr;
            std::lock_guard<std::mutex> elk(err_mu_);
            err = first_err_;
        }
        if (err) std::rethrow_exception(err);
    }

    ~ConvThreadPool() {
        shutdown_workers();
    }

private:
    void shutdown_workers() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_start_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    ConvThreadPool() {
        auto auto_thread_cap = []() -> int {
            unsigned hw = std::thread::hardware_concurrency();
            return (hw > 2u) ? static_cast<int>(std::min<unsigned>(16u, hw - 2u)) : 1;
        };
        int n = 1;
        const char* env_t = std::getenv("ANF_THREADS");
        if (env_t && env_t[0] != '\0') {
            char* end = nullptr;
            long parsed = std::strtol(env_t, &end, 10);
            if (end != env_t && *end == '\0') {
                if (parsed == 0) {
                    n = auto_thread_cap();
                } else {
                    n = static_cast<int>(std::max<long>(1L, std::min<long>(32L, parsed)));
                }
            } else {
                n = 1;
            }
        } else {
            n = auto_thread_cap();
        }
        num_threads_ = n;
        try {
            for (int wi = 0; wi < num_threads_ - 1; ++wi) {
                workers_.emplace_back([this, wi]() { worker_loop(wi); });
            }
        } catch (...) {
            shutdown_workers();
            num_threads_ = 1;
            throw;
        }
    }

    void worker_loop(int worker_idx) {
        uint64_t seen = 0;
        for (;;) {
            const std::function<void(int, int)>* fn = nullptr;
            int rows = 0;
            int chunks = 1;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&]() { return stop_ || epoch_ != seen; });
                if (stop_) return;
                seen = epoch_;
                if (worker_idx >= chunks_ - 1 || !current_fn_) continue;
                fn = current_fn_;
                rows = total_rows_;
                chunks = chunks_;
            }
            int r0 = worker_idx * rows / chunks;
            int r1 = (worker_idx + 1) * rows / chunks;
            try {
                if (r1 > r0) (*fn)(r0, r1);
            } catch (...) {
                std::lock_guard<std::mutex> elk(err_mu_);
                if (!first_err_) first_err_ = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--remaining_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    int num_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex api_mu_;
    std::mutex mu_;
    std::mutex err_mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    bool stop_ = false;
    uint64_t epoch_ = 0;
    const std::function<void(int, int)>* current_fn_ = nullptr;
    int total_rows_ = 0;
    int chunks_ = 1;
    int remaining_ = 0;
    std::exception_ptr first_err_;
};

// Dynamic work-stealing OOC job runner. Runs inner ConvThreadPool single-threaded inside
// each worker to eliminate nested oversubscription and api_mu_ contention.
void run_ooc_jobs(size_t total_jobs,
                  int max_workers,
                  const std::function<void(size_t worker_id, size_t job_idx)>& fn) {
    if (total_jobs == 0) return;
    int workers = std::min<int>({
        std::max(1, max_workers),
        std::max(1, ConvThreadPool::instance().thread_count()),
        static_cast<int>(total_jobs)
    });
    if (workers <= 1) {
        for (size_t j = 0; j < total_jobs; ++j) {
            fn(0, j);
        }
        return;
    }

    std::atomic<size_t> next_job{0};
    std::mutex err_mu;
    std::exception_ptr first_err = nullptr;
    std::atomic<bool> failed{false};

    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(workers));
    struct ThreadJoinGuard {
        std::vector<std::thread>& ts;
        std::atomic<bool>& failed_flag;
        ~ThreadJoinGuard() {
            for (auto& t : ts) {
                if (t.joinable()) t.join();
            }
        }
    } join_guard{threads, failed};

    try {
        for (int wi = 0; wi < workers; ++wi) {
            threads.emplace_back([&, wi]() {
                ScopedOOCWorker guard;
                try {
                    for (;;) {
                        if (failed.load(std::memory_order_relaxed)) break;
                        size_t j = next_job.fetch_add(1, std::memory_order_relaxed);
                        if (j >= total_jobs) break;
                        fn(static_cast<size_t>(wi), j);
                    }
                } catch (...) {
                    failed.store(true, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!first_err) first_err = std::current_exception();
                }
            });
        }
    } catch (...) {
        failed.store(true, std::memory_order_relaxed);
        throw;
    }
    for (auto& t : threads) {
        if (t.joinable()) t.join();
    }
    if (first_err) std::rethrow_exception(first_err);
}

uint64_t estimate_sample_peak_bytes(const QuantGraph& qg, int in_c, int in_h, int in_w) {
    std::map<std::string, int> t_lu;
    for (size_t oi = 0; oi < qg.ops.size(); ++oi) {
        for (const auto& inp : qg.ops[oi].inputs) t_lu[inp] = static_cast<int>(oi);
    }
    for (const auto& o : qg.output_names) t_lu[o] = static_cast<int>(qg.ops.size());

    std::map<std::string, uint64_t> live_bytes;
    uint64_t cur = static_cast<uint64_t>(in_c) * static_cast<uint64_t>(in_h) * static_cast<uint64_t>(in_w) * sizeof(float);
    live_bytes[qg.input_name] = cur;
    uint64_t peak = cur;

    for (size_t oi = 0; oi < qg.ops.size(); ++oi) {
        const auto& op = qg.ops[oi];
        if (op.kind == "Split") {
            for (const auto& so : op.split_outs) {
                uint64_t b = static_cast<uint64_t>(op.out_h) * static_cast<uint64_t>(op.out_w) * static_cast<uint64_t>(so.count) * sizeof(float);
                if (!live_bytes.count(so.name)) {
                    live_bytes[so.name] = b;
                    cur += b;
                }
            }
        } else {
            uint64_t b = static_cast<uint64_t>(op.out_h) * static_cast<uint64_t>(op.out_w) * static_cast<uint64_t>(op.out_c) * sizeof(float);
            if (!live_bytes.count(op.out_name)) {
                live_bytes[op.out_name] = b;
                cur += b;
            }
        }
        if (cur > peak) peak = cur;
        for (const auto& inp : op.inputs) {
            auto it_lu = t_lu.find(inp);
            if (it_lu != t_lu.end() && it_lu->second <= static_cast<int>(oi)) {
                auto it_b = live_bytes.find(inp);
                if (it_b != live_bytes.end()) {
                    cur -= it_b->second;
                    live_bytes.erase(it_b);
                }
            }
        }
    }
    return std::max<uint64_t>(peak, 1ULL);
}

uint64_t estimate_fp32_all_bytes(const QuantGraph& qg, int in_c, int in_h, int in_w) {
    std::set<std::string> seen;
    uint64_t total = static_cast<uint64_t>(in_c) * static_cast<uint64_t>(in_h) * static_cast<uint64_t>(in_w) * sizeof(float);
    seen.insert(qg.input_name);
    for (const auto& op : qg.ops) {
        if (op.kind == "Split") {
            for (const auto& so : op.split_outs) {
                if (seen.insert(so.name).second) {
                    total += static_cast<uint64_t>(op.out_h) * static_cast<uint64_t>(op.out_w) * static_cast<uint64_t>(so.count) * sizeof(float);
                }
            }
        } else {
            if (seen.insert(op.out_name).second) {
                total += static_cast<uint64_t>(op.out_h) * static_cast<uint64_t>(op.out_w) * static_cast<uint64_t>(op.out_c) * sizeof(float);
            }
        }
    }
    return std::max<uint64_t>(total, 1ULL);
}

inline int8_t clamp_i8_val(int64_t v, bool relu = false) {
    int64_t lo = relu ? 0 : -128;
    if (v < lo) return static_cast<int8_t>(lo);
    if (v > 127) return 127;
    return static_cast<int8_t>(v);
}

double eval_act_fp(const std::string& kind, double x, double alpha) {
    if (kind == "Relu") return x > 0.0 ? x : 0.0;
    if (kind == "Sigmoid") {
        double xc = std::max(-700.0, std::min(700.0, x));
        return 1.0 / (1.0 + std::exp(-xc));
    }
    if (kind == "SiLU") {
        double xc = std::max(-700.0, std::min(700.0, x));
        return x / (1.0 + std::exp(-xc));
    }
    if (kind == "LeakyRelu") return x < 0.0 ? (alpha * x) : x;
    if (kind == "HardSwish") {
        double t = std::max(0.0, std::min(6.0, x + 3.0));
        return x * t / 6.0;
    }
    if (kind == "Relu6") return std::max(0.0, std::min(6.0, x));
    return x;
}

TensorF32 nchw_to_nhwc_f32(const std::vector<float>& nchw, int c, int h, int w) {
    TensorF32 out;
    out.h = h;
    out.w = w;
    out.c = c;
    out.data.resize(static_cast<size_t>(h) * w * c);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float* dst = out.data.data() + (static_cast<size_t>(y) * w + x) * c;
            for (int ch = 0; ch < c; ++ch) {
                dst[ch] = nchw[(static_cast<size_t>(ch) * h + y) * w + x];
            }
        }
    }
    return out;
}

// Reorder OIHW [co, ci, kh, kw] -> OHWI [co, kh, kw, ci] for fast contiguous ic dot products.
std::vector<double> reorder_oihw_to_ohwi_f64(const std::vector<double>& w_oihw,
                                             int co, int ci, int kh, int kw) {
    std::vector<double> out(w_oihw.size());
    for (int oc = 0; oc < co; ++oc) {
        for (int ky = 0; ky < kh; ++ky) {
            for (int kx = 0; kx < kw; ++kx) {
                double* dst = out.data() + (((static_cast<size_t>(oc) * kh + ky) * kw + kx) * ci);
                for (int ic = 0; ic < ci; ++ic) {
                    dst[ic] = w_oihw[((static_cast<size_t>(oc) * ci + ic) * kh + ky) * kw + kx];
                }
            }
        }
    }
    return out;
}

std::vector<int8_t> reorder_oihw_to_ohwi_i8(const std::vector<int8_t>& w_oihw,
                                            int co, int ci, int kh, int kw) {
    std::vector<int8_t> out(w_oihw.size());
    for (int oc = 0; oc < co; ++oc) {
        for (int ky = 0; ky < kh; ++ky) {
            for (int kx = 0; kx < kw; ++kx) {
                int8_t* dst = out.data() + (((static_cast<size_t>(oc) * kh + ky) * kw + kx) * ci);
                for (int ic = 0; ic < ci; ++ic) {
                    dst[ic] = w_oihw[((static_cast<size_t>(oc) * ci + ic) * kh + ky) * kw + kx];
                }
            }
        }
    }
    return out;
}

TensorF32 apply_d2s_f32(const TensorF32& in, int block) {
    if (block <= 1) return in;
    int ch = in.c / (block * block);
    TensorF32 out;
    out.h = in.h * block;
    out.w = in.w * block;
    out.c = ch;
    out.data.resize(in.data.size());
    for (int y = 0; y < in.h; ++y) {
        for (int x = 0; x < in.w; ++x) {
            for (int dy = 0; dy < block; ++dy) {
                for (int dx = 0; dx < block; ++dx) {
                    for (int c = 0; c < ch; ++c) {
                        int sc = (dy * block + dx) * ch + c;
                        out.at(y * block + dy, x * block + dx, c) = in.at(y, x, sc);
                    }
                }
            }
        }
    }
    return out;
}

TensorI8 apply_d2s_i8(const TensorI8& in, int block) {
    if (block <= 1) return in;
    int ch = in.c / (block * block);
    TensorI8 out;
    out.h = in.h * block;
    out.w = in.w * block;
    out.c = ch;
    out.data.resize(in.data.size());
    for (int y = 0; y < in.h; ++y) {
        for (int x = 0; x < in.w; ++x) {
            for (int dy = 0; dy < block; ++dy) {
                for (int dx = 0; dx < block; ++dx) {
                    for (int c = 0; c < ch; ++c) {
                        int sc = (dy * block + dx) * ch + c;
                        out.at(y * block + dy, x * block + dx, c) = in.at(y, x, sc);
                    }
                }
            }
        }
    }
    return out;
}

// Compute FP32 convolution (returns pre-activation tensor and post-activation tensor).
// Bit-exact parallelized over output rows with 1x1 fast path and 4-way oc unrolling.
std::pair<TensorF32, TensorF32> eval_fp32_conv(const TensorF32& x,
                                               const QuantGraphOp& op,
                                               const std::vector<double>& w_ohwi) {
    const auto& fw = op.folded;
    int h_pad = x.h + fw.pads[0] + fw.pads[2];
    int w_pad = x.w + fw.pads[1] + fw.pads[3];
    int h_out = (h_pad - fw.kh) / fw.sh + 1;
    int w_out = (w_pad - fw.kw) / fw.sw + 1;
    int co = fw.co_eff;
    int ci = fw.ci;
    int kh = fw.kh;
    int kw = fw.kw;
    int sh = fw.sh;
    int sw = fw.sw;
    int pt = fw.pads[0];
    int pl = fw.pads[1];
    const size_t w_stride = static_cast<size_t>(kh) * kw * ci;

    TensorF32 pre;
    pre.h = h_out;
    pre.w = w_out;
    pre.c = co;
    pre.data.resize(static_cast<size_t>(h_out) * w_out * co);

    const uint64_t est_macs = static_cast<uint64_t>(h_out) * w_out * co * kh * kw * ci;
    ConvThreadPool::instance().parallel_for_rows(h_out, est_macs, [&](int oy0, int oy1) {
        if (kh == 1 && kw == 1) {
            for (int oy = oy0; oy < oy1; ++oy) {
                int iy = oy * sh - pt;
                bool y_ok = (iy >= 0 && iy < x.h);
                for (int ox = 0; ox < w_out; ++ox) {
                    float* dst = pre.data.data() + (static_cast<size_t>(oy) * w_out + ox) * co;
                    int ix = ox * sw - pl;
                    if (!y_ok || ix < 0 || ix >= x.w) {
                        for (int oc = 0; oc < co; ++oc) dst[oc] = static_cast<float>(fw.b[oc]);
                        continue;
                    }
                    const float* xp = x.data.data() + (static_cast<size_t>(iy) * x.w + ix) * ci;
                    int oc = 0;
                    for (; oc + 3 < co; oc += 4) {
                        double a0 = fw.b[oc], a1 = fw.b[oc + 1], a2 = fw.b[oc + 2], a3 = fw.b[oc + 3];
                        const double* w0 = w_ohwi.data() + static_cast<size_t>(oc) * ci;
                        const double* w1 = w0 + ci;
                        const double* w2 = w1 + ci;
                        const double* w3 = w2 + ci;
                        for (int ic = 0; ic < ci; ++ic) {
                            double xv = static_cast<double>(xp[ic]);
                            a0 += xv * w0[ic];
                            a1 += xv * w1[ic];
                            a2 += xv * w2[ic];
                            a3 += xv * w3[ic];
                        }
                        dst[oc] = static_cast<float>(a0);
                        dst[oc + 1] = static_cast<float>(a1);
                        dst[oc + 2] = static_cast<float>(a2);
                        dst[oc + 3] = static_cast<float>(a3);
                    }
                    for (; oc < co; ++oc) {
                        double acc = fw.b[oc];
                        const double* w0 = w_ohwi.data() + static_cast<size_t>(oc) * ci;
                        for (int ic = 0; ic < ci; ++ic) acc += static_cast<double>(xp[ic]) * w0[ic];
                        dst[oc] = static_cast<float>(acc);
                    }
                }
            }
            return;
        }
        for (int oy = oy0; oy < oy1; ++oy) {
            for (int ox = 0; ox < w_out; ++ox) {
                float* dst = pre.data.data() + (static_cast<size_t>(oy) * w_out + ox) * co;
                int oc = 0;
                for (; oc + 3 < co; oc += 4) {
                    double a0 = fw.b[oc], a1 = fw.b[oc + 1], a2 = fw.b[oc + 2], a3 = fw.b[oc + 3];
                    const double* w0_base = w_ohwi.data() + static_cast<size_t>(oc) * w_stride;
                    const double* w1_base = w0_base + w_stride;
                    const double* w2_base = w1_base + w_stride;
                    const double* w3_base = w2_base + w_stride;
                    for (int ky = 0; ky < kh; ++ky) {
                        int iy = oy * sh + ky - pt;
                        if (iy < 0 || iy >= x.h) continue;
                        for (int kx = 0; kx < kw; ++kx) {
                            int ix = ox * sw + kx - pl;
                            if (ix < 0 || ix >= x.w) continue;
                            size_t koff = (static_cast<size_t>(ky) * kw + kx) * ci;
                            const float* xp = x.data.data() + (static_cast<size_t>(iy) * x.w + ix) * ci;
                            const double* w0 = w0_base + koff;
                            const double* w1 = w1_base + koff;
                            const double* w2 = w2_base + koff;
                            const double* w3 = w3_base + koff;
                            for (int ic = 0; ic < ci; ++ic) {
                                double xv = static_cast<double>(xp[ic]);
                                a0 += xv * w0[ic];
                                a1 += xv * w1[ic];
                                a2 += xv * w2[ic];
                                a3 += xv * w3[ic];
                            }
                        }
                    }
                    dst[oc] = static_cast<float>(a0);
                    dst[oc + 1] = static_cast<float>(a1);
                    dst[oc + 2] = static_cast<float>(a2);
                    dst[oc + 3] = static_cast<float>(a3);
                }
                for (; oc < co; ++oc) {
                    double acc = fw.b[oc];
                    const double* w_oc = w_ohwi.data() + static_cast<size_t>(oc) * w_stride;
                    for (int ky = 0; ky < kh; ++ky) {
                        int iy = oy * sh + ky - pt;
                        if (iy < 0 || iy >= x.h) continue;
                        for (int kx = 0; kx < kw; ++kx) {
                            int ix = ox * sw + kx - pl;
                            if (ix < 0 || ix >= x.w) continue;
                            const float* xp = x.data.data() + (static_cast<size_t>(iy) * x.w + ix) * ci;
                            const double* wp = w_oc + (static_cast<size_t>(ky) * kw + kx) * ci;
                            for (int ic = 0; ic < ci; ++ic) {
                                acc += static_cast<double>(xp[ic]) * wp[ic];
                            }
                        }
                    }
                    dst[oc] = static_cast<float>(acc);
                }
            }
        }
    });

    TensorF32 post = pre;
    if (op.has_act) {
        size_t total = post.data.size();
        if (total >= 65536 && h_out >= 4) {
            size_t row_elems = static_cast<size_t>(w_out) * co;
            ConvThreadPool::instance().parallel_for_rows(h_out, total * 4, [&](int oy0, int oy1) {
                size_t b = static_cast<size_t>(oy0) * row_elems;
                size_t e = static_cast<size_t>(oy1) * row_elems;
                for (size_t i = b; i < e; ++i) {
                    post.data[i] = static_cast<float>(eval_act_fp(op.act_kind, static_cast<double>(post.data[i]), op.act_alpha));
                }
            });
        } else {
            for (float& v : post.data) {
                v = static_cast<float>(eval_act_fp(op.act_kind, static_cast<double>(v), op.act_alpha));
            }
        }
    }
    if (fw.block > 1) {
        post = apply_d2s_f32(post, fw.block);
    }
    return {std::move(pre), std::move(post)};
}

TensorF32 eval_fp32_maxpool(const TensorF32& x, int kh, int kw, int sh, int sw, int pt, int pl, int pb, int pr) {
    int ho = (x.h + pt + pb - kh) / sh + 1;
    int wo = (x.w + pl + pr - kw) / sw + 1;
    TensorF32 out;
    out.h = ho;
    out.w = wo;
    out.c = x.c;
    out.data.assign(static_cast<size_t>(ho) * wo * x.c, -std::numeric_limits<float>::infinity());
    for (int oy = 0; oy < ho; ++oy) {
        for (int ox = 0; ox < wo; ++ox) {
            float* dst = out.data.data() + (static_cast<size_t>(oy) * wo + ox) * x.c;
            for (int ky = 0; ky < kh; ++ky) {
                int iy = oy * sh + ky - pt;
                if (iy < 0 || iy >= x.h) continue;
                for (int kx = 0; kx < kw; ++kx) {
                    int ix = ox * sw + kx - pl;
                    if (ix < 0 || ix >= x.w) continue;
                    const float* src = x.data.data() + (static_cast<size_t>(iy) * x.w + ix) * x.c;
                    for (int ch = 0; ch < x.c; ++ch) {
                        if (src[ch] > dst[ch]) dst[ch] = src[ch];
                    }
                }
            }
            for (int ch = 0; ch < x.c; ++ch) {
                if (!std::isfinite(dst[ch])) dst[ch] = 0.0f;
            }
        }
    }
    return out;
}

TensorF32 eval_fp32_avgpool(const TensorF32& x, int kh, int kw, int sh, int sw, int pt, int pl, int pb, int pr) {
    int ho = (x.h + pt + pb - kh) / sh + 1;
    int wo = (x.w + pl + pr - kw) / sw + 1;
    TensorF32 out;
    out.h = ho;
    out.w = wo;
    out.c = x.c;
    out.data.resize(static_cast<size_t>(ho) * wo * x.c);
    double div = static_cast<double>(kh * kw);
    for (int oy = 0; oy < ho; ++oy) {
        for (int ox = 0; ox < wo; ++ox) {
            std::vector<double> acc(x.c, 0.0);
            for (int ky = 0; ky < kh; ++ky) {
                int iy = oy * sh + ky - pt;
                if (iy < 0 || iy >= x.h) continue;
                for (int kx = 0; kx < kw; ++kx) {
                    int ix = ox * sw + kx - pl;
                    if (ix < 0 || ix >= x.w) continue;
                    const float* src = x.data.data() + (static_cast<size_t>(iy) * x.w + ix) * x.c;
                    for (int ch = 0; ch < x.c; ++ch) acc[ch] += static_cast<double>(src[ch]);
                }
            }
            float* dst = out.data.data() + (static_cast<size_t>(oy) * wo + ox) * x.c;
            for (int ch = 0; ch < x.c; ++ch) dst[ch] = static_cast<float>(acc[ch] / div);
        }
    }
    return out;
}

std::pair<double, double> compute_sqnr_cosine(double sig_e, double noise_e, double q_e, double dot, bool has_nonfinite = false) {
    if (has_nonfinite || !std::isfinite(sig_e) || !std::isfinite(noise_e) || !std::isfinite(q_e) || !std::isfinite(dot)) {
        return {-99.9, 0.0};
    }
    double sqnr = 0.0;
    if (noise_e <= 1e-24) {
        sqnr = 99.9;
    } else if (sig_e <= 1e-24) {
        sqnr = 0.0;
    } else {
        double s = 10.0 * std::log10(sig_e / noise_e);
        sqnr = std::isfinite(s) ? std::max(-99.9, std::min(99.9, s)) : -99.9;
    }
    double norm = std::sqrt(sig_e * q_e);
    double cosv = 0.0;
    if (norm <= 1e-24) {
        cosv = (sig_e <= 1e-24 && q_e <= 1e-24) ? 1.0 : 0.0;
    } else {
        double c = dot / norm;
        cosv = std::isfinite(c) ? std::max(-1.0, std::min(1.0, c)) : 0.0;
    }
    return {sqnr, cosv};
}

struct LayerMetricAccum {
    double sig_energy = 0.0;
    double noise_energy = 0.0;
    double q_energy = 0.0;
    double dot_prod = 0.0;
    double abs_err_sum = 0.0;
    double max_abs_err = 0.0;
    uint64_t total_elems = 0;
    uint64_t clipped_elems = 0;
    uint64_t saturated_elems = 0;
    int max_abs_q = 0;
    bool has_nonfinite = false;

    double hist_lo = -1.0;
    double hist_hi = 1.0;
    std::array<uint64_t, 32> fp32_bins{};
    std::array<uint64_t, 32> int8_bins{};

    void configure_hist(double lo, double hi) {
        if (!std::isfinite(lo) || !std::isfinite(hi) || hi - lo < 1e-9) {
            hist_lo = -1.0;
            hist_hi = 1.0;
        } else {
            hist_lo = lo;
            hist_hi = hi;
        }
    }

    void observe(const TensorF32& fp, const TensorI8& q, double scale) {
        size_t n = std::min(fp.data.size(), q.data.size());
        double clip_bound = 127.5 * scale;
        double span = hist_hi - hist_lo;
        double inv_span = (span > 1e-12) ? (32.0 / span) : 0.0;

        double s_sig = 0.0;
        double s_noise = 0.0;
        double s_q = 0.0;
        double s_dot = 0.0;
        double s_abs = 0.0;
        double s_max_err = max_abs_err;
        uint64_t s_clipped = 0;
        uint64_t s_saturated = 0;
        int s_max_q = max_abs_q;

        for (size_t i = 0; i < n; ++i) {
            double f = static_cast<double>(fp.data[i]);
            int qi = static_cast<int>(q.data[i]);
            double dq = static_cast<double>(qi) * scale;
            if (!std::isfinite(f) || !std::isfinite(dq)) {
                has_nonfinite = true;
                continue;
            }
            double diff = f - dq;
            double adiff = std::fabs(diff);

            s_sig += f * f;
            s_noise += diff * diff;
            s_q += dq * dq;
            s_dot += f * dq;
            s_abs += adiff;
            if (adiff > s_max_err) s_max_err = adiff;
            if (std::fabs(f) > clip_bound) s_clipped++;
            if (qi == 127 || qi == -128) s_saturated++;
            int aq = std::abs(qi);
            if (aq > s_max_q) s_max_q = aq;

            if (inv_span > 0.0) {
                double fpos = (f - hist_lo) * inv_span;
                int bf = std::isfinite(fpos) ? static_cast<int>(std::max(0.0, std::min(31.0, fpos))) : 0;
                fp32_bins[static_cast<size_t>(bf)]++;

                double qpos = (dq - hist_lo) * inv_span;
                int bq = std::isfinite(qpos) ? static_cast<int>(std::max(0.0, std::min(31.0, qpos))) : 0;
                int8_bins[static_cast<size_t>(bq)]++;
            }
        }
        sig_energy += s_sig;
        noise_energy += s_noise;
        q_energy += s_q;
        dot_prod += s_dot;
        abs_err_sum += s_abs;
        max_abs_err = s_max_err;
        clipped_elems += s_clipped;
        saturated_elems += s_saturated;
        max_abs_q = s_max_q;
        total_elems += static_cast<uint64_t>(n);
    }

    void merge_from(const LayerMetricAccum& o) {
        sig_energy += o.sig_energy;
        noise_energy += o.noise_energy;
        q_energy += o.q_energy;
        dot_prod += o.dot_prod;
        abs_err_sum += o.abs_err_sum;
        if (o.max_abs_err > max_abs_err) max_abs_err = o.max_abs_err;
        total_elems += o.total_elems;
        clipped_elems += o.clipped_elems;
        saturated_elems += o.saturated_elems;
        if (o.max_abs_q > max_abs_q) max_abs_q = o.max_abs_q;
        has_nonfinite = has_nonfinite || o.has_nonfinite;
        for (size_t i = 0; i < 32; ++i) {
            fp32_bins[i] += o.fp32_bins[i];
            int8_bins[i] += o.int8_bins[i];
        }
    }

    void finalize(LayerQuantMetrics& m) const {
        if (total_elems == 0) return;
        double denom_n = static_cast<double>(total_elems);
        m.mse = has_nonfinite ? std::numeric_limits<double>::infinity() : (noise_energy / denom_n);
        m.mae = has_nonfinite ? std::numeric_limits<double>::infinity() : (abs_err_sum / denom_n);
        m.max_abs_err = has_nonfinite ? std::numeric_limits<double>::infinity() : max_abs_err;
        m.clip_rate = static_cast<double>(clipped_elems) / denom_n;
        m.saturation_rate = static_cast<double>(saturated_elems) / denom_n;
        m.dynamic_range_util = std::min(1.0, static_cast<double>(max_abs_q) / 127.0);

        auto [sqnr, cosv] = compute_sqnr_cosine(sig_energy, noise_energy, q_energy, dot_prod, has_nonfinite);
        m.sqnr_db = sqnr;
        m.cosine_sim = cosv;

        m.hist_lo = hist_lo;
        m.hist_hi = hist_hi;
        for (size_t b = 0; b < 32; ++b) {
            m.fp32_hist[b] = static_cast<double>(fp32_bins[b]) / denom_n;
            m.int8_hist[b] = static_cast<double>(int8_bins[b]) / denom_n;
        }

        if (has_nonfinite || m.sqnr_db < 15.0 || m.cosine_sim < 0.98 || m.clip_rate > 0.05) {
            m.risk_level = "HIGH_RISK";
        } else if (m.sqnr_db < 22.0 || m.cosine_sim < 0.995 || m.clip_rate > 0.01) {
            m.risk_level = "WARN";
        } else {
            m.risk_level = "PASS";
        }
    }
};

EffectiveLayerPolicy resolve_layer_policy(const QuantConfig& cfg, const QuantGraphOp& op) {
    EffectiveLayerPolicy p;
    p.act_method = cfg.act_method;
    p.percentile = cfg.percentile;
    p.weight_method = cfg.weight_method;
    p.bias_correction = cfg.bias_correction;
    for (const auto& ov : cfg.overrides) {
        if (matches_layer_pattern(ov.pattern, op.name, op.out_name, op.kind)) {
            p.overridden = true;
            if (ov.act_method) p.act_method = *ov.act_method;
            if (ov.percentile) p.percentile = *ov.percentile;
            if (ov.weight_method) p.weight_method = *ov.weight_method;
            if (ov.fixed_out_scale) p.fixed_out_scale = *ov.fixed_out_scale;
            if (ov.bias_correction) p.bias_correction = *ov.bias_correction;
        }
    }
    return p;
}

double solve_weight_channel_scale_mse(const double* w_oc, size_t n, double w_amax, double floor_s) {
    if (w_amax <= 1e-12) return std::max(floor_s, 1e-12);
    double best_r = 1.0;
    double best_err = std::numeric_limits<double>::infinity();

    auto eval_r = [&](double r) -> double {
        double s = std::max(r * w_amax / 127.0, floor_s);
        double err = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double q = rint_even(w_oc[i] / s);
            if (q > 127.0) q = 127.0;
            if (q < -127.0) q = -127.0;
            double d = w_oc[i] - q * s;
            err += d * d;
        }
        return err;
    };

    const double coarse[10] = {0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.94, 0.96, 0.98, 1.00};
    for (double r : coarse) {
        double e = eval_r(r);
        if (e < best_err) {
            best_err = e;
            best_r = r;
        }
    }
    // Local refinement around best_r
    for (int step = -3; step <= 3; ++step) {
        double r = std::max(0.50, std::min(1.0, best_r + step * 0.01));
        double e = eval_r(r);
        if (e < best_err) {
            best_err = e;
            best_r = r;
        }
    }
    return std::max(best_r * w_amax / 127.0, floor_s);
}

// Execute hardware-exact INT8 per-channel convolution (with optional ReLU / LUT / D2S).
// Bit-exact parallelized over output rows with 1x1 fast path and 4-way oc unrolling.
TensorI8 exec_hw_conv_per_ch(const TensorI8& x,
                             const std::vector<int8_t>& qw_ohwi,
                             const std::vector<int32_t>& bias_i32,
                             const std::vector<uint8_t>& scales_u8,
                             int shift,
                             const FoldedConvWeights& fw,
                             bool relu,
                             bool use_lut,
                             const std::array<int8_t, 256>& lut) {
    int h_pad = x.h + fw.pads[0] + fw.pads[2];
    int w_pad = x.w + fw.pads[1] + fw.pads[3];
    int h_out = (h_pad - fw.kh) / fw.sh + 1;
    int w_out = (w_pad - fw.kw) / fw.sw + 1;
    int co = fw.co_eff;
    int ci = fw.ci;
    int kh = fw.kh;
    int kw = fw.kw;
    int sh = fw.sh;
    int sw = fw.sw;
    int pt = fw.pads[0];
    int pl = fw.pads[1];
    const size_t w_stride = static_cast<size_t>(kh) * kw * ci;
    const int64_t round_add = (shift > 0) ? (1LL << (shift - 1)) : 0;

    TensorI8 out;
    out.h = h_out;
    out.w = w_out;
    out.c = co;
    out.data.resize(static_cast<size_t>(h_out) * w_out * co);

    auto emit_q = [&](int64_t acc, int oc) -> int8_t {
        int64_t val = acc * static_cast<int64_t>(scales_u8[oc]);
        if (shift > 0) val = (val + round_add) >> shift;
        int8_t q = clamp_i8_val(val, relu);
        if (use_lut) q = lut[static_cast<uint8_t>(q)];
        return q;
    };

    const uint64_t est_macs = static_cast<uint64_t>(h_out) * w_out * co * kh * kw * ci;
    ConvThreadPool::instance().parallel_for_rows(h_out, est_macs, [&](int oy0, int oy1) {
        if (kh == 1 && kw == 1) {
            for (int oy = oy0; oy < oy1; ++oy) {
                int iy = oy * sh - pt;
                bool y_ok = (iy >= 0 && iy < x.h);
                for (int ox = 0; ox < w_out; ++ox) {
                    int8_t* dst = out.data.data() + (static_cast<size_t>(oy) * w_out + ox) * co;
                    int ix = ox * sw - pl;
                    if (!y_ok || ix < 0 || ix >= x.w) {
                        for (int oc = 0; oc < co; ++oc) dst[oc] = emit_q(static_cast<int64_t>(bias_i32[oc]), oc);
                        continue;
                    }
                    const int8_t* xp = x.data.data() + (static_cast<size_t>(iy) * x.w + ix) * ci;
                    int oc = 0;
                    for (; oc + 3 < co; oc += 4) {
                        int64_t a0 = bias_i32[oc], a1 = bias_i32[oc + 1], a2 = bias_i32[oc + 2], a3 = bias_i32[oc + 3];
                        const int8_t* w0 = qw_ohwi.data() + static_cast<size_t>(oc) * ci;
                        const int8_t* w1 = w0 + ci;
                        const int8_t* w2 = w1 + ci;
                        const int8_t* w3 = w2 + ci;
                        for (int ic = 0; ic < ci; ++ic) {
                            int64_t xv = static_cast<int64_t>(xp[ic]);
                            a0 += xv * static_cast<int64_t>(w0[ic]);
                            a1 += xv * static_cast<int64_t>(w1[ic]);
                            a2 += xv * static_cast<int64_t>(w2[ic]);
                            a3 += xv * static_cast<int64_t>(w3[ic]);
                        }
                        dst[oc] = emit_q(a0, oc);
                        dst[oc + 1] = emit_q(a1, oc + 1);
                        dst[oc + 2] = emit_q(a2, oc + 2);
                        dst[oc + 3] = emit_q(a3, oc + 3);
                    }
                    for (; oc < co; ++oc) {
                        int64_t acc = static_cast<int64_t>(bias_i32[oc]);
                        const int8_t* w0 = qw_ohwi.data() + static_cast<size_t>(oc) * ci;
                        for (int ic = 0; ic < ci; ++ic) acc += static_cast<int64_t>(xp[ic]) * static_cast<int64_t>(w0[ic]);
                        dst[oc] = emit_q(acc, oc);
                    }
                }
            }
            return;
        }
        for (int oy = oy0; oy < oy1; ++oy) {
            for (int ox = 0; ox < w_out; ++ox) {
                int8_t* dst = out.data.data() + (static_cast<size_t>(oy) * w_out + ox) * co;
                int oc = 0;
                for (; oc + 3 < co; oc += 4) {
                    int64_t a0 = bias_i32[oc], a1 = bias_i32[oc + 1], a2 = bias_i32[oc + 2], a3 = bias_i32[oc + 3];
                    const int8_t* w0_base = qw_ohwi.data() + static_cast<size_t>(oc) * w_stride;
                    const int8_t* w1_base = w0_base + w_stride;
                    const int8_t* w2_base = w1_base + w_stride;
                    const int8_t* w3_base = w2_base + w_stride;
                    for (int ky = 0; ky < kh; ++ky) {
                        int iy = oy * sh + ky - pt;
                        if (iy < 0 || iy >= x.h) continue;
                        for (int kx = 0; kx < kw; ++kx) {
                            int ix = ox * sw + kx - pl;
                            if (ix < 0 || ix >= x.w) continue;
                            size_t koff = (static_cast<size_t>(ky) * kw + kx) * ci;
                            const int8_t* xp = x.data.data() + (static_cast<size_t>(iy) * x.w + ix) * ci;
                            const int8_t* w0 = w0_base + koff;
                            const int8_t* w1 = w1_base + koff;
                            const int8_t* w2 = w2_base + koff;
                            const int8_t* w3 = w3_base + koff;
                            for (int ic = 0; ic < ci; ++ic) {
                                int64_t xv = static_cast<int64_t>(xp[ic]);
                                a0 += xv * static_cast<int64_t>(w0[ic]);
                                a1 += xv * static_cast<int64_t>(w1[ic]);
                                a2 += xv * static_cast<int64_t>(w2[ic]);
                                a3 += xv * static_cast<int64_t>(w3[ic]);
                            }
                        }
                    }
                    dst[oc] = emit_q(a0, oc);
                    dst[oc + 1] = emit_q(a1, oc + 1);
                    dst[oc + 2] = emit_q(a2, oc + 2);
                    dst[oc + 3] = emit_q(a3, oc + 3);
                }
                for (; oc < co; ++oc) {
                    int64_t acc = static_cast<int64_t>(bias_i32[oc]);
                    const int8_t* w_oc = qw_ohwi.data() + static_cast<size_t>(oc) * w_stride;
                    for (int ky = 0; ky < kh; ++ky) {
                        int iy = oy * sh + ky - pt;
                        if (iy < 0 || iy >= x.h) continue;
                        for (int kx = 0; kx < kw; ++kx) {
                            int ix = ox * sw + kx - pl;
                            if (ix < 0 || ix >= x.w) continue;
                            const int8_t* xp = x.data.data() + (static_cast<size_t>(iy) * x.w + ix) * ci;
                            const int8_t* wp = w_oc + (static_cast<size_t>(ky) * kw + kx) * ci;
                            for (int ic = 0; ic < ci; ++ic) {
                                acc += static_cast<int64_t>(xp[ic]) * static_cast<int64_t>(wp[ic]);
                            }
                        }
                    }
                    dst[oc] = emit_q(acc, oc);
                }
            }
        }
    });

    if (fw.block > 1) {
        out = apply_d2s_i8(out, fw.block);
    }
    return out;
}

// Compute exact integer accumulator peak on a single INT8 input tensor (preserves v1.1.0 single-sample MinMax parity).
// Parallelized with per-row-chunk local min/max reductions merged deterministically.
double compute_acc_peak_scale(const TensorI8& x,
                              double x_scale,
                              const std::vector<int8_t>& qw_ohwi,
                              const std::vector<int32_t>& bias_i32,
                              const std::vector<double>& ws,
                              const FoldedConvWeights& fw,
                              bool relu) {
    int h_pad = x.h + fw.pads[0] + fw.pads[2];
    int w_pad = x.w + fw.pads[1] + fw.pads[3];
    int h_out = (h_pad - fw.kh) / fw.sh + 1;
    int w_out = (w_pad - fw.kw) / fw.sw + 1;
    int co = fw.co_eff;
    int ci = fw.ci;
    int kh = fw.kh;
    int kw = fw.kw;
    int sh = fw.sh;
    int sw = fw.sw;
    int pt = fw.pads[0];
    int pl = fw.pads[1];
    const size_t w_stride = static_cast<size_t>(kh) * kw * ci;

    std::vector<int64_t> max_acc(co, std::numeric_limits<int64_t>::min());
    std::vector<int64_t> min_acc(co, std::numeric_limits<int64_t>::max());
    std::mutex merge_mu;

    const uint64_t est_macs = static_cast<uint64_t>(h_out) * w_out * co * kh * kw * ci;
    ConvThreadPool::instance().parallel_for_rows(h_out, est_macs, [&](int oy0, int oy1) {
        std::vector<int64_t> lmax(co, std::numeric_limits<int64_t>::min());
        std::vector<int64_t> lmin(co, std::numeric_limits<int64_t>::max());
        auto upd = [&](int oc, int64_t v) {
            if (v > lmax[oc]) lmax[oc] = v;
            if (v < lmin[oc]) lmin[oc] = v;
        };
        if (kh == 1 && kw == 1) {
            for (int oy = oy0; oy < oy1; ++oy) {
                int iy = oy * sh - pt;
                bool y_ok = (iy >= 0 && iy < x.h);
                for (int ox = 0; ox < w_out; ++ox) {
                    int ix = ox * sw - pl;
                    if (!y_ok || ix < 0 || ix >= x.w) {
                        for (int oc = 0; oc < co; ++oc) upd(oc, static_cast<int64_t>(bias_i32[oc]));
                        continue;
                    }
                    const int8_t* xp = x.data.data() + (static_cast<size_t>(iy) * x.w + ix) * ci;
                    int oc = 0;
                    for (; oc + 3 < co; oc += 4) {
                        int64_t a0 = bias_i32[oc], a1 = bias_i32[oc + 1], a2 = bias_i32[oc + 2], a3 = bias_i32[oc + 3];
                        const int8_t* w0 = qw_ohwi.data() + static_cast<size_t>(oc) * ci;
                        const int8_t* w1 = w0 + ci;
                        const int8_t* w2 = w1 + ci;
                        const int8_t* w3 = w2 + ci;
                        for (int ic = 0; ic < ci; ++ic) {
                            int64_t xv = static_cast<int64_t>(xp[ic]);
                            a0 += xv * static_cast<int64_t>(w0[ic]);
                            a1 += xv * static_cast<int64_t>(w1[ic]);
                            a2 += xv * static_cast<int64_t>(w2[ic]);
                            a3 += xv * static_cast<int64_t>(w3[ic]);
                        }
                        upd(oc, a0);
                        upd(oc + 1, a1);
                        upd(oc + 2, a2);
                        upd(oc + 3, a3);
                    }
                    for (; oc < co; ++oc) {
                        int64_t acc = static_cast<int64_t>(bias_i32[oc]);
                        const int8_t* w0 = qw_ohwi.data() + static_cast<size_t>(oc) * ci;
                        for (int ic = 0; ic < ci; ++ic) acc += static_cast<int64_t>(xp[ic]) * static_cast<int64_t>(w0[ic]);
                        upd(oc, acc);
                    }
                }
            }
        } else {
            for (int oy = oy0; oy < oy1; ++oy) {
                for (int ox = 0; ox < w_out; ++ox) {
                    int oc = 0;
                    for (; oc + 3 < co; oc += 4) {
                        int64_t a0 = bias_i32[oc], a1 = bias_i32[oc + 1], a2 = bias_i32[oc + 2], a3 = bias_i32[oc + 3];
                        const int8_t* w0_base = qw_ohwi.data() + static_cast<size_t>(oc) * w_stride;
                        const int8_t* w1_base = w0_base + w_stride;
                        const int8_t* w2_base = w1_base + w_stride;
                        const int8_t* w3_base = w2_base + w_stride;
                        for (int ky = 0; ky < kh; ++ky) {
                            int iy = oy * sh + ky - pt;
                            if (iy < 0 || iy >= x.h) continue;
                            for (int kx = 0; kx < kw; ++kx) {
                                int ix = ox * sw + kx - pl;
                                if (ix < 0 || ix >= x.w) continue;
                                size_t koff = (static_cast<size_t>(ky) * kw + kx) * ci;
                                const int8_t* xp = x.data.data() + (static_cast<size_t>(iy) * x.w + ix) * ci;
                                const int8_t* w0 = w0_base + koff;
                                const int8_t* w1 = w1_base + koff;
                                const int8_t* w2 = w2_base + koff;
                                const int8_t* w3 = w3_base + koff;
                                for (int ic = 0; ic < ci; ++ic) {
                                    int64_t xv = static_cast<int64_t>(xp[ic]);
                                    a0 += xv * static_cast<int64_t>(w0[ic]);
                                    a1 += xv * static_cast<int64_t>(w1[ic]);
                                    a2 += xv * static_cast<int64_t>(w2[ic]);
                                    a3 += xv * static_cast<int64_t>(w3[ic]);
                                }
                            }
                        }
                        upd(oc, a0);
                        upd(oc + 1, a1);
                        upd(oc + 2, a2);
                        upd(oc + 3, a3);
                    }
                    for (; oc < co; ++oc) {
                        int64_t acc = static_cast<int64_t>(bias_i32[oc]);
                        const int8_t* w_oc = qw_ohwi.data() + static_cast<size_t>(oc) * w_stride;
                        for (int ky = 0; ky < kh; ++ky) {
                            int iy = oy * sh + ky - pt;
                            if (iy < 0 || iy >= x.h) continue;
                            for (int kx = 0; kx < kw; ++kx) {
                                int ix = ox * sw + kx - pl;
                                if (ix < 0 || ix >= x.w) continue;
                                const int8_t* xp = x.data.data() + (static_cast<size_t>(iy) * x.w + ix) * ci;
                                const int8_t* wp = w_oc + (static_cast<size_t>(ky) * kw + kx) * ci;
                                for (int ic = 0; ic < ci; ++ic) {
                                    acc += static_cast<int64_t>(xp[ic]) * static_cast<int64_t>(wp[ic]);
                                }
                            }
                        }
                        upd(oc, acc);
                    }
                }
            }
        }
        std::lock_guard<std::mutex> lk(merge_mu);
        for (int oc = 0; oc < co; ++oc) {
            if (lmax[oc] > max_acc[oc]) max_acc[oc] = lmax[oc];
            if (lmin[oc] < min_acc[oc]) min_acc[oc] = lmin[oc];
        }
    });

    double peak_max = 0.0;
    for (int oc = 0; oc < co; ++oc) {
        int64_t peak = max_acc[oc];
        if (!relu && -min_acc[oc] > peak) peak = -min_acc[oc];
        double v = static_cast<double>(peak) * ws[oc] * x_scale;
        if (oc == 0 || v > peak_max) peak_max = v;
    }
    return peak_max / 127.0;
}

}  // namespace

void TensorStats::observe_range(const float* data, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        double v = static_cast<double>(data[i]);
        if (!std::isfinite(v)) {
            throw CompilerError("ANF_E_QUANT_NONFINITE",
                                "Non-finite activation (NaN/Inf) encountered during range calibration");
        }
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
        double a = std::fabs(v);
        if (a > absmax) absmax = a;
    }
}

void TensorStats::init_hist(int bins) {
    abs_hist.assign(static_cast<size_t>(bins), 0ULL);
}

void TensorStats::observe_hist(const float* data, size_t n) {
    if (abs_hist.empty() || !std::isfinite(absmax) || absmax <= 1e-12) return;
    size_t bins = abs_hist.size();
    double inv = static_cast<double>(bins) / absmax;
    for (size_t i = 0; i < n; ++i) {
        double raw = static_cast<double>(data[i]);
        if (!std::isfinite(raw)) {
            throw CompilerError("ANF_E_QUANT_NONFINITE",
                                "Non-finite activation (NaN/Inf) encountered during histogram calibration");
        }
        double pos = std::fabs(raw) * inv;
        size_t idx = (pos >= static_cast<double>(bins - 1)) ? (bins - 1) : static_cast<size_t>(std::max(0.0, pos));
        abs_hist[idx]++;
    }
}

// =============================================================================
// Enum & Override helpers
// =============================================================================

std::string act_calib_method_name(ActCalibMethod m) {
    switch (m) {
        case ActCalibMethod::MinMax: return "minmax";
        case ActCalibMethod::Percentile: return "percentile";
        case ActCalibMethod::EntropyKL: return "entropy";
        case ActCalibMethod::MSE: return "mse";
    }
    return "minmax";
}

ActCalibMethod parse_act_calib_method(const std::string& s) {
    std::string k = to_lower(trim_str(s));
    if (k == "minmax" || k == "min_max" || k == "max") return ActCalibMethod::MinMax;
    if (k == "percentile" || k == "pct") return ActCalibMethod::Percentile;
    if (k == "entropy" || k == "kl" || k == "entropy_kl" || k == "kl_divergence") return ActCalibMethod::EntropyKL;
    if (k == "mse" || k == "sqnr" || k == "l2") return ActCalibMethod::MSE;
    throw CompilerError("ANF_E_QUANT_ARG",
                        "Unsupported activation calibration method '" + s +
                            "' (expected minmax|percentile|entropy|mse)");
}

std::string weight_quant_method_name(WeightQuantMethod m) {
    switch (m) {
        case WeightQuantMethod::PerChannelMinMax: return "per_channel_minmax";
        case WeightQuantMethod::PerChannelMSE: return "per_channel_mse";
    }
    return "per_channel_minmax";
}

WeightQuantMethod parse_weight_quant_method(const std::string& s) {
    std::string k = to_lower(trim_str(s));
    if (k == "per_channel_minmax" || k == "minmax") return WeightQuantMethod::PerChannelMinMax;
    if (k == "per_channel_mse" || k == "mse") return WeightQuantMethod::PerChannelMSE;
    throw CompilerError("ANF_E_QUANT_ARG",
                        "Unsupported weight quantization method '" + s +
                            "' (expected per_channel_minmax|per_channel_mse)");
}

JsonValue LayerQuantOverride::to_json() const {
    JsonValue j = JsonValue::object();
    j.set("pattern", pattern);
    if (act_method) j.set("act_method", act_calib_method_name(*act_method));
    if (percentile) j.set("percentile", *percentile);
    if (weight_method) j.set("weight_method", weight_quant_method_name(*weight_method));
    if (fixed_out_scale) j.set("fixed_out_scale", *fixed_out_scale);
    if (bias_correction) j.set("bias_correction", *bias_correction);
    return j;
}

LayerQuantOverride LayerQuantOverride::from_json(const JsonValue& j) {
    LayerQuantOverride ov;
    ov.pattern = j.at("pattern").as_string();
    if (j.contains("act_method") && !j.at("act_method").is_null()) {
        ov.act_method = parse_act_calib_method(j.at("act_method").as_string());
    }
    if (j.contains("percentile") && !j.at("percentile").is_null()) {
        ov.percentile = j.at("percentile").as_double();
    }
    if (j.contains("weight_method") && !j.at("weight_method").is_null()) {
        ov.weight_method = parse_weight_quant_method(j.at("weight_method").as_string());
    }
    if (j.contains("fixed_out_scale") && !j.at("fixed_out_scale").is_null()) {
        ov.fixed_out_scale = j.at("fixed_out_scale").as_double();
    }
    if (j.contains("bias_correction") && !j.at("bias_correction").is_null()) {
        ov.bias_correction = j.at("bias_correction").as_bool();
    }
    return ov;
}

LayerQuantOverride parse_layer_override_spec(const std::string& spec) {
    auto colon = spec.find(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= spec.size()) {
        throw CompilerError("ANF_E_QUANT_ARG",
                            "Invalid --layer-override '" + spec +
                                "' (expected pattern:key=val[,key2=val2])");
    }
    // Allow "op:Conv:method=minmax" by finding the ':' before the first '='
    auto first_eq = spec.find('=');
    if (first_eq == std::string::npos) {
        throw CompilerError("ANF_E_QUANT_ARG", "Missing key=value in --layer-override: " + spec);
    }
    auto sep = spec.rfind(':', first_eq);
    if (sep == std::string::npos || sep == 0) {
        throw CompilerError("ANF_E_QUANT_ARG", "Invalid pattern in --layer-override: " + spec);
    }

    LayerQuantOverride ov;
    ov.pattern = trim_str(spec.substr(0, sep));
    std::string rest = spec.substr(sep + 1);

    size_t start = 0;
    while (start < rest.size()) {
        size_t comma = rest.find(',', start);
        std::string tok = (comma == std::string::npos) ? rest.substr(start) : rest.substr(start, comma - start);
        start = (comma == std::string::npos) ? rest.size() : (comma + 1);
        tok = trim_str(tok);
        if (tok.empty()) continue;
        auto eq = tok.find('=');
        if (eq == std::string::npos || eq == 0) {
            throw CompilerError("ANF_E_QUANT_ARG", "Invalid override token: " + tok);
        }
        std::string k = to_lower(trim_str(tok.substr(0, eq)));
        std::string v = trim_str(tok.substr(eq + 1));
        if (k == "method" || k == "act_method") {
            ov.act_method = parse_act_calib_method(v);
        } else if (k == "percentile" || k == "pct") {
            double p = std::stod(v);
            if (p <= 50.0 || p > 100.0) {
                throw CompilerError("ANF_E_QUANT_ARG", "Percentile must be in (50, 100]");
            }
            ov.percentile = p;
        } else if (k == "weight" || k == "weight_method") {
            ov.weight_method = parse_weight_quant_method(v);
        } else if (k == "scale" || k == "fixed_out_scale") {
            double sc = std::stod(v);
            if (!(sc > 0.0) || !std::isfinite(sc)) {
                throw CompilerError("ANF_E_QUANT_ARG", "fixed_out_scale must be > 0");
            }
            ov.fixed_out_scale = sc;
        } else if (k == "bias_correction" || k == "bc") {
            std::string lv = to_lower(v);
            ov.bias_correction = (lv == "1" || lv == "true" || lv == "on" || lv == "yes");
        } else {
            throw CompilerError("ANF_E_QUANT_ARG", "Unknown layer override key: " + k);
        }
    }
    return ov;
}

bool matches_layer_pattern(const std::string& pattern,
                           const std::string& layer_name,
                           const std::string& out_name,
                           const std::string& op_type) {
    if (pattern.empty()) return false;
    if (pattern.rfind("op:", 0) == 0) {
        return to_lower(pattern.substr(3)) == to_lower(op_type);
    }
    return wildcard_match(pattern, layer_name) || wildcard_match(pattern, out_name);
}

// =============================================================================
// QuantConfig / QuantProfile / QuantReport serialization
// =============================================================================

JsonValue QuantConfig::to_json() const {
    JsonValue j = JsonValue::object();
    j.set("pipeline", pipeline);
    j.set("calib_path", calib_path);
    j.set("act_method", act_calib_method_name(act_method));
    j.set("percentile", percentile);
    j.set("weight_method", weight_quant_method_name(weight_method));
    j.set("histogram_bins", histogram_bins);
    j.set("max_samples", max_samples);
    j.set("bias_correction", bias_correction);
    j.set("cle", cle);
    j.set("sensitivity_scan", sensitivity_scan);
    j.set("sensitivity_top_k", sensitivity_top_k);
    if (!dump_outputs_path.empty()) j.set("dump_outputs_path", dump_outputs_path);
    if (!cache_dir.empty()) j.set("cache_dir", cache_dir);
    if (no_cache) j.set("no_cache", no_cache);
    JsonValue ovs = JsonValue::array();
    for (const auto& ov : overrides) ovs.push_back(ov.to_json());
    j.set("overrides", std::move(ovs));
    return j;
}

QuantConfig QuantConfig::from_json(const JsonValue& j) {
    QuantConfig c;
    if (j.contains("pipeline")) c.pipeline = j.at("pipeline").as_string_or("auto");
    if (j.contains("calib_path")) c.calib_path = j.at("calib_path").as_string_or("");
    if (j.contains("act_method")) c.act_method = parse_act_calib_method(j.at("act_method").as_string());
    if (j.contains("percentile")) c.percentile = j.at("percentile").as_double(99.99);
    if (j.contains("weight_method")) c.weight_method = parse_weight_quant_method(j.at("weight_method").as_string());
    if (j.contains("histogram_bins")) c.histogram_bins = static_cast<int>(j.at("histogram_bins").as_int(2048));
    if (j.contains("max_samples")) c.max_samples = static_cast<int>(j.at("max_samples").as_int(0));
    if (j.contains("bias_correction")) c.bias_correction = j.at("bias_correction").as_bool(false);
    if (j.contains("cle")) c.cle = j.at("cle").as_bool(false);
    if (j.contains("sensitivity_scan")) c.sensitivity_scan = j.at("sensitivity_scan").as_bool(false);
    if (j.contains("sensitivity_top_k")) c.sensitivity_top_k = static_cast<int>(j.at("sensitivity_top_k").as_int(10));
    if (j.contains("dump_outputs_path")) c.dump_outputs_path = j.at("dump_outputs_path").as_string_or("");
    if (j.contains("cache_dir")) c.cache_dir = j.at("cache_dir").as_string_or("");
    if (j.contains("no_cache")) c.no_cache = j.at("no_cache").as_bool(false);
    if (j.contains("overrides") && j.at("overrides").is_array()) {
        for (const auto& item : j.at("overrides").as_array()) {
            c.overrides.push_back(LayerQuantOverride::from_json(item));
        }
    }
    return c;
}

JsonValue QuantLayerProfile::to_json() const {
    JsonValue j = JsonValue::object();
    j.set("op_idx", op_idx);
    j.set("name", name);
    j.set("op_type", op_type);
    j.set("out_name", out_name);
    JsonValue ins = JsonValue::array();
    for (const auto& s : inputs) ins.push_back(s);
    j.set("inputs", std::move(ins));
    j.set("act_method", act_method);
    j.set("weight_method", weight_method);
    j.set("percentile", percentile);
    j.set("overridden", overridden);
    j.set("bias_corrected", bias_corrected);
    j.set("in_scale", in_scale);
    j.set("pre_act_scale", pre_act_scale);
    j.set("out_scale", out_scale);
    j.set("pad_value", static_cast<int>(pad_value));
    j.set("has_conv_params", has_conv_params);
    if (has_conv_params) {
        j.set("relu", relu);
        j.set("use_lut", use_lut);
        j.set("act_kind", act_kind);
        j.set("act_alpha", act_alpha);
        j.set("shift", shift);
        JsonValue sc = JsonValue::array();
        for (uint8_t v : scales_u8) sc.push_back(static_cast<int>(v));
        j.set("scales_u8", std::move(sc));
        JsonValue bi = JsonValue::array();
        for (int32_t v : bias_i32) bi.push_back(static_cast<int64_t>(v));
        j.set("bias_i32", std::move(bi));
        JsonValue ws = JsonValue::array();
        for (double v : weight_scales) ws.push_back(v);
        j.set("weight_scales", std::move(ws));
        if (use_lut) {
            JsonValue lv = JsonValue::array();
            for (int8_t v : lut) lv.push_back(static_cast<int>(v));
            j.set("lut", std::move(lv));
        }
    }
    return j;
}

QuantLayerProfile QuantLayerProfile::from_json(const JsonValue& j) {
    QuantLayerProfile l;
    l.op_idx = static_cast<int>(j.at("op_idx").as_int(0));
    l.name = j.at("name").as_string_or("");
    l.op_type = j.at("op_type").as_string_or("");
    l.out_name = j.at("out_name").as_string_or("");
    if (j.contains("inputs") && j.at("inputs").is_array()) {
        for (const auto& x : j.at("inputs").as_array()) l.inputs.push_back(x.as_string());
    }
    if (j.contains("act_method")) l.act_method = j.at("act_method").as_string_or("minmax");
    if (j.contains("weight_method")) l.weight_method = j.at("weight_method").as_string_or("per_channel_minmax");
    if (j.contains("percentile")) l.percentile = j.at("percentile").as_double(99.99);
    if (j.contains("overridden")) l.overridden = j.at("overridden").as_bool(false);
    if (j.contains("bias_corrected")) l.bias_corrected = j.at("bias_corrected").as_bool(false);
    if (j.contains("in_scale")) l.in_scale = j.at("in_scale").as_double(1.0);
    if (j.contains("pre_act_scale")) l.pre_act_scale = j.at("pre_act_scale").as_double(1.0);
    l.out_scale = j.at("out_scale").as_double(1.0);
    if (j.contains("pad_value")) l.pad_value = static_cast<int8_t>(j.at("pad_value").as_int(0));
    if (j.contains("has_conv_params")) l.has_conv_params = j.at("has_conv_params").as_bool(false);
    if (l.has_conv_params) {
        if (j.contains("relu")) l.relu = j.at("relu").as_bool(false);
        if (j.contains("use_lut")) l.use_lut = j.at("use_lut").as_bool(false);
        if (j.contains("act_kind")) l.act_kind = j.at("act_kind").as_string_or("");
        if (j.contains("act_alpha")) l.act_alpha = j.at("act_alpha").as_double(0.01);
        if (j.contains("shift")) l.shift = static_cast<int>(j.at("shift").as_int(0));
        if (l.shift < 0 || l.shift > 40) {
            throw CompilerError("ANF_E_QUANT_PROFILE",
                                "Invalid quant_profile shift=" + std::to_string(l.shift) +
                                    " for layer '" + l.name + "' (expected 0..40)");
        }
        if (j.contains("scales_u8") && j.at("scales_u8").is_array()) {
            for (const auto& v : j.at("scales_u8").as_array()) {
                int64_t sv = v.as_int();
                if (sv < 0 || sv > 255) {
                    throw CompilerError("ANF_E_QUANT_PROFILE",
                                        "Invalid scales_u8 value in quant_profile for layer '" + l.name + "'");
                }
                l.scales_u8.push_back(static_cast<uint8_t>(sv));
            }
        }
        if (j.contains("bias_i32") && j.at("bias_i32").is_array()) {
            for (const auto& v : j.at("bias_i32").as_array()) {
                l.bias_i32.push_back(static_cast<int32_t>(v.as_int()));
            }
        }
        if (j.contains("weight_scales") && j.at("weight_scales").is_array()) {
            for (const auto& v : j.at("weight_scales").as_array()) {
                double ws = v.as_double();
                if (!(ws > 0.0) || !std::isfinite(ws)) {
                    throw CompilerError("ANF_E_QUANT_PROFILE",
                                        "Non-positive or non-finite weight_scale in quant_profile for layer '" + l.name + "'");
                }
                l.weight_scales.push_back(ws);
            }
        }
        if (!l.scales_u8.empty() && !l.weight_scales.empty() &&
            l.scales_u8.size() != l.weight_scales.size()) {
            throw CompilerError("ANF_E_QUANT_PROFILE",
                                "Mismatched scales_u8/weight_scales lengths in quant_profile for layer '" + l.name + "'");
        }
        if (!l.bias_i32.empty() && !l.weight_scales.empty() &&
            l.bias_i32.size() != l.weight_scales.size()) {
            throw CompilerError("ANF_E_QUANT_PROFILE",
                                "Mismatched bias_i32/weight_scales lengths in quant_profile for layer '" + l.name + "'");
        }
        if (l.use_lut) {
            if (!j.contains("lut") || !j.at("lut").is_array() || j.at("lut").as_array().size() != 256) {
                throw CompilerError("ANF_E_QUANT_PROFILE",
                                    "Missing or invalid 256-entry LUT in quant_profile for layer '" + l.name + "'");
            }
            const auto& arr = j.at("lut").as_array();
            for (size_t i = 0; i < 256; ++i) {
                int64_t lv = arr[i].as_int();
                if (lv < -128 || lv > 127) {
                    throw CompilerError("ANF_E_QUANT_PROFILE",
                                        "LUT entry out of [-128,127] in quant_profile for layer '" + l.name + "'");
                }
                l.lut[i] = static_cast<int8_t>(lv);
            }
        }
    }
    if (!(l.out_scale > 0.0) || !std::isfinite(l.out_scale) ||
        !(l.in_scale > 0.0) || !std::isfinite(l.in_scale) ||
        !(l.pre_act_scale > 0.0) || !std::isfinite(l.pre_act_scale)) {
        throw CompilerError("ANF_E_QUANT_PROFILE",
                            "Non-positive or non-finite scale in quant_profile for layer '" + l.name + "'");
    }
    return l;
}

const QuantLayerProfile* QuantProfile::find_layer_by_output(const std::string& out_name) const {
    for (const auto& l : layers) {
        if (l.out_name == out_name) return &l;
    }
    return nullptr;
}

const QuantLayerProfile* QuantProfile::find_layer_by_index(int op_idx) const {
    for (const auto& l : layers) {
        if (l.op_idx == op_idx) return &l;
    }
    return nullptr;
}

JsonValue QuantProfile::to_json() const {
    JsonValue j = JsonValue::object();
    j.set("quant_profile_schema", schema_version);
    j.set("core_version", core_version);
    j.set("model_path", model_path);
    j.set("pipeline", pipeline);
    j.set("calib_mode", calib_mode);
    j.set("calib_samples", calib_samples);
    j.set("input_name", input_name);
    JsonValue ish = JsonValue::array();
    for (auto d : input_shape) ish.push_back(d);
    j.set("input_shape", std::move(ish));
    j.set("input_scale", input_scale);
    JsonValue outs = JsonValue::array();
    for (const auto& o : output_names) outs.push_back(o);
    j.set("output_names", std::move(outs));
    j.set("config", config.to_json());
    JsonValue ts = JsonValue::object();
    for (const auto& kv : tensor_scales) ts.set(kv.first, kv.second);
    j.set("tensor_scales", std::move(ts));
    JsonValue larr = JsonValue::array();
    for (const auto& l : layers) larr.push_back(l.to_json());
    j.set("layers", std::move(larr));
    return j;
}

QuantProfile QuantProfile::from_json(const JsonValue& j) {
    QuantProfile p;
    if (!j.is_object() || !j.contains("quant_profile_schema")) {
        throw CompilerError("ANF_E_QUANT_PROFILE", "Invalid quant_profile.json: missing quant_profile_schema");
    }
    p.schema_version = static_cast<int>(j.at("quant_profile_schema").as_int(0));
    if (p.schema_version != version::kQuantProfileSchemaVersion) {
        throw CompilerError("ANF_E_QUANT_PROFILE",
                            "Unsupported quant_profile_schema=" + std::to_string(p.schema_version) +
                                " (expected " + std::to_string(version::kQuantProfileSchemaVersion) + ")");
    }
    if (j.contains("core_version")) p.core_version = j.at("core_version").as_string_or(version::kCoreVersion);
    if (j.contains("model_path")) p.model_path = j.at("model_path").as_string_or("");
    if (j.contains("pipeline")) p.pipeline = j.at("pipeline").as_string_or("auto");
    if (j.contains("calib_mode")) p.calib_mode = j.at("calib_mode").as_string_or("");
    if (j.contains("calib_samples")) p.calib_samples = static_cast<int>(j.at("calib_samples").as_int(0));
    if (j.contains("input_name")) p.input_name = j.at("input_name").as_string_or("");
    if (j.contains("input_shape") && j.at("input_shape").is_array()) {
        for (const auto& d : j.at("input_shape").as_array()) p.input_shape.push_back(d.as_int());
    }
    p.input_scale = j.at("input_scale").as_double(1.0);
    if (j.contains("output_names") && j.at("output_names").is_array()) {
        for (const auto& o : j.at("output_names").as_array()) p.output_names.push_back(o.as_string());
    }
    if (j.contains("config") && j.at("config").is_object()) {
        p.config = QuantConfig::from_json(j.at("config"));
    }
    if (j.contains("tensor_scales") && j.at("tensor_scales").is_object()) {
        for (const auto& kv : j.at("tensor_scales").as_object()) {
            p.tensor_scales[kv.first] = kv.second.as_double();
        }
    }
    if (j.contains("layers") && j.at("layers").is_array()) {
        for (const auto& item : j.at("layers").as_array()) {
            p.layers.push_back(QuantLayerProfile::from_json(item));
        }
    }
    return p;
}

QuantProfile QuantProfile::load_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw CompilerError("ANF_E_IO_READ", "Failed to open quant profile: " + path);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return from_json(JsonValue::parse(ss.str()));
}

void QuantProfile::save_file(const std::string& path) const {
    std::ofstream ofs(path);
    if (!ofs) throw CompilerError("ANF_E_IO_WRITE", "Failed to write quant profile: " + path);
    ofs << to_json().dump(2) << '\n';
}

JsonValue LayerQuantMetrics::to_json() const {
    JsonValue j = JsonValue::object();
    j.set("op_idx", op_idx);
    j.set("name", name);
    j.set("op_type", op_type);
    j.set("out_name", out_name);
    JsonValue sh = JsonValue::array();
    for (int d : out_shape) sh.push_back(d);
    j.set("out_shape", std::move(sh));
    j.set("method_used", method_used);
    j.set("overridden", overridden);
    j.set("out_scale", out_scale);
    j.set("shift", shift);
    j.set("fp32_min", fp32_min);
    j.set("fp32_max", fp32_max);
    j.set("fp32_absmax", fp32_absmax);
    j.set("sqnr_db", sqnr_db);
    j.set("cosine_sim", cosine_sim);
    j.set("mse", mse);
    j.set("mae", mae);
    j.set("max_abs_err", max_abs_err);
    j.set("clip_rate", clip_rate);
    j.set("saturation_rate", saturation_rate);
    j.set("dynamic_range_util", dynamic_range_util);
    j.set("wp486_clamped_count", wp486_clamped_count);
    j.set("uses_lut", uses_lut);
    j.set("risk_level", risk_level);
    j.set("hist_lo", hist_lo);
    j.set("hist_hi", hist_hi);
    JsonValue fh = JsonValue::array();
    JsonValue ih = JsonValue::array();
    for (size_t i = 0; i < 32; ++i) {
        fh.push_back(fp32_hist[i]);
        ih.push_back(int8_hist[i]);
    }
    j.set("fp32_hist", std::move(fh));
    j.set("int8_hist", std::move(ih));
    if (has_sensitivity) {
        j.set("sensitivity_sqnr_db", sensitivity_sqnr_db);
        j.set("sensitivity_cosine", sensitivity_cosine);
    }
    if (!suggestion.empty()) j.set("suggestion", suggestion);
    return j;
}

LayerQuantMetrics LayerQuantMetrics::from_json(const JsonValue& j) {
    LayerQuantMetrics m;
    m.op_idx = static_cast<int>(j.at("op_idx").as_int(0));
    m.name = j.at("name").as_string_or("");
    m.op_type = j.at("op_type").as_string_or("");
    m.out_name = j.at("out_name").as_string_or("");
    if (j.contains("out_shape") && j.at("out_shape").is_array()) {
        for (const auto& d : j.at("out_shape").as_array()) m.out_shape.push_back(static_cast<int>(d.as_int()));
    }
    m.method_used = j.at("method_used").as_string_or("minmax");
    m.overridden = j.at("overridden").as_bool(false);
    m.out_scale = j.at("out_scale").as_double(1.0);
    m.shift = static_cast<int>(j.at("shift").as_int(0));
    m.fp32_min = j.at("fp32_min").as_double(0.0);
    m.fp32_max = j.at("fp32_max").as_double(0.0);
    m.fp32_absmax = j.at("fp32_absmax").as_double(0.0);
    m.sqnr_db = j.at("sqnr_db").as_double(0.0);
    m.cosine_sim = j.at("cosine_sim").as_double(1.0);
    m.mse = j.at("mse").as_double(0.0);
    m.mae = j.at("mae").as_double(0.0);
    m.max_abs_err = j.at("max_abs_err").as_double(0.0);
    m.clip_rate = j.at("clip_rate").as_double(0.0);
    m.saturation_rate = j.at("saturation_rate").as_double(0.0);
    m.dynamic_range_util = j.at("dynamic_range_util").as_double(0.0);
    m.wp486_clamped_count = static_cast<int>(j.at("wp486_clamped_count").as_int(0));
    m.uses_lut = j.at("uses_lut").as_bool(false);
    m.risk_level = j.at("risk_level").as_string_or("PASS");
    m.hist_lo = j.at("hist_lo").as_double(-1.0);
    m.hist_hi = j.at("hist_hi").as_double(1.0);
    if (j.contains("fp32_hist") && j.at("fp32_hist").is_array()) {
        const auto& a = j.at("fp32_hist").as_array();
        for (size_t i = 0; i < std::min<size_t>(32, a.size()); ++i) m.fp32_hist[i] = a[i].as_double();
    }
    if (j.contains("int8_hist") && j.at("int8_hist").is_array()) {
        const auto& a = j.at("int8_hist").as_array();
        for (size_t i = 0; i < std::min<size_t>(32, a.size()); ++i) m.int8_hist[i] = a[i].as_double();
    }
    if (j.contains("sensitivity_sqnr_db")) {
        m.has_sensitivity = true;
        m.sensitivity_sqnr_db = j.at("sensitivity_sqnr_db").as_double(99.9);
        if (j.contains("sensitivity_cosine")) m.sensitivity_cosine = j.at("sensitivity_cosine").as_double(1.0);
    }
    if (j.contains("suggestion")) m.suggestion = j.at("suggestion").as_string_or("");
    return m;
}

JsonValue QuantReport::summary_json() const {
    JsonValue s = JsonValue::object();
    s.set("quant_report_schema", schema_version);
    s.set("pipeline", pipeline);
    s.set("calib_mode", calib_mode);
    s.set("calib_samples", calib_samples);
    s.set("act_method", act_method);
    s.set("weight_method", weight_method);
    s.set("percentile", percentile);
    s.set("bias_correction", bias_correction);
    s.set("cle", cle);
    s.set("sensitivity_scanned", sensitivity_scanned);
    s.set("total_layers", static_cast<int64_t>(layers.size()));
    s.set("mean_sqnr_db", mean_sqnr_db);
    s.set("min_sqnr_db", min_sqnr_db);
    s.set("worst_sqnr_layer", worst_sqnr_layer);
    s.set("mean_cosine_sim", mean_cosine_sim);
    s.set("min_cosine_sim", min_cosine_sim);
    s.set("output_sqnr_db", output_sqnr_db);
    s.set("output_cosine_sim", output_cosine_sim);
    s.set("pass_count", pass_count);
    s.set("warn_count", warn_count);
    s.set("high_risk_count", high_risk_count);
    s.set("wp486_clamped_total", wp486_clamped_total);
    s.set("lut_layers_count", lut_layers_count);
    s.set("elapsed_s", elapsed_s);
    if (!cache_status.empty() && cache_status != "disabled") {
        s.set("cache_status", cache_status);
        s.set("cache_fp32_hit", cache_fp32_hit);
        s.set("cache_reused_layers", cache_reused_layers);
    }
    return s;
}

JsonValue QuantReport::to_json() const {
    JsonValue j = JsonValue::object();
    j.set("quant_report_schema", schema_version);
    j.set("core_version", core_version);
    j.set("model_path", model_path);
    j.set("summary", summary_json());
    JsonValue larr = JsonValue::array();
    for (const auto& l : layers) larr.push_back(l.to_json());
    j.set("layers", std::move(larr));
    return j;
}

std::string QuantReport::to_markdown() const {
    std::ostringstream os;
    os << std::fixed << std::setprecision(2);
    os << "# ANF-Compiler Quantization Report\n\n";
    os << "## Global Summary\n\n";
    os << "| Metric | Value |\n";
    os << "| --- | --- |\n";
    os << "| Model | `" << (model_path.empty() ? "<in-memory>" : model_path) << "` |\n";
    os << "| Pipeline | `" << pipeline << "` |\n";
    os << "| Calibration | `" << calib_mode << "` (" << calib_samples << " sample(s)) |\n";
    os << "| Methods | Act: `" << act_method << "`";
    if (act_method == "percentile") os << " (p=" << percentile << "%)";
    os << ", Weight: `" << weight_method << "` |\n";
    os << "| Output SQNR / Cosine | **" << output_sqnr_db << " dB** / **" << std::setprecision(5)
       << output_cosine_sim << "** |\n";
    os << std::setprecision(2);
    os << "| Mean / Min Layer SQNR | " << mean_sqnr_db << " dB / " << min_sqnr_db
       << " dB (`" << worst_sqnr_layer << "`) |\n";
    os << "| Risk Breakdown | PASS: " << pass_count << " · WARN: " << warn_count
       << " · HIGH_RISK: " << high_risk_count << " |\n";
    os << "| WP486 Clamped Weights / LUT Layers | " << wp486_clamped_total << " / " << lut_layers_count << " |\n";
    os << "| Elapsed | " << elapsed_s << " s |\n";
    if (!cache_status.empty() && cache_status != "disabled") {
        os << "| Incremental Cache | `" << cache_status << "` (fp32_hit="
           << (cache_fp32_hit ? "true" : "false") << ", reused=" << cache_reused_layers
           << "/" << layers.size() << " layers) |\n";
    }
    os << "\n";

    os << "## Per-Layer Diagnostics\n\n";
    os << "| # | Layer | Op | Method | Scale | SQNR (dB) | Cosine | Clip% | Util% | Risk |\n";
    os << "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |\n";
    for (const auto& l : layers) {
        os << "| " << l.op_idx << " | `" << l.name << "` | " << l.op_type
           << " | " << l.method_used << (l.overridden ? "*" : "")
           << " | " << std::scientific << std::setprecision(3) << l.out_scale
           << std::fixed << std::setprecision(2)
           << " | " << l.sqnr_db
           << " | " << std::setprecision(4) << l.cosine_sim
           << std::setprecision(2)
           << " | " << (l.clip_rate * 100.0) << "%"
           << " | " << (l.dynamic_range_util * 100.0) << "%"
           << " | **" << l.risk_level << "** |\n";
    }
    if (sensitivity_scanned) {
        std::vector<const LayerQuantMetrics*> sens;
        for (const auto& l : layers) {
            if (l.has_sensitivity) sens.push_back(&l);
        }
        std::sort(sens.begin(), sens.end(), [](const LayerQuantMetrics* a, const LayerQuantMetrics* b) {
            return a->sensitivity_sqnr_db < b->sensitivity_sqnr_db;
        });
        os << "\n## Top-K Sensitive Layers (Isolation Scan)\n\n";
        os << "| Rank | # | Layer | Op | Isolated Out SQNR (dB) | Isolated Cosine | Suggestion |\n";
        os << "| ---: | ---: | --- | --- | ---: | ---: | --- |\n";
        size_t lim = std::min<size_t>(sens.size(), static_cast<size_t>(std::max(1, sensitivity_top_k)));
        for (size_t r = 0; r < lim; ++r) {
            const auto* l = sens[r];
            os << "| " << (r + 1) << " | " << l->op_idx << " | `" << l->name << "` | " << l->op_type
               << " | " << std::fixed << std::setprecision(2) << l->sensitivity_sqnr_db
               << " | " << std::setprecision(5) << l->sensitivity_cosine
               << " | " << l->suggestion << " |\n";
        }
    }
    return os.str();
}

void QuantReport::save_json(const std::string& path) const {
    std::ofstream ofs(path);
    if (!ofs) throw CompilerError("ANF_E_IO_WRITE", "Failed to write quant report JSON: " + path);
    ofs << to_json().dump(2) << '\n';
}

void QuantReport::save_markdown(const std::string& path) const {
    std::ofstream ofs(path);
    if (!ofs) throw CompilerError("ANF_E_IO_WRITE", "Failed to write quant report Markdown: " + path);
    ofs << to_markdown();
}

// =============================================================================
// Histogram-based PTQ activation threshold solvers
// =============================================================================

double solve_activation_scale_from_hist(const std::vector<uint64_t>& hist,
                                        double absmax,
                                        ActCalibMethod method,
                                        double percentile) {
    if (absmax <= 1e-12) return 1.0;
    if (method == ActCalibMethod::MinMax || hist.empty()) {
        return absmax / 127.0;
    }

    uint64_t total = 0;
    for (uint64_t c : hist) total += c;
    if (total == 0) return absmax / 127.0;

    const size_t bins = hist.size();
    const double bin_w = absmax / static_cast<double>(bins);

    if (method == ActCalibMethod::Percentile) {
        double p = std::max(50.0, std::min(100.0, percentile));
        if (p >= 100.0) return absmax / 127.0;
        double target = static_cast<double>(total) * (p / 100.0);
        uint64_t cum = 0;
        size_t chosen = bins - 1;
        for (size_t i = 0; i < bins; ++i) {
            cum += hist[i];
            if (static_cast<double>(cum) >= target) {
                chosen = i;
                break;
            }
        }
        double thresh = (static_cast<double>(chosen) + 1.0) * bin_w;
        return std::max(thresh / 127.0, 1e-10);
    }

    if (method == ActCalibMethod::MSE) {
        auto eval_thresh = [&](double thresh) -> double {
            double sc = std::max(thresh / 127.0, 1e-12);
            double err = 0.0;
            for (size_t i = 0; i < bins; ++i) {
                if (hist[i] == 0) continue;
                double c = (static_cast<double>(i) + 0.5) * bin_w;
                double q = rint_even(c / sc);
                if (q > 127.0) q = 127.0;
                double d = c - q * sc;
                err += static_cast<double>(hist[i]) * d * d;
            }
            return err;
        };

        double best_t = absmax;
        double best_err = eval_thresh(absmax);
        const int steps = 96;
        for (int k = 1; k < steps; ++k) {
            double frac = 0.25 + 0.75 * (static_cast<double>(k) / static_cast<double>(steps));
            double t = absmax * frac;
            double e = eval_thresh(t);
            if (e < best_err) {
                best_err = e;
                best_t = t;
            }
        }
        // Local refinement
        double delta = absmax * (0.75 / static_cast<double>(steps));
        for (int k = -4; k <= 4; ++k) {
            double t = std::max(absmax * 0.05, std::min(absmax, best_t + delta * 0.25 * k));
            double e = eval_thresh(t);
            if (e < best_err) {
                best_err = e;
                best_t = t;
            }
        }
        return std::max(best_t / 127.0, 1e-10);
    }

    // EntropyKL (TensorRT symmetric KL-divergence minimization over 127 quantized levels)
    // Exclude bin 0 (exact zeros from ReLU always quantize to 0 with zero error) so the
    // Dirac mass at zero does not distort KL bin-merging trade-offs.
    constexpr size_t kQuantBins = 127;
    if (bins <= kQuantBins + 1) return absmax / 127.0;

    uint64_t nz_total = 0;
    for (size_t i = 1; i < bins; ++i) nz_total += hist[i];
    if (nz_total < 256) return absmax / 127.0;

    std::vector<double> p_norm(bins, 0.0);
    double inv_tot = 1.0 / static_cast<double>(nz_total);
    for (size_t i = 1; i < bins; ++i) p_norm[i] = static_cast<double>(hist[i]) * inv_tot;

    std::vector<double> tail_sum(bins + 1, 0.0);
    for (size_t i = bins; i-- > 1;) tail_sum[i] = tail_sum[i + 1] + p_norm[i];

    size_t step = std::max<size_t>(1, bins / 256);
    double best_kl = std::numeric_limits<double>::infinity();
    size_t best_cutoff = bins;

    std::vector<double> q_bins(kQuantBins, 0.0);
    std::vector<double> expanded(bins, 0.0);

    std::vector<size_t> cutoffs;
    for (size_t cutoff = kQuantBins + 1; cutoff <= bins; cutoff += step) {
        cutoffs.push_back(cutoff);
    }
    if (cutoffs.empty() || cutoffs.back() != bins) {
        cutoffs.push_back(bins);
    }

    for (size_t cutoff : cutoffs) {
        double tail = (cutoff < bins) ? tail_sum[cutoff] : 0.0;
        if (tail > 0.05) continue;  // Never clip >5% of non-zero activation mass

        size_t span = cutoff - 1;  // bins [1..cutoff)
        std::fill(q_bins.begin(), q_bins.end(), 0.0);
        double slice = static_cast<double>(span) / static_cast<double>(kQuantBins);
        for (size_t q = 0; q < kQuantBins; ++q) {
            size_t b0 = 1 + static_cast<size_t>(std::floor(static_cast<double>(q) * slice));
            size_t b1 = 1 + static_cast<size_t>(std::floor(static_cast<double>(q + 1) * slice));
            if (q + 1 == kQuantBins) b1 = cutoff;
            double s = 0.0;
            for (size_t j = b0; j < b1; ++j) {
                s += (j + 1 == cutoff) ? (p_norm[j] + tail) : p_norm[j];
            }
            q_bins[q] = s;
        }

        // Expand quantized histogram back onto [1..cutoff)
        double q_sum = 0.0;
        for (size_t q = 0; q < kQuantBins; ++q) {
            size_t b0 = 1 + static_cast<size_t>(std::floor(static_cast<double>(q) * slice));
            size_t b1 = 1 + static_cast<size_t>(std::floor(static_cast<double>(q + 1) * slice));
            if (q + 1 == kQuantBins) b1 = cutoff;
            size_t nz = 0;
            for (size_t j = b0; j < b1; ++j) {
                double pj_supp = (j + 1 == cutoff) ? (p_norm[j] + tail) : p_norm[j];
                if (pj_supp > 0.0) ++nz;
            }
            double avg = (nz > 0) ? (q_bins[q] / static_cast<double>(nz)) : 0.0;
            for (size_t j = b0; j < b1; ++j) {
                double pj_supp = (j + 1 == cutoff) ? (p_norm[j] + tail) : p_norm[j];
                expanded[j] = (pj_supp > 0.0) ? avg : 0.0;
                q_sum += expanded[j];
            }
        }
        if (q_sum <= 1e-18) continue;

        double p_sum = 0.0;
        for (size_t j = 1; j < cutoff; ++j) p_sum += p_norm[j];
        double last_p = p_norm[cutoff - 1] + tail;
        p_sum += tail;
        if (p_sum <= 1e-18) continue;

        double kl = 0.0;
        const double eps = 1e-15;
        for (size_t j = 1; j < cutoff; ++j) {
            double pj = (j + 1 == cutoff) ? (last_p / p_sum) : (p_norm[j] / p_sum);
            if (pj <= 0.0) continue;
            double qj = expanded[j] / q_sum;
            if (qj < eps) qj = eps;
            kl += pj * std::log(pj / qj);
        }
        if (kl < best_kl) {
            best_kl = kl;
            best_cutoff = cutoff;
        }
    }

    double thresh = (static_cast<double>(best_cutoff) / static_cast<double>(bins)) * absmax;
    return std::max(thresh / 127.0, 1e-10);
}

// =============================================================================
// Shared Conv/ConvTranspose + BN Weight Folding & Unified QuantGraph Builder
// =============================================================================

FoldedConvWeights fold_conv_bn_weights(const onnx::Node& node,
                                       const onnx::Node* bn,
                                       const std::map<std::string, onnx::TensorData>& const_map) {
    int64_t group = node.get_int("group", 1);
    auto dil = node.get_ints("dilations", {1, 1});
    std::string auto_pad = node.get_string("auto_pad", "NOTSET");
    if (group != 1 || dil != std::vector<int64_t>{1, 1} ||
        (auto_pad != "NOTSET" && auto_pad != "VALID")) {
        throw CompilerError("ANF_E_CONV_GEOM", "Unsupported convolution geometry: " + node.name);
    }

    const auto& wt = const_map.at(node.inputs[1]);
    auto w = wt.to_double();
    bool transpose = (node.op_type == "ConvTranspose");
    int d0 = static_cast<int>(wt.dims[0]);
    int d1 = static_cast<int>(wt.dims[1]);
    int d2 = static_cast<int>(wt.dims[2]);
    int d3 = static_cast<int>(wt.dims[3]);
    int co = transpose ? d1 : d0;

    std::vector<double> b(co, 0.0);
    if (node.inputs.size() > 2 && !node.inputs[2].empty() && const_map.count(node.inputs[2])) {
        b = const_map.at(node.inputs[2]).to_double();
    }

    if (bn != nullptr) {
        auto gamma = const_map.at(bn->inputs[1]).to_double();
        auto beta  = const_map.at(bn->inputs[2]).to_double();
        auto mean  = const_map.at(bn->inputs[3]).to_double();
        auto var   = const_map.at(bn->inputs[4]).to_double();
        double eps = bn->get_float_as_double("epsilon", 1e-5);
        for (int c = 0; c < co; ++c) {
            double gain = gamma[c] / std::sqrt(var[c] + eps);
            b[c] = (b[c] - mean[c]) * gain + beta[c];
            if (transpose) {
                for (int ic = 0; ic < d0; ++ic) {
                    for (int hw = 0; hw < d2 * d3; ++hw) {
                        w[(static_cast<size_t>(ic) * d1 + c) * (d2 * d3) + hw] *= gain;
                    }
                }
            } else {
                for (int rem = 0; rem < d1 * d2 * d3; ++rem) {
                    w[static_cast<size_t>(c) * (d1 * d2 * d3) + rem] *= gain;
                }
            }
        }
    }

    auto st = node.get_ints("strides", {1, 1});
    auto pd = node.get_ints("pads", {0, 0, 0, 0});
    FoldedConvWeights out;
    out.pads = {static_cast<int>(pd[0]), static_cast<int>(pd[1]),
                static_cast<int>(pd.size() > 2 ? pd[2] : pd[0]),
                static_cast<int>(pd.size() > 3 ? pd[3] : pd[1])};
    out.sh = static_cast<int>(st[0]);
    out.sw = static_cast<int>(st[1]);

    if (transpose) {
        int block = d2;
        auto op = node.get_ints("output_padding");
        bool any_pad = (out.pads[0] || out.pads[1] || out.pads[2] || out.pads[3]);
        bool any_op = std::any_of(op.begin(), op.end(), [](int64_t v) { return v != 0; });
        if ((block != 1 && block != 2 && block != 4) || d3 != block ||
            out.sh != block || out.sw != block || any_pad || any_op ||
            node.find_attr("output_shape") != nullptr ||
            (block > 1 && (co % 16 != 0))) {
            throw CompilerError("ANF_E_CONVT", "ConvTranspose requires non-overlapping k=s=1/2/4 and no padding");
        }
        out.block = block;
        out.co_eff = block * block * co;
        out.ci = d0;
        out.kh = 1;
        out.kw = 1;
        out.w.resize(static_cast<size_t>(out.co_eff) * d0);
        for (int dy = 0; dy < block; ++dy) {
            for (int dx = 0; dx < block; ++dx) {
                for (int oc = 0; oc < co; ++oc) {
                    int r = ((dy * block + dx) * co) + oc;
                    for (int ic = 0; ic < d0; ++ic) {
                        out.w[static_cast<size_t>(r) * d0 + ic] =
                            w[((static_cast<size_t>(ic) * co + oc) * block + dy) * block + dx];
                    }
                }
            }
        }
        out.b.resize(out.co_eff);
        for (int t = 0; t < block * block; ++t) {
            for (int oc = 0; oc < co; ++oc) out.b[t * co + oc] = b[oc];
        }
        out.sh = 1;
        out.sw = 1;
    } else {
        out.block = 1;
        out.co_eff = d0;
        out.ci = d1;
        out.kh = d2;
        out.kw = d3;
        out.w = std::move(w);
        out.b = std::move(b);
    }
    return out;
}

QuantGraph build_quant_graph(const onnx::Model& model,
                             const std::map<std::string, std::vector<int64_t>>& shapes,
                             const std::string& pipeline_req) {
    const auto& graph = model.graph;
    auto const_map = graph.initializers;

    std::string effective = (pipeline_req.empty() || pipeline_req == "auto")
        ? detect_pipeline(model)
        : pipeline_req;

    QuantGraph qg;
    qg.pipeline = effective;

    std::set<std::string> output_set;
    for (const auto& o : graph.outputs) {
        qg.output_names.push_back(o.name);
        output_set.insert(o.name);
    }
    for (const auto& vi : graph.inputs) {
        if (!const_map.count(vi.name)) {
            qg.input_name = vi.name;
            break;
        }
    }
    if (qg.input_name.empty()) {
        throw CompilerError("ANF_E_ONNX_INPUT", "No graph input found");
    }
    qg.input_shape = shapes.at(qg.input_name);
    if (qg.input_shape.size() != 4 || qg.input_shape[0] != 1) {
        throw CompilerError("ANF_E_SHAPE", "Expected static batch-one 4D NCHW input");
    }

    // Collect Constant nodes before QDQ stripping
    for (const auto& n : graph.nodes) {
        if (n.op_type == "Constant") {
            auto* va = n.find_attr("value");
            if (va && !n.outputs.empty()) const_map[n.outputs[0]] = va->t;
        }
    }

    // Strip and validate QuantizeLinear / DequantizeLinear (QAT/QDQ ONNX import, M4)
    std::vector<onnx::Node> nodes;
    nodes.reserve(graph.nodes.size());
    std::map<std::string, std::string> act_alias;
    std::map<std::string, std::vector<double>> const_qdq_scales;
    std::map<std::string, std::string> output_redirect;

    auto resolve_act = [&](const std::string& name) -> std::string {
        std::string cur = name;
        while (act_alias.count(cur)) cur = act_alias.at(cur);
        return cur;
    };

    for (const auto& orig_n : graph.nodes) {
        if (orig_n.op_type == "QuantizeLinear" || orig_n.op_type == "DequantizeLinear") {
            qg.has_qdq = true;
            if (orig_n.inputs.size() < 2 || orig_n.outputs.empty()) {
                throw CompilerError("ANF_E_QDQ_FORMAT", "Malformed QDQ node: " + orig_n.name);
            }
            // Enforce strict symmetry (zero_point == 0) required by ANF-ISA v1
            if (orig_n.inputs.size() >= 3 && !orig_n.inputs[2].empty() && const_map.count(orig_n.inputs[2])) {
                auto zps = const_map.at(orig_n.inputs[2]).to_double();
                for (double z : zps) {
                    if (z != 0.0) {
                        throw CompilerError(
                            "ANF_E_QDQ_ASYMMETRIC",
                            "QDQ node '" + orig_n.name + "' (" + orig_n.op_type +
                                ") has non-zero zero_point=" + std::to_string(z) +
                                "; ANF-ISA v1 requires symmetric INT8 (zero_point == 0)");
                    }
                }
            }
            if (!const_map.count(orig_n.inputs[1])) {
                throw CompilerError("ANF_E_QDQ_FORMAT", "Missing constant scale tensor for QDQ node: " + orig_n.name);
            }
            auto scales = const_map.at(orig_n.inputs[1]).to_double();
            for (double sc : scales) {
                if (!(sc > 0.0) || !std::isfinite(sc)) {
                    throw CompilerError("ANF_E_QDQ_FORMAT", "Non-positive QDQ scale at node: " + orig_n.name);
                }
            }

            std::string src = resolve_act(orig_n.inputs[0]);
            std::string out_n = orig_n.outputs[0];
            if (const_map.count(src)) {
                const auto& st = const_map.at(src);
                if (orig_n.op_type == "DequantizeLinear" &&
                    (st.data_type == onnx::DataType::INT8 ||
                     st.data_type == onnx::DataType::UINT8 ||
                     st.data_type == onnx::DataType::INT32)) {
                    auto vals = st.to_double();
                    int axis = static_cast<int>(orig_n.get_int("axis", 0));
                    if (axis < 0) axis += static_cast<int>(st.dims.size());
                    std::vector<double> dq(vals.size(), 0.0);
                    if (scales.size() == 1) {
                        for (size_t k = 0; k < vals.size(); ++k) dq[k] = vals[k] * scales[0];
                    } else if (!st.dims.empty() && axis >= 0 && axis < static_cast<int>(st.dims.size())) {
                        size_t inner = 1;
                        for (size_t d = static_cast<size_t>(axis) + 1; d < st.dims.size(); ++d) {
                            inner *= static_cast<size_t>(st.dims[d]);
                        }
                        size_t dim_ax = static_cast<size_t>(st.dims[axis]);
                        for (size_t k = 0; k < vals.size(); ++k) {
                            size_t ch = (k / inner) % dim_ax;
                            dq[k] = vals[k] * scales[ch % scales.size()];
                        }
                    } else {
                        for (size_t k = 0; k < vals.size(); ++k) dq[k] = vals[k] * scales[0];
                    }
                    onnx::TensorData td;
                    td.name = out_n;
                    td.data_type = onnx::DataType::DOUBLE;
                    td.dims = st.dims;
                    td.raw_bytes.resize(dq.size() * sizeof(double));
                    std::memcpy(td.raw_bytes.data(), dq.data(), td.raw_bytes.size());
                    const_map[out_n] = std::move(td);
                } else {
                    const_map[out_n] = st;
                    const_map[out_n].name = out_n;
                }
                const_qdq_scales[out_n] = scales;
            } else {
                act_alias[out_n] = src;
                qg.qdq_act_scales[src] = scales[0];
                qg.qdq_act_scales[out_n] = scales[0];
                if (output_set.count(out_n)) {
                    output_redirect[src] = out_n;
                }
            }
            continue;
        }
        onnx::Node n = orig_n;
        for (auto& inp : n.inputs) {
            if (!inp.empty() && !const_map.count(inp)) inp = resolve_act(inp);
        }
        nodes.push_back(std::move(n));
    }

    if (!output_redirect.empty()) {
        for (auto& n : nodes) {
            for (auto& o : n.outputs) {
                if (output_redirect.count(o)) o = output_redirect.at(o);
            }
            for (auto& inp : n.inputs) {
                if (output_redirect.count(inp)) inp = output_redirect.at(inp);
            }
        }
        for (const auto& kv : output_redirect) {
            if (qg.qdq_act_scales.count(kv.first)) {
                qg.qdq_act_scales[kv.second] = qg.qdq_act_scales.at(kv.first);
            }
        }
    }

    std::map<std::string, std::vector<size_t>> raw_consumers;
    for (size_t i = 0; i < nodes.size(); ++i) {
        for (const auto& k : nodes[i].inputs) raw_consumers[k].push_back(i);
    }

    auto following_raw = [&](const std::string& key) -> int {
        auto it = raw_consumers.find(key);
        if (it != raw_consumers.end() && it->second.size() == 1 && !output_set.count(key)) {
            return static_cast<int>(it->second[0]);
        }
        return -1;
    };

    // Track logical HWC shape of every produced tensor (handling Alias/Flatten/Reshape cleanly)
    std::map<std::string, std::array<int, 3>> hwc_map;
    hwc_map[qg.input_name] = {
        static_cast<int>(qg.input_shape[2]),
        static_cast<int>(qg.input_shape[3]),
        static_cast<int>(qg.input_shape[1]),
    };

    auto lookup_hwc = [&](const std::string& name) -> std::array<int, 3> {
        auto it = hwc_map.find(name);
        if (it != hwc_map.end()) return it->second;
        const auto& d = shapes.at(name);
        if (d.size() == 4) return {static_cast<int>(d[2]), static_cast<int>(d[3]), static_cast<int>(d[1])};
        if (d.size() == 2) return {1, 1, static_cast<int>(d[1])};
        throw CompilerError("ANF_E_SHAPE", "Unsupported tensor rank for " + name);
    };

    std::set<size_t> skip;
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (skip.count(i) || nodes[i].op_type == "Constant") continue;
        const auto& node = nodes[i];
        const std::string& op_type = node.op_type;
        std::string out_name = node.outputs.empty() ? "" : node.outputs[0];
        std::string node_label = node.name.empty() ? (op_type + "_" + std::to_string(qg.ops.size())) : node.name;

        if (op_type == "Conv" || op_type == "ConvTranspose") {
            const onnx::Node* bn = nullptr;
            int j = following_raw(out_name);
            if (j >= 0 && nodes[j].op_type == "BatchNormalization") {
                bn = &nodes[j];
                if (bn->get_int("training_mode", 0)) {
                    throw CompilerError("ANF_E_BN_TRAIN", "Training mode BatchNormalization unsupported");
                }
                skip.insert(static_cast<size_t>(j));
                out_name = bn->outputs[0];
            }
            j = following_raw(out_name);
            bool has_act = false;
            std::string act_kind;
            double act_alpha = 0.01;
            if (j >= 0) {
                const auto& an = nodes[j];
                if (an.op_type == "Relu" || an.op_type == "Sigmoid" ||
                    an.op_type == "HardSwish" || an.op_type == "LeakyRelu" ||
                    an.op_type == "SiLU") {
                    has_act = true;
                    act_kind = an.op_type;
                    if (act_kind != "Relu") act_alpha = an.get_float_as_double("alpha", 0.01);
                    skip.insert(static_cast<size_t>(j));
                    out_name = an.outputs[0];
                }
            }
            if (!has_act && raw_consumers[out_name].size() == 2 && !output_set.count(out_name)) {
                auto u = raw_consumers[out_name][0];
                auto z = raw_consumers[out_name][1];
                if (u > z) std::swap(u, z);
                if (nodes[u].op_type == "Sigmoid" && nodes[z].op_type == "Mul" &&
                    following_raw(nodes[u].outputs[0]) == static_cast<int>(z)) {
                    std::set<std::string> mul_in(nodes[z].inputs.begin(), nodes[z].inputs.end());
                    if (mul_in == std::set<std::string>{out_name, nodes[u].outputs[0]}) {
                        has_act = true;
                        act_kind = "SiLU";
                        act_alpha = 0.0;
                        skip.insert(u);
                        skip.insert(z);
                        out_name = nodes[z].outputs[0];
                    }
                }
            }

            QuantGraphOp op;
            op.idx = static_cast<int>(qg.ops.size());
            op.kind = op_type;
            op.name = node_label;
            op.out_name = out_name;
            op.inputs = {node.inputs[0]};
            op.folded = fold_conv_bn_weights(node, bn, const_map);
            op.has_bn = (bn != nullptr);
            op.has_act = has_act;
            op.act_kind = act_kind;
            op.act_alpha = act_alpha;
            op.relu = (has_act && act_kind == "Relu");

            auto [ih, iw, ic] = lookup_hwc(node.inputs[0]);
            (void)ic;
            int ho = (ih + op.folded.pads[0] + op.folded.pads[2] - op.folded.kh) / op.folded.sh + 1;
            int wo = (iw + op.folded.pads[1] + op.folded.pads[3] - op.folded.kw) / op.folded.sw + 1;
            op.out_h = ho * op.folded.block;
            op.out_w = wo * op.folded.block;
            op.out_c = op.folded.co_eff / (op.folded.block * op.folded.block);
            if (const_qdq_scales.count(node.inputs[1])) {
                const auto& ws = const_qdq_scales.at(node.inputs[1]);
                std::vector<double> expanded(op.folded.co_eff, ws[0]);
                if (static_cast<int>(ws.size()) == op.folded.co_eff) {
                    expanded = ws;
                } else if (op.folded.block > 1 && static_cast<int>(ws.size()) == op.out_c) {
                    for (int t = 0; t < op.folded.block * op.folded.block; ++t) {
                        for (int oc = 0; oc < op.out_c; ++oc) expanded[t * op.out_c + oc] = ws[oc];
                    }
                }
                if (op.has_bn && bn != nullptr) {
                    auto gamma = const_map.at(bn->inputs[1]).to_double();
                    auto var = const_map.at(bn->inputs[4]).to_double();
                    double eps = bn->get_float_as_double("epsilon", 1e-5);
                    for (int oc = 0; oc < op.folded.co_eff; ++oc) {
                        size_t gidx = static_cast<size_t>(oc) % gamma.size();
                        double g = std::fabs(gamma[gidx] / std::sqrt(std::max(var[gidx] + eps, 1e-12)));
                        if (g > 0.0 && std::isfinite(g)) expanded[static_cast<size_t>(oc)] *= g;
                    }
                }
                qg.qdq_weight_scales[op.idx] = std::move(expanded);
            }
            hwc_map[out_name] = {op.out_h, op.out_w, op.out_c};
            qg.ops.push_back(std::move(op));
        } else if (op_type == "Gemm") {
            auto [ih, iw, ic] = lookup_hwc(node.inputs[0]);
            auto wf = const_map.at(node.inputs[1]).to_double();
            auto wd = const_map.at(node.inputs[1]).dims;
            int rows = static_cast<int>(wd[0]), cols = static_cast<int>(wd[1]);
            if (!node.get_int("transB", 0)) {
                std::vector<double> wt(wf.size());
                for (int r = 0; r < rows; ++r) {
                    for (int c = 0; c < cols; ++c) {
                        wt[static_cast<size_t>(c) * rows + r] = wf[static_cast<size_t>(r) * cols + c];
                    }
                }
                wf = std::move(wt);
                std::swap(rows, cols);
            }
            int co = rows, ci_flat = cols;
            if (ih * iw * ic != ci_flat) {
                throw CompilerError("ANF_E_GEMM_SHAPE", "Gemm input element count does not match weight matrix");
            }
            if (ih > 63 || iw > 63) {
                throw CompilerError("ANF_E_GEMM_SHAPE", "Gemm spatial dims exceed ANF-ISA 6-bit kernel field");
            }
            std::vector<double> b(co, 0.0);
            if (node.inputs.size() > 2 && !node.inputs[2].empty() && const_map.count(node.inputs[2])) {
                b = const_map.at(node.inputs[2]).to_double();
            }

            QuantGraphOp op;
            op.idx = static_cast<int>(qg.ops.size());
            op.kind = "Gemm";
            op.name = node_label;
            op.out_name = out_name;
            op.inputs = {node.inputs[0]};
            op.folded.w = std::move(wf);
            op.folded.b = std::move(b);
            op.folded.co_eff = co;
            op.folded.ci = ic;
            op.folded.kh = ih;
            op.folded.kw = iw;
            op.folded.sh = 1;
            op.folded.sw = 1;
            op.folded.pads = {0, 0, 0, 0};
            op.folded.block = 1;
            op.out_h = 1;
            op.out_w = 1;
            op.out_c = co;
            if (const_qdq_scales.count(node.inputs[1])) {
                const auto& ws = const_qdq_scales.at(node.inputs[1]);
                std::vector<double> expanded(co, ws[0]);
                if (static_cast<int>(ws.size()) == co) expanded = ws;
                qg.qdq_weight_scales[op.idx] = std::move(expanded);
            }
            hwc_map[out_name] = {1, 1, co};
            qg.ops.push_back(std::move(op));
        } else if (op_type == "Add") {
            bool do_relu = false;
            int j = following_raw(out_name);
            if (j >= 0 && nodes[j].op_type == "Relu") {
                skip.insert(static_cast<size_t>(j));
                out_name = nodes[j].outputs[0];
                do_relu = true;
            }
            auto [ih, iw, ic] = lookup_hwc(node.inputs[0]);
            QuantGraphOp op;
            op.idx = static_cast<int>(qg.ops.size());
            op.kind = "Add";
            op.name = node_label;
            op.out_name = out_name;
            op.inputs = {node.inputs[0], node.inputs[1]};
            op.relu = do_relu;
            op.has_act = do_relu;
            op.act_kind = do_relu ? "Relu" : "";
            op.out_h = ih;
            op.out_w = iw;
            op.out_c = ic;
            hwc_map[out_name] = {ih, iw, ic};
            qg.ops.push_back(std::move(op));
        } else if (op_type == "Concat") {
            int64_t axis = node.get_int("axis", 0);
            if (axis != 1 && axis != -3) throw CompilerError("ANF_E_CONCAT", "Concat axis must be channel");
            auto [ch, cw, c0] = lookup_hwc(node.inputs[0]);
            (void)c0;
            int cc = 0;
            for (const auto& k : node.inputs) {
                auto [h, w, c] = lookup_hwc(k);
                if (h != ch || w != cw || (c % 16) != 0) {
                    throw CompilerError("ANF_E_CONCAT", "Concat requires equal H,W and 16-aligned channels");
                }
                cc += c;
            }
            QuantGraphOp op;
            op.idx = static_cast<int>(qg.ops.size());
            op.kind = "Concat";
            op.name = node_label;
            op.out_name = out_name;
            op.inputs = node.inputs;
            op.out_h = ch;
            op.out_w = cw;
            op.out_c = cc;
            hwc_map[out_name] = {ch, cw, cc};
            qg.ops.push_back(std::move(op));
        } else if (op_type == "MaxPool" || op_type == "AveragePool") {
            auto [ih, iw, ic] = lookup_hwc(node.inputs[0]);
            auto ks = node.get_ints("kernel_shape", {2, 2});
            auto st = node.get_ints("strides", {1, 1});
            auto pd = node.get_ints("pads", {0, 0, 0, 0});
            int kh = static_cast<int>(ks[0]), kw = static_cast<int>(ks[1]);
            int sh = static_cast<int>(st[0]), sw = static_cast<int>(st[1]);
            int pt = static_cast<int>(pd[0]), pl = static_cast<int>(pd[1]);
            int pb = static_cast<int>(pd.size() > 2 ? pd[2] : pt);
            int pr = static_cast<int>(pd.size() > 3 ? pd[3] : pl);
            int ho = (ih + pt + pb - kh) / sh + 1;
            int wo = (iw + pl + pr - kw) / sw + 1;
            QuantGraphOp op;
            op.idx = static_cast<int>(qg.ops.size());
            op.kind = (op_type == "MaxPool") ? "MaxPool" : "AvgPool";
            op.name = node_label;
            op.out_name = out_name;
            op.inputs = {node.inputs[0]};
            op.kh = kh; op.kw = kw; op.sh = sh; op.sw = sw;
            op.pt = pt; op.pl = pl; op.pb = pb; op.pr = pr;
            op.out_h = ho; op.out_w = wo; op.out_c = ic;
            hwc_map[out_name] = {ho, wo, ic};
            qg.ops.push_back(std::move(op));
        } else if (op_type == "GlobalAveragePool") {
            auto [ih, iw, ic] = lookup_hwc(node.inputs[0]);
            QuantGraphOp op;
            op.idx = static_cast<int>(qg.ops.size());
            op.kind = "GAP";
            op.name = node_label;
            op.out_name = out_name;
            op.inputs = {node.inputs[0]};
            op.kh = ih; op.kw = iw; op.sh = ih; op.sw = iw;
            op.out_h = 1; op.out_w = 1; op.out_c = ic;
            hwc_map[out_name] = {1, 1, ic};
            qg.ops.push_back(std::move(op));
        } else if (op_type == "Resize") {
            auto [ih, iw, ic] = lookup_hwc(node.inputs[0]);
            const auto& od = shapes.at(out_name);
            int oh = static_cast<int>(od[2]), ow = static_cast<int>(od[3]), oc = static_cast<int>(od[1]);
            QuantGraphOp op;
            op.idx = static_cast<int>(qg.ops.size());
            op.kind = "Resize";
            op.name = node_label;
            op.out_name = out_name;
            op.inputs = {node.inputs[0]};
            op.sy = oh / ih;
            op.sx = ow / iw;
            op.out_h = oh; op.out_w = ow; op.out_c = oc;
            hwc_map[out_name] = {oh, ow, oc};
            qg.ops.push_back(std::move(op));
        } else if (op_type == "Split") {
            auto [ih, iw, ic] = lookup_hwc(node.inputs[0]);
            (void)ic;
            QuantGraphOp op;
            op.idx = static_cast<int>(qg.ops.size());
            op.kind = "Split";
            op.name = node_label;
            op.out_name = node.outputs[0];
            op.inputs = {node.inputs[0]};
            int off = 0;
            for (const auto& ok : node.outputs) {
                const auto& od = shapes.at(ok);
                int cnt = static_cast<int>(od[1]);
                if (off % 16 != 0) throw CompilerError("ANF_E_SPLIT", "Split requires 16-aligned channel offsets");
                op.split_outs.push_back({ok, off, cnt});
                hwc_map[ok] = {ih, iw, cnt};
                off += cnt;
            }
            op.out_h = ih; op.out_w = iw; op.out_c = off;
            qg.ops.push_back(std::move(op));
        } else if (op_type == "Flatten" || op_type == "Reshape") {
            auto in_hwc = lookup_hwc(node.inputs[0]);
            QuantGraphOp op;
            op.idx = static_cast<int>(qg.ops.size());
            op.kind = "Alias";
            op.name = node_label;
            op.out_name = out_name;
            op.inputs = {node.inputs[0]};
            op.out_h = in_hwc[0];
            op.out_w = in_hwc[1];
            op.out_c = in_hwc[2];
            hwc_map[out_name] = in_hwc;
            qg.ops.push_back(std::move(op));
        } else {
            throw CompilerError("ANF_E_UNSUPPORTED_OP", "Unsupported op in quant graph: " + op_type);
        }
    }

    return qg;
}

// Cross-Layer Equalization (Nagel et al. ICCV 2019):
// Equalizes channel weight ranges across consecutive single-consumer Conv pairs
// separated by positively scale-equivariant activations (None / Relu / LeakyRelu).
void apply_cross_layer_equalization(QuantGraph& qg) {
    std::map<std::string, std::vector<size_t>> consumers;
    for (size_t i = 0; i < qg.ops.size(); ++i) {
        for (const auto& inp : qg.ops[i].inputs) consumers[inp].push_back(i);
    }
    std::set<std::string> out_set(qg.output_names.begin(), qg.output_names.end());

    auto is_scale_equivariant = [](const QuantGraphOp& op) -> bool {
        if (!op.has_act) return true;
        return op.act_kind == "Relu" || op.act_kind == "LeakyRelu";
    };

    for (int iter = 0; iter < 4; ++iter) {
        double max_ratio_diff = 0.0;
        for (size_t i = 0; i < qg.ops.size(); ++i) {
            auto& op1 = qg.ops[i];
            if (op1.kind != "Conv" || op1.folded.block != 1) continue;
            if (!is_scale_equivariant(op1) || out_set.count(op1.out_name)) continue;

            // Follow through optional MaxPool/AvgPool/Resize if single-consumer
            std::string cur_out = op1.out_name;
            size_t next_idx = std::string::npos;
            for (int hops = 0; hops < 2; ++hops) {
                auto it = consumers.find(cur_out);
                if (it == consumers.end() || it->second.size() != 1) break;
                size_t cand = it->second[0];
                const auto& cop = qg.ops[cand];
                if (cop.kind == "Conv" && cop.folded.block == 1 && cop.folded.ci == op1.folded.co_eff) {
                    next_idx = cand;
                    break;
                }
                if ((cop.kind == "MaxPool" || cop.kind == "AvgPool" || cop.kind == "Resize") &&
                    !out_set.count(cop.out_name)) {
                    cur_out = cop.out_name;
                    continue;
                }
                break;
            }
            if (next_idx == std::string::npos) continue;

            auto& op2 = qg.ops[next_idx];
            auto& f1 = op1.folded;
            auto& f2 = op2.folded;
            int C = f1.co_eff;
            size_t k1 = static_cast<size_t>(f1.ci) * f1.kh * f1.kw;
            size_t k2_hw = static_cast<size_t>(f2.kh) * f2.kw;

            for (int c = 0; c < C; ++c) {
                double r1 = 0.0;
                const double* w1_c = f1.w.data() + static_cast<size_t>(c) * k1;
                for (size_t k = 0; k < k1; ++k) {
                    double v = std::fabs(w1_c[k]);
                    if (v > r1) r1 = v;
                }
                double r2 = 0.0;
                for (int oc2 = 0; oc2 < f2.co_eff; ++oc2) {
                    const double* w2_oc_c = f2.w.data() +
                        (static_cast<size_t>(oc2) * f2.ci + c) * k2_hw;
                    for (size_t k = 0; k < k2_hw; ++k) {
                        double v = std::fabs(w2_oc_c[k]);
                        if (v > r2) r2 = v;
                    }
                }
                if (r1 <= 1e-6 || r2 <= 1e-6) continue;
                double s = std::sqrt(r1 / r2);
                s = std::max(0.1, std::min(10.0, s));
                double diff = std::fabs(s - 1.0);
                if (diff < 1e-4) continue;
                if (diff > max_ratio_diff) max_ratio_diff = diff;

                double inv_s = 1.0 / s;
                double* w1_mut = f1.w.data() + static_cast<size_t>(c) * k1;
                for (size_t k = 0; k < k1; ++k) w1_mut[k] *= inv_s;
                f1.b[c] *= inv_s;

                for (int oc2 = 0; oc2 < f2.co_eff; ++oc2) {
                    double* w2_mut = f2.w.data() +
                        (static_cast<size_t>(oc2) * f2.ci + c) * k2_hw;
                    for (size_t k = 0; k < k2_hw; ++k) w2_mut[k] *= s;
                }
            }
        }
        if (max_ratio_diff < 1e-3) break;
    }
}

TensorI8 quantize_f32_tensor_sym(const TensorF32& t, double scale) {
    TensorI8 out;
    out.h = t.h;
    out.w = t.w;
    out.c = t.c;
    out.data.resize(t.data.size());
    double inv = (std::isfinite(scale) && scale > 1e-12) ? (1.0 / scale) : 1.0;
    for (size_t i = 0; i < t.data.size(); ++i) {
        double v = static_cast<double>(t.data[i]) * inv;
        if (!std::isfinite(v)) {
            out.data[i] = 0;
            continue;
        }
        double q = rint_even(std::max(-128.0, std::min(127.0, v)));
        out.data[i] = clamp_i8_val(static_cast<int64_t>(q), false);
    }
    return out;
}

TensorF32 dequantize_i8_tensor(const TensorI8& q, double scale) {
    TensorF32 out;
    out.h = q.h;
    out.w = q.w;
    out.c = q.c;
    out.data.resize(q.data.size());
    for (size_t i = 0; i < q.data.size(); ++i) {
        out.data[i] = static_cast<float>(static_cast<double>(q.data[i]) * scale);
    }
    return out;
}

// Compute exact per-channel pre-activation output mean drift (FP32 - quantized INT32*ws*xs) on a single sample.
void accumulate_conv_bias_drift(const TensorF32& fp_in,
                                const TensorF32& fp_pre,
                                double x_scale,
                                const QuantGraphOp& op,
                                const std::vector<int8_t>& qw_ohwi,
                                const QuantConvSolved& sc,
                                std::vector<double>& drift_sum,
                                uint64_t& spatial_cnt) {
    const auto& fw = op.folded;
    auto qx = quantize_f32_tensor_sym(fp_in, x_scale);
    int h_out = fp_pre.h;
    int w_out = fp_pre.w;
    int co = fw.co_eff;
    int ci = fw.ci;
    int kh = fw.kh;
    int kw = fw.kw;
    int sh = fw.sh;
    int sw = fw.sw;
    int pt = fw.pads[0];
    int pl = fw.pads[1];

    for (int oy = 0; oy < h_out; ++oy) {
        for (int ox = 0; ox < w_out; ++ox) {
            const float* fp_px = fp_pre.data.data() + (static_cast<size_t>(oy) * w_out + ox) * co;
            for (int oc = 0; oc < co; ++oc) {
                int64_t acc = static_cast<int64_t>(sc.bias_i32[oc]);
                const int8_t* w_oc = qw_ohwi.data() + static_cast<size_t>(oc) * kh * kw * ci;
                for (int ky = 0; ky < kh; ++ky) {
                    int iy = oy * sh + ky - pt;
                    if (iy < 0 || iy >= qx.h) continue;
                    for (int kx = 0; kx < kw; ++kx) {
                        int ix = ox * sw + kx - pl;
                        if (ix < 0 || ix >= qx.w) continue;
                        const int8_t* xp = qx.data.data() + (static_cast<size_t>(iy) * qx.w + ix) * ci;
                        const int8_t* wp = w_oc + (static_cast<size_t>(ky) * kw + kx) * ci;
                        for (int ic = 0; ic < ci; ++ic) {
                            acc += static_cast<int64_t>(xp[ic]) * static_cast<int64_t>(wp[ic]);
                        }
                    }
                }
                double dq_pre = static_cast<double>(acc) * sc.weight_scales[oc] * x_scale;
                drift_sum[oc] += static_cast<double>(fp_px[oc]) - dq_pre;
            }
        }
    }
    spatial_cnt += static_cast<uint64_t>(h_out) * static_cast<uint64_t>(w_out);
}

QuantConvSolved reconstruct_solved_conv(const QuantGraphOp& op, const QuantLayerProfile& lp) {
    const auto& fw = op.folded;
    int co = fw.co_eff, ci = fw.ci, kh = fw.kh, kw = fw.kw;
    size_t klen = static_cast<size_t>(ci) * kh * kw;

    if (static_cast<int>(lp.weight_scales.size()) != co ||
        static_cast<int>(lp.scales_u8.size()) != co ||
        static_cast<int>(lp.bias_i32.size()) != co ||
        lp.shift < 0 || lp.shift > 40) {
        throw CompilerError("ANF_E_QUANT_PROFILE",
                            "Incompatible quant_profile conv parameters for layer '" + op.name + "'");
    }

    QuantConvSolved solved;
    solved.qw.assign(static_cast<size_t>(co) * klen, 0);
    solved.bias_i32 = lp.bias_i32;
    solved.scales_u8 = lp.scales_u8;
    solved.weight_scales = lp.weight_scales;
    solved.shift = lp.shift;
    solved.pre_act_scale = lp.pre_act_scale;
    solved.out_scale = lp.out_scale;
    solved.use_lut = lp.use_lut;
    solved.lut = lp.lut;

    int wp486_clamped = 0;
    for (int oc = 0; oc < co; ++oc) {
        double s = solved.weight_scales[oc];
        const double* w_oc = fw.w.data() + static_cast<size_t>(oc) * klen;
        int8_t* qw_oc = solved.qw.data() + static_cast<size_t>(oc) * klen;
        for (size_t k = 0; k < klen; ++k) {
            double q = rint_even(w_oc[k] / s);
            if (q < -127.0) {
                wp486_clamped++;
                q = -127.0;
            } else if (q > 127.0) {
                q = 127.0;
            }
            qw_oc[k] = static_cast<int8_t>(q);
        }
    }
    solved.wp486_clamped = wp486_clamped;
    return solved;
}

void finalize_report_summary(QuantReport& rep,
                             const QuantGraph& qg,
                             const std::set<std::string>& out_set,
                             double elapsed_s) {
    double sum_sqnr = 0.0;
    double min_sqnr = std::numeric_limits<double>::infinity();
    double sum_cos = 0.0;
    double min_cos = std::numeric_limits<double>::infinity();
    double out_sqnr_sum = 0.0;
    double out_cos_sum = 0.0;
    int out_layer_cnt = 0;

    rep.worst_sqnr_layer.clear();
    rep.pass_count = 0;
    rep.warn_count = 0;
    rep.high_risk_count = 0;
    rep.wp486_clamped_total = 0;
    rep.lut_layers_count = 0;

    for (const auto& m : rep.layers) {
        sum_sqnr += m.sqnr_db;
        sum_cos += m.cosine_sim;
        if (m.sqnr_db < min_sqnr) {
            min_sqnr = m.sqnr_db;
            rep.worst_sqnr_layer = m.name;
        }
        if (m.cosine_sim < min_cos) min_cos = m.cosine_sim;
        if (m.risk_level == "HIGH_RISK") rep.high_risk_count++;
        else if (m.risk_level == "WARN") rep.warn_count++;
        else rep.pass_count++;

        rep.wp486_clamped_total += m.wp486_clamped_count;
        if (m.uses_lut) rep.lut_layers_count++;

        if (out_set.count(m.out_name)) {
            out_sqnr_sum += m.sqnr_db;
            out_cos_sum += m.cosine_sim;
            out_layer_cnt++;
        }
    }

    if (!rep.layers.empty()) {
        rep.mean_sqnr_db = sum_sqnr / static_cast<double>(rep.layers.size());
        rep.min_sqnr_db = min_sqnr;
        rep.mean_cosine_sim = sum_cos / static_cast<double>(rep.layers.size());
        rep.min_cosine_sim = min_cos;
    }
    if (out_layer_cnt > 0) {
        rep.output_sqnr_db = out_sqnr_sum / static_cast<double>(out_layer_cnt);
        rep.output_cosine_sim = out_cos_sum / static_cast<double>(out_layer_cnt);
    } else if (!rep.layers.empty()) {
        rep.output_sqnr_db = rep.layers.back().sqnr_db;
        rep.output_cosine_sim = rep.layers.back().cosine_sim;
    }
    (void)qg;
    rep.elapsed_s = elapsed_s;
}

// =============================================================================
// Unified Quantization Execution (Calibration + INT8 Simulation + Report)
// =============================================================================

QuantExecutionResult run_quantization(
    const onnx::Model& model,
    const std::map<std::string, std::vector<int64_t>>& shapes,
    const QuantConfig& cfg,
    const std::string& model_path,
    const QuantProfile* frozen_profile,
    const EventCallback& on_event,
    bool need_sample0_tensors) {
    auto t0 = std::chrono::steady_clock::now();

    std::string effective_pipe = (cfg.pipeline.empty() || cfg.pipeline == "auto")
        ? detect_pipeline(model)
        : cfg.pipeline;
    validate_compatibility_or_throw(model, effective_pipe);

    QuantGraph qg = build_quant_graph(model, shapes, effective_pipe);
    if (frozen_profile != nullptr && cfg.cle && !frozen_profile->config.cle) {
        throw CompilerError("ANF_E_QUANT_CONFLICT",
                            "--cle conflicts with frozen quant_profile.json (profile was built with cle=false)");
    }
    bool use_cle = (frozen_profile != nullptr) ? frozen_profile->config.cle : cfg.cle;
    if (qg.has_qdq && use_cle) {
        throw CompilerError("ANF_E_QUANT_CONFLICT",
                            "Cross-layer equalization (--cle) cannot be applied to a QDQ-quantized model");
    }
    if (use_cle) {
        emit_q_progress(on_event, "cle", 10, "log.stage.quantize");
        apply_cross_layer_equalization(qg);
    }
    uint32_t fb_seed = (effective_pipe == "classification") ? 42u : 31u;
    double fb_std = (effective_pipe == "classification") ? 0.5 : 1.0;

    auto ds = load_calibration_dataset(cfg.calib_path, qg.input_shape, cfg.max_samples, fb_seed, fb_std);
    const size_t n_samples = ds.samples.size();
    const int in_c = static_cast<int>(qg.input_shape[1]);
    const int in_h = static_cast<int>(qg.input_shape[2]);
    const int in_w = static_cast<int>(qg.input_shape[3]);

    // Precompute OHWI double weights for fast FP32 Conv evaluation
    std::map<int, std::vector<double>> fp_weights_ohwi;
    for (const auto& op : qg.ops) {
        if (op.kind == "Conv" || op.kind == "ConvTranspose" || op.kind == "Gemm") {
            fp_weights_ohwi[op.idx] = reorder_oihw_to_ohwi_f64(
                op.folded.w, op.folded.co_eff, op.folded.ci, op.folded.kh, op.folded.kw);
        }
    }

    // Resolve per-layer policy & check whether any non-MinMax histogram collection is required
    std::vector<EffectiveLayerPolicy> policies(qg.ops.size());
    bool need_hist = (cfg.act_method != ActCalibMethod::MinMax);
    for (size_t i = 0; i < qg.ops.size(); ++i) {
        policies[i] = resolve_layer_policy(cfg, qg.ops[i]);
        if (policies[i].act_method != ActCalibMethod::MinMax) need_hist = true;
    }
    if (frozen_profile != nullptr) need_hist = false;

    auto run_fp32_sample = [&](size_t s_idx,
                               const std::function<void(const TensorF32&)>& on_input,
                               const std::function<void(const QuantGraphOp&, const TensorF32*, const TensorF32&)>& on_op) {
        std::map<std::string, TensorF32> live;
        TensorF32 x0 = nchw_to_nhwc_f32(ds.samples[s_idx].nchw, in_c, in_h, in_w);
        if (on_input) on_input(x0);
        live[qg.input_name] = std::move(x0);

        // Compute tensor last-use map for immediate cleanup
        std::map<std::string, int> t_lu;
        for (size_t oi = 0; oi < qg.ops.size(); ++oi) {
            for (const auto& inp : qg.ops[oi].inputs) t_lu[inp] = static_cast<int>(oi);
        }
        for (const auto& o : qg.output_names) t_lu[o] = static_cast<int>(qg.ops.size());

        for (size_t oi = 0; oi < qg.ops.size(); ++oi) {
            const auto& op = qg.ops[oi];
            if (op.kind == "Conv" || op.kind == "ConvTranspose" || op.kind == "Gemm") {
                const auto& xin = live.at(op.inputs[0]);
                auto [pre, post] = eval_fp32_conv(xin, op, fp_weights_ohwi.at(op.idx));
                if (on_op) on_op(op, &pre, post);
                live[op.out_name] = std::move(post);
            } else if (op.kind == "Add") {
                const auto& a = live.at(op.inputs[0]);
                const auto& b = live.at(op.inputs[1]);
                TensorF32 y;
                y.h = a.h; y.w = a.w; y.c = a.c;
                y.data.resize(a.data.size());
                for (size_t k = 0; k < a.data.size(); ++k) {
                    float v = a.data[k] + b.data[k];
                    if (op.relu && v < 0.0f) v = 0.0f;
                    y.data[k] = v;
                }
                if (on_op) on_op(op, nullptr, y);
                live[op.out_name] = std::move(y);
            } else if (op.kind == "Concat") {
                int ch = op.out_h, cw = op.out_w, cc = op.out_c;
                TensorF32 y;
                y.h = ch; y.w = cw; y.c = cc;
                y.data.resize(static_cast<size_t>(ch) * cw * cc);
                for (int yy = 0; yy < ch; ++yy) {
                    for (int xx = 0; xx < cw; ++xx) {
                        int off = 0;
                        for (const auto& k : op.inputs) {
                            const auto& t = live.at(k);
                            std::memcpy(&y.at(yy, xx, off), t.data.data() + t.idx(yy, xx, 0),
                                        static_cast<size_t>(t.c) * sizeof(float));
                            off += t.c;
                        }
                    }
                }
                if (on_op) on_op(op, nullptr, y);
                live[op.out_name] = std::move(y);
            } else if (op.kind == "MaxPool") {
                auto y = eval_fp32_maxpool(live.at(op.inputs[0]), op.kh, op.kw, op.sh, op.sw,
                                           op.pt, op.pl, op.pb, op.pr);
                if (on_op) on_op(op, nullptr, y);
                live[op.out_name] = std::move(y);
            } else if (op.kind == "AvgPool") {
                auto y = eval_fp32_avgpool(live.at(op.inputs[0]), op.kh, op.kw, op.sh, op.sw,
                                           op.pt, op.pl, op.pb, op.pr);
                if (on_op) on_op(op, nullptr, y);
                live[op.out_name] = std::move(y);
            } else if (op.kind == "GAP") {
                const auto& xin = live.at(op.inputs[0]);
                auto y = eval_fp32_avgpool(xin, xin.h, xin.w, xin.h, xin.w, 0, 0, 0, 0);
                if (on_op) on_op(op, nullptr, y);
                live[op.out_name] = std::move(y);
            } else if (op.kind == "Resize") {
                const auto& xin = live.at(op.inputs[0]);
                TensorF32 y;
                y.h = op.out_h; y.w = op.out_w; y.c = op.out_c;
                y.data.resize(static_cast<size_t>(op.out_h) * op.out_w * op.out_c);
                for (int yy = 0; yy < op.out_h; ++yy) {
                    for (int xx = 0; xx < op.out_w; ++xx) {
                        std::memcpy(&y.at(yy, xx, 0), xin.data.data() + xin.idx(yy / op.sy, xx / op.sx, 0),
                                    static_cast<size_t>(op.out_c) * sizeof(float));
                    }
                }
                if (on_op) on_op(op, nullptr, y);
                live[op.out_name] = std::move(y);
            } else if (op.kind == "Split") {
                const auto& xin = live.at(op.inputs[0]);
                for (const auto& so : op.split_outs) {
                    TensorF32 y;
                    y.h = xin.h; y.w = xin.w; y.c = so.count;
                    y.data.resize(static_cast<size_t>(xin.h) * xin.w * so.count);
                    for (int yy = 0; yy < xin.h; ++yy) {
                        for (int xx = 0; xx < xin.w; ++xx) {
                            std::memcpy(&y.at(yy, xx, 0), xin.data.data() + xin.idx(yy, xx, so.offset),
                                        static_cast<size_t>(so.count) * sizeof(float));
                        }
                    }
                    live[so.name] = std::move(y);
                }
                if (on_op) on_op(op, nullptr, live.at(op.split_outs.front().name));
            } else if (op.kind == "Alias") {
                TensorF32 y = live.at(op.inputs[0]);
                if (on_op) on_op(op, nullptr, y);
                live[op.out_name] = std::move(y);
            }

            // Free tensors whose last consumer was oi
            for (const auto& inp : op.inputs) {
                auto it = t_lu.find(inp);
                if (it != t_lu.end() && it->second <= static_cast<int>(oi)) {
                    live.erase(inp);
                }
            }
        }
    };

    const bool cache_enabled = !cfg.cache_dir.empty() && frozen_profile == nullptr;
    const bool ooc_active = is_ooc_enabled(cfg) && ConvThreadPool::instance().thread_count() >= 2;
    const int n_threads = std::max(1, ConvThreadPool::instance().thread_count());
    const uint64_t sample_peak_bytes = estimate_sample_peak_bytes(qg, in_c, in_h, in_w);
    const uint64_t ooc_mem_budget = get_ooc_mem_budget_bytes(cfg);
    int ooc_sample_workers = 1;
    if (ooc_active && n_samples >= 2) {
        uint64_t by_mem = std::max<uint64_t>(1ULL, ooc_mem_budget / sample_peak_bytes);
        uint64_t capped = std::min<uint64_t>(
            {static_cast<uint64_t>(n_threads), static_cast<uint64_t>(n_samples), by_mem});
        ooc_sample_workers = static_cast<int>(capped);
    }
    // Pass C holds both fp_live (FP32, 4 B/elem) and q_live (INT8, 1 B/elem) simultaneously (~1.25x).
    const uint64_t eval_sample_bytes = (sample_peak_bytes * 5ULL + 3ULL) / 4ULL;
    int ooc_eval_workers = 1;
    if (ooc_active && n_samples >= 2) {
        uint64_t by_mem = std::max<uint64_t>(1ULL, ooc_mem_budget / std::max<uint64_t>(1ULL, eval_sample_bytes));
        uint64_t capped = std::min<uint64_t>(static_cast<uint64_t>(ooc_sample_workers), by_mem);
        ooc_eval_workers = static_cast<int>(capped);
    }
    std::mutex prog_mu;
    auto emit_q_progress_ts = [&](const std::string& stage, int pct, const std::string& key, const std::string& detail = "") {
        std::lock_guard<std::mutex> lk(prog_mu);
        emit_q_progress(on_event, stage, pct, key, detail);
    };

    const int hbins = std::max(256, cfg.histogram_bins);
    const std::string fp32_fp = cache_enabled
        ? compute_fp32_fingerprint(qg, ds, effective_pipe, use_cle, hbins)
        : std::string();
    bool cache_fp32_hit = false;

    // Pass A1/A2: Load Level-1 FP32 stats + histogram cache or run FP32 calibration passes
    TensorStats input_stats;
    std::vector<TensorStats> pre_stats(qg.ops.size());
    std::vector<TensorStats> post_stats(qg.ops.size());

    if (cache_enabled && !cfg.no_cache &&
        load_fp32_stats_cache(cfg.cache_dir, fp32_fp, qg.ops.size(), hbins, input_stats, pre_stats, post_stats)) {
        cache_fp32_hit = true;
        emit_q_progress(on_event, "calibrate_cache_hit", 45, "log.stage.quantize");
    } else {
        emit_q_progress(on_event, "calibrate_range", 15, "log.stage.quantize");
        if (ooc_active && ooc_sample_workers >= 2) {
            std::vector<TensorStats> w_in(static_cast<size_t>(ooc_sample_workers));
            std::vector<std::vector<TensorStats>> w_pre(static_cast<size_t>(ooc_sample_workers), std::vector<TensorStats>(qg.ops.size()));
            std::vector<std::vector<TensorStats>> w_post(static_cast<size_t>(ooc_sample_workers), std::vector<TensorStats>(qg.ops.size()));
            std::atomic<size_t> done_cnt{0};
            run_ooc_jobs(n_samples, ooc_sample_workers, [&](size_t wi, size_t s) {
                run_fp32_sample(
                    s,
                    [&](const TensorF32& x0) { w_in[wi].observe_range(x0.data.data(), x0.data.size()); },
                    [&](const QuantGraphOp& op, const TensorF32* pre, const TensorF32& post) {
                        if (pre) w_pre[wi][static_cast<size_t>(op.idx)].observe_range(pre->data.data(), pre->data.size());
                        w_post[wi][static_cast<size_t>(op.idx)].observe_range(post.data.data(), post.data.size());
                    });
                size_t d = done_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
                int pct = 15 + static_cast<int>((d * 18) / n_samples);
                emit_q_progress_ts("calibrate_range", pct, "log.stage.quantize",
                                   "FP32 range OOC sample " + std::to_string(d) + "/" + std::to_string(n_samples));
            });
            auto merge_range = [](TensorStats& dst, const TensorStats& src) {
                if (src.min_v < dst.min_v) dst.min_v = src.min_v;
                if (src.max_v > dst.max_v) dst.max_v = src.max_v;
                if (src.absmax > dst.absmax) dst.absmax = src.absmax;
            };
            for (int wi = 0; wi < ooc_sample_workers; ++wi) {
                merge_range(input_stats, w_in[static_cast<size_t>(wi)]);
                for (size_t i = 0; i < qg.ops.size(); ++i) {
                    merge_range(pre_stats[i], w_pre[static_cast<size_t>(wi)][i]);
                    merge_range(post_stats[i], w_post[static_cast<size_t>(wi)][i]);
                }
            }
        } else {
            for (size_t s = 0; s < n_samples; ++s) {
                if (n_samples > 1) {
                    int pct = 15 + static_cast<int>((s * 18) / n_samples);
                    emit_q_progress(on_event, "calibrate_range", pct, "log.stage.quantize",
                                    "FP32 range sample " + std::to_string(s + 1) + "/" + std::to_string(n_samples));
                }
                run_fp32_sample(
                    s,
                    [&](const TensorF32& x0) { input_stats.observe_range(x0.data.data(), x0.data.size()); },
                    [&](const QuantGraphOp& op, const TensorF32* pre, const TensorF32& post) {
                        if (pre) pre_stats[static_cast<size_t>(op.idx)].observe_range(pre->data.data(), pre->data.size());
                        post_stats[static_cast<size_t>(op.idx)].observe_range(post.data.data(), post.data.size());
                    });
            }
        }

        // Always collect histograms when cache is enabled so future method switches hit Level 1.
        if (need_hist || cache_enabled) {
            emit_q_progress(on_event, "calibrate_hist", 35, "log.stage.quantize");
            input_stats.init_hist(hbins);
            for (size_t i = 0; i < qg.ops.size(); ++i) {
                pre_stats[i].init_hist(hbins);
                post_stats[i].init_hist(hbins);
            }
            if (ooc_active && ooc_sample_workers >= 2) {
                std::vector<TensorStats> w_in(static_cast<size_t>(ooc_sample_workers), input_stats);
                std::vector<std::vector<TensorStats>> w_pre(static_cast<size_t>(ooc_sample_workers), pre_stats);
                std::vector<std::vector<TensorStats>> w_post(static_cast<size_t>(ooc_sample_workers), post_stats);
                std::atomic<size_t> done_cnt{0};
                run_ooc_jobs(n_samples, ooc_sample_workers, [&](size_t wi, size_t s) {
                    run_fp32_sample(
                        s,
                        [&](const TensorF32& x0) { w_in[wi].observe_hist(x0.data.data(), x0.data.size()); },
                        [&](const QuantGraphOp& op, const TensorF32* pre, const TensorF32& post) {
                            if (pre) w_pre[wi][static_cast<size_t>(op.idx)].observe_hist(pre->data.data(), pre->data.size());
                            w_post[wi][static_cast<size_t>(op.idx)].observe_hist(post.data.data(), post.data.size());
                        });
                    size_t d = done_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
                    int pct = 35 + static_cast<int>((d * 15) / n_samples);
                    emit_q_progress_ts("calibrate_hist", pct, "log.stage.quantize",
                                       "FP32 hist OOC sample " + std::to_string(d) + "/" + std::to_string(n_samples));
                });
                auto merge_hist = [](TensorStats& dst, const TensorStats& src) {
                    for (size_t b = 0; b < dst.abs_hist.size(); ++b) {
                        dst.abs_hist[b] += src.abs_hist[b];
                    }
                };
                for (int wi = 0; wi < ooc_sample_workers; ++wi) {
                    merge_hist(input_stats, w_in[static_cast<size_t>(wi)]);
                    for (size_t i = 0; i < qg.ops.size(); ++i) {
                        merge_hist(pre_stats[i], w_pre[static_cast<size_t>(wi)][i]);
                        merge_hist(post_stats[i], w_post[static_cast<size_t>(wi)][i]);
                    }
                }
            } else {
                for (size_t s = 0; s < n_samples; ++s) {
                    if (n_samples > 1) {
                        int pct = 35 + static_cast<int>((s * 15) / n_samples);
                        emit_q_progress(on_event, "calibrate_hist", pct, "log.stage.quantize",
                                        "FP32 hist sample " + std::to_string(s + 1) + "/" + std::to_string(n_samples));
                    }
                    run_fp32_sample(
                        s,
                        [&](const TensorF32& x0) { input_stats.observe_hist(x0.data.data(), x0.data.size()); },
                        [&](const QuantGraphOp& op, const TensorF32* pre, const TensorF32& post) {
                            if (pre) pre_stats[static_cast<size_t>(op.idx)].observe_hist(pre->data.data(), pre->data.size());
                            post_stats[static_cast<size_t>(op.idx)].observe_hist(post.data.data(), post.data.size());
                        });
                }
            }
        }
        if (cache_enabled) {
            save_fp32_stats_cache(cfg.cache_dir, fp32_fp, hbins, input_stats, pre_stats, post_stats);
        }
    }

    // Pass B: Solve quantization parameters (or replay frozen QuantProfile) and simulate sample 0
    emit_q_progress(on_event, "quantize_solve", 55, "log.stage.quantize");
    QuantExecutionResult res;
    res.sample0_fp32_nchw = ds.samples[0].nchw;

    QuantProfile& prof = res.profile;
    prof.schema_version = version::kQuantProfileSchemaVersion;
    prof.core_version = version::kCoreVersion;
    prof.model_path = model_path;
    prof.pipeline = effective_pipe;
    prof.calib_mode = ds.mode;
    prof.calib_samples = static_cast<int>(n_samples);
    prof.input_name = qg.input_name;
    prof.input_shape = qg.input_shape;
    prof.output_names = qg.output_names;
    prof.config = cfg;

    double input_scale = 1.0;
    if (frozen_profile != nullptr) {
        input_scale = frozen_profile->input_scale;
    } else if (qg.qdq_act_scales.count(qg.input_name)) {
        input_scale = qg.qdq_act_scales.at(qg.input_name);
    } else {
        input_scale = solve_activation_scale_from_hist(
            input_stats.abs_hist, input_stats.absmax, cfg.act_method, cfg.percentile);
    }
    if (!(input_scale > 0.0) || !std::isfinite(input_scale)) input_scale = 1.0;
    prof.input_scale = input_scale;
    prof.tensor_scales[qg.input_name] = input_scale;
    res.tensor_pad_values[qg.input_name] = 0;

    std::set<std::string> out_set(qg.output_names.begin(), qg.output_names.end());

    // Level 2: Compute cumulative layer prefix hashes & check for full/partial cache hit
    std::vector<std::string> prefix_hashes;
    PrefixCacheMeta cached_meta;
    bool have_meta = false;
    size_t first_dirty = 0;
    size_t ckpt_k = 0;
    std::map<std::string, TensorF32> ckpt0_fp;
    std::map<std::string, TensorI8> ckpt0_q;

    if (cache_enabled) {
        prefix_hashes = compute_layer_prefix_hashes(qg, policies, fp32_fp, input_scale, n_samples == 1);
        if (!cfg.no_cache && load_prefix_meta(cfg.cache_dir, fp32_fp, cached_meta) &&
            cached_meta.prefix_hashes.size() == qg.ops.size() &&
            cached_meta.profile.layers.size() == qg.ops.size() &&
            cached_meta.layer_metrics.size() == qg.ops.size() &&
            cached_meta.layer_wp486_counts.size() == qg.ops.size()) {
            have_meta = true;
            first_dirty = qg.ops.size();
            for (size_t oi = 0; oi < qg.ops.size(); ++oi) {
                if (cached_meta.prefix_hashes[oi] != prefix_hashes[oi]) {
                    first_dirty = oi;
                    break;
                }
            }
            // Full-hit fast path: zero FP32/INT8 simulation needed (skipped when caller needs sample0_int8_tensors)
            if (!need_sample0_tensors && first_dirty == qg.ops.size() && !cfg.sensitivity_scan && cfg.dump_outputs_path.empty()) {
                prof = cached_meta.profile;
                prof.model_path = model_path;
                prof.config = cfg;
                res.tensor_pad_values = cached_meta.tensor_pad_values;
                for (size_t oi = 0; oi < qg.ops.size(); ++oi) {
                    const auto& op = qg.ops[oi];
                    if (op.kind == "Conv" || op.kind == "ConvTranspose" || op.kind == "Gemm") {
                        res.solved_convs[op.idx] = reconstruct_solved_conv(op, prof.layers[oi]);
                    }
                }
                QuantReport& rep = res.report;
                rep.schema_version = version::kQuantReportSchemaVersion;
                rep.core_version = version::kCoreVersion;
                rep.model_path = model_path;
                rep.pipeline = effective_pipe;
                rep.calib_mode = ds.mode;
                rep.calib_samples = static_cast<int>(n_samples);
                rep.act_method = act_calib_method_name(cfg.act_method);
                rep.weight_method = weight_quant_method_name(cfg.weight_method);
                rep.percentile = cfg.percentile;
                rep.bias_correction = cfg.bias_correction;
                rep.cle = cfg.cle;
                rep.sensitivity_scanned = false;
                rep.sensitivity_top_k = cfg.sensitivity_top_k;
                rep.layers = cached_meta.layer_metrics;
                rep.cache_status = "full_hit";
                rep.cache_fp32_hit = cache_fp32_hit;
                rep.cache_reused_layers = static_cast<int>(qg.ops.size());
                finalize_report_summary(rep, qg, out_set,
                                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                res.graph = std::move(qg);
                emit_q_progress(on_event, "quantize_done", 95, "log.stage.done");
                return res;
            }
            // Partial-hit: pick largest valid checkpoint cut <= first_dirty (skipped when caller needs all sample0_int8_tensors)
            if (!need_sample0_tensors) {
                std::vector<int> sorted_ckpts = cached_meta.checkpoint_ops;
                std::sort(sorted_ckpts.begin(), sorted_ckpts.end(), std::greater<int>());
                for (int cand : sorted_ckpts) {
                    if (cand <= 0 || static_cast<size_t>(cand) > first_dirty) continue;
                    BoundaryCheckpointReader rdr;
                    std::string cp = checkpoint_file_path(cfg.cache_dir, fp32_fp, cand);
                    if (rdr.open(cp, cand, static_cast<uint64_t>(n_samples), fp32_fp,
                                 prefix_hashes[static_cast<size_t>(cand - 1)])) {
                        if (rdr.read_next_sample(ckpt0_fp, ckpt0_q)) {
                            ckpt_k = static_cast<size_t>(cand);
                            rdr.close();
                            break;
                        }
                        rdr.close();
                    }
                }
            }
        }
    }

    // Quantize sample 0 input
    auto quantize_input_sample = [&](const std::vector<float>& nchw_f32) -> TensorI8 {
        TensorI8 xq;
        xq.h = in_h;
        xq.w = in_w;
        xq.c = in_c;
        xq.data.resize(static_cast<size_t>(in_h) * in_w * in_c);
        double inv_scale = (std::isfinite(input_scale) && input_scale > 1e-12) ? (1.0 / input_scale) : 1.0;
        for (int y = 0; y < in_h; ++y) {
            for (int x = 0; x < in_w; ++x) {
                for (int c = 0; c < in_c; ++c) {
                    double v = static_cast<double>(nchw_f32[(static_cast<size_t>(c) * in_h + y) * in_w + x]) * inv_scale;
                    if (!std::isfinite(v)) {
                        xq.at(y, x, c) = 0;
                        continue;
                    }
                    double q = rint_even(std::max(-127.0, std::min(127.0, v)));
                    xq.at(y, x, c) = static_cast<int8_t>(q);
                }
            }
        }
        return xq;
    };

    // Precompute OHWI int8 weights for solved convs to speed up multi-sample evaluation
    std::map<int, std::vector<int8_t>> solved_qw_ohwi;
    std::vector<int> layer_wp486_counts(qg.ops.size(), 0);

    if (ckpt_k > 0) {
        // Restore prefix 0..ckpt_k-1 from cached metadata & checkpoint sample 0
        for (size_t oi = 0; oi < ckpt_k; ++oi) {
            const auto& op = qg.ops[oi];
            const auto& lp = cached_meta.profile.layers[oi];
            prof.layers.push_back(lp);
            layer_wp486_counts[oi] = cached_meta.layer_wp486_counts[oi];
            if (op.kind == "Split") {
                for (const auto& so : op.split_outs) {
                    auto it_s = cached_meta.profile.tensor_scales.find(so.name);
                    if (it_s != cached_meta.profile.tensor_scales.end()) prof.tensor_scales[so.name] = it_s->second;
                    auto it_p = cached_meta.tensor_pad_values.find(so.name);
                    if (it_p != cached_meta.tensor_pad_values.end()) res.tensor_pad_values[so.name] = it_p->second;
                }
            } else {
                prof.tensor_scales[op.out_name] = lp.out_scale;
                res.tensor_pad_values[op.out_name] = lp.pad_value;
            }
            if (op.kind == "Conv" || op.kind == "ConvTranspose" || op.kind == "Gemm") {
                auto sc = reconstruct_solved_conv(op, lp);
                solved_qw_ohwi[op.idx] = reorder_oihw_to_ohwi_i8(
                    sc.qw, op.folded.co_eff, op.folded.ci, op.folded.kh, op.folded.kw);
                res.solved_convs[op.idx] = std::move(sc);
            }
        }
        res.sample0_int8_tensors = ckpt0_q;
    } else {
        res.sample0_int8_tensors[qg.input_name] = quantize_input_sample(ds.samples[0].nchw);
    }

    // OOC Dimension B: pre-solve independent EntropyKL/MSE activation scales in parallel
    std::vector<std::optional<double>> precomputed_pre_scale(qg.ops.size());
    std::vector<std::optional<double>> precomputed_post_scale(qg.ops.size());
    if (ooc_active && frozen_profile == nullptr) {
        std::vector<size_t> solver_ops;
        for (size_t oi = ckpt_k; oi < qg.ops.size(); ++oi) {
            if (have_meta && oi < first_dirty) continue;
            const auto& op = qg.ops[oi];
            if (op.kind != "Conv" && op.kind != "ConvTranspose" && op.kind != "Gemm") continue;
            const auto& pol = policies[oi];
            if (pol.act_method == ActCalibMethod::EntropyKL || pol.act_method == ActCalibMethod::MSE) {
                solver_ops.push_back(oi);
            }
        }
        if (solver_ops.size() >= 2) {
            run_ooc_jobs(solver_ops.size(), n_threads, [&](size_t, size_t j) {
                size_t oi = solver_ops[j];
                const auto& op = qg.ops[oi];
                const auto& pol = policies[oi];
                if (!pol.fixed_out_scale.has_value() &&
                    !(!pol.overridden && qg.qdq_act_scales.count(op.out_name) && (!op.has_act || op.relu))) {
                    const auto& st = op.relu ? post_stats[oi] : pre_stats[oi];
                    precomputed_pre_scale[oi] = solve_activation_scale_from_hist(
                        st.abs_hist, st.absmax, pol.act_method, pol.percentile);
                }
                if (op.has_act && !op.relu && op.act_kind != "Sigmoid" && op.act_kind != "Relu6" &&
                    !pol.fixed_out_scale.has_value() &&
                    !(!pol.overridden && qg.qdq_act_scales.count(op.out_name))) {
                    precomputed_post_scale[oi] = solve_activation_scale_from_hist(
                        post_stats[oi].abs_hist, post_stats[oi].absmax, pol.act_method, pol.percentile);
                }
            });
        }
    }

    for (size_t oi = ckpt_k; oi < qg.ops.size(); ++oi) {
        const auto& op = qg.ops[oi];
        // For clean layers between ckpt_k and first_dirty, reuse cached profile verbatim (incl. bias_i32)
        if (have_meta && oi < first_dirty) {
            const auto& lp = cached_meta.profile.layers[oi];
            prof.layers.push_back(lp);
            layer_wp486_counts[oi] = cached_meta.layer_wp486_counts[oi];
            if (op.kind == "Conv" || op.kind == "ConvTranspose" || op.kind == "Gemm") {
                auto sc = reconstruct_solved_conv(op, lp);
                auto qw_ohwi = reorder_oihw_to_ohwi_i8(
                    sc.qw, op.folded.co_eff, op.folded.ci, op.folded.kh, op.folded.kw);
                TensorI8 y0 = exec_hw_conv_per_ch(
                    res.sample0_int8_tensors.at(op.inputs[0]), qw_ohwi,
                    sc.bias_i32, sc.scales_u8, sc.shift, op.folded,
                    op.relu, sc.use_lut, sc.lut);
                res.sample0_int8_tensors[op.out_name] = std::move(y0);
                res.tensor_pad_values[op.out_name] = lp.pad_value;
                prof.tensor_scales[op.out_name] = lp.out_scale;
                solved_qw_ohwi[op.idx] = std::move(qw_ohwi);
                res.solved_convs[op.idx] = std::move(sc);
            } else if (op.kind == "Add") {
                double sa = prof.tensor_scales.at(op.inputs[0]);
                double sb = prof.tensor_scales.at(op.inputs[1]);
                double step = lp.out_scale;
                const auto& a = res.sample0_int8_tensors.at(op.inputs[0]);
                const auto& b = res.sample0_int8_tensors.at(op.inputs[1]);
                TensorI8 y{a.h, a.w, a.c, std::vector<int8_t>(a.data.size())};
                auto lut_a = rescale_table(sa, step);
                auto lut_b = rescale_table(sb, step);
                for (size_t k = 0; k < a.data.size(); ++k) {
                    int qa = (sa == step) ? static_cast<int>(a.data[k]) : static_cast<int>(lut_a[static_cast<uint8_t>(a.data[k])]);
                    int qb = (sb == step) ? static_cast<int>(b.data[k]) : static_cast<int>(lut_b[static_cast<uint8_t>(b.data[k])]);
                    y.data[k] = clamp_i8_val(qa + qb, op.relu);
                }
                res.sample0_int8_tensors[op.out_name] = std::move(y);
                res.tensor_pad_values[op.out_name] = lp.pad_value;
                prof.tensor_scales[op.out_name] = step;
            } else if (op.kind == "Concat") {
                double step = lp.out_scale;
                TensorI8 y{op.out_h, op.out_w, op.out_c, std::vector<int8_t>(static_cast<size_t>(op.out_h) * op.out_w * op.out_c)};
                for (int yy = 0; yy < op.out_h; ++yy) {
                    for (int xx = 0; xx < op.out_w; ++xx) {
                        int co_off = 0;
                        for (const auto& k : op.inputs) {
                            const auto& t = res.sample0_int8_tensors.at(k);
                            double ts = prof.tensor_scales.at(k);
                            for (int c = 0; c < t.c; ++c) {
                                double q = rint_even(static_cast<double>(t.at(yy, xx, c)) * ts / step);
                                y.at(yy, xx, co_off + c) = clamp_i8_val(static_cast<int64_t>(q));
                            }
                            co_off += t.c;
                        }
                    }
                }
                res.sample0_int8_tensors[op.out_name] = std::move(y);
                res.tensor_pad_values[op.out_name] = 0;
                prof.tensor_scales[op.out_name] = step;
            } else if (op.kind == "MaxPool") {
                res.sample0_int8_tensors[op.out_name] = hw_maxpool_nhwc(
                    res.sample0_int8_tensors.at(op.inputs[0]), op.out_h, op.out_w, op.kh, op.kw, op.sh, op.sw, op.pt, op.pl);
                res.tensor_pad_values[op.out_name] = lp.pad_value;
                prof.tensor_scales[op.out_name] = lp.out_scale;
            } else if (op.kind == "AvgPool" || op.kind == "GAP") {
                res.sample0_int8_tensors[op.out_name] = hw_avgpool_nhwc(
                    res.sample0_int8_tensors.at(op.inputs[0]), op.out_h, op.out_w, op.kh, op.kw, op.sh, op.sw, op.pt, op.pl);
                res.tensor_pad_values[op.out_name] = 0;
                prof.tensor_scales[op.out_name] = lp.out_scale;
            } else if (op.kind == "Resize") {
                const auto& xin = res.sample0_int8_tensors.at(op.inputs[0]);
                TensorI8 y{op.out_h, op.out_w, op.out_c, std::vector<int8_t>(static_cast<size_t>(op.out_h) * op.out_w * op.out_c)};
                for (int yy = 0; yy < op.out_h; ++yy)
                    for (int xx = 0; xx < op.out_w; ++xx)
                        std::memcpy(&y.at(yy, xx, 0), xin.data.data() + xin.idx(yy / op.sy, xx / op.sx, 0), static_cast<size_t>(op.out_c));
                res.sample0_int8_tensors[op.out_name] = std::move(y);
                res.tensor_pad_values[op.out_name] = lp.pad_value;
                prof.tensor_scales[op.out_name] = lp.out_scale;
            } else if (op.kind == "Split") {
                const auto& xin = res.sample0_int8_tensors.at(op.inputs[0]);
                for (const auto& so : op.split_outs) {
                    TensorI8 y{xin.h, xin.w, so.count, std::vector<int8_t>(static_cast<size_t>(xin.h) * xin.w * so.count)};
                    for (int yy = 0; yy < xin.h; ++yy)
                        for (int xx = 0; xx < xin.w; ++xx)
                            std::memcpy(&y.at(yy, xx, 0), xin.data.data() + xin.idx(yy, xx, so.offset), static_cast<size_t>(so.count));
                    res.sample0_int8_tensors[so.name] = std::move(y);
                    res.tensor_pad_values[so.name] = 0;
                    prof.tensor_scales[so.name] = lp.out_scale;
                }
            } else if (op.kind == "Alias") {
                res.sample0_int8_tensors[op.out_name] = res.sample0_int8_tensors.at(op.inputs[0]);
                res.tensor_pad_values[op.out_name] = lp.pad_value;
                prof.tensor_scales[op.out_name] = lp.out_scale;
            }
            continue;
        }
        const auto& pol = policies[oi];
        const QuantLayerProfile* fp_layer = frozen_profile ? frozen_profile->find_layer_by_output(op.out_name) : nullptr;
        if (!fp_layer && frozen_profile) fp_layer = frozen_profile->find_layer_by_index(op.idx);

        QuantLayerProfile lp;
        lp.op_idx = op.idx;
        lp.name = op.name;
        lp.op_type = op.kind;
        lp.out_name = op.out_name;
        lp.inputs = op.inputs;
        lp.act_method = fp_layer ? fp_layer->act_method : act_calib_method_name(pol.act_method);
        lp.weight_method = fp_layer ? fp_layer->weight_method : weight_quant_method_name(pol.weight_method);
        lp.percentile = fp_layer ? fp_layer->percentile : pol.percentile;
        lp.overridden = fp_layer ? fp_layer->overridden : pol.overridden;
        lp.in_scale = prof.tensor_scales.at(op.inputs[0]);

        if (op.kind == "Conv" || op.kind == "ConvTranspose" || op.kind == "Gemm") {
            const auto& fw = op.folded;
            int co = fw.co_eff, ci = fw.ci, kh = fw.kh, kw = fw.kw;
            if (static_cast<int64_t>(ci) * kh * kw * 128 * 127 > 2147483647LL) {
                throw CompilerError("ANF_E_QUANT_CONV", "Incompatible channels or unsafe INT32 accumulator at " + op.name);
            }
            double x_scale = lp.in_scale;

            QuantConvSolved solved;
            solved.qw.assign(static_cast<size_t>(co) * ci * kh * kw, 0);
            solved.bias_i32.assign(co, 0);
            solved.weight_scales.assign(co, 1e-12);
            solved.scales_u8.assign(co, 1);

            double ws_max = 0.0;
            int wp486_clamped = 0;
            bool use_frozen_ws = (fp_layer && fp_layer->has_conv_params &&
                                  static_cast<int>(fp_layer->weight_scales.size()) == co);
            bool use_qdq_ws = (!use_frozen_ws && !pol.overridden &&
                               qg.qdq_weight_scales.count(op.idx) &&
                               static_cast<int>(qg.qdq_weight_scales.at(op.idx).size()) == co);
            if (use_qdq_ws) lp.weight_method = "qdq_import";

            std::vector<int> oc_clamped(static_cast<size_t>(co), 0);
            auto solve_oc = [&](int oc) {
                const double* w_oc = fw.w.data() + static_cast<size_t>(oc) * ci * kh * kw;
                size_t klen = static_cast<size_t>(ci) * kh * kw;
                double w_amax = 0.0;
                for (size_t k = 0; k < klen; ++k) {
                    double v = std::fabs(w_oc[k]);
                    if (v > w_amax) w_amax = v;
                }
                double b_floor = std::fabs(fw.b[oc]) / (x_scale * 2147483647.0);
                double floor_s = std::max(b_floor, 1e-12);

                double s = floor_s;
                if (use_frozen_ws) {
                    s = std::max(fp_layer->weight_scales[oc], floor_s);
                } else if (use_qdq_ws) {
                    s = std::max(qg.qdq_weight_scales.at(op.idx)[oc], floor_s);
                } else if (pol.weight_method == WeightQuantMethod::PerChannelMSE) {
                    s = solve_weight_channel_scale_mse(w_oc, klen, w_amax, floor_s);
                } else {
                    s = std::max(w_amax / 127.0, floor_s);
                }
                solved.weight_scales[oc] = s;

                int8_t* qw_oc = solved.qw.data() + static_cast<size_t>(oc) * klen;
                int clamped_local = 0;
                for (size_t k = 0; k < klen; ++k) {
                    double q = rint_even(w_oc[k] / s);
                    if (q < -127.0) {
                        clamped_local++;
                        q = -127.0;
                    } else if (q > 127.0) {
                        q = 127.0;
                    }
                    qw_oc[k] = static_cast<int8_t>(q);
                }
                oc_clamped[static_cast<size_t>(oc)] = clamped_local;

                if (fp_layer && fp_layer->has_conv_params &&
                    static_cast<int>(fp_layer->bias_i32.size()) == co) {
                    solved.bias_i32[oc] = fp_layer->bias_i32[oc];
                } else {
                    double bq = rint_even(fw.b[oc] / (x_scale * s));
                    if (bq > 2147483647.0) bq = 2147483647.0;
                    if (bq < -2147483648.0) bq = -2147483648.0;
                    solved.bias_i32[oc] = static_cast<int32_t>(bq);
                }
            };
            if (ooc_active && !use_frozen_ws && !use_qdq_ws &&
                pol.weight_method == WeightQuantMethod::PerChannelMSE && co >= 16) {
                ConvThreadPool::instance().parallel_for_rows(
                    co, static_cast<uint64_t>(co) * ci * kh * kw * 64ULL,
                    [&](int c0, int c1) {
                        for (int oc = c0; oc < c1; ++oc) solve_oc(oc);
                    });
            } else {
                for (int oc = 0; oc < co; ++oc) solve_oc(oc);
            }
            for (int oc = 0; oc < co; ++oc) {
                if (solved.weight_scales[oc] > ws_max) ws_max = solved.weight_scales[oc];
                wp486_clamped += oc_clamped[static_cast<size_t>(oc)];
            }

            auto qw_ohwi = reorder_oihw_to_ohwi_i8(solved.qw, co, ci, kh, kw);

            // Determine pre-activation scale
            double pre_scale = 1.0;
            bool exact_v11_single_minmax = (frozen_profile == nullptr &&
                                            n_samples == 1 &&
                                            pol.act_method == ActCalibMethod::MinMax &&
                                            pol.weight_method == WeightQuantMethod::PerChannelMinMax &&
                                            !pol.fixed_out_scale.has_value());
            if (fp_layer && fp_layer->has_conv_params) {
                pre_scale = fp_layer->pre_act_scale;
            } else if (pol.fixed_out_scale.has_value() && (!op.has_act || op.relu)) {
                pre_scale = *pol.fixed_out_scale;
            } else if (!pol.overridden && qg.qdq_act_scales.count(op.out_name) && (!op.has_act || op.relu)) {
                pre_scale = qg.qdq_act_scales.at(op.out_name);
                lp.act_method = "qdq_import";
            } else if (exact_v11_single_minmax) {
                pre_scale = compute_acc_peak_scale(
                    res.sample0_int8_tensors.at(op.inputs[0]), x_scale, qw_ohwi,
                    solved.bias_i32, solved.weight_scales, fw, op.relu);
            } else if (precomputed_pre_scale[oi].has_value()) {
                pre_scale = *precomputed_pre_scale[oi];
            } else {
                const auto& st = op.relu ? post_stats[oi] : pre_stats[oi];
                pre_scale = solve_activation_scale_from_hist(
                    st.abs_hist, st.absmax, pol.act_method, pol.percentile);
            }
            if (!std::isfinite(pre_scale)) pre_scale = 1.0;
            pre_scale = std::max({pre_scale, 1e-10, (ws_max * x_scale) / 255.0});

            int shift = 0;
            if (fp_layer && fp_layer->has_conv_params &&
                static_cast<int>(fp_layer->scales_u8.size()) == co) {
                shift = fp_layer->shift;
                solved.scales_u8 = fp_layer->scales_u8;
            } else {
                double gain_max = 0.0;
                std::vector<double> gain(co);
                for (int oc = 0; oc < co; ++oc) {
                    gain[oc] = solved.weight_scales[oc] * x_scale / pre_scale;
                    if (!std::isfinite(gain[oc]) || gain[oc] < 0.0) gain[oc] = 0.0;
                    if (oc == 0 || gain[oc] > gain_max) gain_max = gain[oc];
                }
                if (gain_max > 0.0 && std::isfinite(gain_max)) {
                    double s_raw = std::floor(std::log2(255.0 / gain_max));
                    shift = std::isfinite(s_raw) ? static_cast<int>(std::max(0.0, std::min(40.0, s_raw))) : 0;
                } else {
                    shift = 0;
                }
                double mult = static_cast<double>(1ULL << shift);
                for (int oc = 0; oc < co; ++oc) {
                    double sv = rint_even(gain[oc] * mult);
                    if (!std::isfinite(sv) || sv < 1.0) sv = 1.0;
                    if (sv > 255.0) sv = 255.0;
                    solved.scales_u8[oc] = static_cast<uint8_t>(sv);
                }
            }

            solved.shift = shift;
            solved.pre_act_scale = pre_scale;
            solved.use_lut = (op.has_act && !op.relu);
            double out_scale = pre_scale;
            if (solved.use_lut) {
                if (fp_layer && fp_layer->has_conv_params && fp_layer->use_lut) {
                    out_scale = fp_layer->out_scale;
                    solved.lut = fp_layer->lut;
                } else {
                    if (pol.fixed_out_scale.has_value()) {
                        out_scale = *pol.fixed_out_scale;
                    } else if (!pol.overridden && qg.qdq_act_scales.count(op.out_name)) {
                        out_scale = qg.qdq_act_scales.at(op.out_name);
                        lp.act_method = "qdq_import";
                    } else if (op.act_kind == "Sigmoid") {
                        out_scale = 1.0 / 127.0;
                    } else if (op.act_kind == "Relu6") {
                        out_scale = 6.0 / 127.0;
                    } else if (exact_v11_single_minmax) {
                        out_scale = pre_scale;
                    } else if (precomputed_post_scale[oi].has_value()) {
                        out_scale = *precomputed_post_scale[oi];
                    } else {
                        out_scale = solve_activation_scale_from_hist(
                            post_stats[oi].abs_hist, post_stats[oi].absmax, pol.act_method, pol.percentile);
                    }
                    out_scale = std::max(out_scale, 1e-10);
                    solved.lut = activation_table(op.act_kind, pre_scale, out_scale, op.act_alpha);
                }
            }
            solved.out_scale = out_scale;
            solved.wp486_clamped = wp486_clamped;
            layer_wp486_counts[oi] = wp486_clamped;

            TensorI8 y0 = exec_hw_conv_per_ch(
                res.sample0_int8_tensors.at(op.inputs[0]), qw_ohwi,
                solved.bias_i32, solved.scales_u8, solved.shift, fw,
                op.relu, solved.use_lut, solved.lut);

            int8_t pad_val = (solved.use_lut && fw.block == 1) ? solved.lut[0] : int8_t(0);
            res.sample0_int8_tensors[op.out_name] = std::move(y0);
            res.tensor_pad_values[op.out_name] = pad_val;
            prof.tensor_scales[op.out_name] = out_scale;

            lp.has_conv_params = true;
            lp.relu = op.relu;
            lp.use_lut = solved.use_lut;
            lp.act_kind = op.act_kind;
            lp.act_alpha = op.act_alpha;
            lp.pre_act_scale = pre_scale;
            lp.out_scale = out_scale;
            lp.pad_value = pad_val;
            lp.shift = shift;
            lp.scales_u8 = solved.scales_u8;
            lp.bias_i32 = solved.bias_i32;
            lp.weight_scales = solved.weight_scales;
            lp.lut = solved.lut;

            solved_qw_ohwi[op.idx] = std::move(qw_ohwi);
            res.solved_convs[op.idx] = std::move(solved);
        } else if (op.kind == "Add") {
            double sa = prof.tensor_scales.at(op.inputs[0]);
            double sb = prof.tensor_scales.at(op.inputs[1]);
            double step = std::max(sa, sb);
            if (fp_layer) step = fp_layer->out_scale;
            else if (pol.fixed_out_scale.has_value()) step = *pol.fixed_out_scale;
            else if (!pol.overridden && qg.qdq_act_scales.count(op.out_name)) {
                step = qg.qdq_act_scales.at(op.out_name);
                lp.act_method = "qdq_import";
            }

            const auto& a = res.sample0_int8_tensors.at(op.inputs[0]);
            const auto& b = res.sample0_int8_tensors.at(op.inputs[1]);
            TensorI8 y;
            y.h = a.h; y.w = a.w; y.c = a.c;
            y.data.resize(a.data.size());
            auto lut_a = rescale_table(sa, step);
            auto lut_b = rescale_table(sb, step);
            for (size_t k = 0; k < a.data.size(); ++k) {
                int qa = (sa == step) ? static_cast<int>(a.data[k]) : static_cast<int>(lut_a[static_cast<uint8_t>(a.data[k])]);
                int qb = (sb == step) ? static_cast<int>(b.data[k]) : static_cast<int>(lut_b[static_cast<uint8_t>(b.data[k])]);
                y.data[k] = clamp_i8_val(qa + qb, op.relu);
            }
            int8_t pa = res.tensor_pad_values.count(op.inputs[0]) ? res.tensor_pad_values.at(op.inputs[0]) : 0;
            int8_t pb = res.tensor_pad_values.count(op.inputs[1]) ? res.tensor_pad_values.at(op.inputs[1]) : 0;
            int64_t rpa = static_cast<int64_t>(clamp_i8_val(static_cast<int64_t>(rint_even(static_cast<double>(pa) * sa / step)), false));
            int64_t rpb = static_cast<int64_t>(clamp_i8_val(static_cast<int64_t>(rint_even(static_cast<double>(pb) * sb / step)), false));
            int8_t pad_val = clamp_i8_val(rpa + rpb, op.relu);

            res.sample0_int8_tensors[op.out_name] = std::move(y);
            res.tensor_pad_values[op.out_name] = pad_val;
            prof.tensor_scales[op.out_name] = step;
            lp.pre_act_scale = step;
            lp.out_scale = step;
            lp.pad_value = pad_val;
            lp.relu = op.relu;
        } else if (op.kind == "Concat") {
            double step = 0.0;
            for (const auto& k : op.inputs) {
                double sc = prof.tensor_scales.at(k);
                if (sc > step) step = sc;
            }
            if (fp_layer) step = fp_layer->out_scale;
            else if (pol.fixed_out_scale.has_value()) step = *pol.fixed_out_scale;
            else if (!pol.overridden && qg.qdq_act_scales.count(op.out_name)) {
                step = qg.qdq_act_scales.at(op.out_name);
                lp.act_method = "qdq_import";
            }

            TensorI8 y;
            y.h = op.out_h; y.w = op.out_w; y.c = op.out_c;
            y.data.resize(static_cast<size_t>(op.out_h) * op.out_w * op.out_c);
            for (int yy = 0; yy < op.out_h; ++yy) {
                for (int xx = 0; xx < op.out_w; ++xx) {
                    int co_off = 0;
                    for (const auto& k : op.inputs) {
                        const auto& t = res.sample0_int8_tensors.at(k);
                        double ts = prof.tensor_scales.at(k);
                        for (int c = 0; c < t.c; ++c) {
                            double q = rint_even(static_cast<double>(t.at(yy, xx, c)) * ts / step);
                            y.at(yy, xx, co_off + c) = clamp_i8_val(static_cast<int64_t>(q));
                        }
                        co_off += t.c;
                    }
                }
            }
            res.sample0_int8_tensors[op.out_name] = std::move(y);
            res.tensor_pad_values[op.out_name] = 0;
            prof.tensor_scales[op.out_name] = step;
            lp.pre_act_scale = step;
            lp.out_scale = step;
        } else if (op.kind == "MaxPool") {
            const auto& xin = res.sample0_int8_tensors.at(op.inputs[0]);
            auto y = hw_maxpool_nhwc(xin, op.out_h, op.out_w, op.kh, op.kw, op.sh, op.sw, op.pt, op.pl);
            int8_t pv = res.tensor_pad_values.count(op.inputs[0]) ? res.tensor_pad_values.at(op.inputs[0]) : 0;
            res.sample0_int8_tensors[op.out_name] = std::move(y);
            res.tensor_pad_values[op.out_name] = pv;
            prof.tensor_scales[op.out_name] = lp.in_scale;
            lp.pre_act_scale = lp.in_scale;
            lp.out_scale = lp.in_scale;
            lp.pad_value = pv;
        } else if (op.kind == "AvgPool" || op.kind == "GAP") {
            const auto& xin = res.sample0_int8_tensors.at(op.inputs[0]);
            auto y = hw_avgpool_nhwc(xin, op.out_h, op.out_w, op.kh, op.kw, op.sh, op.sw, op.pt, op.pl);
            res.sample0_int8_tensors[op.out_name] = std::move(y);
            res.tensor_pad_values[op.out_name] = 0;
            prof.tensor_scales[op.out_name] = lp.in_scale;
            lp.pre_act_scale = lp.in_scale;
            lp.out_scale = lp.in_scale;
        } else if (op.kind == "Resize") {
            const auto& xin = res.sample0_int8_tensors.at(op.inputs[0]);
            TensorI8 y;
            y.h = op.out_h; y.w = op.out_w; y.c = op.out_c;
            y.data.resize(static_cast<size_t>(op.out_h) * op.out_w * op.out_c);
            for (int yy = 0; yy < op.out_h; ++yy) {
                for (int xx = 0; xx < op.out_w; ++xx) {
                    std::memcpy(&y.at(yy, xx, 0),
                                xin.data.data() + xin.idx(yy / op.sy, xx / op.sx, 0),
                                static_cast<size_t>(op.out_c));
                }
            }
            int8_t pv = res.tensor_pad_values.count(op.inputs[0]) ? res.tensor_pad_values.at(op.inputs[0]) : 0;
            res.sample0_int8_tensors[op.out_name] = std::move(y);
            res.tensor_pad_values[op.out_name] = pv;
            prof.tensor_scales[op.out_name] = lp.in_scale;
            lp.pre_act_scale = lp.in_scale;
            lp.out_scale = lp.in_scale;
            lp.pad_value = pv;
        } else if (op.kind == "Split") {
            const auto& xin = res.sample0_int8_tensors.at(op.inputs[0]);
            for (const auto& so : op.split_outs) {
                TensorI8 y;
                y.h = xin.h; y.w = xin.w; y.c = so.count;
                y.data.resize(static_cast<size_t>(xin.h) * xin.w * so.count);
                for (int yy = 0; yy < xin.h; ++yy) {
                    for (int xx = 0; xx < xin.w; ++xx) {
                        std::memcpy(&y.at(yy, xx, 0),
                                    xin.data.data() + xin.idx(yy, xx, so.offset),
                                    static_cast<size_t>(so.count));
                    }
                }
                res.sample0_int8_tensors[so.name] = std::move(y);
                res.tensor_pad_values[so.name] = 0;
                prof.tensor_scales[so.name] = lp.in_scale;
            }
            lp.pre_act_scale = lp.in_scale;
            lp.out_scale = lp.in_scale;
        } else if (op.kind == "Alias") {
            res.sample0_int8_tensors[op.out_name] = res.sample0_int8_tensors.at(op.inputs[0]);
            res.tensor_pad_values[op.out_name] =
                res.tensor_pad_values.count(op.inputs[0]) ? res.tensor_pad_values.at(op.inputs[0]) : 0;
            prof.tensor_scales[op.out_name] = lp.in_scale;
            lp.pre_act_scale = lp.in_scale;
            lp.out_scale = lp.in_scale;
        }
        prof.layers.push_back(std::move(lp));
    }

    // Pass B2 (M3): Empirical Per-Channel Bias Correction (compares FP32 pre-act vs quantized INT32*ws*xs)
    bool any_bc = false;
    size_t bc_start_oi = have_meta ? first_dirty : ckpt_k;
    if (frozen_profile == nullptr) {
        for (size_t oi = bc_start_oi; oi < qg.ops.size(); ++oi) {
            if (policies[oi].bias_correction &&
                (qg.ops[oi].kind == "Conv" || qg.ops[oi].kind == "ConvTranspose" || qg.ops[oi].kind == "Gemm")) {
                any_bc = true;
                break;
            }
        }
    }
    if (any_bc) {
        emit_q_progress(on_event, "bias_correction", 65, "log.stage.quantize");
        size_t bc_samples = std::min<size_t>(n_samples, 16);
        std::map<int, std::vector<double>> drift_sums;
        std::map<int, uint64_t> drift_cnts;
        for (size_t oi = bc_start_oi; oi < qg.ops.size(); ++oi) {
            if (policies[oi].bias_correction && res.solved_convs.count(qg.ops[oi].idx)) {
                drift_sums[qg.ops[oi].idx].assign(qg.ops[oi].folded.co_eff, 0.0);
                drift_cnts[qg.ops[oi].idx] = 0;
            }
        }

        // Stream FP32 forward sample-by-sample (starting from checkpoint when available)
        std::map<std::string, int> bc_lu;
        for (size_t oi = 0; oi < qg.ops.size(); ++oi) {
            for (const auto& inp : qg.ops[oi].inputs) bc_lu[inp] = static_cast<int>(oi);
        }
        for (const auto& o : qg.output_names) bc_lu[o] = static_cast<int>(qg.ops.size());

        BoundaryCheckpointReader bc_reader;
        if (ckpt_k > 0 && bc_samples > 1) {
            std::string cp = checkpoint_file_path(cfg.cache_dir, fp32_fp, static_cast<int>(ckpt_k));
            bool ok = bc_reader.open(cp, static_cast<int>(ckpt_k), static_cast<uint64_t>(n_samples),
                                     fp32_fp, prefix_hashes[ckpt_k - 1]);
            if (ok) {
                // Skip sample 0 (already in ckpt0_fp)
                std::map<std::string, TensorF32> dummy_fp;
                std::map<std::string, TensorI8> dummy_q;
                ok = bc_reader.read_next_sample(dummy_fp, dummy_q);
            }
            if (!ok) {
                bc_reader.close();
                ckpt_k = 0;
                ckpt0_fp.clear();
                ckpt0_q.clear();
            }
        }

        auto run_bc_sample = [&](size_t s,
                                 std::map<std::string, TensorF32> fp_live,
                                 std::map<int, std::vector<double>>& s_drifts,
                                 std::map<int, uint64_t>& s_cnts) {
            (void)s;
            for (size_t oi = ckpt_k; oi < qg.ops.size(); ++oi) {
                const auto& op = qg.ops[oi];
                if (op.kind == "Conv" || op.kind == "ConvTranspose" || op.kind == "Gemm") {
                    const auto& xin = fp_live.at(op.inputs[0]);
                    auto [pre, post] = eval_fp32_conv(xin, op, fp_weights_ohwi.at(op.idx));
                    if (s_drifts.count(op.idx)) {
                        accumulate_conv_bias_drift(
                            xin, pre, prof.layers[oi].in_scale, op,
                            solved_qw_ohwi.at(op.idx), res.solved_convs.at(op.idx),
                            s_drifts.at(op.idx), s_cnts.at(op.idx));
                    }
                    fp_live[op.out_name] = std::move(post);
                } else if (op.kind == "Add") {
                    const auto& a = fp_live.at(op.inputs[0]);
                    const auto& b = fp_live.at(op.inputs[1]);
                    TensorF32 y{a.h, a.w, a.c, std::vector<float>(a.data.size())};
                    for (size_t k = 0; k < a.data.size(); ++k) {
                        float v = a.data[k] + b.data[k];
                        if (op.relu && v < 0.0f) v = 0.0f;
                        y.data[k] = v;
                    }
                    fp_live[op.out_name] = std::move(y);
                } else if (op.kind == "Concat") {
                    TensorF32 y{op.out_h, op.out_w, op.out_c, std::vector<float>(static_cast<size_t>(op.out_h) * op.out_w * op.out_c)};
                    for (int yy = 0; yy < op.out_h; ++yy) {
                        for (int xx = 0; xx < op.out_w; ++xx) {
                            int off = 0;
                            for (const auto& k : op.inputs) {
                                const auto& t = fp_live.at(k);
                                std::memcpy(&y.at(yy, xx, off), t.data.data() + t.idx(yy, xx, 0), static_cast<size_t>(t.c) * sizeof(float));
                                off += t.c;
                            }
                        }
                    }
                    fp_live[op.out_name] = std::move(y);
                } else if (op.kind == "MaxPool") {
                    fp_live[op.out_name] = eval_fp32_maxpool(fp_live.at(op.inputs[0]), op.kh, op.kw, op.sh, op.sw, op.pt, op.pl, op.pb, op.pr);
                } else if (op.kind == "AvgPool" || op.kind == "GAP") {
                    const auto& fx = fp_live.at(op.inputs[0]);
                    fp_live[op.out_name] = (op.kind == "GAP")
                        ? eval_fp32_avgpool(fx, fx.h, fx.w, fx.h, fx.w, 0, 0, 0, 0)
                        : eval_fp32_avgpool(fx, op.kh, op.kw, op.sh, op.sw, op.pt, op.pl, op.pb, op.pr);
                } else if (op.kind == "Resize") {
                    const auto& fx = fp_live.at(op.inputs[0]);
                    TensorF32 y{op.out_h, op.out_w, op.out_c, std::vector<float>(static_cast<size_t>(op.out_h) * op.out_w * op.out_c)};
                    for (int yy = 0; yy < op.out_h; ++yy)
                        for (int xx = 0; xx < op.out_w; ++xx)
                            std::memcpy(&y.at(yy, xx, 0), fx.data.data() + fx.idx(yy / op.sy, xx / op.sx, 0), static_cast<size_t>(op.out_c) * sizeof(float));
                    fp_live[op.out_name] = std::move(y);
                } else if (op.kind == "Split") {
                    const auto& fx = fp_live.at(op.inputs[0]);
                    for (const auto& so : op.split_outs) {
                        TensorF32 y{fx.h, fx.w, so.count, std::vector<float>(static_cast<size_t>(fx.h) * fx.w * so.count)};
                        for (int yy = 0; yy < fx.h; ++yy)
                            for (int xx = 0; xx < fx.w; ++xx)
                                std::memcpy(&y.at(yy, xx, 0), fx.data.data() + fx.idx(yy, xx, so.offset), static_cast<size_t>(so.count) * sizeof(float));
                        fp_live[so.name] = std::move(y);
                    }
                } else if (op.kind == "Alias") {
                    fp_live[op.out_name] = fp_live.at(op.inputs[0]);
                }
                for (const auto& inp : op.inputs) {
                    auto it = bc_lu.find(inp);
                    if (it != bc_lu.end() && it->second <= static_cast<int>(oi)) fp_live.erase(inp);
                }
            }
        };

        auto init_sample_drift = [&]() {
            std::map<int, std::vector<double>> sd;
            std::map<int, uint64_t> sc;
            for (const auto& kv : drift_sums) {
                sd[kv.first].assign(kv.second.size(), 0.0);
                sc[kv.first] = 0;
            }
            return std::make_pair(std::move(sd), std::move(sc));
        };
        auto merge_sample_drift = [&](const std::map<int, std::vector<double>>& sd,
                                      const std::map<int, uint64_t>& sc) {
            for (const auto& kv : sd) {
                auto& dst = drift_sums[kv.first];
                for (size_t oc = 0; oc < dst.size(); ++oc) dst[oc] += kv.second[oc];
                drift_cnts[kv.first] += sc.at(kv.first);
            }
        };

        if (ooc_active && ckpt_k == 0 && bc_samples >= 2 && ooc_sample_workers >= 2) {
            std::vector<std::map<int, std::vector<double>>> sample_drifts(bc_samples);
            std::vector<std::map<int, uint64_t>> sample_cnts(bc_samples);
            for (size_t s = 0; s < bc_samples; ++s) {
                auto p = init_sample_drift();
                sample_drifts[s] = std::move(p.first);
                sample_cnts[s] = std::move(p.second);
            }
            std::atomic<size_t> done_cnt{0};
            run_ooc_jobs(bc_samples, ooc_sample_workers, [&](size_t, size_t s) {
                std::map<std::string, TensorF32> fp_live;
                fp_live[qg.input_name] = nchw_to_nhwc_f32(ds.samples[s].nchw, in_c, in_h, in_w);
                run_bc_sample(s, std::move(fp_live), sample_drifts[s], sample_cnts[s]);
                size_t d = done_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
                int pct = 65 + static_cast<int>((d * 8) / bc_samples);
                emit_q_progress_ts("bias_correction", pct, "log.stage.quantize",
                                   "Bias correction OOC sample " + std::to_string(d) + "/" + std::to_string(bc_samples));
            });
            for (size_t s = 0; s < bc_samples; ++s) {
                merge_sample_drift(sample_drifts[s], sample_cnts[s]);
            }
        } else {
            for (size_t s = 0; s < bc_samples; ++s) {
                if (bc_samples > 1) {
                    int pct = 65 + static_cast<int>((s * 8) / bc_samples);
                    emit_q_progress(on_event, "bias_correction", pct, "log.stage.quantize",
                                    "Bias correction sample " + std::to_string(s + 1) + "/" + std::to_string(bc_samples));
                }
                std::map<std::string, TensorF32> fp_live;
                if (ckpt_k > 0) {
                    if (s == 0) {
                        fp_live = ckpt0_fp;
                    } else {
                        std::map<std::string, TensorI8> unused_q;
                        if (!bc_reader.read_next_sample(fp_live, unused_q)) {
                            throw CompilerError("ANF_E_IO_READ", "Failed reading boundary checkpoint during bias correction");
                        }
                    }
                } else {
                    fp_live[qg.input_name] = nchw_to_nhwc_f32(ds.samples[s].nchw, in_c, in_h, in_w);
                }
                auto [sd, sc] = init_sample_drift();
                run_bc_sample(s, std::move(fp_live), sd, sc);
                merge_sample_drift(sd, sc);
            }
        }

        // Apply per-channel drift correction into bias_i32
        for (size_t oi = 0; oi < qg.ops.size(); ++oi) {
            int idx = qg.ops[oi].idx;
            if (!drift_sums.count(idx) || drift_cnts[idx] == 0) continue;
            auto& sc = res.solved_convs.at(idx);
            double x_scale = prof.layers[oi].in_scale;
            double inv_cnt = 1.0 / static_cast<double>(drift_cnts[idx]);
            for (size_t oc = 0; oc < sc.bias_i32.size(); ++oc) {
                double mean_drift = drift_sums[idx][oc] * inv_cnt;
                double denom = x_scale * sc.weight_scales[oc];
                if (denom <= 1e-18) continue;
                double db = rint_even(mean_drift / denom);
                double nb = static_cast<double>(sc.bias_i32[oc]) + db;
                if (nb > 2147483647.0) nb = 2147483647.0;
                if (nb < -2147483648.0) nb = -2147483648.0;
                sc.bias_i32[oc] = static_cast<int32_t>(nb);
            }
            prof.layers[oi].bias_i32 = sc.bias_i32;
            prof.layers[oi].bias_corrected = true;
        }
    }

    // Pass C: Paired FP32 vs hardware-exact INT8 simulation across calibration samples for QuantReport
    emit_q_progress(on_event, "quantize_eval", 75, "log.stage.quantize");
    std::vector<LayerMetricAccum> accums(qg.ops.size());
    for (size_t oi = 0; oi < qg.ops.size(); ++oi) {
        accums[oi].configure_hist(post_stats[oi].min_v, post_stats[oi].max_v);
    }

    std::vector<NpzEntry> dumped_outputs;
    const bool want_dump = !cfg.dump_outputs_path.empty();

    // Precompute tensor last-use map for memory-bounded evaluation
    std::map<std::string, int> eval_lu;
    for (size_t oi = 0; oi < qg.ops.size(); ++oi) {
        for (const auto& inp : qg.ops[oi].inputs) eval_lu[inp] = static_cast<int>(oi);
    }
    for (const auto& o : qg.output_names) eval_lu[o] = static_cast<int>(qg.ops.size());

    // Open streaming checkpoint reader when resuming from ckpt_k > 0
    BoundaryCheckpointReader eval_reader;
    if (ckpt_k > 0 && n_samples > 1) {
        std::string cp = checkpoint_file_path(cfg.cache_dir, fp32_fp, static_cast<int>(ckpt_k));
        bool ok = eval_reader.open(cp, static_cast<int>(ckpt_k), static_cast<uint64_t>(n_samples),
                                   fp32_fp, prefix_hashes[ckpt_k - 1]);
        if (ok) {
            std::map<std::string, TensorF32> dummy_fp;
            std::map<std::string, TensorI8> dummy_q;
            ok = eval_reader.read_next_sample(dummy_fp, dummy_q);
        }
        if (!ok) {
            eval_reader.close();
            // Gracefully degrade corrupt checkpoint to full recompute from op 0.
            ckpt_k = 0;
            ckpt0_fp.clear();
            ckpt0_q.clear();
            res.sample0_int8_tensors.clear();
            res.sample0_int8_tensors[qg.input_name] = quantize_input_sample(ds.samples[0].nchw);
        }
    }

    // Select strided candidate checkpoint cuts strictly after ckpt_k (decided on sample 0 by byte budget)
    std::set<size_t> candidate_cuts;
    if (cache_enabled && qg.ops.size() >= 4) {
        size_t stride = std::max<size_t>(1, qg.ops.size() / 10);
        for (size_t cut = ckpt_k + stride; cut < qg.ops.size(); cut += stride) {
            candidate_cuts.insert(cut);
        }
    }
    std::map<size_t, std::unique_ptr<BoundaryCheckpointWriter>> active_writers;

    using CkptSnapMap = std::map<size_t, std::pair<std::map<std::string, TensorF32>, std::map<std::string, TensorI8>>>;
    auto make_empty_accums = [&]() {
        std::vector<LayerMetricAccum> v(qg.ops.size());
        for (size_t oi = 0; oi < qg.ops.size(); ++oi) {
            v[oi].configure_hist(post_stats[oi].min_v, post_stats[oi].max_v);
        }
        return v;
    };

    auto eval_single_sample = [&](size_t s,
                                  std::map<std::string, TensorF32> fp_live,
                                  std::map<std::string, TensorI8> q_live,
                                  const std::set<size_t>& snap_cuts,
                                  std::vector<LayerMetricAccum>& out_accums,
                                  CkptSnapMap* out_snaps,
                                  std::vector<NpzEntry>* out_dumps,
                                  std::map<std::string, TensorI8>* out_sample0_q) {
        for (size_t oi = ckpt_k; oi < qg.ops.size(); ++oi) {
            const auto& op = qg.ops[oi];
            const auto& lp = prof.layers[oi];

            if (op.kind == "Conv" || op.kind == "ConvTranspose" || op.kind == "Gemm") {
                auto [pre, post] = eval_fp32_conv(fp_live.at(op.inputs[0]), op, fp_weights_ohwi.at(op.idx));
                (void)pre;
                const auto& sc = res.solved_convs.at(op.idx);
                auto qy = exec_hw_conv_per_ch(
                    q_live.at(op.inputs[0]), solved_qw_ohwi.at(op.idx),
                    sc.bias_i32, sc.scales_u8, sc.shift, op.folded,
                    op.relu, sc.use_lut, sc.lut);
                out_accums[oi].observe(post, qy, lp.out_scale);
                fp_live[op.out_name] = std::move(post);
                q_live[op.out_name] = std::move(qy);
            } else if (op.kind == "Add") {
                const auto& fa = fp_live.at(op.inputs[0]);
                const auto& fb = fp_live.at(op.inputs[1]);
                TensorF32 fy;
                fy.h = fa.h; fy.w = fa.w; fy.c = fa.c;
                fy.data.resize(fa.data.size());
                for (size_t k = 0; k < fa.data.size(); ++k) {
                    float v = fa.data[k] + fb.data[k];
                    if (op.relu && v < 0.0f) v = 0.0f;
                    fy.data[k] = v;
                }
                const auto& qa_t = q_live.at(op.inputs[0]);
                const auto& qb_t = q_live.at(op.inputs[1]);
                double sa = prof.tensor_scales.at(op.inputs[0]);
                double sb = prof.tensor_scales.at(op.inputs[1]);
                double step = lp.out_scale;
                auto lut_a = rescale_table(sa, step);
                auto lut_b = rescale_table(sb, step);
                TensorI8 qy;
                qy.h = qa_t.h; qy.w = qa_t.w; qy.c = qa_t.c;
                qy.data.resize(qa_t.data.size());
                for (size_t k = 0; k < qa_t.data.size(); ++k) {
                    int qa = (sa == step) ? static_cast<int>(qa_t.data[k]) : static_cast<int>(lut_a[static_cast<uint8_t>(qa_t.data[k])]);
                    int qb = (sb == step) ? static_cast<int>(qb_t.data[k]) : static_cast<int>(lut_b[static_cast<uint8_t>(qb_t.data[k])]);
                    qy.data[k] = clamp_i8_val(qa + qb, op.relu);
                }
                out_accums[oi].observe(fy, qy, step);
                fp_live[op.out_name] = std::move(fy);
                q_live[op.out_name] = std::move(qy);
            } else if (op.kind == "Concat") {
                TensorF32 fy;
                fy.h = op.out_h; fy.w = op.out_w; fy.c = op.out_c;
                fy.data.resize(static_cast<size_t>(op.out_h) * op.out_w * op.out_c);
                TensorI8 qy;
                qy.h = op.out_h; qy.w = op.out_w; qy.c = op.out_c;
                qy.data.resize(static_cast<size_t>(op.out_h) * op.out_w * op.out_c);
                double step = lp.out_scale;
                for (int yy = 0; yy < op.out_h; ++yy) {
                    for (int xx = 0; xx < op.out_w; ++xx) {
                        int off = 0;
                        for (const auto& k : op.inputs) {
                            const auto& ft = fp_live.at(k);
                            const auto& qt = q_live.at(k);
                            double ts = prof.tensor_scales.at(k);
                            std::memcpy(&fy.at(yy, xx, off), ft.data.data() + ft.idx(yy, xx, 0),
                                        static_cast<size_t>(ft.c) * sizeof(float));
                            for (int c = 0; c < qt.c; ++c) {
                                double q = rint_even(static_cast<double>(qt.at(yy, xx, c)) * ts / step);
                                qy.at(yy, xx, off + c) = clamp_i8_val(static_cast<int64_t>(q));
                            }
                            off += ft.c;
                        }
                    }
                }
                out_accums[oi].observe(fy, qy, step);
                fp_live[op.out_name] = std::move(fy);
                q_live[op.out_name] = std::move(qy);
            } else if (op.kind == "MaxPool") {
                auto fy = eval_fp32_maxpool(fp_live.at(op.inputs[0]), op.kh, op.kw, op.sh, op.sw,
                                            op.pt, op.pl, op.pb, op.pr);
                auto qy = hw_maxpool_nhwc(q_live.at(op.inputs[0]), op.out_h, op.out_w,
                                          op.kh, op.kw, op.sh, op.sw, op.pt, op.pl);
                out_accums[oi].observe(fy, qy, lp.out_scale);
                fp_live[op.out_name] = std::move(fy);
                q_live[op.out_name] = std::move(qy);
            } else if (op.kind == "AvgPool" || op.kind == "GAP") {
                const auto& fx = fp_live.at(op.inputs[0]);
                auto fy = (op.kind == "GAP")
                    ? eval_fp32_avgpool(fx, fx.h, fx.w, fx.h, fx.w, 0, 0, 0, 0)
                    : eval_fp32_avgpool(fx, op.kh, op.kw, op.sh, op.sw, op.pt, op.pl, op.pb, op.pr);
                auto qy = hw_avgpool_nhwc(q_live.at(op.inputs[0]), op.out_h, op.out_w,
                                          op.kh, op.kw, op.sh, op.sw, op.pt, op.pl);
                out_accums[oi].observe(fy, qy, lp.out_scale);
                fp_live[op.out_name] = std::move(fy);
                q_live[op.out_name] = std::move(qy);
            } else if (op.kind == "Resize") {
                const auto& fx = fp_live.at(op.inputs[0]);
                const auto& qx = q_live.at(op.inputs[0]);
                TensorF32 fy{op.out_h, op.out_w, op.out_c, std::vector<float>(static_cast<size_t>(op.out_h) * op.out_w * op.out_c)};
                TensorI8 qy{op.out_h, op.out_w, op.out_c, std::vector<int8_t>(static_cast<size_t>(op.out_h) * op.out_w * op.out_c)};
                for (int yy = 0; yy < op.out_h; ++yy) {
                    for (int xx = 0; xx < op.out_w; ++xx) {
                        std::memcpy(&fy.at(yy, xx, 0), fx.data.data() + fx.idx(yy / op.sy, xx / op.sx, 0), static_cast<size_t>(op.out_c) * sizeof(float));
                        std::memcpy(&qy.at(yy, xx, 0), qx.data.data() + qx.idx(yy / op.sy, xx / op.sx, 0), static_cast<size_t>(op.out_c));
                    }
                }
                out_accums[oi].observe(fy, qy, lp.out_scale);
                fp_live[op.out_name] = std::move(fy);
                q_live[op.out_name] = std::move(qy);
            } else if (op.kind == "Split") {
                const auto& fx = fp_live.at(op.inputs[0]);
                const auto& qx = q_live.at(op.inputs[0]);
                for (const auto& so : op.split_outs) {
                    TensorF32 fy{fx.h, fx.w, so.count, std::vector<float>(static_cast<size_t>(fx.h) * fx.w * so.count)};
                    TensorI8 qy{qx.h, qx.w, so.count, std::vector<int8_t>(static_cast<size_t>(qx.h) * qx.w * so.count)};
                    for (int yy = 0; yy < fx.h; ++yy) {
                        for (int xx = 0; xx < fx.w; ++xx) {
                            std::memcpy(&fy.at(yy, xx, 0), fx.data.data() + fx.idx(yy, xx, so.offset), static_cast<size_t>(so.count) * sizeof(float));
                            std::memcpy(&qy.at(yy, xx, 0), qx.data.data() + qx.idx(yy, xx, so.offset), static_cast<size_t>(so.count));
                        }
                    }
                    out_accums[oi].observe(fy, qy, lp.out_scale);
                    fp_live[so.name] = std::move(fy);
                    q_live[so.name] = std::move(qy);
                }
            } else if (op.kind == "Alias") {
                fp_live[op.out_name] = fp_live.at(op.inputs[0]);
                q_live[op.out_name] = q_live.at(op.inputs[0]);
                out_accums[oi].observe(fp_live[op.out_name], q_live[op.out_name], lp.out_scale);
            }

            if (out_sample0_q) {
                if (op.kind == "Split") {
                    for (const auto& so : op.split_outs) (*out_sample0_q)[so.name] = q_live.at(so.name);
                } else {
                    (*out_sample0_q)[op.out_name] = q_live.at(op.out_name);
                }
            }

            for (const auto& inp : op.inputs) {
                auto it = eval_lu.find(inp);
                if (it != eval_lu.end() && it->second <= static_cast<int>(oi)) {
                    fp_live.erase(inp);
                    q_live.erase(inp);
                }
            }

            size_t next_cut = oi + 1;
            if (out_snaps && snap_cuts.count(next_cut)) {
                (*out_snaps)[next_cut] = {fp_live, q_live};
            }
        }

        if (out_dumps) {
            for (const auto& oname : qg.output_names) {
                const auto& ft = fp_live.at(oname);
                const auto& qt = q_live.at(oname);
                double sc = prof.tensor_scales.at(oname);
                std::vector<float> fp_nchw(ft.data.size());
                std::vector<float> dq_nchw(qt.data.size());
                for (int y = 0; y < ft.h; ++y) {
                    for (int x = 0; x < ft.w; ++x) {
                        for (int c = 0; c < ft.c; ++c) {
                            size_t dst_i = (static_cast<size_t>(c) * ft.h + y) * ft.w + x;
                            fp_nchw[dst_i] = ft.at(y, x, c);
                            dq_nchw[dst_i] = static_cast<float>(static_cast<double>(qt.at(y, x, c)) * sc);
                        }
                    }
                }
                std::vector<int64_t> sh = (ft.h == 1 && ft.w == 1 && effective_pipe == "classification")
                    ? std::vector<int64_t>{1, ft.c}
                    : std::vector<int64_t>{1, ft.c, ft.h, ft.w};
                auto to_raw = [](const std::vector<float>& v) {
                    std::vector<uint8_t> r(v.size() * sizeof(float));
                    std::memcpy(r.data(), v.data(), r.size());
                    return r;
                };
                out_dumps->push_back({"dequant__" + oname + "__s" + std::to_string(s), "<f4", sh, to_raw(dq_nchw)});
                out_dumps->push_back({"fp32__" + oname + "__s" + std::to_string(s), "<f4", sh, to_raw(fp_nchw)});
            }
        }
    };

    auto open_and_write_s0_ckpts = [&](const CkptSnapMap& s0_snaps) {
        for (const auto& kv : s0_snaps) {
            size_t next_cut = kv.first;
            const auto& fp_s = kv.second.first;
            const auto& q_s = kv.second.second;
            uint64_t est_bytes = 0;
            for (const auto& tkv : fp_s) est_bytes += static_cast<uint64_t>(tkv.second.data.size()) * sizeof(float);
            for (const auto& tkv : q_s) est_bytes += static_cast<uint64_t>(tkv.second.data.size());
            if (est_bytes * static_cast<uint64_t>(n_samples) <= kMaxCheckpointBytesPerCut) {
                auto wr = std::make_unique<BoundaryCheckpointWriter>();
                std::string cp = checkpoint_file_path(cfg.cache_dir, fp32_fp, static_cast<int>(next_cut));
                if (wr->open(cp, static_cast<int>(next_cut), static_cast<uint64_t>(n_samples),
                             fp32_fp, prefix_hashes[next_cut - 1])) {
                    if (wr->write_sample(fp_s, q_s)) {
                        active_writers[next_cut] = std::move(wr);
                    }
                }
            }
        }
    };

    if (ooc_active && ckpt_k == 0 && n_samples >= 2 && ooc_eval_workers >= 2) {
        // Sample 0 runs on main thread with full ConvThreadPool row parallelism
        {
            emit_q_progress(on_event, "quantize_eval", 75, "log.stage.quantize",
                            "Eval sample 1/" + std::to_string(n_samples));
            std::map<std::string, TensorF32> fp_live;
            std::map<std::string, TensorI8> q_live;
            fp_live[qg.input_name] = nchw_to_nhwc_f32(ds.samples[0].nchw, in_c, in_h, in_w);
            q_live[qg.input_name] = quantize_input_sample(ds.samples[0].nchw);
            auto s0_acc = make_empty_accums();
            CkptSnapMap s0_snaps;
            std::vector<NpzEntry> s0_dumps;
            eval_single_sample(0, std::move(fp_live), std::move(q_live), candidate_cuts,
                               s0_acc, cache_enabled ? &s0_snaps : nullptr,
                               want_dump ? &s0_dumps : nullptr, &res.sample0_int8_tensors);
            for (size_t oi = 0; oi < qg.ops.size(); ++oi) accums[oi].merge_from(s0_acc[oi]);
            if (cache_enabled) open_and_write_s0_ckpts(s0_snaps);
            if (want_dump) {
                for (auto& e : s0_dumps) dumped_outputs.push_back(std::move(e));
            }
        }
        std::set<size_t> active_cut_set;
        for (const auto& kv : active_writers) active_cut_set.insert(kv.first);

        // Process samples 1..n_samples-1 in memory-bounded micro-batch waves (FP32+INT8 aware)
        for (size_t base = 1; base < n_samples; base += static_cast<size_t>(ooc_eval_workers)) {
            size_t wave_len = std::min<size_t>(static_cast<size_t>(ooc_eval_workers), n_samples - base);
            std::vector<std::vector<LayerMetricAccum>> wave_acc(wave_len);
            std::vector<CkptSnapMap> wave_snaps(wave_len);
            std::vector<std::vector<NpzEntry>> wave_dumps(wave_len);
            for (size_t bi = 0; bi < wave_len; ++bi) wave_acc[bi] = make_empty_accums();

            std::atomic<size_t> wave_done{0};
            run_ooc_jobs(wave_len, static_cast<int>(wave_len), [&](size_t, size_t bi) {
                size_t s = base + bi;
                std::map<std::string, TensorF32> fp_live;
                std::map<std::string, TensorI8> q_live;
                fp_live[qg.input_name] = nchw_to_nhwc_f32(ds.samples[s].nchw, in_c, in_h, in_w);
                q_live[qg.input_name] = quantize_input_sample(ds.samples[s].nchw);
                eval_single_sample(s, std::move(fp_live), std::move(q_live), active_cut_set,
                                   wave_acc[bi], !active_cut_set.empty() ? &wave_snaps[bi] : nullptr,
                                   want_dump ? &wave_dumps[bi] : nullptr, nullptr);
                size_t d = base + wave_done.fetch_add(1, std::memory_order_relaxed) + 1;
                int pct = 75 + static_cast<int>((d * 18) / n_samples);
                emit_q_progress_ts("quantize_eval", pct, "log.stage.quantize",
                                   "Eval OOC sample " + std::to_string(d) + "/" + std::to_string(n_samples));
            });

            // Deterministic commit in exact sample index order
            for (size_t bi = 0; bi < wave_len; ++bi) {
                for (size_t oi = 0; oi < qg.ops.size(); ++oi) accums[oi].merge_from(wave_acc[bi][oi]);
                for (auto& kv : active_writers) {
                    auto it_sn = wave_snaps[bi].find(kv.first);
                    if (it_sn != wave_snaps[bi].end() && kv.second && kv.second->is_open()) {
                        kv.second->write_sample(it_sn->second.first, it_sn->second.second);
                    }
                }
                if (want_dump) {
                    for (auto& e : wave_dumps[bi]) dumped_outputs.push_back(std::move(e));
                }
            }
        }
    } else {
        std::set<size_t> active_cut_set;
        for (size_t s = 0; s < n_samples; ++s) {
            if (n_samples > 1) {
                int pct = 75 + static_cast<int>((s * 18) / n_samples);
                emit_q_progress(on_event, "quantize_eval", pct, "log.stage.quantize",
                                "Eval sample " + std::to_string(s + 1) + "/" + std::to_string(n_samples));
            }
            std::map<std::string, TensorF32> fp_live;
            std::map<std::string, TensorI8> q_live;
            if (ckpt_k > 0) {
                if (s == 0) {
                    fp_live = ckpt0_fp;
                    q_live = ckpt0_q;
                } else {
                    if (!eval_reader.read_next_sample(fp_live, q_live)) {
                        throw CompilerError("ANF_E_IO_READ", "Failed reading boundary checkpoint sample");
                    }
                }
            } else {
                fp_live[qg.input_name] = nchw_to_nhwc_f32(ds.samples[s].nchw, in_c, in_h, in_w);
                q_live[qg.input_name] = quantize_input_sample(ds.samples[s].nchw);
            }
            auto s_acc = make_empty_accums();
            CkptSnapMap s_snaps;
            std::vector<NpzEntry> s_dumps;
            const auto& cuts = (s == 0) ? candidate_cuts : active_cut_set;
            eval_single_sample(s, std::move(fp_live), std::move(q_live), cuts,
                               s_acc, (cache_enabled && !cuts.empty()) ? &s_snaps : nullptr,
                               want_dump ? &s_dumps : nullptr, (s == 0) ? &res.sample0_int8_tensors : nullptr);
            for (size_t oi = 0; oi < qg.ops.size(); ++oi) accums[oi].merge_from(s_acc[oi]);
            if (cache_enabled) {
                if (s == 0) {
                    open_and_write_s0_ckpts(s_snaps);
                    for (const auto& kv : active_writers) active_cut_set.insert(kv.first);
                } else {
                    for (auto& kv : active_writers) {
                        auto it_sn = s_snaps.find(kv.first);
                        if (it_sn != s_snaps.end() && kv.second && kv.second->is_open()) {
                            kv.second->write_sample(it_sn->second.first, it_sn->second.second);
                        }
                    }
                }
            }
            if (want_dump) {
                for (auto& e : s_dumps) dumped_outputs.push_back(std::move(e));
            }
        }
    }

    if (want_dump && !dumped_outputs.empty()) {
        std::filesystem::path dp(cfg.dump_outputs_path);
        if (dp.has_parent_path()) std::filesystem::create_directories(dp.parent_path());
        write_npz_stored(cfg.dump_outputs_path, dumped_outputs);
    }

    // Build QuantReport
    QuantReport& rep = res.report;
    rep.schema_version = version::kQuantReportSchemaVersion;
    rep.core_version = version::kCoreVersion;
    rep.model_path = model_path;
    rep.pipeline = effective_pipe;
    rep.calib_mode = ds.mode;
    rep.calib_samples = static_cast<int>(n_samples);
    rep.act_method = act_calib_method_name(cfg.act_method);
    rep.weight_method = weight_quant_method_name(cfg.weight_method);
    rep.percentile = cfg.percentile;
    rep.bias_correction = cfg.bias_correction;
    rep.cle = cfg.cle;
    rep.sensitivity_scanned = false;
    rep.sensitivity_top_k = cfg.sensitivity_top_k;

    rep.layers.reserve(qg.ops.size());
    for (size_t oi = 0; oi < ckpt_k; ++oi) {
        rep.layers.push_back(cached_meta.layer_metrics[oi]);
    }
    for (size_t oi = ckpt_k; oi < qg.ops.size(); ++oi) {
        const auto& op = qg.ops[oi];
        const auto& lp = prof.layers[oi];

        LayerQuantMetrics m;
        m.op_idx = op.idx;
        m.name = op.name;
        m.op_type = op.kind;
        m.out_name = op.out_name;
        m.out_shape = {op.out_h, op.out_w, op.out_c};
        m.method_used = lp.act_method;
        m.overridden = lp.overridden;
        m.out_scale = lp.out_scale;
        m.shift = lp.shift;
        m.fp32_min = std::isfinite(post_stats[oi].min_v) ? post_stats[oi].min_v : 0.0;
        m.fp32_max = std::isfinite(post_stats[oi].max_v) ? post_stats[oi].max_v : 0.0;
        m.fp32_absmax = post_stats[oi].absmax;
        m.wp486_clamped_count = layer_wp486_counts[oi];
        m.uses_lut = lp.use_lut;
        accums[oi].finalize(m);
        rep.layers.push_back(std::move(m));
    }

    if (!cache_enabled) {
        rep.cache_status = "disabled";
    } else if (ckpt_k > 0) {
        rep.cache_status = "partial_hit";
    } else if (cache_fp32_hit) {
        rep.cache_status = "fp32_hit";
    } else {
        rep.cache_status = "miss";
    }
    rep.cache_fp32_hit = cache_fp32_hit;
    rep.cache_reused_layers = static_cast<int>(ckpt_k);
    finalize_report_summary(rep, qg, out_set,
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    // Commit streaming checkpoints and save Level-2 prefix metadata
    if (cache_enabled) {
        std::set<int> ckpt_set;
        if (have_meta) {
            for (int old_c : cached_meta.checkpoint_ops) {
                if (old_c > 0 && static_cast<size_t>(old_c) <= ckpt_k) {
                    ckpt_set.insert(old_c);
                }
            }
        }
        for (auto& kv : active_writers) {
            if (kv.second && kv.second->commit()) {
                ckpt_set.insert(static_cast<int>(kv.first));
            }
        }
        PrefixCacheMeta meta;
        meta.cache_version = kQuantCacheVersion;
        meta.fp32_fingerprint = fp32_fp;
        meta.input_scale = input_scale;
        meta.prefix_hashes = std::move(prefix_hashes);
        meta.layer_wp486_counts = layer_wp486_counts;
        meta.tensor_pad_values = res.tensor_pad_values;
        meta.profile = prof;
        meta.layer_metrics = rep.layers;
        meta.checkpoint_ops.assign(ckpt_set.begin(), ckpt_set.end());
        save_prefix_meta(cfg.cache_dir, meta);
    }

    // Pass D (M3): Per-Layer Isolation Sensitivity Scan (--sensitivity)
    if (cfg.sensitivity_scan && !qg.ops.empty()) {
        emit_q_progress(on_event, "sensitivity_scan", 88, "log.stage.quantize");
        auto apply_sens_result = [&](size_t target_k, double sqnr_db, double cosine) {
            auto& lm = rep.layers[target_k];
            lm.has_sensitivity = true;
            lm.sensitivity_sqnr_db = sqnr_db;
            lm.sensitivity_cosine = cosine;
            if (lm.sensitivity_sqnr_db < 18.0) {
                lm.suggestion = "High sensitivity: try --layer-override " + lm.name + ":method=minmax,bias_correction=on or QAT";
            } else if (lm.sensitivity_sqnr_db < 25.0) {
                lm.suggestion = "Moderate sensitivity: test percentile=99.99 / bias_correction=on";
            } else {
                lm.suggestion = "Low sensitivity (quantization-friendly)";
            }
        };

        const uint64_t fp32_all_bytes = estimate_fp32_all_bytes(qg, in_c, in_h, in_w);
        const bool use_sens_ooc = ooc_active && (fp32_all_bytes * 4ULL < ooc_mem_budget * 3ULL);
        if (use_sens_ooc) {
            const uint64_t remain_bytes = (ooc_mem_budget > fp32_all_bytes) ? (ooc_mem_budget - fp32_all_bytes) : 0ULL;
            const int sens_workers = std::min<int>(
                n_threads,
                static_cast<int>(std::max<uint64_t>(1ULL, remain_bytes / std::max<uint64_t>(1ULL, sample_peak_bytes))));
            // OOC Dimension C: cache full sample-0 FP32 activations once, then scan layers in parallel
            // starting directly at target_k and skipping untouched sibling branches.
            std::map<std::string, TensorF32> fp32_all;
            fp32_all[qg.input_name] = nchw_to_nhwc_f32(ds.samples[0].nchw, in_c, in_h, in_w);
            for (size_t oi = 0; oi < qg.ops.size(); ++oi) {
                const auto& op = qg.ops[oi];
                if (op.kind == "Conv" || op.kind == "ConvTranspose" || op.kind == "Gemm") {
                    auto [pre, post] = eval_fp32_conv(fp32_all.at(op.inputs[0]), op, fp_weights_ohwi.at(op.idx));
                    (void)pre;
                    fp32_all[op.out_name] = std::move(post);
                } else if (op.kind == "Add") {
                    const auto& a = fp32_all.at(op.inputs[0]);
                    const auto& b = fp32_all.at(op.inputs[1]);
                    TensorF32 y{a.h, a.w, a.c, std::vector<float>(a.data.size())};
                    for (size_t j = 0; j < a.data.size(); ++j) {
                        float v = a.data[j] + b.data[j];
                        if (op.relu && v < 0.0f) v = 0.0f;
                        y.data[j] = v;
                    }
                    fp32_all[op.out_name] = std::move(y);
                } else if (op.kind == "Concat") {
                    TensorF32 y{op.out_h, op.out_w, op.out_c, std::vector<float>(static_cast<size_t>(op.out_h) * op.out_w * op.out_c)};
                    for (int yy = 0; yy < op.out_h; ++yy)
                        for (int xx = 0; xx < op.out_w; ++xx) {
                            int off = 0;
                            for (const auto& k : op.inputs) {
                                const auto& t = fp32_all.at(k);
                                std::memcpy(&y.at(yy, xx, off), t.data.data() + t.idx(yy, xx, 0), static_cast<size_t>(t.c) * sizeof(float));
                                off += t.c;
                            }
                        }
                    fp32_all[op.out_name] = std::move(y);
                } else if (op.kind == "MaxPool") {
                    fp32_all[op.out_name] = eval_fp32_maxpool(fp32_all.at(op.inputs[0]), op.kh, op.kw, op.sh, op.sw, op.pt, op.pl, op.pb, op.pr);
                } else if (op.kind == "AvgPool" || op.kind == "GAP") {
                    const auto& fx = fp32_all.at(op.inputs[0]);
                    fp32_all[op.out_name] = (op.kind == "GAP")
                        ? eval_fp32_avgpool(fx, fx.h, fx.w, fx.h, fx.w, 0, 0, 0, 0)
                        : eval_fp32_avgpool(fx, op.kh, op.kw, op.sh, op.sw, op.pt, op.pl, op.pb, op.pr);
                } else if (op.kind == "Resize") {
                    const auto& fx = fp32_all.at(op.inputs[0]);
                    TensorF32 y{op.out_h, op.out_w, op.out_c, std::vector<float>(static_cast<size_t>(op.out_h) * op.out_w * op.out_c)};
                    for (int yy = 0; yy < op.out_h; ++yy)
                        for (int xx = 0; xx < op.out_w; ++xx)
                            std::memcpy(&y.at(yy, xx, 0), fx.data.data() + fx.idx(yy / op.sy, xx / op.sx, 0), static_cast<size_t>(op.out_c) * sizeof(float));
                    fp32_all[op.out_name] = std::move(y);
                } else if (op.kind == "Split") {
                    const auto& fx = fp32_all.at(op.inputs[0]);
                    for (const auto& so : op.split_outs) {
                        TensorF32 y{fx.h, fx.w, so.count, std::vector<float>(static_cast<size_t>(fx.h) * fx.w * so.count)};
                        for (int yy = 0; yy < fx.h; ++yy)
                            for (int xx = 0; xx < fx.w; ++xx)
                                std::memcpy(&y.at(yy, xx, 0), fx.data.data() + fx.idx(yy, xx, so.offset), static_cast<size_t>(so.count) * sizeof(float));
                        fp32_all[so.name] = std::move(y);
                    }
                } else if (op.kind == "Alias") {
                    fp32_all[op.out_name] = fp32_all.at(op.inputs[0]);
                }
            }

            std::vector<size_t> targets;
            for (size_t target_k = 0; target_k < qg.ops.size(); ++target_k) {
                const auto& top = qg.ops[target_k];
                if (top.kind == "Conv" || top.kind == "ConvTranspose" || top.kind == "Gemm" || top.kind == "Add") {
                    targets.push_back(target_k);
                }
            }
            struct SensResult {
                double sqnr_db = 99.9;
                double cosine = 1.0;
            };
            std::vector<SensResult> sens_res(targets.size());
            std::atomic<size_t> done_cnt{0};

            run_ooc_jobs(targets.size(), sens_workers, [&](size_t, size_t ti) {
                size_t target_k = targets[ti];
                std::map<std::string, TensorF32> ov_live;
                auto get_t = [&](const std::string& name) -> const TensorF32& {
                    auto it = ov_live.find(name);
                    if (it != ov_live.end()) return it->second;
                    return fp32_all.at(name);
                };

                for (size_t oi = target_k; oi < qg.ops.size(); ++oi) {
                    const auto& op = qg.ops[oi];
                    const auto& lp = prof.layers[oi];
                    if (oi == target_k) {
                        if (op.kind == "Conv" || op.kind == "ConvTranspose" || op.kind == "Gemm") {
                            auto qx = quantize_f32_tensor_sym(get_t(op.inputs[0]), lp.in_scale);
                            const auto& sc = res.solved_convs.at(op.idx);
                            auto qy = exec_hw_conv_per_ch(
                                qx, solved_qw_ohwi.at(op.idx), sc.bias_i32, sc.scales_u8,
                                sc.shift, op.folded, op.relu, sc.use_lut, sc.lut);
                            ov_live[op.out_name] = dequantize_i8_tensor(qy, lp.out_scale);
                        } else if (op.kind == "Add") {
                            double sa = prof.tensor_scales.at(op.inputs[0]);
                            double sb = prof.tensor_scales.at(op.inputs[1]);
                            double step = lp.out_scale;
                            auto qa_t = quantize_f32_tensor_sym(get_t(op.inputs[0]), sa);
                            auto qb_t = quantize_f32_tensor_sym(get_t(op.inputs[1]), sb);
                            auto lut_a = rescale_table(sa, step);
                            auto lut_b = rescale_table(sb, step);
                            TensorI8 qy{qa_t.h, qa_t.w, qa_t.c, std::vector<int8_t>(qa_t.data.size())};
                            for (size_t j = 0; j < qa_t.data.size(); ++j) {
                                int qa = (sa == step) ? static_cast<int>(qa_t.data[j]) : static_cast<int>(lut_a[static_cast<uint8_t>(qa_t.data[j])]);
                                int qb = (sb == step) ? static_cast<int>(qb_t.data[j]) : static_cast<int>(lut_b[static_cast<uint8_t>(qb_t.data[j])]);
                                qy.data[j] = clamp_i8_val(qa + qb, op.relu);
                            }
                            ov_live[op.out_name] = dequantize_i8_tensor(qy, step);
                        }
                    } else {
                        bool touched = false;
                        for (const auto& inp : op.inputs) {
                            if (ov_live.count(inp)) {
                                touched = true;
                                break;
                            }
                        }
                        if (!touched) continue;
                        if (op.kind == "Conv" || op.kind == "ConvTranspose" || op.kind == "Gemm") {
                            auto [pre, post] = eval_fp32_conv(get_t(op.inputs[0]), op, fp_weights_ohwi.at(op.idx));
                            (void)pre;
                            ov_live[op.out_name] = std::move(post);
                        } else if (op.kind == "Add") {
                            const auto& a = get_t(op.inputs[0]);
                            const auto& b = get_t(op.inputs[1]);
                            TensorF32 y{a.h, a.w, a.c, std::vector<float>(a.data.size())};
                            for (size_t j = 0; j < a.data.size(); ++j) {
                                float v = a.data[j] + b.data[j];
                                if (op.relu && v < 0.0f) v = 0.0f;
                                y.data[j] = v;
                            }
                            ov_live[op.out_name] = std::move(y);
                        } else if (op.kind == "Concat") {
                            TensorF32 y{op.out_h, op.out_w, op.out_c, std::vector<float>(static_cast<size_t>(op.out_h) * op.out_w * op.out_c)};
                            for (int yy = 0; yy < op.out_h; ++yy)
                                for (int xx = 0; xx < op.out_w; ++xx) {
                                    int off = 0;
                                    for (const auto& k : op.inputs) {
                                        const auto& t = get_t(k);
                                        std::memcpy(&y.at(yy, xx, off), t.data.data() + t.idx(yy, xx, 0), static_cast<size_t>(t.c) * sizeof(float));
                                        off += t.c;
                                    }
                                }
                            ov_live[op.out_name] = std::move(y);
                        } else if (op.kind == "MaxPool") {
                            ov_live[op.out_name] = eval_fp32_maxpool(get_t(op.inputs[0]), op.kh, op.kw, op.sh, op.sw, op.pt, op.pl, op.pb, op.pr);
                        } else if (op.kind == "AvgPool" || op.kind == "GAP") {
                            const auto& fx = get_t(op.inputs[0]);
                            ov_live[op.out_name] = (op.kind == "GAP")
                                ? eval_fp32_avgpool(fx, fx.h, fx.w, fx.h, fx.w, 0, 0, 0, 0)
                                : eval_fp32_avgpool(fx, op.kh, op.kw, op.sh, op.sw, op.pt, op.pl, op.pb, op.pr);
                        } else if (op.kind == "Resize") {
                            const auto& fx = get_t(op.inputs[0]);
                            TensorF32 y{op.out_h, op.out_w, op.out_c, std::vector<float>(static_cast<size_t>(op.out_h) * op.out_w * op.out_c)};
                            for (int yy = 0; yy < op.out_h; ++yy)
                                for (int xx = 0; xx < op.out_w; ++xx)
                                    std::memcpy(&y.at(yy, xx, 0), fx.data.data() + fx.idx(yy / op.sy, xx / op.sx, 0), static_cast<size_t>(op.out_c) * sizeof(float));
                            ov_live[op.out_name] = std::move(y);
                        } else if (op.kind == "Split") {
                            const auto& fx = get_t(op.inputs[0]);
                            for (const auto& so : op.split_outs) {
                                TensorF32 y{fx.h, fx.w, so.count, std::vector<float>(static_cast<size_t>(fx.h) * fx.w * so.count)};
                                for (int yy = 0; yy < fx.h; ++yy)
                                    for (int xx = 0; xx < fx.w; ++xx)
                                        std::memcpy(&y.at(yy, xx, 0), fx.data.data() + fx.idx(yy, xx, so.offset), static_cast<size_t>(so.count) * sizeof(float));
                                ov_live[so.name] = std::move(y);
                            }
                        } else if (op.kind == "Alias") {
                            ov_live[op.out_name] = get_t(op.inputs[0]);
                        }
                    }
                    for (const auto& inp : op.inputs) {
                        auto it = eval_lu.find(inp);
                        if (it != eval_lu.end() && it->second <= static_cast<int>(oi)) ov_live.erase(inp);
                    }
                }

                double sig_e = 0.0, noise_e = 0.0, q_e = 0.0, dot = 0.0;
                for (const auto& oname : qg.output_names) {
                    if (!fp32_all.count(oname)) continue;
                    const auto& rf = fp32_all.at(oname);
                    const auto& tf = get_t(oname);
                    for (size_t j = 0; j < rf.data.size(); ++j) {
                        double r = static_cast<double>(rf.data[j]);
                        double q = static_cast<double>(tf.data[j]);
                        double d = r - q;
                        sig_e += r * r;
                        noise_e += d * d;
                        q_e += q * q;
                        dot += r * q;
                    }
                }
                auto [sqnr_ooc, cos_ooc] = compute_sqnr_cosine(sig_e, noise_e, q_e, dot);
                sens_res[ti].sqnr_db = sqnr_ooc;
                sens_res[ti].cosine = cos_ooc;

                size_t d = done_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
                if (!targets.empty()) {
                    int pct = 88 + static_cast<int>((d * 6) / targets.size());
                    emit_q_progress_ts("sensitivity_scan", pct, "log.stage.quantize",
                                       "Sensitivity OOC " + std::to_string(d) + "/" + std::to_string(targets.size()));
                }
            });

            for (size_t ti = 0; ti < targets.size(); ++ti) {
                apply_sens_result(targets[ti], sens_res[ti].sqnr_db, sens_res[ti].cosine);
            }
        } else {
            // Sequential low-memory reference path (OOC=OFF)
            std::map<std::string, TensorF32> ref_outs;
            std::map<std::string, TensorF32> ref_live;
            ref_live[qg.input_name] = nchw_to_nhwc_f32(ds.samples[0].nchw, in_c, in_h, in_w);
            for (size_t oi = 0; oi < qg.ops.size(); ++oi) {
                const auto& op = qg.ops[oi];
                if (op.kind == "Conv" || op.kind == "ConvTranspose" || op.kind == "Gemm") {
                    auto [pre, post] = eval_fp32_conv(ref_live.at(op.inputs[0]), op, fp_weights_ohwi.at(op.idx));
                    (void)pre;
                    if (out_set.count(op.out_name)) ref_outs[op.out_name] = post;
                    ref_live[op.out_name] = std::move(post);
                } else if (op.kind == "Add") {
                    const auto& a = ref_live.at(op.inputs[0]);
                    const auto& b = ref_live.at(op.inputs[1]);
                    TensorF32 y{a.h, a.w, a.c, std::vector<float>(a.data.size())};
                    for (size_t j = 0; j < a.data.size(); ++j) {
                        float v = a.data[j] + b.data[j];
                        if (op.relu && v < 0.0f) v = 0.0f;
                        y.data[j] = v;
                    }
                    if (out_set.count(op.out_name)) ref_outs[op.out_name] = y;
                    ref_live[op.out_name] = std::move(y);
                } else if (op.kind == "Concat") {
                    TensorF32 y{op.out_h, op.out_w, op.out_c, std::vector<float>(static_cast<size_t>(op.out_h) * op.out_w * op.out_c)};
                    for (int yy = 0; yy < op.out_h; ++yy)
                        for (int xx = 0; xx < op.out_w; ++xx) {
                            int off = 0;
                            for (const auto& k : op.inputs) {
                                const auto& t = ref_live.at(k);
                                std::memcpy(&y.at(yy, xx, off), t.data.data() + t.idx(yy, xx, 0), static_cast<size_t>(t.c) * sizeof(float));
                                off += t.c;
                            }
                        }
                    if (out_set.count(op.out_name)) ref_outs[op.out_name] = y;
                    ref_live[op.out_name] = std::move(y);
                } else if (op.kind == "MaxPool") {
                    auto y = eval_fp32_maxpool(ref_live.at(op.inputs[0]), op.kh, op.kw, op.sh, op.sw, op.pt, op.pl, op.pb, op.pr);
                    if (out_set.count(op.out_name)) ref_outs[op.out_name] = y;
                    ref_live[op.out_name] = std::move(y);
                } else if (op.kind == "AvgPool" || op.kind == "GAP") {
                    const auto& fx = ref_live.at(op.inputs[0]);
                    auto y = (op.kind == "GAP")
                        ? eval_fp32_avgpool(fx, fx.h, fx.w, fx.h, fx.w, 0, 0, 0, 0)
                        : eval_fp32_avgpool(fx, op.kh, op.kw, op.sh, op.sw, op.pt, op.pl, op.pb, op.pr);
                    if (out_set.count(op.out_name)) ref_outs[op.out_name] = y;
                    ref_live[op.out_name] = std::move(y);
                } else if (op.kind == "Resize") {
                    const auto& fx = ref_live.at(op.inputs[0]);
                    TensorF32 y{op.out_h, op.out_w, op.out_c, std::vector<float>(static_cast<size_t>(op.out_h) * op.out_w * op.out_c)};
                    for (int yy = 0; yy < op.out_h; ++yy)
                        for (int xx = 0; xx < op.out_w; ++xx)
                            std::memcpy(&y.at(yy, xx, 0), fx.data.data() + fx.idx(yy / op.sy, xx / op.sx, 0), static_cast<size_t>(op.out_c) * sizeof(float));
                    if (out_set.count(op.out_name)) ref_outs[op.out_name] = y;
                    ref_live[op.out_name] = std::move(y);
                } else if (op.kind == "Split") {
                    const auto& fx = ref_live.at(op.inputs[0]);
                    for (const auto& so : op.split_outs) {
                        TensorF32 y{fx.h, fx.w, so.count, std::vector<float>(static_cast<size_t>(fx.h) * fx.w * so.count)};
                        for (int yy = 0; yy < fx.h; ++yy)
                            for (int xx = 0; xx < fx.w; ++xx)
                                std::memcpy(&y.at(yy, xx, 0), fx.data.data() + fx.idx(yy, xx, so.offset), static_cast<size_t>(so.count) * sizeof(float));
                        if (out_set.count(so.name)) ref_outs[so.name] = y;
                        ref_live[so.name] = std::move(y);
                    }
                } else if (op.kind == "Alias") {
                    auto y = ref_live.at(op.inputs[0]);
                    if (out_set.count(op.out_name)) ref_outs[op.out_name] = y;
                    ref_live[op.out_name] = std::move(y);
                }
                for (const auto& inp : op.inputs) {
                    auto it = eval_lu.find(inp);
                    if (it != eval_lu.end() && it->second <= static_cast<int>(oi)) ref_live.erase(inp);
                }
            }

            for (size_t target_k = 0; target_k < qg.ops.size(); ++target_k) {
                const auto& top = qg.ops[target_k];
                if (top.kind != "Conv" && top.kind != "ConvTranspose" && top.kind != "Gemm" && top.kind != "Add") {
                    continue;
                }
                std::map<std::string, TensorF32> live;
                live[qg.input_name] = nchw_to_nhwc_f32(ds.samples[0].nchw, in_c, in_h, in_w);
                for (size_t oi = 0; oi < qg.ops.size(); ++oi) {
                    const auto& op = qg.ops[oi];
                    const auto& lp = prof.layers[oi];
                    if (oi == target_k) {
                        if (op.kind == "Conv" || op.kind == "ConvTranspose" || op.kind == "Gemm") {
                            auto qx = quantize_f32_tensor_sym(live.at(op.inputs[0]), lp.in_scale);
                            const auto& sc = res.solved_convs.at(op.idx);
                            auto qy = exec_hw_conv_per_ch(
                                qx, solved_qw_ohwi.at(op.idx), sc.bias_i32, sc.scales_u8,
                                sc.shift, op.folded, op.relu, sc.use_lut, sc.lut);
                            live[op.out_name] = dequantize_i8_tensor(qy, lp.out_scale);
                        } else if (op.kind == "Add") {
                            double sa = prof.tensor_scales.at(op.inputs[0]);
                            double sb = prof.tensor_scales.at(op.inputs[1]);
                            double step = lp.out_scale;
                            auto qa_t = quantize_f32_tensor_sym(live.at(op.inputs[0]), sa);
                            auto qb_t = quantize_f32_tensor_sym(live.at(op.inputs[1]), sb);
                            auto lut_a = rescale_table(sa, step);
                            auto lut_b = rescale_table(sb, step);
                            TensorI8 qy{qa_t.h, qa_t.w, qa_t.c, std::vector<int8_t>(qa_t.data.size())};
                            for (size_t j = 0; j < qa_t.data.size(); ++j) {
                                int qa = (sa == step) ? static_cast<int>(qa_t.data[j]) : static_cast<int>(lut_a[static_cast<uint8_t>(qa_t.data[j])]);
                                int qb = (sb == step) ? static_cast<int>(qb_t.data[j]) : static_cast<int>(lut_b[static_cast<uint8_t>(qb_t.data[j])]);
                                qy.data[j] = clamp_i8_val(qa + qb, op.relu);
                            }
                            live[op.out_name] = dequantize_i8_tensor(qy, step);
                        }
                    } else {
                        if (op.kind == "Conv" || op.kind == "ConvTranspose" || op.kind == "Gemm") {
                            auto [pre, post] = eval_fp32_conv(live.at(op.inputs[0]), op, fp_weights_ohwi.at(op.idx));
                            (void)pre;
                            live[op.out_name] = std::move(post);
                        } else if (op.kind == "Add") {
                            const auto& a = live.at(op.inputs[0]);
                            const auto& b = live.at(op.inputs[1]);
                            TensorF32 y{a.h, a.w, a.c, std::vector<float>(a.data.size())};
                            for (size_t j = 0; j < a.data.size(); ++j) {
                                float v = a.data[j] + b.data[j];
                                if (op.relu && v < 0.0f) v = 0.0f;
                                y.data[j] = v;
                            }
                            live[op.out_name] = std::move(y);
                        } else if (op.kind == "Concat") {
                            TensorF32 y{op.out_h, op.out_w, op.out_c, std::vector<float>(static_cast<size_t>(op.out_h) * op.out_w * op.out_c)};
                            for (int yy = 0; yy < op.out_h; ++yy)
                                for (int xx = 0; xx < op.out_w; ++xx) {
                                    int off = 0;
                                    for (const auto& k : op.inputs) {
                                        const auto& t = live.at(k);
                                        std::memcpy(&y.at(yy, xx, off), t.data.data() + t.idx(yy, xx, 0), static_cast<size_t>(t.c) * sizeof(float));
                                        off += t.c;
                                    }
                                }
                            live[op.out_name] = std::move(y);
                        } else if (op.kind == "MaxPool") {
                            live[op.out_name] = eval_fp32_maxpool(live.at(op.inputs[0]), op.kh, op.kw, op.sh, op.sw, op.pt, op.pl, op.pb, op.pr);
                        } else if (op.kind == "AvgPool" || op.kind == "GAP") {
                            const auto& fx = live.at(op.inputs[0]);
                            live[op.out_name] = (op.kind == "GAP")
                                ? eval_fp32_avgpool(fx, fx.h, fx.w, fx.h, fx.w, 0, 0, 0, 0)
                                : eval_fp32_avgpool(fx, op.kh, op.kw, op.sh, op.sw, op.pt, op.pl, op.pb, op.pr);
                        } else if (op.kind == "Resize") {
                            const auto& fx = live.at(op.inputs[0]);
                            TensorF32 y{op.out_h, op.out_w, op.out_c, std::vector<float>(static_cast<size_t>(op.out_h) * op.out_w * op.out_c)};
                            for (int yy = 0; yy < op.out_h; ++yy)
                                for (int xx = 0; xx < op.out_w; ++xx)
                                    std::memcpy(&y.at(yy, xx, 0), fx.data.data() + fx.idx(yy / op.sy, xx / op.sx, 0), static_cast<size_t>(op.out_c) * sizeof(float));
                            live[op.out_name] = std::move(y);
                        } else if (op.kind == "Split") {
                            const auto& fx = live.at(op.inputs[0]);
                            for (const auto& so : op.split_outs) {
                                TensorF32 y{fx.h, fx.w, so.count, std::vector<float>(static_cast<size_t>(fx.h) * fx.w * so.count)};
                                for (int yy = 0; yy < fx.h; ++yy)
                                    for (int xx = 0; xx < fx.w; ++xx)
                                        std::memcpy(&y.at(yy, xx, 0), fx.data.data() + fx.idx(yy, xx, so.offset), static_cast<size_t>(so.count) * sizeof(float));
                                live[so.name] = std::move(y);
                            }
                        } else if (op.kind == "Alias") {
                            live[op.out_name] = live.at(op.inputs[0]);
                        }
                    }
                    for (const auto& inp : op.inputs) {
                        auto it = eval_lu.find(inp);
                        if (it != eval_lu.end() && it->second <= static_cast<int>(oi)) live.erase(inp);
                    }
                }

                double sig_e = 0.0, noise_e = 0.0, q_e = 0.0, dot = 0.0;
                for (const auto& oname : qg.output_names) {
                    if (!ref_outs.count(oname) || !live.count(oname)) continue;
                    const auto& rf = ref_outs.at(oname);
                    const auto& tf = live.at(oname);
                    for (size_t j = 0; j < rf.data.size(); ++j) {
                        double r = static_cast<double>(rf.data[j]);
                        double q = static_cast<double>(tf.data[j]);
                        double d = r - q;
                        sig_e += r * r;
                        noise_e += d * d;
                        q_e += q * q;
                        dot += r * q;
                    }
                }
                auto [sqnr, cosv] = compute_sqnr_cosine(sig_e, noise_e, q_e, dot);
                apply_sens_result(target_k, sqnr, cosv);
            }
        }
        rep.sensitivity_scanned = true;
        rep.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    res.graph = std::move(qg);
    emit_q_progress(on_event, "quantize_done", 95, "log.stage.done");
    return res;
}

JsonValue quantize_onnx_model(
    const std::string& onnx_path,
    const std::string& out_dir,
    const QuantConfig& cfg,
    const std::string& input_profile_path,
    const EventCallback& on_event) {
    emit_q_progress(on_event, "parse", 5, "log.stage.parse");
    auto model = onnx::load_onnx(onnx_path);
    std::map<std::string, std::vector<int64_t>> shapes;
    onnx::infer_shapes(model, shapes);

    std::optional<QuantProfile> loaded_prof;
    if (!input_profile_path.empty()) {
        loaded_prof = QuantProfile::load_file(input_profile_path);
    }

    auto qres = run_quantization(
        model, shapes, cfg, onnx_path,
        loaded_prof ? &(*loaded_prof) : nullptr,
        on_event);

    namespace fs = std::filesystem;
    fs::create_directories(out_dir);
    std::string prof_path = (fs::path(out_dir) / "quant_profile.json").string();
    std::string rep_json_path = (fs::path(out_dir) / "quant_report.json").string();
    std::string rep_md_path = (fs::path(out_dir) / "quant_report.md").string();

    qres.profile.save_file(prof_path);
    qres.report.save_json(rep_json_path);
    qres.report.save_markdown(rep_md_path);

    JsonValue out = JsonValue::object();
    out.set("ok", true);
    out.set("out_dir", out_dir);
    out.set("quant_profile_path", prof_path);
    out.set("quant_report_json_path", rep_json_path);
    out.set("quant_report_md_path", rep_md_path);
    if (!cfg.dump_outputs_path.empty()) {
        out.set("dump_outputs_path", cfg.dump_outputs_path);
    }
    out.set("summary", qres.report.summary_json());
    out.set("report", qres.report.to_json());
    emit_q_progress(on_event, "done", 100, "log.stage.done");
    return out;
}

}  // namespace anf
