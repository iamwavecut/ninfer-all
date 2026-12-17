// FP64 references over the actual BF16 inputs, at the Nano release's head and expert sizes.
#include "models/mistral5/kernels.h"
#include "core/device_buffer.h"
#include "cuda_availability.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::models::mistral5;
namespace k = kernels;
using k::B;

std::mt19937 rng(31);

template <class T>
struct Array {
    std::vector<T> host;
    DeviceBuffer device;

    explicit Array(std::size_t n) : host(n), device(sizeof(T) * n) {}

    T* p() { return static_cast<T*>(device.p); }

    T& operator[](int i) { return host.at(i); }

    void upload() { device.copy_from_host(host.data(), device.bytes); }

    void load() { device.copy_to_host(host.data(), device.bytes); }

    void random(float scale = 1.f) {
        for (auto& x : host) { x = T(std::uniform_real_distribution<float>(-scale, scale)(rng)); }
        upload();
    }
};

double rounded(double x) { return float(B(float(x))); }

double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }

void expect(bool ok, const std::string& msg) {
    if (!ok) { throw std::runtime_error(msg); }
}

void close(double actual, double expected, double abs, const char* item, double rel = 0) {
    if (!(std::abs(actual - expected) <= abs + rel * std::abs(expected))) {
        throw std::runtime_error(std::string(item) + " got " + std::to_string(actual) +
                                 ", expected " + std::to_string(expected));
    }
}

void wide() {
    Array<B> read(3), write(3), keep(3), norm(hidden), x(hidden), y(hidden), out(hidden);
    Array<float> streams(3 * hidden);
    read.random();
    write.random();
    keep.random();
    norm.random();
    x.random();
    y.random();
    streams.random();
    Connection c{read.p(), write.p(), keep.p(), norm.p()};
    k::write(streams.p(), c, x.p(), y.p(), 1, nullptr);
    k::read(streams.p(), read.p(), norm.p(), out.p(), 1, nullptr);
    out.load();
    std::vector<double> sum(hidden);
    for (int s = 0; s < 3; ++s) {
        for (int i = 0; i < hidden; ++i) {
            double update = double(x[i]) + double(y[i]);
            double v      = streams[s * hidden + i] * (1 - .1 * sigmoid(-float(keep[s]))) +
                            2 * sigmoid(write[s]) * update;
            sum[i] += sigmoid(read[s]) * v;
        }
    }
    double rms =
        std::sqrt(std::inner_product(sum.begin(), sum.end(), sum.begin(), 0.) / hidden + 1e-5);
    for (int i = 0; i < hidden; ++i) {
        close(out[i], sum[i] / rms * float(norm[i]), 1e-5, "wide", .004);
    }
}

void recurrent() {
    constexpr int n = 5, Q = heads * key, K = 3 * Q, V = 3 * heads * value;
    Array<B> q(n * Q), keys(n * K), v(n * V), b(n * heads * 3), decay(n * heads),
        gate(n * heads * value), out(n * heads * value), a(heads), dt(heads), norm(heads * value),
        hist(k::history), qc(4 * Q), kc(4 * K), vc(4 * V);
    Array<float> s(k::state_values);
    q.random();
    keys.random();
    v.random();
    b.random();
    decay.random();
    gate.random();
    a.random();
    dt.random();
    norm.random();
    hist.random();
    qc.random();
    kc.random();
    vc.random();
    s.random(.01f);
    Layer l{};
    l.q_conv = qc.p();
    l.k_conv = kc.p();
    l.v_conv = vc.p();
    l.dt     = dt.p();
    l.a_log  = a.p();
    l.o_norm = norm.p();
    for (int start : {0, 3}) {
        k::Delta d{q.p() + start * Q,
                   keys.p() + start * K,
                   v.p() + start * V,
                   b.p() + start * heads * 3,
                   decay.p() + start * heads,
                   gate.p() + start * heads * value,
                   out.p() + start * heads * value};
        k::delta(l, d, hist.p(), s.p(), start ? 2 : 3, nullptr);
    }
    out.load();
    auto conv = [&](Array<B>& x, Array<B>& w, int dim, int offset, int t, int c) {
        double z = 0;
        for (int j = 0; j < 4; ++j) {
            int at = t - 3 + j;
            z += double(w[4 * c + j]) *
                 double(at < 0 ? hist[offset + (at + 3) * dim + c] : x[at * dim + c]);
        }
        return rounded(z * sigmoid(z));
    };
    auto unit = [](double* x) {
        double l2 = std::sqrt(std::inner_product(x, x + key, x, 0.) + 1e-6);
        for (int i = 0; i < key; ++i) { x[i] /= l2; }
    };
    std::vector<double> state(s.host.begin(), s.host.end());
    for (int t = 0; t < n; ++t) {
        for (int h = 0; h < heads; ++h) {
            int th        = t * heads + h;
            double f      = std::exp(-std::exp(double(a[h])) *
                                     std::log1p(std::exp(double(decay[th]) + double(dt[h]))));
            double* block = state.data() + h * key * value;
            for (int j = 0; j < key * value; ++j) { block[j] *= f; }
            for (int r = 0; r < 3; ++r) {
                double kvec[key];
                int sub = h * 3 + r;
                for (int i = 0; i < key; ++i) {
                    kvec[i] = conv(keys, kc, K, 3 * Q, t, sub * key + i);
                }
                unit(kvec);
                for (int j = 0; j < value; ++j) {
                    double* row   = block + j * key;
                    double error  = conv(v, vc, V, 3 * (Q + K), t, sub * value + j) -
                                    std::inner_product(row, row + key, kvec, 0.);
                    double update = error * sigmoid(b[3 * th + r]);
                    for (int i = 0; i < key; ++i) { row[i] += update * kvec[i]; }
                }
            }
            double qvec[key], z[value];
            for (int i = 0; i < key; ++i) { qvec[i] = conv(q, qc, Q, 0, t, h * key + i); }
            unit(qvec);
            for (int j = 0; j < value; ++j) {
                double dot = std::inner_product(qvec, qvec + key, block + j * key, 0.);
                double g   = gate[th * value + j];
                z[j]       = rounded(dot / std::sqrt(double(key))) * g * sigmoid(g);
            }
            double rms = std::sqrt(std::inner_product(z, z + value, z, 0.) / value + 1e-5);
            for (int j = 0; j < value; ++j) {
                close(out[th * value + j], z[j] / rms * float(norm[h * value + j]), .002,
                      "GDP gate", .005);
            }
        }
    }
    s.load();
    for (int i = 0; i < k::state_values; ++i) { close(s[i], state[i], 2e-5, "GDP state"); }
}

void routing() {
    Array<float> logits(2 * experts), bias(experts), w(2 * selected);
    Array<int> ids(2 * selected);
    for (int i = 0; i < experts; ++i) {
        logits[i] = float(i % 23 - 11) / 8;
        bias[i]   = i % 51 == 0 ? 1.f : 0.f;
    }
    logits.upload();
    bias.upload();
    k::route(logits.p(), bias.p(), ids.p(), w.p(), 2, nullptr);
    ids.load();
    w.load();
    for (int t = 0; t < 2; ++t) {
        std::vector<int> order(experts);
        std::iota(order.begin(), order.end(), 0);
        auto p = [&](int i) { return sigmoid(logits[t * experts + i]); };
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return p(a) + bias[a] > p(b) + bias[b]; });
        double sum = 0;
        for (int j = 0; j < selected; ++j) { sum += p(order[j]); }
        for (int j = 0; j < selected; ++j) {
            expect(ids[t * selected + j] == order[j], "router index");
            close(w[t * selected + j], 3.16 * p(order[j]) / sum, 2e-6, "router weight");
        }
    }
}

void products() {
    constexpr int bytes = latent * width / 32 * 17;
    Array<unsigned char> up(bytes), down(bytes);
    Array<int> ids(selected);
    Array<float> w(selected);
    Array<B> x(latent), norm(latent), mid(selected * width), y(selected * latent), out(latent);
    for (auto* u : {&up, &down}) {
        for (int i = 0; i < bytes; ++i) {
            (*u)[i] = static_cast<unsigned char>(i % 17 ? rng() % 256 : 119 + rng() % 3);
        }
        u->upload();
    }
    x.random();
    norm.random();
    ids.upload();
    w.random();
    Layer layer{};
    layer.w1          = up.p();
    layer.w2          = down.p();
    layer.latent_norm = norm.p();
    k::moe(layer, nullptr, ids.p(), w.p(), x.p(), mid.p(), y.p(), out.p(), 1, nullptr);
    mid.load();
    y.load();
    out.load();
    const double mag[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    auto dot           = [&](Array<unsigned char>& a, int row, int cols, const auto& input) {
        double z = 0;
        for (int i = 0; i < cols; ++i) {
            auto* p  = a.host.data() + 17 * ((row * cols + i) / 32);
            int code = (p[1 + i % 16] >> (i % 32 >= 16 ? 4 : 0)) & 15;
            z += std::ldexp(mag[code % 8], int(p[0]) - 127) * (code >= 8 ? -1 : 1) *
                 double(input[i]);
        }
        return z;
    };
    std::vector<double> activated(width), sum(latent);
    for (int i = 0; i < width; ++i) {
        double z     = 16 * std::tanh(std::max(0., dot(up, i, latent, x.host)) / 16);
        activated[i] = rounded(z * z);
        close(mid[i], activated[i], 2e-6, "expert up", .008);
    }
    for (int i = 0; i < latent; ++i) {
        double z = rounded(dot(down, i, width, activated));
        close(y[i], z, 1e-4, "expert down", .008);
        sum[i] = z * std::accumulate(w.host.begin(), w.host.end(), 0.);
    }
    double rms =
        std::sqrt(std::inner_product(sum.begin(), sum.end(), sum.begin(), 0.) / latent + 1e-5);
    for (int i = 0; i < latent; ++i) {
        close(out[i], sum[i] / rms * float(norm[i]), .002, "latent RMS", .01);
    }
}

void attention() {
    constexpr int base = index_top - 1, n = 5, end = base + n, C = k::cache_width;
    Array<int> pos(1), top(n * index_top);
    Array<unsigned> scores(n * end);
    Array<B> cache(end * C), q(n * 4096), keys(n * 256), v(n * 256), iq(n * 512), ik(n * 128),
        iw(n * 4), y(n * 4096);
    pos[0] = base;
    pos.upload();
    q.random(.25f);
    keys.random();
    v.random();
    iq.random();
    ik.random();
    iw.random();
    cache.random();
    for (int i = 0; i < 4; ++i) { iw[4 + i] = B(0.f); }
    iw.upload();
    k::Attention a{q.p(), keys.p(), v.p(), iq.p(), ik.p(), iw.p(), y.p(), scores.p(), top.p()};
    k::attend(a, cache.p(), pos.p(), end, n, nullptr);
    top.load();
    y.load();
    auto fp8 = [](Array<B>& x) {
        for (std::size_t j = 0; j < x.host.size(); j += 128) {
            double max = 0;
            for (int i = 0; i < 128; ++i) { max = std::max(max, std::abs(double(x.host[j + i]))); }
            double s = std::exp2(std::ceil(std::log2(max / 448.)));
            for (int i = 0; i < 128; ++i) {
                double z      = double(x.host[j + i]) / s;
                double step   = std::exp2(std::max(-9., std::floor(std::log2(std::abs(z))) - 3));
                x.host[j + i] = B(float(std::nearbyint(z / step) * step * s));
            }
        }
    };
    fp8(keys);
    fp8(v);
    fp8(iq);
    fp8(ik);
    for (int t = 0; t < n; ++t) {
        int p = base + t;
        std::copy_n(&keys[t * 256], 256, &cache[p * C]);
        std::copy_n(&v[t * 256], 256, &cache[p * C + 256]);
        std::copy_n(&ik[t * 128], 128, &cache[p * C + 512]);
        std::vector<int> order(p + 1);
        std::iota(order.begin(), order.end(), 0);
        if (p >= index_top) {
            std::vector<double> score(p + 1);
            for (int i = 0; i <= p; ++i) {
                for (int h = 0; h < 4; ++h) {
                    double dot = 0;
                    for (int j = 0; j < 128; ++j) {
                        dot += double(iq[(t * 4 + h) * 128 + j]) * double(cache[i * C + 512 + j]);
                    }
                    score[i] += std::max(0., dot) * float(iw[t * 4 + h]);
                }
            }
            std::stable_sort(order.begin(), order.end(),
                             [&](int i, int j) { return score[i] > score[j]; });
            order.resize(index_top);
            std::sort(order.begin(), order.end());
            expect(std::equal(order.begin(), order.end(), &top[t * index_top]),
                   "DSA top 2048 at row " + std::to_string(t));
        }
        for (int h = 0; h < 16; ++h) {
            double z[256] = {}, sum = 0;
            for (int i : order) {
                double dot = 0;
                for (int j = 0; j < 256; ++j) {
                    dot += double(q[(16 * t + h) * 256 + j]) * double(cache[i * C + j]);
                }
                double weight = std::exp(dot / 16);
                sum += weight;
                for (int j = 0; j < 256; ++j) { z[j] += weight * double(cache[i * C + 256 + j]); }
            }
            for (int j = 0; j < 256; ++j) {
                close(y[(16 * t + h) * 256 + j], z[j] / sum, 2e-6, "MQA", .004);
            }
        }
    }
}

void draft() {
    // At a chunk boundary the first pair uses the preceding target's final row.
    constexpr int n = 3;
    Array<B> table(n * hidden), h(n * hidden), prior(hidden), we(hidden), wh(hidden),
        paired(2 * n * hidden), sum(n * hidden), out(n * hidden);
    Array<int> ids(n);
    table.random();
    h.random();
    prior.random();
    we.random();
    wh.random();
    ids.host = {2, 0, 1};
    ids.upload();
    k::draft_input(ids.p(), table.p(), prior.p(), h.p(), we.p(), wh.p(), paired.p(), n, nullptr);
    k::residual_norm(h.p(), table.p(), table.p(), wh.p(), sum.p(), out.p(), n, nullptr);
    out.load();
    sum.load();
    paired.load();
    for (int t = 0; t < n; ++t) {
        for (int part = 0; part < 3; ++part) {
            double sq = 0;
            std::vector<double> x(hidden);
            for (int i = 0; i < hidden; ++i) {
                int j = t * hidden + i;
                x[i]  = part == 0   ? double(table[ids[t] * hidden + i])
                        : part == 1 ? double(t ? h[j - hidden] : prior[i])
                                    : double(h[j]) + 2 * double(table[j]);
                sq += x[i] * x[i];
                if (part == 2) { close(sum[j], rounded(x[i]), 0, "MTP residual"); }
            }
            double inv = 1 / std::sqrt(sq / hidden + 1e-5);
            for (int i = 0; i < hidden; ++i) {
                double actual = part == 2 ? double(out[t * hidden + i])
                                          : double(paired[(2 * t + part) * hidden + i]);
                close(actual, x[i] * inv * float(part == 0 ? we[i] : wh[i]), 1e-6, "MTP pair",
                      .004);
            }
        }
    }
}

void pixtral() {
    constexpr int w = 6, n = 4 * w, h = 2048;
    Array<B> x(n * h), update(n * h), norm(h), normalized(n * h), merged(n * h);
    Array<B> q(n * h), kvec(n * h), gate(n * h), up(n * h);
    x.random();
    update.random();
    norm.random();
    q.random();
    kvec.random();
    gate.random();
    up.random();
    k::vision_norm(x.p(), update.p(), norm.p(), normalized.p(), n, nullptr);
    k::vision_merge(normalized.p(), merged.p(), n, w, nullptr);
    k::vision_rope(q.p(), kvec.p(), n, w, nullptr);
    k::vision_activation(gate.p(), up.p(), n * h, nullptr);
    k::vision_activation(up.p(), nullptr, n * h, nullptr);
    auto q0 = q.host, k0 = kvec.host, gate0 = gate.host, up0 = up.host;
    q.load();
    kvec.load();
    merged.load();
    gate.load();
    up.load();
    for (int t = 0; t < n; ++t) {
        double sq = 0;
        for (int c = 0; c < h; ++c) {
            int j    = t * h + c;
            double z = rounded(double(x[j]) + double(update[j]));
            sq += z * z;
        }
        for (int c = 0; c < h; ++c) {
            int j     = t * h + c;
            double z  = rounded(double(x[j]) + double(update[j]));
            int cell  = (t / w / 2) * (w / 2) + (t % w) / 2;
            int pixel = (t / w % 2) * 2 + t % 2;
            close(merged[(cell * h + c) * 4 + pixel], z * float(norm[c]) / std::sqrt(sq / h + 1e-5),
                  1e-6, "patch merge", .004);
            double f = gate0[j], g = up0[j];
            close(gate[j], f * sigmoid(f) * g, 1e-6, "SwiGLU", .004);
            close(up[j],
                  .5 * g *
                      (1 + std::tanh(std::sqrt(2 / std::acos(-1.)) * (g + .044715 * g * g * g))),
                  1e-6, "GELU", .004);
            if (c % 2) { continue; }
            int pair     = (c % 128) / 2;
            int freq     = (pair % 32) * 2 + int(pair >= 32);
            double angle = double(pair < 32 ? t / w : t % w) / std::pow(10000., freq / 64.);
            auto rotate  = [&](auto& original, auto& actual) {
                double a = original[j], b = original[j + 1];
                close(actual[j], a * std::cos(angle) - b * std::sin(angle), 1e-6, "vision cosine",
                      .004);
                close(actual[j + 1], b * std::cos(angle) + a * std::sin(angle), 1e-6, "vision sine",
                      .004);
            };
            rotate(q0, q);
            rotate(k0, kvec);
        }
    }
}

} // namespace

int main() {
    int devices = 0;
    auto err    = cudaGetDeviceCount(&devices);
    if (ninfer::test::cuda_unavailable(err) || (err == cudaSuccess && !devices)) { return 77; }
    try {
        wide();
        recurrent();
        routing();
        products();
        attention();
        draft();
        pixtral();
        std::cout << "Mistral 5 wide residual, GDP, MoE, DSA, MTP and Pixtral passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
