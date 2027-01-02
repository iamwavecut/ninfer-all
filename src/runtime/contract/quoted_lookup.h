#pragma once
#include "ninfer/base.h"
#include <algorithm>
#include <cstdlib>
#include <exception>
#include <string_view>
#include <span>
#include <string>
#include <vector>

namespace ninfer::runtime {
// Request-local proposal source for JSON strings and nested strings inside tool arguments.
// Reads only the current prompt. All proposals still go through the ordinary target verifier.
class QuotedLookup {
    using T                           = TokenId;
    using Span                        = std::span<const T>;
    static constexpr unsigned buckets = 1u << 16;
    static constexpr unsigned key     = 4;
    std::vector<T> tokens;
    std::vector<int> head, prev;
    bool attempted = false;

    static unsigned hash(Span seq) {
        unsigned x = 0;
        for (T t : seq.last(key)) x = x * 16777619u + unsigned(t);
        return (x ^ (x >> 16)) & (buckets - 1);
    }

    static std::string quote(const std::string& src) {
        std::string out;
        out.reserve(src.size());
        for (char c : src) {
            switch (c) {
            case '\n':
                out += "\\n";
                break;
            case '\t':
                out += "\\t";
                break;
            case '\r':
                out += "\\r";
                break;
            case '"':
            case '\\':
                out += '\\';
                out += c;
                break;
            default:
                out += c;
            }
        }
        return out;
    }
public:
    static bool enabled() {
        static bool on = [] {
            const char* v = std::getenv("NINFER_QUOTED_LOOKUP");
            return v && std::string_view(v) == "1";
        }();
        return on;
    }

    template <class Frontend>
    void prepare(const Frontend& f, Span prompt, Span output) {
        if (attempted || output.size() < 8 || prompt.size() < 16) return;
        try {
            int depth = 0;
            std::string tail;
            for (auto t : output.last(std::min<std::size_t>(output.size(), 20)))
                tail += f.token_bytes(t);
            if (tail.find("\\\"") != std::string::npos ||
                tail.find("\\\\\\\\") != std::string::npos)
                depth = 2;
            else if (tail.find("\\\\") != std::string::npos)
                depth = 1;
            if (!depth) return;
            attempted = true;
            std::string text;
            for (auto t : prompt) {
                if (t < 0)
                    text += '\n';
                else
                    text += f.token_bytes(t);
                if (text.size() > 2u * 1024 * 1024) return;
            }
            text = quote(text);
            if (depth == 2) text = quote(text);
            auto encoded = f.tokenize_text(text, false);
            if (encoded.size() > 1024 * 1024) return;
            prev.resize(encoded.size());
            head.assign(buckets, -1);
            for (unsigned i = key; i < encoded.size(); ++i) {
                int& h  = head[hash(Span(encoded).first(i))];
                prev[i] = h;
                h       = int(i);
            }
            tokens = std::move(encoded);
        } catch (const std::exception&) {
            // A frontend may reject a reconstructed prompt. Ordinary lookup remains valid.
            attempted = true;
            tokens.clear();
        }
    }

    unsigned draft(Span seq, unsigned limit, T* out, unsigned min_match = key) const {
        if (tokens.empty() || seq.size() < std::max(key, min_match) || !limit) return 0;
        const unsigned max_n = unsigned(std::min<std::size_t>(seq.size(), 96));
        unsigned best = 0, follow = 0;
        int ticks = 48;
        for (int i = head[hash(seq)]; i >= 0 && ticks-- > 0; i = prev[i]) {
            unsigned n = 0;
            while (n < max_n && n < unsigned(i) && seq[seq.size() - n - 1] == tokens[i - n - 1])
                ++n;
            if (n > best) {
                best   = n;
                follow = unsigned(i);
                if (n == max_n) break;
            }
        }
        if (best < min_match) return 0;
        const unsigned n = std::min({limit, unsigned(tokens.size() - follow),
                                     best >= 14  ? 31u
                                     : best >= 6 ? 15u
                                                 : 7u});
        std::copy_n(tokens.data() + follow, n, out);
        return n;
    }
};
} // namespace ninfer::runtime
