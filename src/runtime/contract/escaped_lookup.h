#pragma once

#include "ninfer/base.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::runtime {

// A model's tokenizer, for a proposer that works on text.
struct TokenText {
    // A token's text; empty for a special or added token and for an id the vocabulary skips.
    std::function<std::string_view(TokenId)> bytes;
    // The tokens of the whole characters that a text begins with.
    std::function<std::vector<TokenId>(std::string_view)> tokens;
};

// Copies between text and its form inside a JSON string. A model that puts a file into a JSON
// argument of a tool call writes \n for each newline and \" for each quote, \\n and \\\" in a JSON
// text inside another, and one that read a file in a tool's JSON result writes it without them. The
// tokens of the copy are then not those of its source, and a context lookup (lookup_draft.h) loses
// the copy at every escape.
//
// This one compares text. The sequence's last tokens are unescaped once or twice, or escaped once
// or twice, and searched in the text of the sequence before them; what follows there, escaped or
// unescaped the same way, becomes the drafts. It takes a source that gives the last N tokens if one
// of the matched characters is an escape, the sign of the other form, and then keeps to that source
// as lookup_draft keeps to its own: through an edit too, after which it finds the place again by
// kHotTokens tokens near where the source would be.
//
// Verification decides about the drafts as about any others.
class EscapedLookup {
public:
    // The sequence's last tokens that are compared with a source.
    static constexpr std::size_t kTail = 64;

    struct Copy {
        std::vector<TokenId> tokens;
        std::size_t matched = 0; // the sequence's last tokens that the source gives, up to kTail
        std::size_t source  = 0; // the source's next token, as its place in the sequence
        bool escapes        = false; // the matched text has an escape
    };

    void reset() noexcept { *this = {}; }

    // Up to `most` tokens that continue `ledger`, whose last token may still change (LookupIndex).
    // Reset before replacing any earlier one.
    [[nodiscard]] Copy propose(std::span<const TokenId> ledger, const TokenText& tokenizer,
                               std::size_t ngram, std::size_t most) {
        const std::size_t size = ledger.size();
        if (most == 0 || ngram == 0 || size <= ngram) { return {}; }
        if (size <= ends_.size()) { reset(); }
        if (depth_ != 0 && size - std::min(size, at_) > kTail) { depth_ = 0; }

        std::size_t first = size;
        while (first > 0 && size - first < std::max(kTail, ngram) &&
               !tokenizer.bytes(ledger[first - 1]).empty()) {
            --first;
        }
        if (size - first < ngram) { return {}; }
        Tail written;
        for (const TokenId token : ledger.subspan(first)) {
            written.begins.push_back(static_cast<int>(written.text.size()));
            written.text += tokenizer.bytes(token);
        }
        if (depth_ == 0 && written.text.find_first_of("\\\"\n\t\r") == std::string::npos) {
            return {};
        }
        read(ledger.first(size - 1), tokenizer);

        struct Found {
            int depth           = 0;
            std::size_t follow  = 0;
            std::size_t matched = 0;
            bool escapes        = false;
            std::string pending;
        } best;
        const std::array depths{depth_, 1, 2, -1, -2};
        for (std::size_t i = 0; i < depths.size(); ++i) {
            const int depth = depths[i];
            if (depth == 0 || (i != 0 && depth == depth_) || (depth < 0 && !escapes_)) { continue; }
            Tail tail = written;
            for (int level = 0; level < std::abs(depth); ++level) {
                depth > 0 ? unescape(tail, level) : escape(tail);
            }
            const std::size_t length = tail.text.size();
            // The characters of the last `tokens` tokens; none where they are no one JSON string's.
            const auto span = [&](std::size_t tokens) {
                const int begin = tail.begins[tail.begins.size() - tokens];
                return begin == kNone ? std::string::npos : length - static_cast<std::size_t>(begin);
            };
            std::size_t follow = std::string::npos, common = 0;
            const auto take = [&](std::size_t place, std::size_t least) {
                const std::size_t count = same(place, tail.text);
                if (least == std::string::npos || count < least || count <= common) { return false; }
                follow = place;
                common = count;
                return true;
            };
            if (depth == depth_) {
                const std::size_t since = size - at_;
                const std::size_t ahead = since == 0                     ? 0
                                          : since <= tail.begins.size() ? span(since)
                                                                         : std::string::npos;
                if (ahead != std::string::npos && !take(follow_ + ahead, span(ngram)) &&
                    ngram > kHotTokens) {
                    const std::size_t place = follow_ + ahead, least = span(kHotTokens);
                    // Ahead of the source first (a deletion), then behind it (an insertion).
                    for (std::size_t d = 0; d <= kHotWindow; ++d) {
                        if (take(place + d, least) || (d <= place && take(place - d, least))) {
                            break;
                        }
                    }
                }
            }
            if (follow == std::string::npos && tail.escape != kNone) {
                const std::size_t least =
                    std::max(span(ngram), length - static_cast<std::size_t>(tail.escape));
                find(tail.text, [&](std::size_t place) {
                    (void)take(place, least);
                    return common == length;
                });
            }
            if (follow == std::string::npos) { continue; }
            const auto matched = static_cast<std::size_t>(
                std::ranges::count_if(tail.begins, [&](int begin) {
                    return begin != kNone && length - static_cast<std::size_t>(begin) <= common;
                }));
            if (matched <= best.matched) { continue; }
            best = {depth, follow, matched,
                    tail.escape != kNone &&
                        length - static_cast<std::size_t>(tail.escape) <= common,
                    std::move(tail.pending)};
            if (depth == depth_) { break; }
        }
        if (best.depth == 0) { return {}; }
        depth_  = best.depth;
        follow_ = best.follow;
        at_     = size;

        bool whole             = true;
        const std::string next = continuation(best.depth, best.follow, best.pending, most, whole);
        if (next.empty()) { return {}; }
        Copy copy{tokenizer.tokens(next), best.matched,
                  static_cast<std::size_t>(std::ranges::upper_bound(ends_, best.follow) -
                                           ends_.begin()),
                  best.escapes};
        // The last token of a text that was cut may be a part of the source's.
        if (!whole && copy.tokens.size() <= most && !copy.tokens.empty()) { copy.tokens.pop_back(); }
        copy.tokens.resize(std::min(copy.tokens.size(), most));
        return copy;
    }

private:
    static constexpr int kNone = -1;
    // What stands for a token without text in the sequence's text: no text has this byte.
    static constexpr char kStop = '\xff';
    static constexpr std::size_t kKey       = 8;
    static constexpr std::size_t kBuckets   = std::size_t{1} << 16;
    static constexpr int kCandidates        = 64;
    static constexpr std::size_t kHotTokens = 4;
    static constexpr std::size_t kHotWindow = 256;
    static constexpr std::size_t kTokenBytes = 16;

    // The sequence's last text in the form it is compared in.
    struct Tail {
        std::string text;
        std::vector<int> begins; // where each of the last tokens begins in it, kNone where it is cut off
        int escape = kNone;      // where the last escape begins in it
        // The sequence's last characters that it leaves out: the beginning of an escape.
        std::string pending;
    };

    std::string text_;                 // the text of the sequence's tokens so far
    std::vector<std::uint32_t> ends_;  // where each of them ends in it
    // The places of `text_` by the kKey bytes before them: the newest of each hash, and for each
    // place the one before it, both one more than the place, 0 for none.
    std::vector<std::uint32_t> heads_, links_;
    bool escapes_ = false; // `text_` has a backslash
    // The source of the last copy: how many times its text is escaped for the sequence's (negative:
    // unescaped), its next character, and the sequence's size then. Depth 0: none.
    int depth_          = 0;
    std::size_t follow_ = 0;
    std::size_t at_     = 0;

    // The character that a backslash and `letter` stand for in a JSON string, 0 for none.
    [[nodiscard]] static char plain(char letter) noexcept {
        switch (letter) {
        case 'n': return '\n';
        case 't': return '\t';
        case 'r': return '\r';
        case 'b': return '\b';
        case 'f': return '\f';
        case '"':
        case '\\':
        case '/': return letter;
        default: return 0;
        }
    }

    // The letter after the backslash for a character that a JSON string escapes, 0 for any other.
    [[nodiscard]] static char letter(char character) noexcept {
        switch (character) {
        case '\n': return 'n';
        case '\t': return 't';
        case '\r': return 'r';
        case '\b': return 'b';
        case '\f': return 'f';
        case '"':
        case '\\': return character;
        default: return 0;
        }
    }

    [[nodiscard]] static std::string escaped(std::string_view text) {
        std::string out;
        out.reserve(text.size() + text.size() / 8 + 1);
        for (const char c : text) {
            if (const char e = letter(c); e != 0) {
                out += '\\';
                out += e;
            } else {
                out += c;
            }
        }
        return out;
    }

    static void escape(Tail& tail) {
        std::string out;
        std::size_t mark = 0;
        tail.escape      = kNone;
        for (std::size_t i = 0; i < tail.text.size(); ++i) {
            while (mark < tail.begins.size() && tail.begins[mark] <= static_cast<int>(i)) {
                tail.begins[mark++] = static_cast<int>(out.size());
            }
            if (const char e = letter(tail.text[i]); e != 0) {
                tail.escape = static_cast<int>(out.size());
                out += '\\';
                out += e;
            } else {
                out += tail.text[i];
            }
        }
        tail.text = std::move(out);
    }

    // The characters of the JSON string that `tail` ends in, already unescaped `level` times.
    static void unescape(Tail& tail, int level) {
        std::string out;
        std::size_t mark = 0, i = 0;
        tail.escape         = kNone;
        const auto pass_to  = [&](std::size_t end, bool cut) {
            while (mark < tail.begins.size() && tail.begins[mark] < static_cast<int>(end)) {
                if (tail.begins[mark] != kNone) {
                    tail.begins[mark] = cut ? kNone : static_cast<int>(out.size());
                }
                ++mark;
            }
        };
        while (i < tail.text.size()) {
            char c               = tail.text[i];
            std::size_t length   = 1;
            bool inside          = c != '"' && c != '\n';
            const bool backslash = c == '\\';
            if (backslash) {
                if (i + 1 == tail.text.size()) { break; }
                c      = plain(tail.text[i + 1]);
                length = 2;
                inside = c != 0;
            }
            if (!inside) {
                // The string begins after it, or this is none.
                out.clear();
                tail.escape = kNone;
                std::fill_n(tail.begins.begin(), mark, kNone);
                pass_to(i + length, true);
            } else {
                pass_to(i + length, false);
                if (backslash) { tail.escape = static_cast<int>(out.size()); }
                out += c;
            }
            i += length;
        }
        std::string rest = tail.text.substr(i);
        for (int k = 0; k < level; ++k) { rest = escaped(rest); }
        tail.pending = rest + tail.pending;
        pass_to(tail.text.size() + 1, false);
        tail.text = std::move(out);
    }

    // What a JSON string's characters before its end, or before what is none, stand for.
    [[nodiscard]] static std::string unescaped(std::string_view text) {
        std::string out;
        for (std::size_t i = 0; i < text.size(); ++i) {
            char c = text[i];
            if (c == '"' || c == '\n') { break; }
            if (c == '\\') {
                if (++i == text.size() || (c = plain(text[i])) == 0) { break; }
            }
            out += c;
        }
        return out;
    }

    [[nodiscard]] static std::size_t bucket(const char* key) noexcept {
        std::uint64_t word;
        static_assert(sizeof(word) == kKey);
        std::memcpy(&word, key, sizeof(word));
        return static_cast<std::size_t>((word * 0x9e3779b97f4a7c15ULL) >> 48);
    }
    static_assert(kBuckets == std::size_t{1} << 16);

    void read(std::span<const TokenId> tokens, const TokenText& tokenizer) {
        for (const TokenId token : tokens.subspan(ends_.size())) {
            const std::string_view bytes = tokenizer.bytes(token);
            if (bytes.empty()) {
                text_ += kStop;
            } else {
                text_ += bytes;
                escapes_ = escapes_ || bytes.find('\\') != std::string_view::npos;
            }
            ends_.push_back(static_cast<std::uint32_t>(text_.size()));
        }
        if (heads_.empty()) { heads_.resize(kBuckets); }
        links_.reserve(text_.size());
        for (std::size_t place = links_.size(); place < text_.size(); ++place) {
            std::uint32_t before = 0;
            if (place >= kKey) {
                before = std::exchange(heads_[bucket(text_.data() + place - kKey)],
                                       static_cast<std::uint32_t>(place + 1));
            }
            links_.push_back(before);
        }
    }

    // Calls `visit` with the places that may follow `tail`, the newest first, until it is true.
    template<class Visit>
    void find(const std::string& tail, Visit visit) const {
        if (tail.size() < kKey) { return; }
        std::uint32_t link = heads_[bucket(tail.data() + tail.size() - kKey)];
        for (int i = 0; link != 0 && i < kCandidates; ++i) {
            if (visit(std::size_t{link} - 1)) { return; }
            link = links_[link - 1];
        }
    }

    // How many of the last characters of `tail` stand before `place`.
    [[nodiscard]] std::size_t same(std::size_t place, const std::string& tail) const noexcept {
        if (place >= text_.size()) { return 0; }
        const std::size_t most = std::min(place, tail.size());
        std::size_t count      = 0;
        while (count < most && text_[place - 1 - count] == tail[tail.size() - 1 - count]) { ++count; }
        return count;
    }

    // The source's text from `follow` on in the sequence's form, without the `pending` characters
    // that the sequence has of it: enough for `most` tokens. `whole` becomes false where it is cut.
    [[nodiscard]] std::string continuation(int depth, std::size_t follow, std::string_view pending,
                                           std::size_t most, bool& whole) const {
        const std::size_t levels = static_cast<std::size_t>(std::abs(depth));
        std::string_view source  = std::string_view(text_).substr(follow);
        const std::size_t limit  = most * kTokenBytes * (depth < 0 ? levels + 1 : 1);
        whole                    = source.size() <= limit;
        source                   = source.substr(0, limit);
        if (const std::size_t stop = source.find(kStop); stop != std::string_view::npos) {
            source = source.substr(0, stop);
            whole  = true;
        }
        std::string out(source);
        for (std::size_t level = 0; level < levels; ++level) {
            out = depth > 0 ? escaped(out) : unescaped(out);
        }
        return out.starts_with(pending) ? out.substr(pending.size()) : std::string();
    }
};

} // namespace ninfer::runtime
