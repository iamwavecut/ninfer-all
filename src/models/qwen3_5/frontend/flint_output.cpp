#include "models/qwen3_5/frontend/flint_output.h"

#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"

#include <array>
#include <cctype>
#include <utility>

namespace ninfer::models::qwen3_5::frontend {
namespace {

std::int32_t single_token(const Tokenizer& tokenizer, std::string_view text) {
    const std::vector<int> ids = tokenizer.encode(text);
    return ids.size() == 1 ? ids.front() : -1;
}

void skip_space(std::string_view text, std::size_t& at) {
    while (at < text.size() && std::isspace(static_cast<unsigned char>(text[at])) != 0) { ++at; }
}

// The text between `open` at `at` and the next `close`, moving `at` past the close.
bool take_tagged(std::string_view text, std::size_t& at, std::string_view open,
                 std::string_view close, std::string_view& out) {
    skip_space(text, at);
    if (!text.substr(at).starts_with(open)) { return false; }
    const std::size_t begin = at + open.size();
    const std::size_t end   = text.find(close, begin);
    if (end == std::string_view::npos) { return false; }
    out = text.substr(begin, end - begin);
    at  = end + close.size();
    return true;
}

constexpr std::array kCallOpens{kFlintCallOpen};
constexpr std::array kValueOpens{kFlintValueOpen};
constexpr std::array kBeforeValues{kFlintKeyClose};
constexpr std::array kValueCloses{kFlintValueClose};
constexpr std::array kNextArguments{kFlintKeyOpen};
constexpr ArgumentValueTags kValueTags{.open       = kValueOpens,
                                       .before     = kBeforeValues,
                                       .close      = kValueCloses,
                                       .next       = kNextArguments,
                                       .call_close = {},
                                       .call_open  = {}};

} // namespace

FlintMarkers FlintMarkers::from(const Tokenizer& tokenizer) {
    FlintMarkers out;
    out.think_open  = single_token(tokenizer, kFlintThinkOpen);
    out.think_close = single_token(tokenizer, kFlintThinkClose);
    out.call_open   = single_token(tokenizer, kFlintCallOpen);
    return out;
}

CallBlockState parse_flint_call(std::string_view region, std::string_view forced,
                                const ToolCallOutputContract& contract, bool quotes,
                                GeneratedToolCall& out, ToolCallParseDiagnostics& diagnostics) {
    // The name runs to the first argument (whitespace before it is not the name's), or to the end.
    const std::size_t first = region.find(kFlintKeyOpen);
    std::string_view name   = region.substr(0, first);
    while (!name.empty() && std::isspace(static_cast<unsigned char>(name.front())) != 0) {
        name.remove_prefix(1);
    }
    while (!name.empty() && std::isspace(static_cast<unsigned char>(name.back())) != 0) {
        name.remove_suffix(1);
    }
    if (name.empty() || name.find('<') != std::string_view::npos ||
        (!forced.empty() && name != forced)) {
        return CallBlockState::Malformed;
    }
    std::vector<std::pair<std::string_view, std::string_view>> arguments;
    std::size_t at = first == std::string_view::npos ? region.size() : first;
    for (;;) {
        skip_space(region, at);
        if (at == region.size()) { break; }
        std::string_view key;
        if (!take_tagged(region, at, kFlintKeyOpen, kFlintKeyClose, key) || key.empty()) {
            return CallBlockState::Malformed;
        }
        skip_space(region, at);
        if (!region.substr(at).starts_with(kFlintValueOpen)) { return CallBlockState::Malformed; }
        at += kFlintValueOpen.size();
        const auto end = find_argument_value_end(region, at, kValueTags, quotes);
        if (!end) { return CallBlockState::Open; }
        arguments.emplace_back(key, region.substr(at, end->first - at));
        at = end->first + end->second;
    }
    out = normalize_untyped_tool_call(name, arguments, contract, diagnostics);
    return CallBlockState::Read;
}

FlintToolCallDecoder::FlintToolCallDecoder(std::shared_ptr<const ToolCallOutputContract> contract)
    : contract_(std::move(contract)) {
    if (contract_ == nullptr || contract_->forced_tool_name.empty()) { return; }
    // The region the reader sees has to begin where the prompt left off.
    region_ = contract_->forced_tool_name;
    if (forced_call_opens_argument(*contract_)) { region_.append(kFlintKeyOpen); }
    seeded_bytes_            = region_.size();
    in_call_                 = true;
    diagnostics_.marker_seen = true;
}

std::string_view FlintToolCallDecoder::forced_name() const noexcept {
    return seeded_bytes_ != 0 ? std::string_view(contract_->forced_tool_name) : std::string_view{};
}

CallBlockState FlintToolCallDecoder::read_region(bool quotes) {
    GeneratedToolCall call;
    const CallBlockState state =
        parse_flint_call(region_, forced_name(), *contract_, quotes, call, diagnostics_);
    if (state == CallBlockState::Read) {
        calls_.push_back(std::move(call));
        ++diagnostics_.structured_call_count;
    }
    return state;
}

std::string FlintToolCallDecoder::feed(std::string_view text) {
    std::string published;
    pending_.append(text);
    for (;;) {
        if (!in_call_) {
            if (text_.take_opener(pending_, kCallOpens, {published, calls_, diagnostics_})
                    .empty()) {
                return published;
            }
            in_call_                 = true;
            diagnostics_.marker_seen = true;
            region_.clear();
            seeded_bytes_ = 0;
        }
        const std::size_t close = pending_.find(kFlintCallClose);
        if (close == std::string::npos) {
            const std::size_t hold = partial_suffix(pending_, kFlintCallClose);
            region_.append(pending_, 0, pending_.size() - hold);
            pending_.erase(0, pending_.size() - hold);
            return published;
        }
        region_.append(pending_, 0, close);
        pending_.erase(0, close + kFlintCallClose.size());
        const CallBlockState state = read_region(quotes_);
        if (state == CallBlockState::Open && quotes_) {
            region_.append(kFlintCallClose);
            holds_close_ = true;
            continue;
        }
        in_call_     = false;
        holds_close_ = false;
        text_.close_call(state == CallBlockState::Read && (quotes_ || !text_.holds_opener(region_)),
                         std::string_view(region_).substr(seeded_bytes_), kFlintCallClose, pending_,
                         {published, calls_, diagnostics_});
        region_.clear();
        seeded_bytes_ = 0;
    }
}

FlintToolCallDecoder::Terminal FlintToolCallDecoder::finish(bool ended_by_model) {
    Terminal out;
    if (in_call_) {
        region_.append(std::exchange(pending_, {}));
        // A turn cut inside a call's name leaves the beginning of another name.
        const auto read_unclosed = [&](bool quotes) {
            return (seeded_bytes_ != 0 || ended_by_model ||
                    region_.find(kFlintKeyOpen) != std::string::npos) &&
                   read_region(quotes) == CallBlockState::Read;
        };
        bool read = read_unclosed(true);
        if (!read && holds_close_ && ended_by_model) {
            // No quote after all: the first closing marker ended its call.
            const std::string text = region_.substr(seeded_bytes_);
            region_.resize(seeded_bytes_);
            holds_close_ = false;
            quotes_      = false;
            out.content  = feed(text);
            if (in_call_) { region_.append(std::exchange(pending_, {})); }
        }
        read = read || !in_call_ ||
               (ended_by_model && !text_.holds_opener(region_) && read_unclosed(false));
        // A forced turn that ends after its last argument is a complete call missing only its
        // closing marker. Supplying that marker invents no argument byte; anything less
        // complete does not parse and stays text.
        if (in_call_ &&
            text_.finish_call(read, std::string_view(region_).substr(seeded_bytes_), ended_by_model,
                              {out.content, calls_, diagnostics_}) &&
            seeded_bytes_ != 0) {
            diagnostics_.forced_call_closed = true;
        }
    }
    if (!in_call_) {
        text_.finish_text(pending_, ended_by_model, {out.content, calls_, diagnostics_});
    }
    pending_.clear();
    region_.clear();
    seeded_bytes_   = 0;
    in_call_        = false;
    holds_close_    = false;
    quotes_         = true;
    out.tool_calls  = std::move(calls_);
    out.diagnostics = diagnostics_;
    return out;
}

} // namespace ninfer::models::qwen3_5::frontend
