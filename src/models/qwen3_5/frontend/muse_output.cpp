#include "models/qwen3_5/frontend/muse_output.h"

#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <optional>
#include <stdexcept>
#include <utility>

namespace ninfer::models::qwen3_5::frontend {
namespace {

std::int32_t single_token(const Tokenizer& tokenizer, std::string_view text) {
    const std::vector<int> ids = tokenizer.encode(text, {.parse_added_tokens = true});
    return ids.size() == 1 ? ids.front() : -1;
}

bool space(char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; }

void skip_space(std::string_view text, std::size_t& at) {
    while (at < text.size() && space(text[at])) { ++at; }
}

// A tag of the ATEM markup and the form without the colon of its name.
struct Tag {
    std::string_view text;
    std::string_view slip;
};

constexpr Tag kCallsOpen{kMuseCallsOpen, kMuseCallsOpenSlip};
constexpr Tag kCallsClose{kMuseCallsClose, kMuseCallsCloseSlip};
constexpr Tag kInvokeOpen{kMuseInvokeOpen, "<ateminvoke name=\""};
constexpr Tag kInvokeClose{kMuseInvokeClose, "</ateminvoke>"};
constexpr Tag kParameterOpen{kMuseParameterOpen, "<atemparameter name=\""};
constexpr Tag kParameterClose{kMuseParameterClose, "</atemparameter>"};

// The form of `tag` that `text` begins with, or empty.
std::string_view tag_at(std::string_view text, const Tag& tag) {
    return text.starts_with(tag.text)   ? tag.text
           : text.starts_with(tag.slip) ? tag.slip
                                        : std::string_view{};
}

// The first of either form of `tag` in `text`, and that form; npos when it holds none.
std::pair<std::size_t, std::string_view> find_tag(std::string_view text, const Tag& tag) {
    const std::size_t right = text.find(tag.text);
    const std::size_t slip  = text.substr(0, right).find(tag.slip);
    return slip != std::string_view::npos ? std::pair{slip, tag.slip} : std::pair{right, tag.text};
}

constexpr std::array kParameterOpens{kParameterOpen.text, kParameterOpen.slip};
constexpr std::array kParameterCloses{kParameterClose.text, kParameterClose.slip};
constexpr std::array<std::string_view, 3> kBeforeParameters{"\">", kParameterClose.text,
                                                            kParameterClose.slip};
constexpr std::array kInvokeCloses{kInvokeClose.text, kInvokeClose.slip};
constexpr std::array kInvokeOpens{kInvokeOpen.text, kInvokeOpen.slip};
constexpr ArgumentValueTags kValueTags{.open       = kParameterOpens,
                                       .before     = kBeforeParameters,
                                       .close      = kParameterCloses,
                                       .next       = kParameterOpens,
                                       .call_close = kInvokeCloses,
                                       .call_open  = kInvokeOpens};

// The length of the longest suffix of `text` that begins `marker` (shorter than the marker).
std::size_t partial_suffix(std::string_view text, std::string_view marker) {
    const std::size_t maximum = std::min(text.size(), marker.size() - 1);
    for (std::size_t size = maximum; size != 0; --size) {
        if (text.substr(text.size() - size) == marker.substr(0, size)) { return size; }
    }
    return 0;
}

// The longest suffix of `text` that begins either form of `tag`.
std::size_t partial_suffix(std::string_view text, const Tag& tag) {
    return std::max(partial_suffix(text, tag.text), partial_suffix(text, tag.slip));
}

// `open` at `at` (after white space), an attribute value up to `">`, moving `at` past it.
bool take_name(std::string_view text, std::size_t& at, const Tag& open, std::string& out) {
    skip_space(text, at);
    const std::string_view form = tag_at(text.substr(at), open);
    if (form.empty()) { return false; }
    const std::size_t begin = at + form.size();
    const std::size_t end   = text.find("\">", begin);
    if (end == std::string_view::npos) { return false; }
    out = muse_unescape_attribute(text.substr(begin, end - begin));
    at  = end + 2;
    return !out.empty();
}

using Json = nlohmann::ordered_json;

Json literal(std::string_view text) {
    return Json{{"type", "const_string"}, {"value", std::string(text)}};
}

Json whitespace() { return Json{{"type", "regex"}, {"pattern", "[ \\t\\r\\n]{0,8}"}}; }

Json sequence(Json::array_t elements) {
    return Json{{"type", "sequence"}, {"elements", std::move(elements)}};
}

// What one invoke of `tool` holds after its opener `<atem:invoke name="NAME">`: its parameters, the
// invoke close and the whitespace after it.
Json::array_t invoke_after_opener(const ToolCallOutputContract::Tool& tool) {
    if (!tool.unambiguous) {
        throw std::invalid_argument("structured output requires unambiguous tool definitions");
    }
    Json::array_t elements = {whitespace()};
    if (tool.strict) {
        elements.push_back(Json{{"type", "json_schema"},
                                {"json_schema", Json::parse(strict_tool_parameters_schema(tool))},
                                {"style", "muse_atem_xml"}});
        elements.push_back(whitespace());
    } else {
        for (const auto& parameter : tool.parameters) {
            if (parameter.name.empty()) {
                throw std::invalid_argument("tool parameter cannot be represented in ATEM");
            }
            const Json value{{"type", "any_text"},
                             {"excludes", Json::array({kMuseParameterClose, kMuseParameterOpen,
                                                       kMuseInvokeClose, kMuseCallsClose})}};
            const Json tagged{{"type", "tag"},
                              {"begin", std::string(kMuseParameterOpen) +
                                            muse_escape_attribute(parameter.name) + "\">"},
                              {"content", value},
                              {"end", kMuseParameterClose}};
            elements.push_back(
                Json{{"type", "optional"}, {"content", sequence({tagged, whitespace()})}});
        }
    }
    elements.push_back(literal(kMuseInvokeClose));
    elements.push_back(whitespace());
    return elements;
}

// Any declared tool's invoke, from its opener on.
Json any_invoke(const ToolCallOutputContract& contract) {
    if (contract.tools.empty()) { throw std::invalid_argument("no tools are declared"); }
    Json::array_t invokes;
    for (const auto& tool : contract.tools) {
        Json::array_t elements = {literal(std::string(kMuseInvokeOpen) +
                                          muse_escape_attribute(tool.name) + "\">")};
        for (Json& element : invoke_after_opener(tool)) { elements.push_back(std::move(element)); }
        invokes.push_back(sequence(std::move(elements)));
    }
    return Json{{"type", "or"}, {"elements", std::move(invokes)}};
}

// A block's content after `<atem:function_calls>`, up to its close.
Json block_content(const ToolCallOutputContract& contract) {
    return sequence({whitespace(), Json{{"type", "plus"}, {"content", any_invoke(contract)}}});
}

// Free text in which every `<atem:function_calls>` block holds declared tools' invokes, after the
// forced call's invoke and its block's close when the prompt opened one. The free text holds none
// of `excludes`.
Json calls_in_blocks(const ToolCallOutputContract& contract, Json::array_t excludes) {
    Json blocks{{"type", "triggered_tags"},
                {"triggers", Json::array({kMuseCallsOpen})},
                {"tags", Json::array({Json{{"type", "tag"},
                                           {"begin", kMuseCallsOpen},
                                           {"content", block_content(contract)},
                                           {"end", kMuseCallsClose}}})},
                {"at_least_one", false},
                {"stop_after_first", false}};
    if (!excludes.empty()) { blocks["excludes"] = std::move(excludes); }
    if (contract.forced_tool_name.empty()) { return blocks; }
    // The prompt ends inside the forced call's invoke, after its head.
    Json::array_t elements = invoke_after_opener(forced_tool(contract));
    elements.push_back(Json{{"type", "star"}, {"content", any_invoke(contract)}});
    elements.push_back(literal(kMuseCallsClose));
    elements.push_back(std::move(blocks));
    return sequence(std::move(elements));
}

} // namespace

std::string muse_escape_attribute(std::string_view value) {
    std::string out;
    out.reserve(value.size());
    for (const char c : value) {
        switch (c) {
        case '&': out.append("&amp;"); break;
        case '"': out.append("&quot;"); break;
        case '\'': out.append("&#39;"); break;
        case '<': out.append("&lt;"); break;
        case '>': out.append("&gt;"); break;
        default: out.push_back(c);
        }
    }
    return out;
}

std::string muse_tool_call_text_format(const ToolCallOutputContract& contract) {
    return calls_in_blocks(contract, {}).dump();
}

std::string muse_messages_before_response_format(const ToolCallOutputContract& contract) {
    return calls_in_blocks(contract, {kMuseResponseHeader}).dump();
}

std::string muse_calls_turn_format(const ToolCallOutputContract& contract) {
    // A forced call is the turn's first call. Otherwise the messages before the first block, which
    // the triggered tags' at_least_one would not admit, then that block and the messages after it.
    if (!contract.forced_tool_name.empty()) {
        return calls_in_blocks(contract, {kMuseResponseHeader}).dump();
    }
    return sequence({Json{{"type", "any_text"},
                          {"excludes", Json::array({kMuseCallsOpen, kMuseResponseHeader})}},
                     Json{{"type", "tag"},
                          {"begin", kMuseCallsOpen},
                          {"content", block_content(contract)},
                          {"end", kMuseCallsClose}},
                     calls_in_blocks(contract, {kMuseResponseHeader})})
        .dump();
}

MuseMarkers MuseMarkers::from(const Tokenizer& tokenizer) {
    MuseMarkers out;
    out.start   = single_token(tokenizer, kMuseStart);
    out.message = single_token(tokenizer, kMuseMessage);
    out.eom     = single_token(tokenizer, kMuseEom);
    out.eot     = single_token(tokenizer, kMuseEot);
    // ` to=self` and ` to=user` part where the recipient begins; a reasoning header is banned by
    // the token that names `self`, when the recipient is one token of its own.
    const std::vector<int> self = tokenizer.encode(" to=self");
    const std::vector<int> user = tokenizer.encode(" to=user");
    if (self.size() == user.size() && self.size() >= 2 &&
        std::equal(self.begin(), self.end() - 1, user.begin()) && self.back() != user.back()) {
        out.self_recipient = self.back();
    }
    return out;
}

bool MuseMarkers::complete() const noexcept {
    return start >= 0 && message >= 0 && eom >= 0 && eot >= 0;
}

bool MuseMarkers::markup(std::int32_t token) const noexcept {
    return token == start || token == message || token == eom;
}

std::string_view muse_recipient(std::string_view header) noexcept {
    const std::size_t to = header.find("to=");
    if (to == std::string_view::npos) { return {}; }
    std::string_view recipient = header.substr(to + 3);
    while (!recipient.empty() && space(recipient.front())) { recipient.remove_prefix(1); }
    const std::size_t end = std::find_if(recipient.begin(), recipient.end(), space) - recipient.begin();
    return recipient.substr(0, end);
}

MuseBlock muse_block_for(std::string_view recipient) noexcept {
    if (recipient == "self") { return MuseBlock::Reasoning; }
    if (recipient.empty() || recipient == "user" || recipient == "commentary") {
        return MuseBlock::Content;
    }
    return MuseBlock::Call;
}

bool muse_header_begins(std::string_view text) noexcept {
    while (!text.empty() && space(text.front())) { text.remove_prefix(1); }
    if (text.starts_with(kMuseAssistant)) {
        text.remove_prefix(kMuseAssistant.size());
        while (!text.empty() && space(text.front())) { text.remove_prefix(1); }
    } else if (kMuseAssistant.starts_with(text)) {
        return true;
    }
    constexpr std::string_view to = "to=";
    if (!text.starts_with(to)) { return to.starts_with(text); }
    // A function's name (64 bytes in the APIs), then nothing but white space.
    constexpr std::size_t longest = 128;
    const std::string_view name   = muse_recipient(text);
    if (name.size() > longest) { return false; }
    const auto rest =
        text.substr(static_cast<std::size_t>(name.data() + name.size() - text.data()));
    return name.empty() || std::all_of(rest.begin(), rest.end(), space);
}

std::string muse_empty_call(std::string_view recipient, const ToolCallOutputContract& contract) {
    const std::string_view name = declared_tool_name(recipient, contract);
    if (std::none_of(contract.tools.begin(), contract.tools.end(), [&](const auto& tool) {
            return tool.name == name && !tool.requires_arguments;
        })) {
        return {};
    }
    std::string out(kMuseCallsOpen);
    out.append(kMuseInvokeOpen).append(muse_escape_attribute(name)).append("\">");
    out.append(kMuseInvokeClose).append(kMuseCallsClose);
    return out;
}

std::string muse_unescape_attribute(std::string_view value) {
    std::string out;
    out.reserve(value.size());
    for (std::size_t at = 0; at < value.size();) {
        bool replaced = false;
        for (const auto& [entity, byte] :
             {std::pair<std::string_view, char>{"&amp;", '&'}, {"&quot;", '"'}, {"&#39;", '\''},
              {"&lt;", '<'}, {"&gt;", '>'}}) {
            if (value.substr(at).starts_with(entity)) {
                out.push_back(byte);
                at += entity.size();
                replaced = true;
                break;
            }
        }
        if (!replaced) { out.push_back(value[at++]); }
    }
    return out;
}

CallBlockState parse_muse_calls(std::string_view body, std::string_view forced,
                                const ToolCallOutputContract& contract, bool quotes,
                                std::vector<GeneratedToolCall>& out,
                                ToolCallParseDiagnostics& diagnostics) {
    std::vector<GeneratedToolCall> calls;
    ToolCallParseDiagnostics counted = diagnostics;
    std::size_t at                   = 0;
    for (;;) {
        skip_space(body, at);
        if (at == body.size()) { break; }
        std::string name;
        if (!take_name(body, at, kInvokeOpen, name) ||
            (calls.empty() && !forced.empty() && declared_tool_name(name, contract) != forced)) {
            return CallBlockState::Malformed;
        }
        std::vector<std::string> keys;
        std::vector<std::pair<std::string_view, std::string_view>> arguments;
        for (;;) {
            skip_space(body, at);
            if (const auto close = tag_at(body.substr(at), kInvokeClose); !close.empty()) {
                at += close.size();
                break;
            }
            std::string key;
            if (!take_name(body, at, kParameterOpen, key)) { return CallBlockState::Malformed; }
            // Spaces of a value are its own: it runs to the parameter's close as written.
            const auto end = find_argument_value_end(body, at, kValueTags, quotes);
            if (!end) { return CallBlockState::Open; }
            keys.push_back(std::move(key));
            arguments.emplace_back(std::string_view{}, body.substr(at, end->first - at));
            at = end->first + end->second;
        }
        for (std::size_t i = 0; i < keys.size(); ++i) { arguments[i].first = keys[i]; }
        calls.push_back(normalize_untyped_tool_call(name, arguments, contract, counted));
    }
    if (calls.empty()) { return CallBlockState::Malformed; }
    diagnostics = counted;
    diagnostics.structured_call_count += static_cast<std::uint32_t>(calls.size());
    for (auto& call : calls) { out.push_back(std::move(call)); }
    return CallBlockState::Read;
}

std::string MuseToolCallDecoder::forced_invoke_head(std::string_view name) {
    std::string head("\n");
    head.append(kMuseInvokeOpen);
    head.append(muse_escape_attribute(name));
    head.append("\">\n");
    return head;
}

MuseToolCallDecoder::MuseToolCallDecoder(std::shared_ptr<const ToolCallOutputContract> contract)
    : contract_(std::move(contract)) {
    if (contract_ == nullptr || contract_->forced_tool_name.empty()) { return; }
    // The generation prompt ends inside the forced call's invoke, after its name.
    region_                  = forced_invoke_head(contract_->forced_tool_name);
    seeded_bytes_            = region_.size();
    in_call_                 = true;
    diagnostics_.marker_seen = true;
}

CallBlockState MuseToolCallDecoder::read_block(std::string_view body, bool quotes) {
    const std::string_view forced =
        seeded_bytes_ != 0 ? std::string_view(contract_->forced_tool_name) : std::string_view{};
    return parse_muse_calls(body, forced, *contract_, quotes, calls_, diagnostics_);
}

std::string MuseToolCallDecoder::feed(std::string_view text) {
    std::string published;
    pending_.append(text);
    for (;;) {
        if (!in_call_) {
            const auto [open, tag] = find_tag(pending_, kCallsOpen);
            if (open == std::string::npos) {
                const std::size_t hold = partial_suffix(pending_, kCallsOpen);
                published.append(pending_, 0, pending_.size() - hold);
                pending_.erase(0, pending_.size() - hold);
                return published;
            }
            published.append(pending_, 0, open);
            pending_.erase(0, open + tag.size());
            opener_                  = tag;
            in_call_                 = true;
            diagnostics_.marker_seen = true;
            region_.clear();
            seeded_bytes_ = 0;
        }
        const auto [close, tag] = find_tag(pending_, kCallsClose);
        if (close == std::string::npos) {
            const std::size_t hold = partial_suffix(pending_, kCallsClose);
            region_.append(pending_, 0, pending_.size() - hold);
            pending_.erase(0, pending_.size() - hold);
            return published;
        }
        region_.append(pending_, 0, close);
        pending_.erase(0, close + tag.size());
        const CallBlockState state = read_block(region_, quotes_);
        if (state == CallBlockState::Open && quotes_) {
            region_.append(tag);
            holds_close_ = true;
            continue;
        }
        in_call_     = false;
        holds_close_ = false;
        if (state != CallBlockState::Read) {
            diagnostics_.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
            // Only what the model produced: a forced call's head came from the prompt.
            if (seeded_bytes_ == 0) { published.append(opener_); }
            published.append(region_, seeded_bytes_, std::string::npos);
            published.append(tag);
        }
        region_.clear();
        seeded_bytes_ = 0;
    }
}

MuseToolCallDecoder::Terminal MuseToolCallDecoder::finish(bool ended_by_model) {
    Terminal out;
    if (in_call_) {
        // A call ended without its closing tags is read only when its invoke is whole: a forced
        // turn that ends after `</atem:invoke>` misses only the block's close.
        const auto read_unclosed = [&](bool quotes) {
            std::string_view body(region_);
            while (!body.empty() && space(body.back())) { body.remove_suffix(1); }
            return (body.ends_with(kInvokeClose.text) || body.ends_with(kInvokeClose.slip)) &&
                   read_block(body, quotes) == CallBlockState::Read;
        };
        region_.append(std::exchange(pending_, {}));
        bool read = read_unclosed(true);
        if (!read && holds_close_ && ended_by_model) {
            // No quote after all: the first closing tag ended its block.
            const std::string text = region_.substr(seeded_bytes_);
            region_.resize(seeded_bytes_);
            holds_close_ = false;
            quotes_      = false;
            out.content  = feed(text);
            if (in_call_) { region_.append(std::exchange(pending_, {})); }
        }
        read = read || !in_call_ || (ended_by_model && read_unclosed(false));
        if (!in_call_) {
            out.content.append(pending_);
        } else if (read) {
            if (seeded_bytes_ != 0) { diagnostics_.forced_call_closed = true; }
        } else {
            diagnostics_.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
            if (seeded_bytes_ == 0) { out.content.append(opener_); }
            out.content.append(region_, seeded_bytes_, std::string::npos);
        }
    } else {
        out.content = pending_;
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
