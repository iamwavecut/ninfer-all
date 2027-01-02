#include "text/structured_output.h"
#include "core/thread_batch.h"
#include "ninfer/request.h"
#include "text/bad_words.h"
#include "text/banned_scripts.h"
#include "text/schema_forms.h"
#include "text/schema_normalization.h"
#include "text/string_constraints.h"
#include <bit>
#include <xgrammar/xgrammar.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace ninfer::text {
namespace {
using Json = nlohmann::ordered_json;

bool contains_schema_reference(const Json& schema) {
    if (!schema.is_object()) return false;
    if (schema.contains("$ref") || schema.contains("$dynamicRef") || schema.contains("$recursiveRef")) return true;
    for (const auto& [key, value] : schema.items()) {
        if (key == "properties" || key == "$defs" || key == "definitions" || key == "patternProperties" || key == "dependentSchemas") {
            if (value.is_object()) for (const auto& child : value)
                if (contains_schema_reference(child)) return true;
        } else if (key == "anyOf" || key == "allOf" || key == "oneOf" || key == "prefixItems") {
            if (value.is_array()) for (const auto& child : value)
                if (contains_schema_reference(child)) return true;
        } else if (key == "items" || key == "additionalProperties" || key == "propertyNames" || key == "not" || key == "contains" || key == "if" || key == "then" || key == "else") {
            if (contains_schema_reference(value)) return true;
        }
    }
    return false;
}

// The drafts whose supported keywords mean the same.
bool supported_dialect(const Json& value) {
    if (!value.is_string()) { return false; }
    std::string_view name = value.get_ref<const std::string&>();
    if (name.ends_with('#')) { name.remove_suffix(1); }
    return name == "https://json-schema.org/draft/2020-12/schema" ||
           name == "https://json-schema.org/draft/2019-09/schema" ||
           name == "http://json-schema.org/draft-07/schema" ||
           name == "http://json-schema.org/draft-06/schema";
}

void schema_check(const Json& s) {
    if (s.is_boolean()) { return; }
    if (!s.is_object()) { throw std::invalid_argument("JSON schema must be an object or boolean"); }
    static const std::unordered_set<std::string> annotations = {
        "$schema",  "title",    "description", "default",
        "examples", "$comment", "$defs",       "definitions", "$id"};
    static const std::unordered_set<std::string> supported = {"type",
                                                              "properties",
                                                              "required",
                                                              "additionalProperties",
                                                              "items",
                                                              "uniqueItems",
                                                              "prefixItems",
                                                              "minItems",
                                                              "maxItems",
                                                              "maxProperties",
                                                              "pattern",
                                                              "format",
                                                              "minLength",
                                                              "maxLength",
                                                              "enum",
                                                              "const",
                                                              "anyOf",
                                                              "$ref",
                                                              "minimum",
                                                              "maximum",
                                                              "exclusiveMinimum",
                                                              "exclusiveMaximum"};
    for (const auto& [key, value] : s.items()) {
        if (key == "$schema" && !supported_dialect(value)) {
            throw std::invalid_argument("unsupported JSON Schema dialect");
        }
        if ((key == "minLength" || key == "maxLength" || key == "minItems" || key == "maxItems" || key == "maxProperties") &&
            (!value.is_number_integer() || value < 0 || value > 2147483647)) {
            throw std::invalid_argument(key + " must be a nonnegative 32-bit integer");
        }
        if (key == "minimum" || key == "maximum" || key == "exclusiveMinimum" ||
            key == "exclusiveMaximum") {
            // The pinned compiler represents bounds as doubles. Keep integer bounds exact
            // and reject non-finite values before they reach its range arithmetic.
            if (!value.is_number() || !std::isfinite(value.get<double>()) ||
                std::abs(value.get<long double>()) > 9007199254740991.0L) {
                throw std::invalid_argument(key + " requires a finite bound within +/- (2^53-1)");
            }
            if (!s.contains("type") || (s.at("type") != "integer" && s.at("type") != "number")) {
                throw std::invalid_argument(
                    "numeric bounds require explicit integer or number type");
            }
        }
        if (key == "oneOf") {
            throw std::invalid_argument(
                "oneOf needs branches that provably exclude each other: by type, by constants, or "
                "by an object's required property");
        }
        if (key == "allOf") {
            throw std::invalid_argument("allOf is supported only with one schema and no "
                                        "constraints beside it");
        }
        if (!annotations.contains(key) && !supported.contains(key)) {
            throw std::invalid_argument("unsupported JSON schema keyword: " + key);
        }
        if (key == "$id") {
            if (!value.is_string() || contains_schema_reference(s))
                throw std::invalid_argument("schema resource identifiers with references need explicit scoped resolution");
        }
        if (key == "maxProperties") {
            const bool object_type = s.contains("type") &&
                (s.at("type") == "object" || (s.at("type").is_array() &&
                 std::any_of(s.at("type").begin(), s.at("type").end(), [](const auto& type) { return type == "object"; })));
            if (!object_type && !s.contains("properties") && !s.contains("additionalProperties"))
                throw std::invalid_argument("maxProperties requires a represented object branch");
        }
        if (key == "uniqueItems" && !value.is_boolean())
            throw std::invalid_argument("uniqueItems must be boolean");
        if (key == "required") {
            if (!value.is_array()) throw std::invalid_argument("required must be an array of unique property names");
            std::unordered_set<std::string> names;
            for (const auto& name : value) {
                if (!name.is_string() || !names.insert(name.get<std::string>()).second)
                    throw std::invalid_argument("required must be an array of unique property names");
                const bool declared = s.contains("properties") && s.at("properties").is_object() &&
                                      s.at("properties").contains(name.get<std::string>());
                if (!declared && s.contains("additionalProperties") && s.at("additionalProperties") == false)
                    throw std::invalid_argument("required property is forbidden by additionalProperties: " + name.get<std::string>());
            }
        }
        if (key == "pattern" || key == "format") {
            if (!value.is_string() || !s.contains("type") || s.at("type") != "string") {
                throw std::invalid_argument(key + " requires a string value and explicit string type");
            }
            // The pinned converter chooses one string representation. Refuse conjunctions
            // until their intersection is implemented; never silently discard a bound.
            if (s.contains("minLength") || s.contains("maxLength") ||
                (s.contains("pattern") && s.contains("format"))) {
                throw std::invalid_argument("pattern/format cannot be combined with length bounds or each other");
            }
        }
        if (key == "$ref" &&
            (!value.is_string() || (value != "#" && !value.get<std::string>().starts_with("#/")))) {
            throw std::invalid_argument("JSON schema supports only local fragment $ref values");
        }
        if (key == "$ref" && value != "#") {
            const auto ref = value.get<std::string>();
            // The pinned compiler interprets literal object paths, not RFC 6901 escapes.
            // Reject ambiguous spellings rather than resolving a different schema silently.
            if (ref.find_first_of("~%") != std::string::npos || ref.ends_with('/') ||
                ref.find("//") != std::string::npos) {
                throw std::invalid_argument(
                    "$ref requires nonempty, unescaped object path segments");
            }
        }
        if (key == "properties" || key == "$defs" || key == "definitions") {
            if (!value.is_object()) { throw std::invalid_argument(key + " must be an object"); }
            for (const auto& child : value) { schema_check(child); }
        } else if (key == "items" || key == "additionalProperties") {
            schema_check(value);
        } else if (key == "anyOf" || key == "prefixItems") {
            if (!value.is_array()) { throw std::invalid_argument(key + " must be an array"); }
            for (const auto& child : value) { schema_check(child); }
        }
    }
    // XGrammar prioritizes these branches over their siblings. Disallow combinations that
    // would otherwise silently discard constraints (annotations and definitions are harmless).
    for (const char* branch : {"$ref", "const", "enum", "anyOf"}) {
        if (!s.contains(branch)) { continue; }
        for (const auto& [key, value] : s.items()) {
            if (key != branch && !annotations.contains(key)) {
                // Pydantic Literal may emit both assertions. Compile the constant only
                // when it satisfies enum as well; object order and number kinds are semantic.
                if (((std::string_view(branch) == "const" && key == "enum") ||
                     (std::string_view(branch) == "enum" && key == "const")) &&
                    s.at("enum").is_array() &&
                    std::any_of(s.at("enum").begin(), s.at("enum").end(),
                                [&](const auto& candidate) {
                                    return same_json_value(s.at("const"), candidate);
                                })) {
                    continue;
                }
                if (key == "type" &&
                    (std::string_view(branch) == "enum" || std::string_view(branch) == "const")) {
                    const auto matches = [&](const Json& v) {
                        if (!value.is_string()) { return false; }
                        const auto type = value.get<std::string>();
                        return (type == "string" && v.is_string()) ||
                               (type == "integer" && v.is_number_integer()) ||
                               (type == "number" && v.is_number()) ||
                               (type == "boolean" && v.is_boolean()) ||
                               (type == "null" && v.is_null()) ||
                               (type == "array" && v.is_array()) ||
                               (type == "object" && v.is_object());
                    };
                    if (s.contains("const") && matches(s.at("const"))) { continue; }
                    if (s.contains("enum") && s.at("enum").is_array() &&
                        std::all_of(s.at("enum").begin(), s.at("enum").end(), matches)) {
                        continue;
                    }
                }
                throw std::invalid_argument(std::string(branch) + " cannot be combined with " +
                                            key);
            }
        }
    }
}

// An EBNF string literal of `text`: the grammar parser reads UTF-8 as is, so only the quote, the
// backslash and control bytes are escaped.
std::string ebnf_literal(std::string_view text) {
    std::string out = "\"";
    for (const char ch : text) {
        const auto byte = static_cast<unsigned char>(ch);
        if (ch == '"' || ch == '\\') {
            out += '\\';
            out += ch;
        } else if (byte < 0x20 || byte == 0x7f) {
            char escape[5];
            std::snprintf(escape, sizeof(escape), "\\x%02x", byte);
            out += escape;
        } else {
            out += ch;
        }
    }
    return out + "\"";
}

// The grammar of a Choice: the response is exactly one of the strings.
std::string choice_grammar(const std::vector<std::string>& choices) {
    std::string ebnf = "root ::= ";
    for (std::size_t index = 0; index < choices.size(); ++index) {
        if (index != 0) { ebnf += " | "; }
        ebnf += ebnf_literal(choices[index]);
    }
    return ebnf;
}

const char* kind_name(StructuredOutputKind kind) {
    switch (kind) {
    case StructuredOutputKind::Regex:
        return "regex";
    case StructuredOutputKind::Choice:
        return "choices";
    case StructuredOutputKind::Grammar:
        return "grammar";
    default:
        return "JSON schema";
    }
}
} // namespace

void validate_structured_output(const StructuredOutputOptions& options) {
    const bool text_grammar = options.kind == StructuredOutputKind::Regex ||
                              options.kind == StructuredOutputKind::Grammar;
    if (options.kind == StructuredOutputKind::JsonSchema) {
        try {
            const auto normalized_schema = normalize_json_schema(options.schema);
            schema_check(Json::parse(normalized_schema));
            StringConstraintState::AnalyzeSchema(normalized_schema);
        } catch (const Json::exception& e) {
            throw std::invalid_argument(std::string("invalid JSON schema: ") + e.what());
        }
    } else if (!options.schema.empty()) {
        throw std::invalid_argument("schema requires JsonSchema mode");
    }
    if (text_grammar) {
        if (options.grammar.empty()) {
            throw std::invalid_argument(std::string(kind_name(options.kind)) + " is empty");
        }
        // Parsing needs no vocabulary, so a malformed constraint fails before admission.
        try {
            if (options.kind == StructuredOutputKind::Regex) {
                (void)xgrammar::Grammar::FromRegex(options.grammar);
            } else {
                (void)xgrammar::Grammar::FromEBNF(options.grammar, "root");
            }
        } catch (const std::exception& e) {
            throw std::invalid_argument(std::string("invalid ") + kind_name(options.kind) + ": " +
                                        e.what());
        }
    } else if (!options.grammar.empty()) {
        throw std::invalid_argument("grammar text requires Regex or Grammar mode");
    }
    if (options.kind == StructuredOutputKind::Choice) {
        if (options.choices.empty()) { throw std::invalid_argument("choices are empty"); }
        if (std::any_of(options.choices.begin(), options.choices.end(),
                        [](const std::string& choice) { return choice.empty(); })) {
            throw std::invalid_argument("a choice is empty");
        }
    } else if (!options.choices.empty()) {
        throw std::invalid_argument("choices require Choice mode");
    }
}

bool has_strict_grammar(const std::string& schema) {
    // A client sends the same tools with every request, and a conversion takes about half a
    // millisecond.
    constexpr std::size_t kKept = 1024;
    static std::mutex mutex;
    static std::unordered_map<std::string, bool> known;
    {
        std::lock_guard lock(mutex);
        if (const auto found = known.find(schema); found != known.end()) { return found->second; }
    }
    bool converts = true;
    try {
        (void)xgrammar::Grammar::FromJSONSchema(schema);
    } catch (const std::exception&) { converts = false; }
    std::lock_guard lock(mutex);
    if (known.size() >= kKept) { known.clear(); }
    known.emplace(schema, converts);
    return converts;
}

struct GrammarState::Impl {
    // None for a state that only bans words.
    std::optional<xgrammar::GrammarMatcher> matcher;
    int vocab_size;
    std::shared_ptr<const std::vector<std::string>> vocabulary;
    std::shared_ptr<const std::vector<std::uint8_t>> stops;
    std::unique_ptr<StringConstraintState> strings;
    // The tokens of the request's banned scripts, out of every column.
    std::shared_ptr<const BannedTokens> banned_tokens;
    // The request's banned words, and the filter's state after the text accepted so far.
    std::shared_ptr<const BadWordsFilter> banned;
    BadWordsFilter::State banned_at = BadWordsFilter::kStart;
    std::uint64_t accepted          = 0;
    bool ban_completions            = true;
    // The bans of one generated position (ban_at).
    std::uint64_t ban_position     = ~std::uint64_t{0};
    std::vector<TokenId> ban_tokens;
    bool ban_position_completions = false;
    // dictate(): the tokenizer, and the answer's text from the reasoning's close on, whose layout it
    // follows: the first line and the last few thousand bytes, since every round copies this state.
    static constexpr std::size_t kTextHead = 256, kTextTail = 8192;
    std::shared_ptr<const StructuredCompiler::Encode> encode;
    std::string reasoning_close;
    std::string written;

    Impl(std::optional<xgrammar::GrammarMatcher> matcher, int vocab_size,
         std::shared_ptr<const std::vector<std::string>> vocabulary,
         std::shared_ptr<const std::vector<std::uint8_t>> stops,
         std::unique_ptr<StringConstraintState> strings)
        : matcher(std::move(matcher)), vocab_size(vocab_size), vocabulary(std::move(vocabulary)),
          stops(std::move(stops)), strings(std::move(strings)) {}
    std::string_view semantic_bytes(TokenId token) const {
        return (*stops)[token] ? std::string_view{} : std::string_view((*vocabulary)[token]);
    }
    void write(TokenId token) {
        written += semantic_bytes(token);
        if (!reasoning_close.empty() && written.ends_with(reasoning_close)) { written.clear(); }
        if (written.size() > kTextHead + 2 * kTextTail) {
            written.erase(kTextHead, written.size() - kTextHead - kTextTail);
        }
    }
};

GrammarState::GrammarState(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GrammarState::~GrammarState() = default;
GrammarState::GrammarState(GrammarState&&) noexcept = default;
GrammarState& GrammarState::operator=(GrammarState&&) noexcept = default;

std::unique_ptr<GrammarState> GrammarState::fork() const {
    auto strings = impl_->strings ? std::make_unique<StringConstraintState>(*impl_->strings) : nullptr;
    std::optional<xgrammar::GrammarMatcher> matcher;
    if (impl_->matcher) { matcher = impl_->matcher->Fork(); }
    auto impl = std::make_unique<Impl>(std::move(matcher), impl_->vocab_size, impl_->vocabulary,
                                       impl_->stops, std::move(strings));
    impl->banned_tokens            = impl_->banned_tokens;
    impl->banned                   = impl_->banned;
    impl->banned_at                = impl_->banned_at;
    impl->accepted                 = impl_->accepted;
    impl->ban_completions          = impl_->ban_completions;
    impl->ban_position             = impl_->ban_position;
    impl->ban_tokens               = impl_->ban_tokens;
    impl->ban_position_completions = impl_->ban_position_completions;
    impl->encode                   = impl_->encode;
    impl->reasoning_close          = impl_->reasoning_close;
    impl->written                  = impl_->written;
    return std::unique_ptr<GrammarState>(new GrammarState(std::move(impl)));
}

std::shared_ptr<GrammarState>
GrammarState::with_bad_words(std::shared_ptr<GrammarState> grammar,
                             std::shared_ptr<const BadWordsFilter> filter) {
    if (!filter) { return grammar; }
    if (!grammar) {
        grammar = std::shared_ptr<GrammarState>(new GrammarState(std::make_unique<Impl>(
            std::nullopt, static_cast<int>(filter->vocab_size()), nullptr, nullptr, nullptr)));
    } else if (filter->vocab_size() != static_cast<std::size_t>(grammar->impl_->vocab_size)) {
        throw std::logic_error("bad_words filter and grammar have different vocabularies");
    }
    grammar->impl_->banned    = std::move(filter);
    grammar->impl_->banned_at = BadWordsFilter::kStart;
    return grammar;
}

std::shared_ptr<GrammarState>
GrammarState::with_banned_tokens(std::shared_ptr<GrammarState> grammar,
                                 std::shared_ptr<const BannedTokens> tokens) {
    if (!tokens) { return grammar; }
    if (!grammar) {
        grammar = std::shared_ptr<GrammarState>(new GrammarState(std::make_unique<Impl>(
            std::nullopt, static_cast<int>(tokens->vocab_size()), nullptr, nullptr, nullptr)));
    } else if (tokens->vocab_size() != static_cast<std::size_t>(grammar->impl_->vocab_size)) {
        throw std::logic_error("banned_scripts tokens and grammar have different vocabularies");
    }
    grammar->impl_->banned_tokens = std::move(tokens);
    return grammar;
}

bool GrammarState::has_grammar() const noexcept { return impl_->matcher.has_value(); }

std::uint64_t GrammarState::accepted_tokens() const noexcept { return impl_->accepted; }

void GrammarState::ban_completions(bool banned) noexcept { impl_->ban_completions = banned; }

void GrammarState::ban_at(std::uint64_t position, std::span<const TokenId> tokens,
                          bool completions) {
    if (position != impl_->ban_position) {
        impl_->ban_position = position;
        impl_->ban_tokens.clear();
        impl_->ban_position_completions = false;
    }
    for (const TokenId token : tokens) {
        if (token < 0 || token >= impl_->vocab_size) {
            throw std::invalid_argument("banned token is outside the vocabulary");
        }
        if (std::find(impl_->ban_tokens.begin(), impl_->ban_tokens.end(), token) ==
            impl_->ban_tokens.end()) {
            impl_->ban_tokens.push_back(token);
        }
    }
    impl_->ban_position_completions = impl_->ban_position_completions || completions;
}

void GrammarState::accept(std::span<const TokenId> tokens) {
    for (TokenId token : tokens) {
        if (token < 0 || token >= impl_->vocab_size ||
            (impl_->matcher && impl_->matcher->IsTerminated()))
            throw GrammarViolation("generated token violates the structured output grammar");
        if (impl_->banned_tokens && impl_->banned_tokens->banned(token))
            throw GrammarViolation("generated token " + std::to_string(token) +
                                   " writes a banned script (banned_scripts)");
        if (impl_->matcher) {
            auto next = impl_->strings ? std::make_unique<StringConstraintState>(*impl_->strings) : nullptr;
            if ((next && !next->accept(impl_->semantic_bytes(token))) || !impl_->matcher->AcceptToken(token))
                throw GrammarViolation("generated token " + std::to_string(token) +
                                       " violates the structured output grammar");
            if (next) impl_->strings = std::move(next);
            if (impl_->encode) { impl_->write(token); }
        }
        if (impl_->banned) {
            const auto next = impl_->banned->advance(impl_->banned_at, token);
            if (!next)
                throw GrammarViolation("generated token " + std::to_string(token) +
                                       " completes a banned word (bad_words)");
            impl_->banned_at = *next;
        }
        ++impl_->accepted;
    }
}

namespace {

constexpr std::string_view kSpace = " \t\r\n";

// The whitespace before `next`, text the grammar dictates after any whitespace, in an answer that
// stands at `text`: what it wrote before the same text, then what it wrote between the same two
// characters, then what its style of JSON (on one line, or a name a line) puts there.
std::string_view joint(std::string_view text, std::string_view next, std::string& made) {
    const auto before = [&](std::size_t at) {
        const std::size_t last =
            at == 0 ? std::string_view::npos : text.find_last_not_of(kSpace, at - 1);
        return last == std::string_view::npos ? std::string_view{}
                                              : text.substr(last, at - last);
    };
    if (next.size() > 2 && next.front() == '"') {
        if (const std::size_t at = text.rfind(next); at != std::string_view::npos && at != 0) {
            if (const std::string_view gap = before(at); !gap.empty()) { return gap.substr(1); }
        }
    }
    const char last = text.empty() ? '\0' : text.back();
    constexpr std::size_t kReach = 4096;
    for (std::size_t at = text.size(); at-- > 0 && text.size() - at < kReach;) {
        if (text[at] != next.front()) { continue; }
        if (const std::string_view gap = before(at); !gap.empty() && gap.front() == last) {
            // A line's indentation depends on its depth.
            if (gap.find('\n') != std::string_view::npos) { break; }
            return gap.substr(1);
        }
    }
    // A name a line: the first brace or bracket of the answer ends its line.
    const std::size_t open = text.find_first_of("{[");
    const std::size_t line = open == std::string_view::npos ? open : open + 1;
    const bool lines       = line < text.size() && text[line] == '\n';
    const bool closes      = next.front() == '}' || next.front() == ']';
    const bool opened      = last == '{' || last == '[';
    if (lines && (opened || last == ',' || closes)) {
        const auto indent = [&](std::size_t from) {
            const std::size_t end = text.find_first_not_of(" \t", from);
            return (end == std::string_view::npos ? text.size() : end) - from;
        };
        const std::size_t unit = indent(line + 1);
        std::size_t depth      = indent(text.rfind('\n') + 1);
        if (opened && !closes) { depth += unit; }
        if (closes && !opened) { depth -= std::min(unit, depth); }
        made.assign(1, '\n');
        made.append(depth, unit != 0 && text[line + 1] == '\t' ? '\t' : ' ');
        return made;
    }
    return last == ':' || last == ',' ? std::string_view(" ") : std::string_view{};
}

// The one byte that JSON may go on with where `matcher` also takes whitespace; none where it takes
// no whitespace or leaves a choice, as inside a string or after a digit.
std::optional<char> after_space(xgrammar::GrammarMatcher& matcher) {
    const auto takes = [&](char byte) {
        if (!matcher.AcceptString(std::string(1, byte))) { return false; }
        matcher.Rollback(1);
        return true;
    };
    if (!takes(' ')) { return std::nullopt; }
    std::optional<char> only;
    for (const char byte : std::string_view("\",:}]{[tfn-.0a")) {
        if (!takes(byte)) { continue; }
        if (only) { return std::nullopt; }
        only = byte;
    }
    return only;
}

// What the grammar leaves no choice about after `text`, up to `most` bytes. `matcher` is where it
// was when this returns.
std::string dictated(xgrammar::GrammarMatcher& matcher, std::string text, std::size_t most) {
    std::string out, made;
    int accepted = 0;
    while (out.size() < most && !matcher.IsTerminated()) {
        std::string next = matcher.FindJumpForwardString();
        if (next.empty()) {
            const std::optional<char> byte = after_space(matcher);
            if (!byte) { break; }
            next.assign(1, *byte);
            if (!matcher.AcceptString(next)) { break; }
            next += matcher.FindJumpForwardString();
            matcher.Rollback(1);
            // A token may end inside the whitespace, as one of a comma and a newline does: what is
            // left of it follows, if the answer's whitespace begins like the usual one.
            const std::string_view whole = text;
            const std::string_view said  = whole.substr(0, whole.find_last_not_of(kSpace) + 1);
            const std::string_view begun = whole.substr(said.size());
            const std::string_view usual = joint(said, next, made);
            if (usual.starts_with(begun)) { next.insert(0, usual.substr(begun.size())); }
        }
        if (!matcher.AcceptString(next)) { break; }
        ++accepted;
        out += next;
        text += next;
    }
    matcher.Rollback(accepted);
    return out;
}

// The length of the whole UTF-8 characters that `text` begins with. A grammar works on bytes: two
// values that begin with the same bytes of different characters dictate a part of a character, and
// a token that ends inside one leaves the rest of it to dictate. A tokenizer takes neither.
std::size_t whole_characters(std::string_view text) {
    std::size_t at = 0;
    while (at < text.size()) {
        const auto lead = static_cast<unsigned char>(text[at]);
        const std::size_t length = lead < 0x80                   ? 1
                                   : lead >= 0xC2 && lead < 0xE0 ? 2
                                   : lead >= 0xE0 && lead < 0xF0 ? 3
                                   : lead >= 0xF0 && lead < 0xF5 ? 4
                                                                 : 0;
        if (length == 0 || length > text.size() - at) { break; }
        const auto follows = [&](std::size_t i) {
            const auto byte = static_cast<unsigned char>(text[at + i]);
            // The second byte rules out an overlong form, a surrogate and what is past U+10FFFF.
            const unsigned low  = i == 1 && lead == 0xE0 ? 0xA0 : i == 1 && lead == 0xF0 ? 0x90 : 0x80;
            const unsigned high = i == 1 && lead == 0xED ? 0x9F : i == 1 && lead == 0xF4 ? 0x8F : 0xBF;
            return byte >= low && byte <= high;
        };
        std::size_t i = 1;
        while (i < length && follows(i)) { ++i; }
        if (i != length) { break; }
        at += length;
    }
    return at;
}

} // namespace

std::vector<TokenId> GrammarState::dictate(std::span<const TokenId> drafts, std::size_t room,
                                           std::size_t least) const {
    drafts = drafts.first(std::min(room, drafts.size()));
    std::vector<TokenId> out(drafts.begin(), drafts.end());
    if (!impl_->matcher || !impl_->encode || impl_->matcher->IsTerminated()) { return out; }
    xgrammar::GrammarMatcher matcher = impl_->matcher->Fork();
    std::string text                 = impl_->written;
    std::size_t kept                 = 0;
    for (const TokenId token : out) {
        if (token < 0 || token >= impl_->vocab_size || matcher.IsTerminated() ||
            !matcher.AcceptToken(token)) {
            break;
        }
        text += impl_->semantic_bytes(token);
        ++kept;
    }
    // Drafts that all stand get nothing after them: a value they guessed may be wrong, and the text
    // past it would only widen the round.
    if ((kept != 0 && kept == out.size()) || matcher.IsTerminated()) { return out; }
    // A token is a byte at least; the longest names take a few tokens.
    constexpr std::size_t kTokenBytes = 16;
    std::string next = dictated(matcher, std::move(text), (room - kept) * kTokenBytes);
    next.resize(whole_characters(next));
    if (next.empty()) { return out; }
    out.resize(kept);
    for (const TokenId token : (*impl_->encode)(next)) {
        if (out.size() == room || token < 0 || token >= impl_->vocab_size ||
            !matcher.AcceptToken(token)) {
            break;
        }
        out.push_back(token);
    }
    if (out.size() < least) { out.assign(drafts.begin(), drafts.end()); }
    return out;
}

void GrammarState::fill_masks(std::span<std::uint32_t> masks,
                              std::span<const TokenId> drafts) const {
    const int words = xgrammar::GetBitmaskSize(impl_->vocab_size);
    if (masks.size() != (drafts.size() + 1) * words)
        throw std::logic_error("incorrect grammar mask shape");
    std::fill(masks.begin(), masks.end(), ~std::uint32_t{0});
    // The grammar after each prefix of the drafts the grammar admits, made in order (accepting a
    // token is cheap); the masks, the costly part, then fill one column per thread. A draft the
    // grammar rejects, one that writes a banned script or one that completes a banned word leaves
    // the columns after it unrestricted.
    struct Column {
        std::optional<xgrammar::GrammarMatcher> matcher;
        std::unique_ptr<StringConstraintState> strings;
        BadWordsFilter::State banned_at = BadWordsFilter::kStart;
    };
    std::vector<Column> columns;
    columns.reserve(drafts.size() + 1);
    std::optional<xgrammar::GrammarMatcher> matcher;
    if (impl_->matcher) { matcher = impl_->matcher->Fork(); }
    auto strings = impl_->strings ? std::make_unique<StringConstraintState>(*impl_->strings) : nullptr;
    BadWordsFilter::State banned_at = impl_->banned_at;
    for (std::size_t col = 0; col <= drafts.size(); ++col) {
        if (matcher && matcher->IsTerminated()) break;
        // No later column needs this state after the last draft.
        if (col == drafts.size()) {
            columns.push_back({std::move(matcher), std::move(strings), banned_at});
            break;
        }
        std::optional<xgrammar::GrammarMatcher> column;
        if (matcher) { column = matcher->Fork(); }
        columns.push_back({std::move(column),
                           strings ? std::make_unique<StringConstraintState>(*strings) : nullptr,
                           banned_at});
        const TokenId token = drafts[col];
        if (token < 0 || token >= impl_->vocab_size ||
            (impl_->banned_tokens && impl_->banned_tokens->banned(token)) ||
            (matcher && !matcher->AcceptToken(token)))
            break;
        if (strings && !strings->accept(impl_->semantic_bytes(token))) break;
        if (impl_->banned) {
            const auto next = impl_->banned->advance(banned_at, token);
            if (!next) break;
            banned_at = *next;
        }
    }
    const auto fill = [&](std::size_t col) {
        Column& column        = columns[col];
        if (column.matcher) {
            std::int64_t shape[2] = {1, words};
            DLTensor tensor{};
            tensor.data = masks.data() + col * words;
            tensor.device = {kDLCPU, 0}; tensor.ndim = 2;
            tensor.dtype = {kDLInt, 32, 1}; tensor.shape = shape;
            column.matcher->FillNextTokenBitmask(&tensor);
        }
        if (impl_->vocab_size % 32)
            masks[(col + 1) * words - 1] &= (1U << (impl_->vocab_size % 32)) - 1;
        auto row = masks.subspan(col * words, words);
        const bool ban_position = impl_->accepted + col == impl_->ban_position;
        if (impl_->banned &&
            (impl_->ban_completions || (ban_position && impl_->ban_position_completions)))
            impl_->banned->clear_banned(column.banned_at, row);
        if (impl_->banned_tokens) impl_->banned_tokens->clear_banned(row);
        if (ban_position) {
            for (const TokenId token : impl_->ban_tokens)
                row[static_cast<std::size_t>(token) / 32] &=
                    ~(1U << (static_cast<unsigned>(token) % 32));
        }
        // Semantic work is absent for ordinary schemas.
        const auto& constraint = column.strings;
        if (constraint) {
            for (int word = 0; word < words; ++word) {
                auto candidates = row[word];
                while (candidates) {
                    const int bit = std::countr_zero(candidates);
                    const TokenId token = word * 32 + bit;
                    const auto bytes = impl_->semantic_bytes(token);
                    if (!(*impl_->stops)[token] && constraint->needs_check(bytes) && !constraint->accepts(bytes))
                        row[word] &= ~(1U << bit);
                    candidates &= candidates - 1;
                }
            }
        }
        if (std::none_of(row.begin(), row.end(), [](auto word) { return word != 0; }))
            throw std::runtime_error(impl_->matcher
                                         ? "structured output grammar has no admissible next token"
                                         : "the request's bans leave no admissible next token");
    };
    std::vector<std::exception_ptr> errors(columns.size());
    ThreadBatch threads;
    // Banned words and scripts alone cost microseconds a column: without a grammar the columns fill here.
    const std::size_t here = impl_->matcher ? std::min<std::size_t>(1, columns.size()) : columns.size();
    for (std::size_t col = here; col < columns.size(); ++col) {
        threads.start([&, col] {
            try { fill(col); } catch (...) { errors[col] = std::current_exception(); }
        });
    }
    for (std::size_t col = 0; col < here; ++col) {
        try { fill(col); } catch (...) { errors[col] = std::current_exception(); }
    }
    threads.join();
    for (const auto& error : errors) {
        if (error) std::rethrow_exception(error);
    }
}

struct StructuredCompiler::Impl {
    std::shared_ptr<const std::vector<std::string>> vocabulary;
    std::shared_ptr<const std::vector<std::uint8_t>> stops;
    xgrammar::TokenizerInfo tokenizer;
    xgrammar::GrammarCompiler compiler;
    std::shared_ptr<const Encode> encode;
    std::mutex mutex;

    Impl(std::vector<std::string> vocab, std::vector<int> stop_ids, std::int64_t cache_bytes,
         Encode tokens)
        : vocabulary(std::make_shared<const std::vector<std::string>>(std::move(vocab))),
          tokenizer(*vocabulary, xgrammar::VocabType::RAW, static_cast<int>(vocabulary->size()), stop_ids),
          compiler(tokenizer, 4, true, cache_bytes),
          encode(tokens ? std::make_shared<const Encode>(std::move(tokens)) : nullptr) {
        auto flags = std::make_shared<std::vector<std::uint8_t>>(vocabulary->size());
        for (int token : stop_ids) {
            if (token < 0 || static_cast<std::size_t>(token) >= flags->size())
                throw std::invalid_argument("stop token is outside the vocabulary");
            (*flags)[token] = 1;
        }
        stops = std::move(flags);
    }

    std::shared_ptr<GrammarState> state(const xgrammar::CompiledGrammar& grammar,
                                        std::unique_ptr<StringConstraintState> strings,
                                        const std::string& reasoning_close) const {
        auto made = std::make_unique<GrammarState::Impl>(xgrammar::GrammarMatcher(grammar),
                                                         tokenizer.GetVocabSize(), vocabulary,
                                                         stops, std::move(strings));
        made->encode          = encode;
        made->reasoning_close = reasoning_close;
        return std::shared_ptr<GrammarState>(new GrammarState(std::move(made)));
    }
};

StructuredCompiler::StructuredCompiler(std::vector<std::string> vocab, std::vector<int> stops,
                                       std::int64_t cache_bytes, Encode encode)
    : impl_(std::make_unique<Impl>(std::move(vocab), std::move(stops), cache_bytes,
                                   std::move(encode))) {}

StructuredCompiler::~StructuredCompiler() = default;

std::shared_ptr<GrammarState>
StructuredCompiler::compile(const StructuredOutputOptions& options,
                            const StructuredOutputEnvelope& envelope) {
    validate_structured_output(options);
    if (options.kind == StructuredOutputKind::None) { return {}; }
    std::lock_guard lock(impl_->mutex);
    try {
        const bool enveloped = !envelope.reasoning_close.empty() ||
                               !envelope.alternative_format.empty() ||
                               !envelope.response_alternative_format.empty();
        const bool json = options.kind == StructuredOutputKind::JsonObject ||
                          options.kind == StructuredOutputKind::JsonSchema;
        std::unique_ptr<StringConstraintState> strings;
        // The final response's grammar on its own, and as a structural-tag format for an envelope.
        std::optional<xgrammar::CompiledGrammar> grammar;
        Json content;
        if (json) {
            const auto normalized_schema = options.kind == StructuredOutputKind::JsonSchema
                                               ? normalize_json_schema(options.schema)
                                               : std::string("{\"type\":\"object\"}");
            strings = std::make_unique<StringConstraintState>(normalized_schema,
                                                              envelope.reasoning_close);
            if (!strings->has_constraints()) strings.reset();
            // strict_mode=false retains JSON Schema defaults for additional properties/items; a
            // strict JsonSchema request closes undeclared object properties.
            const bool strict = options.kind == StructuredOutputKind::JsonSchema && options.strict;
            grammar = impl_->compiler.CompileJSONSchema(normalized_schema, true, std::nullopt,
                                                        std::nullopt, strict, 8);
            if (enveloped) {
                std::ostringstream ebnf;
                ebnf << grammar->GetGrammar();
                content = Json{{"type", "grammar"}, {"grammar", ebnf.str()}};
            }
        } else if (options.kind == StructuredOutputKind::Regex) {
            content = Json{{"type", "regex"}, {"pattern", options.grammar}};
            if (!enveloped) { grammar = impl_->compiler.CompileRegex(options.grammar); }
        } else {
            const std::string ebnf = options.kind == StructuredOutputKind::Choice
                                         ? choice_grammar(options.choices)
                                         : options.grammar;
            content                = Json{{"type", "grammar"}, {"grammar", ebnf}};
            if (!enveloped) { grammar = impl_->compiler.CompileGrammar(ebnf, "root"); }
        }
        if (enveloped) {
            // The final response's root starts at its first byte; Qwen's reasoning close is
            // followed by whitespace (including the canonical budget-control suffix's two
            // newlines), which the output session strips from the content.
            content = Json{
                {"type", "sequence"},
                {"elements", Json::array({Json{{"type", "regex"}, {"pattern", "[ \\t\\r\\n]{0,8}"}},
                                          content})}};
            if (!envelope.alternative_format.empty()) {
                content = Json{
                    {"type", "or"},
                    {"elements", Json::array({content, Json::parse(envelope.alternative_format)})}};
            }
            if (!envelope.reasoning_close.empty()) {
                // any_text excludes the first closing delimiter, including split-token and
                // overlapping prefixes. A wildcard repetition would allow reasoning to consume
                // the delimiter and bypass the final-content constraint. A reasoning format
                // excludes it too.
                Json reasoning =
                    envelope.reasoning_format.empty()
                        ? Json{{"type", "any_text"},
                               {"excludes", Json::array({envelope.reasoning_close})}}
                        : Json::parse(envelope.reasoning_format);
                content = Json{
                    {"type", "sequence"},
                    {"elements",
                     Json::array({std::move(reasoning),
                                  Json{{"type", "const_string"}, {"value", envelope.reasoning_close}},
                                  content})}};
            }
            if (!envelope.response_alternative_format.empty()) {
                content = Json{{"type", "or"},
                               {"elements",
                                Json::array({content,
                                             Json::parse(envelope.response_alternative_format)})}};
            }
            grammar = impl_->compiler.CompileStructuralTag(
                Json{{"type", "structural_tag"}, {"format", content}}.dump());
        }
        return impl_->state(*grammar, std::move(strings), envelope.reasoning_close);
    } catch (const std::exception& e) {
        throw std::invalid_argument(std::string("cannot compile ") + kind_name(options.kind) +
                                    ": " + e.what());
    }
}

std::shared_ptr<GrammarState>
StructuredCompiler::compile_format(const std::string& format,
                                   const StructuredOutputEnvelope& envelope) {
    std::lock_guard lock(impl_->mutex);
    try {
        Json content = Json::parse(format);
        if (!envelope.reasoning_close.empty()) {
            Json reasoning = envelope.reasoning_format.empty()
                                 ? Json{{"type", "any_text"},
                                        {"excludes", Json::array({envelope.reasoning_close})}}
                                 : Json::parse(envelope.reasoning_format);
            content = Json{{"type", "sequence"},
                           {"elements", Json::array({std::move(reasoning),
                                                     Json{{"type", "const_string"},
                                                          {"value", envelope.reasoning_close}},
                                                     content})}};
        }
        if (!envelope.response_alternative_format.empty()) {
            content =
                Json{{"type", "or"},
                     {"elements",
                      Json::array({content, Json::parse(envelope.response_alternative_format)})}};
        }
        auto grammar = impl_->compiler.CompileStructuralTag(
            Json{{"type", "structural_tag"}, {"format", content}}.dump());
        return impl_->state(grammar, nullptr, envelope.reasoning_close);
    } catch (const std::exception& e) {
        throw std::invalid_argument(std::string("cannot compile tool calls: ") + e.what());
    }
}
} // namespace ninfer::text
