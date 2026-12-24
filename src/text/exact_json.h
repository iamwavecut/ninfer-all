#pragma once

#include <nlohmann/json.hpp>

#include <optional>
#include <string>
#include <string_view>

namespace ninfer::text {

// JSON whose numbers keep the digits they were written with. A parsed number holds a 64-bit integer
// or a double; an integer past 64 bits and a decimal that a double rounds would come back as another
// number. Here such a number is a binary value that holds its text, which only exact_number() and
// dump_exact_json() read; every other value is the one Json::parse gives.
[[nodiscard]] nlohmann::ordered_json parse_exact_json(std::string_view text); // discarded: invalid

// The text of a number that parse_exact_json() kept, nothing for any other value.
[[nodiscard]] std::optional<std::string_view> exact_number(const nlohmann::ordered_json& value);

// Compact JSON text with the kept numbers as they were written.
[[nodiscard]] std::string dump_exact_json(
    const nlohmann::ordered_json& value,
    nlohmann::ordered_json::error_handler_t errors = nlohmann::ordered_json::error_handler_t::strict);

} // namespace ninfer::text
