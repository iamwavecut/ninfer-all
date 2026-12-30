#pragma once

#include <nlohmann/json.hpp>

#include <stdexcept>
#include <string>

namespace ninfer::calibrate {

inline constexpr char report_host[] = "ninfer-all.selit.ski";
inline constexpr char report_path[] = "/v1/ninfer/profiles";
inline constexpr char report_schema[] = "ninfer.calibration-report";
inline constexpr int report_version = 2;

struct ReportResponse {
    int status;
    std::string body;
};

// Both senders use the exact bytes that report_body produced. Each attempt
// needs a fresh ticket, even when the previous acknowledgement was lost.
template <class Post>
void deliver_report(const std::string& body, const std::string& digest, Post post) {
    if (digest.size() != 64) { throw std::runtime_error("Cannot hash the report"); }
    const ReportResponse challenge = post(std::string(report_path) + "/challenge", digest, "", "");
    if (challenge.status != 200) {
        throw std::runtime_error("Challenge returned HTTP " + std::to_string(challenge.status));
    }
    const auto ticket = nlohmann::json::parse(challenge.body, nullptr, false);
    if (!ticket.is_object() || !ticket.contains("ticket") || !ticket["ticket"].is_string()) {
        throw std::runtime_error("Invalid report challenge");
    }
    const auto proof = ticket["ticket"].get<std::string>();
    if (proof.size() != 64 || proof.find_first_not_of("0123456789abcdef") != std::string::npos) {
        throw std::runtime_error("Invalid report ticket");
    }
    const ReportResponse response = post(report_path, digest, proof, body);
    if (response.status != 201 && response.status != 200) {
        throw std::runtime_error("The receiver returned HTTP " + std::to_string(response.status));
    }
    const auto reply = nlohmann::json::parse(response.body, nullptr, false);
    if (!reply.is_object() || !reply.contains("accepted") || reply["accepted"] != true) {
        throw std::runtime_error("The receiver did not confirm the report");
    }
}

} // namespace ninfer::calibrate
