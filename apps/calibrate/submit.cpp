#include "report.h"
#include "submission.h"

#include "product/https_client.h"

#include <chrono>
#include <stdexcept>

namespace ninfer::calibrate {

void submit_report(const std::string& body) {
    using namespace std::chrono_literals;
    auto client = product::verifying_https_client(report_host, 443);
    client->set_follow_location(false);
    client->set_decompress(false);
    client->set_connection_timeout(5s);
    client->set_read_timeout(10s);
    client->set_write_timeout(10s);
    client->set_max_timeout(20s);
    client->set_payload_max_length(4096);
    deliver_report(body, httplib::detail::SHA_256(body),
                   [&](const std::string& path, const std::string& digest,
                       const std::string& proof, const std::string& data) {
        httplib::Headers headers{{"Idempotency-Key", digest}};
        if (!proof.empty()) { headers.emplace("X-NInfer-Ticket", proof); }
        auto response = client->Post(path, headers, data, "application/json");
        if (!response) {
            throw std::runtime_error(std::string(proof.empty() ? "Challenge" : "HTTPS request") +
                                     " failed (" + httplib::to_string(response.error()) + ")");
        }
        return ReportResponse{response->status, std::move(response->body)};
    });
}

} // namespace ninfer::calibrate
