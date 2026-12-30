#pragma once
#include "model.h"
#include <SDL3/SDL.h>
#include <future>
#include <atomic>

namespace desktop {
fs::path calibrationTool(const fs::path& dir);
Strings requestEvents(const fs::path& file);

struct Gpu {
    double utilization = -1, used = -1, total = -1;
};

// Values 1..10 match Fault in cpu/src/files.rs. 400..599 are HTTP statuses.
// Keep the technical detail for diagnostics and translate the code at draw time.
struct TransferError : std::runtime_error {
    enum : uint32_t {
        Other = 1,
        Dns,
        Connection,
        Timeout,
        Tls,
        Redirect,
        Range,
        Write,
        Checksum,
        Response,
        Size,
        Space,
        LocalFile,
        Metadata,
        Cache
    };

    uint32_t code;

    TransferError(uint32_t code, const string& detail) : std::runtime_error(detail), code(code) {}

    static TransferError capture(const std::exception& e, uint32_t fallback) {
        if (auto* cause = dynamic_cast<const TransferError*>(&e)) return *cause;
        return {fallback, e.what()};
    }
};

struct Sample {
    Strings advertised;
    std::map<string, Gpu> gpus;
    int running = -1, capacity = 0, waiting = 0, queue = 0;
    double rate = 0;
    string model, version;
    std::optional<TransferError> error;
    bool healthy = false;
};

string request(const string& url, const string& token = {});

struct Response {
    string etag, body;
    bool unchanged = false;
};
Response metadataRequest(const string& url, const string& etag);
string digestText(const string& text);

struct Job {
    fs::path staging;
    std::atomic<uint64_t> bytes = 0, total = 0;
    std::atomic<bool> cancel = false;
};

void file_io(unsigned operation, const fs::path& input, const string& target);
void download(const string& url, const fs::path& dest, const string& hash, uint64_t size,
              Job& progress);
string check_server(const fs::path& folder);

class Server {
    SDL_Process* child = nullptr;
    SDL_IOStream* lease;
    std::future<Sample> probe;
    uint64_t next = 0, generation = 0, probe_generation = 0;
    string pending;
    void read(bool finished = false);
public:
    Profile launch, effective;
    Args network;
    string name, log;
    Sample sample;
    explicit Server(SDL_IOStream* lease = nullptr) : lease(lease) {}
    Server(const Server&) = delete;
    ~Server();

    bool active() const { return child; }
    uint64_t instance() const { return active() ? generation : 0; }

    void calibrate(const fs::path& dir, const string& device, bool report,const string& output={},const string& backend="auto");
    uint64_t started = 0;
    bool calibrating = false;
    std::optional<int> calibrationExit;
    void start(const fs::path& dir, const Catalog& catalog, const Profile& profile,
               string profile_name);
    void stop();
    bool poll();
};
} // namespace desktop
