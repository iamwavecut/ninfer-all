#pragma once
#include "model_limits.h"
#include "../apps/calibrate/submission.h"
#include <SDL3/SDL.h>
#include <future>
#include <memory>
#include <stop_token>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <thread>

namespace desktop {
fs::path calibrationTool(const fs::path& dir);
Strings requestEvents(const fs::path& file);

struct Gpu {
    double utilization = -1, used = -1, total = -1;
};

// Values 1..10 and 12 match Fault in cpu/src/files.rs. 400..599 are HTTP statuses.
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
        Cache,
        Listener,
        MissingServer,
        ServerVersion,
        Signature,
        Launcher,
        Archive = 30,
        ServerFiles,
        StartServer,
        StartCalibrator,
        Stopping,
        NoPackage,
        SourceChanged,
        PackageContents
    };

    uint32_t code;

    TransferError(uint32_t code, const string& detail) : std::runtime_error(detail), code(code) {}

    static TransferError capture(const std::exception& e, uint32_t fallback) {
        if (auto* cause = dynamic_cast<const TransferError*>(&e)) return *cause;
        return {fallback, e.what()};
    }
};

inline bool routerMode(const Args& a) {
    return a.contains("models-dir") || a.contains("models-preset");
}

struct MonitorTargets {
    string api, stats;
};

MonitorTargets monitorTargets(uint32_t pid, const Args& args);
bool childOwnsConflict(uint32_t pid, const Args& target, int port);

struct Sample {
    enum class Phase { Starting, Loading, Ready, IdleRouter, NoLoad, Unavailable };
    Phase phase = Phase::Starting;

    bool healthy() const { return phase == Phase::Ready || phase == Phase::IdleRouter; }

    void compare(const Sample& previous);
    bool confirms(const string& build, const string& expectedModel, bool router) const;
    Strings advertised;
    std::map<string, Gpu> gpus;
    int running = -1, capacity = 0, waiting = 0, queue = 0;
    double rate = -1, uptime = 0;
    uint64_t tokens = 0;
    string model, version;
    std::optional<TransferError> error;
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
    // Keep resume data until the UI accepts the worker's result.
    std::vector<fs::path> archives;
    void acceptArchives();

    // Network bytes count the complete bundle. A local pass has its own
    // denominator and must never credit the same download twice.
    struct Progress {
        enum Phase { Transfer, Verify, Copy, Assemble, Extract } phase;

        uint64_t done, size;

        double fraction() const { return size ? std::min(1., double(done) / size) : 0.; }
    };

    Progress progress() const;
    void verify(const fs::path& file, const string& digest);
    void copy(const fs::path& source, const fs::path& dest, uint64_t size);
    using Part = std::pair<fs::path, uint64_t>;
    void assemble(const std::vector<Part>& inputs, const fs::path& dest);

    struct Step {
        Step(Job& job, Progress::Phase phase, uint64_t size);
        Step(const Step&)            = delete;
        Step& operator=(const Step&) = delete;
        ~Step();
        bool advance(size_t count);

    private:
        Job& job;
    };

private:
    mutable std::mutex guard;
    std::optional<Progress> local;
};

void file_io(unsigned operation, const fs::path& input, const string& target);
void extract_archive(const fs::path& archive, const fs::path& stage,
                     const std::function<void(const string&)>& record,
                     const std::function<bool(size_t)>& advance = {});
// Completed members stay alongside partial downloads until the set is ready.
uint64_t reserveArchive(uint64_t& available, const fs::path& folder, const string& hash,
                        uint64_t size);
fs::path downloadCached(const string& url, const fs::path& folder, const string& hash,
                        uint64_t size, Job& progress);

// The offer, disk estimate and eventual download share the same ordered assets.
struct ServerPackage {
    struct Part {
        string url, digest;
        uint64_t bytes;
    };

    struct Space {
        uint64_t download = 0, required = 0, available = 0;
    };

    string tag, filename, platform, cuda;
    uint64_t bytes = 0;
    std::vector<Part> parts;
    static ServerPackage select(const Json& release, const string& target);
    Space space(const fs::path& folder) const;
    fs::path fetch(const fs::path& stage, Job& job) const;
};
void download(const string& url, const fs::path& dest, const string& hash, uint64_t size,
              Job& progress);
string check_server(const fs::path& folder, std::stop_token cancel = {});

struct CalibrationReport {
    using Post = std::function<ninfer::calibrate::ReportResponse(const string&, const string&,
                                                                 const string&, const string&)>;
    static ninfer::calibrate::ReportResponse post(const string& url, const string& digest,
                                                  const string& proof, const string& body);
    static string destination();

    bool available() const { return !body.empty(); }

    bool busy() const { return upload.valid(); }

    bool accepted   = false;
    size_t routes   = 0;
    uint64_t memory = 0;
    std::optional<TransferError> failure;

    const string& json() const { return body; }

    void prepare(string data);
    void discard();

    explicit CalibrationReport(Post transport = post) : transport(std::move(transport)) {}

    void send();
    bool poll();

private:
    Post transport;
    string body;
    std::future<void> upload;
};

// Keep the server's units and precision. A state arena can hold more than KV.
struct MemoryPlanSummary {
    struct Device {
        string number, weights, state, workspace, cache;
    };

    std::vector<Device> devices;
    string pinned, available, vram, kv;
    uint64_t tokens = 0;
    // If the server prints only rounded rows, offer an approximation only
    // when the report accounts for every device and has no host-mapped KV.
    std::optional<uint64_t> approximateBuffers(const Args& settings) const;
    bool hostTier = false;
    static string plainLine(string line);
    static MemoryPlanSummary read(const string& log);
};

enum class LaunchMode { Serve, MemoryPlan, Estimate };

class Server {
    SDL_Process* child = nullptr;
    std::optional<std::weak_ptr<SDL_IOStream>> lease;
    std::future<SDL_Process*> creation;
    std::atomic<bool> cancelled = false;
    bool discardOutput          = false;
    uint64_t stopDeadline = 0, processStarted = 0;
    void create(Strings args, fs::path directory, bool separate, uint32_t error);
    void takeProcess();
    void signalStop();
    void release();
    std::future<Sample> probe;
    uint64_t next = 0, generation = 0, probe_generation = 0;
    string pending, contribution;
    bool reviewing = false;
    std::jthread reportReader;
    void read(bool finished = false);
public:
    ModelProbe models;
    Profile launch, effective;
    Args network;
    string name, log;
    Sample sample;
    static constexpr size_t historyLimit = 30;
    std::vector<double> rates;
    uint32_t pid() const;
    Server() = default;

    explicit Server(std::weak_ptr<SDL_IOStream> input) : lease(std::move(input)) {}
    Server(const Server&) = delete;
    ~Server();

    bool launching() const { return creation.valid(); }

    bool cancelling() const { return cancelled; }

    bool active() const { return child || launching(); }

    bool requestStop();
    uint64_t instance() const { return active() ? generation : 0; }

    CalibrationReport report;
    void calibrate(const fs::path& dir, const string& device, bool preview,
                   const string& output = {}, const string& backend = "auto");
    uint64_t started = 0;
    bool calibrating = false;
    std::optional<int> exitStatus;
    string status() const;
    void checkListeners(const Args& target) const;
    void start(const fs::path& dir, const Catalog& catalog, Profile profile, string profile_name,
               LaunchMode mode = LaunchMode::Serve);
    void stop();
    bool poll();
};
} // namespace desktop
