#include "process.h"
#include <fstream>
#include <chrono>
#include <memory>
#include <charconv>
#include <cmath>
#include <cerrno>
#include <cstdio>
#include <utility>
#include <regex>
#ifdef _WIN32
#    include <fcntl.h>
#    include <io.h>
#    include <sys/stat.h>
#    include <windows.h>
#endif

namespace desktop {
namespace {
using Sink = bool (*)(void*, const uint8_t*, size_t);
extern "C" uint32_t desktop_io(unsigned, const char*, const char*, Sink, void*, char*);

void io(unsigned op, const string& a, const string& b, Sink callback, void* context) {
    char error[512] = {};
    auto code       = desktop_io(op, a.c_str(), b.c_str(), callback, context, error);
    if (!code) return;
    if (op == 3) {
        if (code == ListenError::Unavailable) throw ListenError(ListenError::Unavailable, "host");
        auto kind = code == ListenError::Busy     ? ListenError::Busy
                    : code == ListenError::Denied ? ListenError::Denied
                                                  : ListenError::Bind;
        throw ListenError(kind, b, a.substr(a.rfind(':') + 1));
    }
    if (code == TransferError::Space) throw TransferError(code, error);
    if (op == 2) throw TransferError(TransferError::Archive, error);
    if (op == 1 && code != TransferError::Checksum)
        throw TransferError(TransferError::LocalFile, error);
    if (op == 0 || op == 4 || op == 5 || code == TransferError::Checksum)
        throw TransferError(code, error);
    throw std::runtime_error(error);
}

bool collect(void* user, const uint8_t* bytes, size_t count) {
    auto& result = *static_cast<string*>(user);
    if (result.size() + count > 8 * 1024 * 1024) return false;
    result.append(reinterpret_cast<const char*>(bytes), count);
    return true;
}

SDL_Process* spawn(const Strings& args, SDL_IOStream* lease = nullptr,
                   const fs::path& directory = {}, bool separate = false) {
    std::vector<const char*> ptrs;
    for (auto& s : args) ptrs.push_back(s.c_str());
    ptrs.push_back(nullptr);
    auto props = SDL_CreateProperties();
    SDL_SetPointerProperty(props, SDL_PROP_PROCESS_CREATE_ARGS_POINTER, ptrs.data());
    if (!directory.empty() &&
        !SDL_SetStringProperty(props, SDL_PROP_PROCESS_CREATE_WORKING_DIRECTORY_STRING,
                               utf8(directory).c_str())) {
        SDL_DestroyProperties(props);
        throw std::runtime_error(SDL_GetError());
    }
    if (lease) {
        if (!SDL_SetNumberProperty(props, SDL_PROP_PROCESS_CREATE_STDIN_NUMBER,
                                   SDL_PROCESS_STDIO_REDIRECT) ||
            !SDL_SetPointerProperty(props, SDL_PROP_PROCESS_CREATE_STDIN_POINTER, lease)) {
            SDL_DestroyProperties(props);
            throw std::runtime_error(SDL_GetError());
        }
    }
    SDL_SetNumberProperty(props, SDL_PROP_PROCESS_CREATE_STDOUT_NUMBER, SDL_PROCESS_STDIO_APP);
    if (separate)
        SDL_SetNumberProperty(props, SDL_PROP_PROCESS_CREATE_STDERR_NUMBER, SDL_PROCESS_STDIO_APP);
    else
        SDL_SetBooleanProperty(props, SDL_PROP_PROCESS_CREATE_STDERR_TO_STDOUT_BOOLEAN, true);
    auto process = SDL_CreateProcessWithProperties(props);
    SDL_DestroyProperties(props);
    if (!process) throw std::runtime_error(SDL_GetError());
    return process;
}

void metrics(Sample& sample, const string& body) {
    for (auto& line : split(body, '\n')) {
        if (!line.starts_with("ninfer:gpu_")) continue;
        auto at = line.find("{device=\""), end = line.rfind("\"} ");
        if (at == string::npos || end == string::npos || end <= at + 9) continue;
        auto metric = line.substr(0, at), device = line.substr(at + 9, end - at - 9);
        if (device.find_first_not_of("0123456789") != string::npos) continue;
        double value;
        auto last    = line.data() + line.size();
        auto [p, ec] = std::from_chars(line.data() + end + 3, last, value);
        if (ec != std::errc{} || p != last || !std::isfinite(value) || value < 0) continue;
        if (metric == "ninfer:gpu_utilization_percent") sample.gpus[device].utilization = value;
        if (metric == "ninfer:gpu_memory_used_bytes") sample.gpus[device].used = value;
        if (metric == "ninfer:gpu_memory_total_bytes") sample.gpus[device].total = value;
    }
}

string errorCode(const Json& reply) {
    auto error = reply.find("error");
    if (error == reply.end() || !error->is_object()) return {};
    auto code = error->find("code");
    return code != error->end() && code->is_string() ? code->get<string>() : string{};
}

Sample measure(uint32_t pid, const Args& a, bool readIndex) {
    Sample state;
    try {
        const auto targets = monitorTargets(pid, a);
        const auto& addr   = targets.stats;
        if (targets.api.empty() || addr.empty()) {
            state.error.emplace(TransferError::Listener, "Waiting for child listeners");
            return state;
        }
        state.phase = Sample::Phase::Unavailable;
        string body;
        try {
            io(0, addr + "/health", "", collect, &body);
        } catch (const TransferError& e) {
            if (e.code == 503) {
                auto reply = Json::parse(body, nullptr, false);
                if (errorCode(reply) == "model_loading") {
                    state.phase = Sample::Phase::Loading;
                    return state;
                }
                if (reply.is_object() && reply.value("status", "") == "unavailable")
                    state.version = reply.value("version", "");
            }
            throw;
        }
        const auto health = Json::parse(body);
        state.version     = health.at("version");
        require(health.value("status", "") == "ok" && !state.version.empty(),
                "Invalid health response");
        state.phase = Sample::Phase::NoLoad;
        bool router = routerMode(a);
        if (readIndex) {
            try {
                auto index = Json::parse(request(targets.api + "/v1", get(a, "api-key")));
                require(index.value("service", "") == "ninfer-serve" &&
                            index.value("object", "") == "api_base" &&
                            (!router || index.value("model", "") == "router") &&
                            index.at("endpoints").is_array() && !index.at("endpoints").empty(),
                        "Invalid server index");
                for (auto& item : index.at("endpoints"))
                    state.advertised.push_back(item.at("method").get<string>() + " " +
                                               item.at("path").get<string>());
            } catch (const std::exception&) {
                state.advertised.clear();
                if (router) throw;
            }
        }
        body.clear();
        try {
            io(0, addr + "/v1/load", get(a, "api-key"), collect, &body);
        } catch (const TransferError& e) {
            // A router with one inactive slot answers 503; one with several can
            // have no default slot to observe. Never load a model to poll it.
            if (router && (e.code == 404 || e.code == 503)) {
                auto reason = errorCode(Json::parse(body, nullptr, false));
                if ((e.code == 404 && reason == "model_not_found") ||
                    (e.code == 503 && reason == "model_not_loaded")) {
                    state.phase = Sample::Phase::IdleRouter;
                    return state;
                }
            }
            throw;
        }
        auto data = Json::parse(body);
        require(data.at("object") == "ninfer.load", "Invalid load response");
        state.capacity = data.at("capacity").at("max_concurrency");
        state.queue    = data.at("capacity").at("max_pending_requests");
        state.running  = data.at("requests").at("running");
        state.waiting  = data.at("requests").at("waiting");
        state.model    = data.at("model");
        state.uptime       = data.at("uptime_seconds");
        const auto& tokens = data.at("counters").at("committed_decode_tokens");
        require(tokens.is_number_unsigned() && state.uptime >= 0 && state.capacity > 0 &&
                    state.running >= 0 && state.waiting >= 0 && state.queue >= 0 &&
                    !state.model.empty(),
                "Invalid server counters");
        state.tokens = tokens;
        state.phase  = Sample::Phase::Ready;
        try {
            metrics(state, request(addr + "/metrics", get(a, "api-key")));
        } catch (const std::exception&) { /* The metrics endpoint is optional. */
        }
    } catch (const std::exception& e) {
        state.error   = TransferError::capture(e, TransferError::Response);
        state.running = -1;
        state.model.clear();
    }
    return state;
}
} // namespace

bool Sample::confirms(const string& build, const string& expectedModel, bool router) const {
    auto label = "ninfer-serve " + version;
    if (!healthy() || version.empty() || (build != label && !build.starts_with(label + " (")))
        return false;
    if (router) return !advertised.empty() && !error;
    return running >= 0 && !model.empty() && (expectedModel.empty() || expectedModel == model);
}

void Sample::compare(const Sample& previous) {
    // /v1/load has monotonic counters. /stats reports an average since startup,
    // which would still show activity after the last request finished.
    rate = -1;
    if (running < 0 || previous.running < 0 || model != previous.model ||
        version != previous.version || uptime <= previous.uptime || tokens < previous.tokens)
        return;
    auto delta = double(tokens - previous.tokens) / (uptime - previous.uptime);
    if (std::isfinite(delta) && delta < double(UINT64_MAX)) rate = delta;
}

uint32_t Server::pid() const {
    return child ? uint32_t(SDL_GetNumberProperty(SDL_GetProcessProperties(child),
                                                  SDL_PROP_PROCESS_PID_NUMBER, 0))
                 : 0;
}

string MemoryPlanSummary::plainLine(string line) {
    static const std::regex colors(R"(\x1b\[[0-9;]{0,40}m)");
    if (line.find('\x1b') != string::npos) line = std::regex_replace(line, colors, "");
    if (line.ends_with('\r')) line.pop_back();
    return line;
}

MemoryPlanSummary MemoryPlanSummary::read(const string& log) {
    // Only the exit code decides success. A different server's log format
    // remains available verbatim even if none of its rows match.
    static const string size = R"(([0-9]{1,4}(?:\.[0-9]{1,3})? (?:B|KiB|MiB|GiB|TiB|PiB|EiB)))";
    static const std::regex device(R"(device ([0-9]{1,5}) \| weights )" + size + R"( \| state )" +
                                   size + R"( \| workspace )" + size + R"((?: \| expert cache )" +
                                   size + ")?");
    static const std::regex buffers(R"(buffers \| VRAM )" + size + R"( \| KV payload )" + size);
    static const std::regex host(R"(host \| )" + size + " of pinned weights");
    static const std::regex capacity(
        R"(capacity \| KV ([0-9,]{1,26}) tokens, [^|]+ \| pages [0-9,/]+ \| runtime )" + size +
        R"( \| free )" + size);
    MemoryPlanSummary result;
    for (auto line : split(log, '\n')) {
        if (line.size() > 1024) continue;
        line = plainLine(std::move(line));
        // The service logger prefixes each message with a timestamp and level.
        if (auto pos = line.find("  INFO  "); pos != string::npos) line.erase(0, pos + 8);
        std::smatch match;
        if (line.starts_with("KV host tier |")) result.hostTier = true;
        if (std::regex_match(line, match, device)) {
            result.devices.push_back({match[1], match[2], match[3], match[4], match[5]});
        } else if (std::regex_match(line, match, buffers)) {
            result.vram = match[1];
            result.kv   = match[2];
        } else if (std::regex_match(line, match, host)) {
            result.pinned = match[1];
        } else if (std::regex_match(line, match, capacity)) {
            string digits = match[1];
            std::erase(digits, ',');
            uint64_t tokens = 0;
            if (std::from_chars(digits.data(), digits.data() + digits.size(), tokens).ec ==
                std::errc{}) {
                result.tokens    = tokens;
                result.available = match[3];
            }
        }
    }
    return result;
}

std::optional<uint64_t> MemoryPlanSummary::approximateBuffers(const Args& settings) const {
    if (!vram.empty() || !tokens || hostTier || devices.empty()) return {};
    auto expected = split(get(settings, "devices", get(settings, "device", "0")), ',');
    if (expected.size() != devices.size()) return {};
    static const Strings units = {"B", "KiB", "MiB", "GiB", "TiB", "PiB", "EiB"};
    double total               = 0;
    for (const auto& device : devices) {
        if (std::erase(expected, device.number) != 1) return {};
        for (auto* part : {&device.weights, &device.state, &device.workspace, &device.cache}) {
            if (part->empty()) continue;
            const auto space = part->find(' ');
            if (space == string::npos) return {};
            auto unit = std::find(units.begin(), units.end(), part->substr(space + 1));
            if (unit == units.end()) return {};
            double value      = 0;
            const auto end    = part->data() + space;
            const auto parsed = std::from_chars(part->data(), end, value);
            if (parsed.ec != std::errc{} || parsed.ptr != end) return {};
            total += std::ldexp(value, 10 * int(unit - units.begin()));
        }
    }
    if (!(total > 0 && total < 0x1p64)) return {};
    return uint64_t(total);
}

string Server::status() const {
    if (cancelling()) return launching() ? "Отмена операции…" : "Сервер останавливается";
    if (!active()) return exitStatus.value_or(0) ? "Сбой сервера" : "Сервер остановлен";
    if (sample.healthy()) return "Сервер запущен";
    if (sample.phase == Sample::Phase::NoLoad) return "Нет данных о нагрузке";
    if (sample.phase == Sample::Phase::Loading) return "Загрузка модели";
    if (sample.phase == Sample::Phase::Starting) return "Сервер запускается";
    return "Сервер недоступен";
}

Strings requestEvents(const fs::path& file) {
    // Read only the end of a regular file. Do not copy prompts, arbitrary fields or messages.
    Strings lines;
    std::error_code ec;
    if (!fs::is_regular_file(file, ec)) return {};
    std::ifstream input(file, std::ios::binary | std::ios::ate);
    const auto end = input.tellg();
    if (end <= 0) return {};
    const std::streamoff start = std::max<std::streamoff>(0, std::streamoff(end) - 131072);
    input.seekg(start);
    string text(static_cast<size_t>(end - start), '\0');
    input.read(text.data(), std::streamsize(text.size()));
    text.resize(size_t(input.gcount()));
    auto last               = text.rfind('\n');
    static const Args names = {
        {"server_start", "Сервер запущен"},      {"request_start", "Запрос принят"},
        {"request_rejected", "Запрос отклонён"}, {"request_done", "Запрос выполнен"},
        {"request_error", "Ошибка запроса"},     {"throughput", "Пропускная способность"}};
    while (last != string::npos && last > 0 && lines.size() < 8) {
        auto sep = text.rfind('\n', last - 1);
        if (sep == string::npos && start) break;
        auto from = sep == string::npos ? 0 : sep + 1;
        auto row  = Json::parse(text.begin() + from, text.begin() + last, nullptr, false);
        last      = sep;
        if (!row.is_object() || !row.contains("artifact_type") ||
            row.at("artifact_type") != "ninfer_serve_request_log" || !row.contains("event") ||
            !row.at("event").is_string())
            continue;
        auto line = get(names, row.at("event"));
        if (line.empty()) continue;
        auto add = [&](const char* section, const char* key, const char* label) {
            if (row.contains(section) && row.at(section).contains(key) &&
                row.at(section).at(key).is_number_unsigned())
                line += "   ·   " + string(label) +
                        std::to_string(row.at(section).at(key).get<uint64_t>());
        };
        add("request", "request_id", "#");
        add("result", "prompt_tokens", "↓ ");
        add("result", "completion_tokens", "↑ ");
        lines.push_back(std::move(line));
    }
    return lines;
}

string request(const string& url, const string& token) {
    string result;
    io(0, url, token, collect, &result);
    return result;
}

Response metadataRequest(const string& url, const string& etag) {
    string result;
    io(5, url, etag, collect, &result);
    if (result.empty() && !etag.empty()) return {etag, {}, true};
    auto end = result.find('\n');
    require(end != string::npos && end + 1 < result.size(), "Missing metadata");
    return {result.substr(0, end), result.substr(end + 1)};
}

string digestText(const string& text) {
    require(text.find('\0') == string::npos, "Invalid JSON bytes");
    string digest;
    io(6, text, "", collect, &digest);
    return digest;
}

void file_io(unsigned op, const fs::path& file, const string& target) {
    io(op, utf8(file), target, collect, nullptr);
}

void extract_archive(const fs::path& archive, const fs::path& stage,
                     const std::function<void(const string&)>& record,
                     const std::function<bool(size_t)>& advance) {
    // Keep exceptions on this side of the Rust callback boundary.
    struct Tracker {
        const std::function<void(const string&)>& record;
        const std::function<bool(size_t)>& advance;
        std::exception_ptr failure;
    } tracker{record, advance, {}};

    auto track = [](void* opaque, const uint8_t* bytes, size_t count) {
        auto& self = *static_cast<Tracker*>(opaque);
        try {
            // Progress never replaces a path notification, including the
            // closing notification for a cancelled write.
            if (!bytes) return !self.advance || self.advance(count);
            self.record(string(reinterpret_cast<const char*>(bytes), count));
            return true;
        } catch (...) {
            self.failure = std::current_exception();
            return false;
        }
    };
    try {
        io(2, utf8(archive), utf8(stage), track, &tracker);
    } catch (...) {
        if (tracker.failure) std::rethrow_exception(tracker.failure);
        throw;
    }
}

Job::Progress Job::progress() const {
    std::lock_guard lock(guard);
    if (local) return *local;
    return {Progress::Transfer, bytes.load(), total.load()};
}

Job::Step::Step(Job& job, Progress::Phase phase, uint64_t size) : job(job) {
    if (job.cancel) throw std::runtime_error("Cancelled");
    std::lock_guard lock(job.guard);
    job.local = Progress{phase, 0, size};
}

Job::Step::~Step() {
    std::lock_guard lock(job.guard);
    job.local.reset();
}

bool Job::Step::advance(size_t count) {
    std::lock_guard lock(job.guard);
    job.local->done += count;
    return !job.cancel;
}

void Job::verify(const fs::path& file, const string& digest) {
    Step step(*this, Progress::Verify, fs::file_size(file));
    auto tick = [](void* context, const uint8_t*, size_t count) {
        return static_cast<Step*>(context)->advance(count);
    };
    io(1, utf8(file), digest, tick, &step);
    if (cancel) throw std::runtime_error("Cancelled");
}

static TransferError writeFailure(int error) {
    return TransferError(error == ENOSPC ? TransferError::Space : TransferError::Write,
                         "Cannot write staged file");
}

void Job::copy(const fs::path& source, const fs::path& dest, uint64_t size) {
    assemble({{source, size}}, dest);
}

void Job::assemble(const std::vector<Part>& inputs, const fs::path& dest) {
    auto available = fs::space(dest.parent_path()).available;
    uint64_t size  = 0;
    for (const auto& part : inputs) {
        if (part.second > available - size)
            throw TransferError(TransferError::Space, "Insufficient disk space");
        size += part.second;
    }
    Step step(*this, inputs.size() == 1 ? Progress::Copy : Progress::Assemble, size);
    // Only remove an incomplete file if this operation created it.
#ifdef _WIN32
    int fd = _wopen(dest.c_str(), _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY, _S_IREAD | _S_IWRITE);
    if (fd < 0) throw writeFailure(errno);
    auto output = _fdopen(fd, "wb");
    if (!output) _close(fd);
#else
    auto output = std::fopen(dest.c_str(), "wbx");
    if (!output) throw writeFailure(errno);
#endif
    try {
        if (!output) throw writeFailure(errno);
        std::vector<char> buffer(1024 * 1024);
        for (const auto& [source, length] : inputs) {
            std::ifstream input(source, std::ios::binary);
            if (!input) throw TransferError(TransferError::LocalFile, "Cannot read file");
            auto left = length;
            while (left) {
                if (cancel) throw std::runtime_error("Cancelled");
                auto count = std::min<uint64_t>(left, buffer.size());
                if (!input.read(buffer.data(), count))
                    throw TransferError(TransferError::LocalFile, "Cannot read file");
                if (std::fwrite(buffer.data(), 1, count, output) != count)
                    throw writeFailure(errno);
                left -= count;
                if (!step.advance(count)) throw std::runtime_error("Cancelled");
            }
            if (input.peek() != std::char_traits<char>::eof())
                throw TransferError(TransferError::Size, "File too large");
        }
        if (std::fclose(std::exchange(output, nullptr))) throw writeFailure(errno);
    } catch (...) {
        if (output) std::fclose(output);
        std::error_code ec;
        fs::remove(dest, ec);
        throw;
    }
}

static fs::path partialFile(const fs::path& folder, const string& hash) {
    if (hash.size() != 64 || hash.find_first_not_of("0123456789abcdef") != string::npos)
        throw TransferError(TransferError::Metadata, "Invalid digest");
    return folder / (".ninfer-" + hash + ".part");
}

static uint64_t downloaded(const fs::path& folder, const string& hash, uint64_t size) {
    const auto temp = partialFile(folder, hash);
    if (fs::is_symlink(temp)) throw TransferError(TransferError::LocalFile, "Invalid partial file");
    auto prior = fs::exists(temp) ? fs::file_size(temp) : 0;
    return prior <= size ? prior : 0;
}

uint64_t reserveArchive(uint64_t& available, const fs::path& folder, const string& hash,
                        uint64_t size) {
    // Reserve room for assembly and extraction. Existing bytes already occupy disk space.
    const auto missing = size - downloaded(folder, hash, size);
    if (missing > available || (available - missing) / 2 < size)
        throw TransferError(TransferError::Space, "Insufficient disk space");
    available -= missing + 2 * size;
    return missing;
}

fs::path downloadCached(const string& url, const fs::path& folder, const string& hash,
                        uint64_t size, Job& progress) {
    if (progress.cancel) throw std::runtime_error("Cancelled");
    auto prior      = downloaded(folder, hash, size);
    const auto temp = partialFile(folder, hash);
    if (prior < size) {
        if (url.empty()) throw TransferError(TransferError::Size, "Incomplete cached file");
        if (fs::space(folder).available < size - prior)
            throw TransferError(TransferError::Space, "Insufficient disk space");

        struct Output {
            std::ofstream stream;
            Job& progress;
            const fs::path& file;
            uint64_t remaining;
            uint64_t offset;
            bool tooLarge = false;
            int error     = 0;
        };

        auto receive = [&](uint64_t offset) {
            const auto before = progress.bytes.load();
            Output out{{}, progress, temp, size - offset, offset};
            auto write = [](void* user, const uint8_t* bytes, size_t count) {
                auto& sink = *static_cast<Output*>(user);
                if (sink.progress.cancel) return false;
                if (count > sink.remaining) {
                    sink.tooLarge = true;
                    return false;
                }
                // A failed full retry must not truncate the partial download.
                try {
                    errno = 0;
                    if (!sink.stream.is_open())
                        sink.stream.open(sink.file,
                                         std::ios::binary |
                                             (sink.offset ? std::ios::app : std::ios::trunc));
                    sink.stream.write(reinterpret_cast<const char*>(bytes), count);
                } catch (...) { return false; }
                if (!sink.stream) {
                    sink.error = errno;
                    return false;
                }
                sink.remaining -= count;
                // Credit the saved prefix only once, after the source accepted Range.
                sink.progress.bytes += count + sink.offset;
                sink.offset = 0;
                return true;
            };
            auto finish = [&] {
                if (!out.stream.is_open()) {
                    if (out.error) throw writeFailure(out.error);
                    return;
                }
                errno = 0;
                out.stream.close();
                if (out.stream) return;
                const int error = out.error ? out.error : errno;
                // A short write can persist just part of the last network block.
                std::error_code ec;
                auto saved = fs::file_size(temp, ec);
                if (!ec && saved <= size) progress.bytes = before + saved;
                throw writeFailure(error);
            };
            try {
                io(4, url, std::to_string(offset), write, &out);
            } catch (const TransferError&) {
                finish();
                if (out.tooLarge) throw TransferError(TransferError::Size, "File too large");
                throw;
            }
            if (!out.stream.is_open()) throw TransferError(TransferError::Size, "Empty file");
            finish();
        };
        try {
            receive(prior);
        } catch (const TransferError& e) {
            if (!prior || e.code != TransferError::Range || progress.cancel) throw;
            receive(0);
        }
    } else {
        progress.bytes += prior;
    }
    if (fs::file_size(temp) != size) throw TransferError(TransferError::Size, "Incomplete file");
    try {
        progress.verify(temp, hash);
    } catch (const TransferError& e) {
        if (e.code == TransferError::Checksum) fs::remove(temp);
        throw;
    }
    if (progress.cancel) throw std::runtime_error("Cancelled");
    return temp;
}

void download(const string& url, const fs::path& dest, const string& hash, uint64_t size,
              Job& progress) {
    auto cached = downloadCached(url, dest.parent_path().parent_path(), hash, size, progress);
    progress.archives.push_back(cached);
    std::error_code ec;
    fs::create_hard_link(cached, dest, ec);
    if (ec) progress.copy(cached, dest, size);
}

void Job::acceptArchives() {
    std::error_code ec;
    for (const auto& file : archives) fs::remove(file, ec);
    archives.clear();
}

string check_server(const fs::path& folder, std::stop_token cancel) {
    auto exe = executable(folder);
    std::error_code ec;
    if (folder.empty() || !fs::is_regular_file(exe, ec)) {
        if (ec && ec != std::errc::no_such_file_or_directory)
            throw TransferError(TransferError::LocalFile, ec.message());
        throw TransferError(TransferError::MissingServer, "ninfer-serve not found");
    }
    if (cancel.stop_requested()) return {};
    std::unique_ptr<SDL_Process, decltype(&SDL_DestroyProcess)> proc(nullptr, SDL_DestroyProcess);
    try {
        proc.reset(spawn({utf8(exe), "--version"}));
    } catch (const std::runtime_error& e) {
        throw TransferError(TransferError::ServerVersion, e.what());
    }
    string result;
    auto until = SDL_GetTicks() + 5000;
    while (!cancel.stop_requested() && SDL_GetTicks() < until) {
        char b[4096];
        auto count = SDL_ReadIO(SDL_GetProcessOutput(proc.get()), b, sizeof b);
        result.append(b, count);
        int status = 0;
        if (SDL_WaitProcess(proc.get(), false, &status)) {
            count = SDL_ReadIO(SDL_GetProcessOutput(proc.get()), b, sizeof b);
            result.append(b, count);
            result.resize(result.find_first_of("\r\n") == string::npos
                              ? result.size()
                              : result.find_first_of("\r\n"));
            if (status != 0 || result.empty())
                throw TransferError(TransferError::ServerVersion, "Server version check failed");
            return result;
        }
        SDL_Delay(10);
    }
    SDL_KillProcess(proc.get(), true);
    if (cancel.stop_requested()) return {};
    throw TransferError(TransferError::Timeout, "Server version check timed out");
}

fs::path calibrationTool(const fs::path& dir) {
    return dir /
#ifdef _WIN32
           "ninfer-calibrate.exe";
#else
           "ninfer-calibrate";
#endif
}

void Server::create(Strings args, fs::path directory, bool separate, uint32_t error) {
    // The OS can hold the caller in process creation for seconds. Transfer only
    // command data and hold the directory lease until the child inherits it.
    auto input = lease ? std::shared_ptr<SDL_IOStream>(*lease) : nullptr;
    try {
        creation =
            std::async(std::launch::async,
                       [args = std::move(args), directory = std::move(directory),
                        input = std::move(input), separate, &cancel = cancelled]() -> SDL_Process* {
                           if (cancel) return nullptr;
                           return spawn(args, input.get(), directory, separate);
                       });
    } catch (const std::system_error& e) { throw TransferError(error, e.what()); }
    discardOutput = false;
    started       = SDL_GetTicks();
    exitStatus.reset();
    pending.clear();
}

bool Server::requestStop() {
    if (!active()) return false;
    // A slow tool may exit with success even after the stop timeout.
    // Never present a cancelled plan or offer its report for submission.
    discardOutput = calibrating || network.contains("memory-plan");
    if (!cancelled.exchange(true) && child) signalStop();
    return true;
}

void Server::takeProcess() {
    try {
        child = creation.get();
    } catch (const std::exception& e) {
        const bool stopped = cancelled;
        release();
        if (stopped) return;
        throw TransferError(
            calibrating ? TransferError::StartCalibrator : TransferError::StartServer, e.what());
    }
    if (!child) return release();
    processStarted = SDL_GetTicks();
    next           = processStarted + 300;
    if (cancelled) signalStop();
}

void Server::calibrate(const fs::path& dir, const string& device, bool preview,
                       const string& output, const string& backend) {
    checkInput(!active(), "Идёт калибровка GPU");
    require(!device.empty() && device.size() <= 9 &&
                device.find_first_not_of("0123456789") == string::npos,
            "Invalid device number");
    auto exe = calibrationTool(dir);
    if (!dir.is_absolute() || !fs::is_regular_file(exe))
        throw TransferError(TransferError::StartCalibrator, "ninfer-calibrate not found");
    checkInput(!report.busy() && !report.available(),
               "Сначала завершите работу с текущим отчётом.");
    Strings args = {utf8(exe), "--device", device, "--no-report"};
    if (preview) args.push_back("--print-report");
    if (!output.empty()) args.insert(args.end(), {"--out", output});
    if (backend != "auto") args.insert(args.end(), {"--cuda-backend", backend});
    create(std::move(args), {}, preview, TransferError::StartCalibrator);
    report.discard();
    reviewing = preview;
    contribution.clear();
    calibrating = true;
    log     = "ninfer-calibrate --device " + device + " --no-report" +
              (preview ? " --print-report" : "") + "\n";
}

void Server::checkListeners(const Args& target) const {
    if (conflictingPorts(target)) throw ListenError(ListenError::SamePort, "stats-port");
    for (bool stats : {false, true}) {
        auto port = listenPort(target, stats);
        if (stats && port == 0) continue;
        auto address = listener(target, stats);
        if (address.empty()) throw ListenError(ListenError::InvalidHost, "host");
        // A running child can own either port. An address change can still fail.
        bool reused =
            active() && (port == listenPort(network) || port == listenPort(network, true));
        if (reused && (address == listener(network) || address == listener(network, true)))
            continue;
        try {
            io(3, address, stats ? "stats-port" : "port", collect, nullptr);
        } catch (const ListenError& error) {
            if (!reused || (error.code != ListenError::Busy && error.code != ListenError::Denied) ||
                !childOwnsConflict(pid(), target, port))
                throw;
        }
    }
}

void Server::start(const fs::path& dir, const Catalog& catalog, Profile profile,
                   string profile_name, LaunchMode mode) {
    checkInput(!active(), "Сервер запущен");
    if (dir.empty() || !fs::is_regular_file(executable(dir)))
        throw TransferError(TransferError::MissingServer, "ninfer-serve not found");
    // The setup shortcut measures a private copy. Keep both switches explicit
    // even if the user's configuration files change while the child starts.
    if (mode == LaunchMode::Estimate) {
        profile.values["memory-plan"] = "on";
        profile.values["log-level"]   = "info";
    }
    auto activeProfile = profile.resolve(catalog).effective.absolute(catalog);
    // Resolve the files again at launch. A changed INI must never turn a restart
    // into a one-shot command, or a requested measurement into a listener.
    const bool planning = activeProfile.values.contains("memory-plan");
    checkInput(planning == (mode != LaunchMode::Serve),
               "Режим запуска изменился. Проверьте параметры.", "--memory-plan");
    models.check(activeProfile);
    auto& a   = activeProfile.values;
    auto args = profile.argv(catalog);
    checkInput(!profile.model.starts_with('-'), "Укажите полный путь к файлу модели.");
    if (!planning)
        checkListeners(a);
    else if (!profile.values.contains("memory-plan"))
        // Keep the command one-shot if the INI changes before the server opens it.
        args.push_back("--memory-plan");
    args.insert(args.begin(), utf8(executable(dir)));
    create(std::move(args), profile.directory, false, TransferError::StartServer);
    calibrating = false;
    reviewing   = false;
    network     = a;
    effective   = std::move(activeProfile);
    launch      = std::move(profile);
    name        = std::move(profile_name);
    log.clear();
    sample = {};
    rates.clear();
    ++generation;
}

namespace {
constexpr size_t reportLimit = 2 * 1024 * 1024;

// Keep one excess byte to reject oversized reports, but drain the rest so the
// child can finish. Only the owner of stdout may touch the buffer.
bool readReportChunk(SDL_IOStream* stream, string& data) {
    char buf[8192];
    const auto n = SDL_ReadIO(stream, buf, sizeof buf);
    if (n && data.size() <= reportLimit)
        data.append(buf, std::min(n, reportLimit + 1 - data.size()));
    return n != 0;
}

void readReport(SDL_IOStream* stream, string& data, std::jthread& reader, bool finished) {
    // Join before the final drain and before SDL destroys the stream, including
    // when the user stopped calibration.
    if (finished) reader = {};
    if (!stream || reader.joinable()) return;

    // Short reports already in the pipe need neither a thread nor a full buffer.
    int chunks = 0;
    while ((finished || chunks < 32) && readReportChunk(stream, data)) ++chunks;
    if (finished) {
        if (data.size() > reportLimit) data.clear();
        return;
    }
    if (!chunks || SDL_GetIOStatus(stream) == SDL_IO_STATUS_EOF) return;

    // Only start the reader once output is in flight. A small pipe can fill
    // after 512 bytes. Waiting for the next UI tick can stall each write.
    data.reserve(reportLimit + 1);
    reader = std::jthread([stream, &data](std::stop_token stop) {
        Uint64 delay = SDL_US_TO_NS(100);
        while (!stop.stop_requested()) {
            if (readReportChunk(stream, data)) {
                delay = SDL_US_TO_NS(100);
            } else if (SDL_GetIOStatus(stream) == SDL_IO_STATUS_NOT_READY) {
                SDL_DelayNS(delay);
                delay = std::min(delay * 2, SDL_MS_TO_NS(4));
            } else {
                break;
            }
        }
    });
}
} // namespace

void Server::read(bool finished) {
    char buf[8192];
    auto stream = SDL_GetProcessOutput(child);
    if (reviewing) {
        readReport(stream, contribution, reportReader, finished);
        stream = static_cast<SDL_IOStream*>(SDL_GetPointerProperty(
            SDL_GetProcessProperties(child), SDL_PROP_PROCESS_STDERR_POINTER, nullptr));
    }
    for (int i = 0; stream && i < 32; ++i) {
        auto n = SDL_ReadIO(stream, buf, sizeof buf);
        if (!n) break;
        pending.append(buf, n);
    }
    // Buffer split lines until the delimiter or process exit. Mask the longer key first
    // when the user chose one as a prefix of the other.
    auto count = finished ? pending.size() : pending.rfind('\n') + 1;
    if (count) {
        string lines = pending.substr(0, count);
        pending.erase(0, count);
        Strings keys = {get(network, "api-key"), get(network, "admin-token")};
        if (keys[0].size() < keys[1].size()) std::swap(keys[0], keys[1]);
        for (const auto& value : keys) {
            if (value.empty()) continue;
            for (size_t i = 0; (i = lines.find(value, i)) != string::npos; i += 10)
                lines.replace(i, value.size(), "<redacted>");
        }
        log += lines;
        if (log.size() > 65536) log.erase(0, log.size() - 65536);
    }
    if (pending.size() > 65536) pending.clear();
}

bool Server::poll() {
    if (launching()) {
        if (creation.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
        takeProcess();
        return true;
    }
    if (!child) return false;
    const bool planning = network.contains("memory-plan");
    const auto previous = log.size();
    read();
    int status = 0;
    if (SDL_WaitProcess(child, false, &status)) {
        read(true);
        if (reviewing && !discardOutput && status == 0) {
            report.prepare(std::move(contribution));
            if (!report.available()) status = 3;
        }
        if (!cancelled && !discardOutput) {
            exitStatus = status;
            if (!planning) log += "\nExit " + std::to_string(status);
        }
        release();
        return true;
    }
    if (cancelled) {
        if (SDL_GetTicks() < stopDeadline) return false;
        cancelled = false;
        throw TransferError(TransferError::Stopping, "Process is still shutting down");
    }
    if (calibrating) return true;
    if (planning) return log.size() != previous;
    bool changed = false;
    if (probe.valid() && probe.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        auto result = probe.get();
        if (generation == probe_generation) {
            if (result.phase == Sample::Phase::Starting &&
                (sample.phase != Sample::Phase::Starting ||
                 SDL_GetTicks() - processStarted >= 10000))
                result.phase = Sample::Phase::Unavailable;
            if (result.healthy() && result.advertised.empty() && sample.version == result.version)
                result.advertised = std::move(sample.advertised);
            result.compare(sample);
            if (result.rate < 0)
                rates.clear();
            else {
                if (rates.size() == historyLimit) rates.erase(rates.begin());
                rates.push_back(result.rate);
            }
            sample  = std::move(result);
            changed = true;
        }
    }
    if (!probe.valid() && SDL_GetTicks() >= next) {
        next             = SDL_GetTicks() + 1000;
        probe_generation = generation;
        probe = std::async(std::launch::async, measure, pid(), network, sample.advertised.empty());
    }
    return changed;
}

void Server::signalStop() {
    sample = {};
    rates.clear();
#ifdef _WIN32
    auto id = pid();
    if (id) {
        // SDL can attach to the parent's console on the first log message,
        // even in a GUI process. Windows allows only one console at a time.
        FreeConsole();
        if (AttachConsole(id)) {
            GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, id);
            FreeConsole();
        }
    }
#else
    SDL_KillProcess(child, false);
#endif
    stopDeadline = SDL_GetTicks() + 8000;
}

void Server::stop() {
    // Transactions and destruction require a stopped child on return.
    // Interactive requests use requestStop() and poll() between frames.
    if (launching()) {
        requestStop();
        takeProcess();
    }
    if (!child) return;
    if (!cancelled) signalStop();
    int status = 0;
    while (!SDL_WaitProcess(child, false, &status) && SDL_GetTicks() < stopDeadline) {
        read();
        SDL_Delay(10);
    }
    if (!SDL_WaitProcess(child, false, &status)) {
        throw TransferError(TransferError::Stopping, "Process is still shutting down");
    }
    read(true);
    release();
}

void Server::release() {
    if (child) SDL_DestroyProcess(child);
    child  = nullptr;
    cancelled = false;
    contribution.clear();
    rates.clear();
    sample = {};
    launch = {};
    effective = {};
    network.clear();
}

Server::~Server() {
    try {
        stop();
    } catch (const std::exception& e) { SDL_Log("%s", e.what()); }
}
} // namespace desktop
