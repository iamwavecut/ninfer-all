#include "window.h"
#include "serve/serve_options.h"
#include "process.h"
#include "update.h"
#include <cpp-httplib/httplib.h>
#include <algorithm>
#include <iostream>
#include <fstream>
#include <cstdlib>
#include <ctime>
#include <cmath>
#include <set>
#include <tuple>
#ifdef _WIN32
#    include <windows.h>
#endif
using namespace desktop;

namespace {
void rejects(auto f) {
    try {
        f();
    } catch (const std::exception&) { return; }
    throw std::runtime_error("Expected failure");
}

void expectFailure(uint32_t code, auto run) {
    try {
        run();
    } catch (const TransferError& e) {
        require(e.code == code, "Expected transfer error " + std::to_string(code) + ", got " +
                                    std::to_string(e.code) + " " + e.what());
        return;
    }
    throw std::runtime_error("Expected transfer error " + std::to_string(code));
}

// A single v2 run. Increase the number of keys for a report that crosses
// both the process pipe capacity and the launcher's log limit.
string reportFixture(int count = 1) {
    auto body = Json::parse(R"({
        "confirmations":{"attn_pv_f16/decode":[3,1,2,-4,201]},
        "cuda_driver":13050,"cuda_runtime":13040,"dependencies":{"attn_pv_f16/decode":13},
        "full":true,"hardware_class":"nvidia-geforce-rtx-3090-sm86","margin":0.03,
        "memory_bus_bits":384,"memory_mib":24576,"multiprocessors":82,
        "ninfer_build":"unknown","ninfer_version":"2026-12-29.1","power_limit_w":350.0,
        "quality":[9,3,0],"rates":{"bf16":0.0,"d2d":456.0,"fp8":0.0,"half":420.0,
        "int8":0.0,"mixed":0.0,"simt":70.0,"spread":0.0},"repeat":11,
        "revisions":{"attn_pv_f16/decode":"1/2/abc"},"route_catalog":"0123456789abcdef",
        "routes":{"attn_pv_f16/decode":[[1,""],[4,"on"]]},
        "schema":"ninfer.calibration-report","version":2
    })");
    for (int i = 1; i < count; ++i) {
        auto key = "test/" + std::to_string(i);
        for (auto field : {"dependencies", "routes", "revisions"})
            body[field][key] = body[field]["attn_pv_f16/decode"];
    }
    return body.dump();
}

// Keep both boundary cases canonical and valid apart from the transport limit.
string sizedReport(size_t bytes) {
    auto body = reportFixture();
    body.insert(body.find("unknown"), bytes - body.size(), 'a');
    return body;
}

void exerciseReport(const fs::path& dir, Server& calibration) {
    const auto body = reportFixture(1400);
    auto& report    = calibration.report;
    require(!report.available(), "A local run prepared a contribution");
    auto run = [&](string device) {
        calibration.calibrate(dir, device, true);
        auto until = SDL_GetTicks() + 10000;
        while (calibration.active() && SDL_GetTicks() < until) {
            calibration.poll();
            SDL_Delay(5);
        }
        require(!calibration.active(), "Blocked calibration pipe for device " + device);
    };
    for (string device : {"3", "4", "5"}) {
        run(device);
        require(!report.available() && calibration.exitStatus != 0, "Invalid process output");
        rejects([&] { report.send(); });
    }
    // A native dialog can suspend the UI loop while the process writes stdout.
    // Once the first bytes arrive, the writer must be able to finish independently.
    auto begin = [&](const string& output) {
        calibration.calibrate(dir, "6", true, output);
        const auto until = SDL_GetTicks() + 10000;
        while (calibration.active() && calibration.log.find("writing report") == string::npos &&
               SDL_GetTicks() < until) {
            calibration.poll();
            SDL_Delay(5);
        }
        require(calibration.log.find("writing report") != string::npos, "Missing report marker");
        // The first stdout read can precede the marker on stderr.
        calibration.poll();
        return until;
    };
    const auto done  = dir / "report-written";
    const auto until = begin(utf8(done));
    while (!fs::exists(done) && SDL_GetTicks() < until) SDL_Delay(5);
    require(fs::exists(done), "Calibration output depends on UI polling");
    while (calibration.active() && SDL_GetTicks() < until) {
        calibration.poll();
        SDL_Delay(5);
    }
    require(!calibration.active() && calibration.exitStatus == 0 &&
                report.json() == sizedReport(2 * 1024 * 1024),
            "Clipped report at the size limit");
    report.discard();
    begin({});
    require(calibration.active(), "Calibration exited before cancellation");
    calibration.stop();
    require(!calibration.active() && !report.available(), "Cancelled report available");
    for (auto key : {"uuid", "host", "path"}) {
        auto invalid = Json::parse(body);
        invalid[key] = "private";
        report.prepare(invalid.dump());
        require(!report.available(), "Unknown field reached review");
    }
    run("2");
    require(calibration.exitStatus == 0 && report.json() == body && body.size() > 65536 &&
                calibration.log.find("private-path") != string::npos &&
                calibration.log.find("attn_pv_f16") == string::npos,
            "Report clipped or mixed with logs");
    rejects([&] { run("2"); });
    report.discard();
    require(!report.available() && !report.accepted, "Discard kept report");
    const auto dest = CalibrationReport::destination();
    require(dest == "https://ninfer-all.selit.ski/v1/ninfer/profiles", "Recipient");
    httplib::Server receiver;
    int port = receiver.bind_to_any_port("127.0.0.1");
    require(port > 0, "No loopback receiver");
    string local                = "http://127.0.0.1:" + std::to_string(port);
    const auto digest           = digestText(body);
    std::atomic<int> challenges = 0, uploads = 0;
    receiver.Post("/v1/ninfer/profiles/challenge", [&](const auto& req, auto& reply) {
        if (!req.body.empty() || req.get_header_value("Idempotency-Key") != digest ||
            req.has_header("X-NInfer-Ticket")) {
            reply.status = 400;
            return;
        }
        switch (++challenges) {
        case 1:
            reply.set_redirect(local + "/v1/ninfer/profiles", 307);
            return;
        case 2:
            reply.set_content(string(4100, 'X'), "application/json");
            return;
        case 3:
            reply.set_content(R"({"ticket":"bad"})", "application/json");
            return;
        }
        reply.set_content(Json{{"ticket", string(64, char('0' + challenges.load()))}}.dump(),
                          "application/json");
    });
    receiver.Post("/v1/ninfer/profiles", [&](const auto& req, auto& reply) {
        if (req.body != body || req.get_header_value("Idempotency-Key") != digest ||
            req.get_header_value("Content-Type") != "application/json" ||
            req.get_header_value("X-NInfer-Ticket") != string(64, char('0' + challenges.load()))) {
            reply.status = 400;
            return;
        }
        int attempt  = ++uploads;
        reply.status = attempt == 1 ? 503 : attempt == 3 ? 201 : 200;
        reply.set_content(Json{{"accepted", attempt >= 3}}.dump(), "application/json");
    });
    std::thread listener([&] { receiver.listen_after_bind(); });
    try {
        report = CalibrationReport([&](auto& url, auto& hash, auto& proof, auto& data) {
            require(url == dest || url == dest + "/challenge", "Wrong report URL");
            return CalibrationReport::post(local + url.substr(url.find("/v1/")), hash, proof, data);
        });
        report.prepare(body);
        for (int attempt = 1; attempt <= 7; ++attempt) {
            report.send();
            rejects([&] { report.send(); });
            rejects([&] { report.discard(); });
            auto until = SDL_GetTicks() + 5000;
            while (!report.poll() && SDL_GetTicks() < until) SDL_Delay(2);
            require(!report.busy() && challenges == attempt && uploads == std::max(0, attempt - 3),
                    "Unexpected request count");
            if (attempt <= 5) {
                require(report.json() == body && !report.accepted && report.failure &&
                            report.failure->code ==
                                (attempt == 1   ? uint32_t(TransferError::Redirect)
                                 : attempt == 4 ? 503U
                                                : uint32_t(TransferError::Response)),
                        "Lost retry or incorrect failure at step " + std::to_string(attempt));
            } else {
                require(!report.failure && !report.available() && report.accepted,
                        "Missing receipt");
                rejects([&] { report.send(); });
                if (attempt == 6) report.prepare(body);
            }
        }
    } catch (...) {
        receiver.stop();
        listener.join();
        throw;
    }
    receiver.stop();
    listener.join();
}

int fixture(const Strings& args) {
    if (args.at(0) == "--device") {
        require(args.at(2) == "--no-report", "Unexpected calibration consent");
        if (args.size() > 3 && args[3] == "--print-report") {
            std::cerr << "stored at private-path\n";
            if (args[1] == "3")
                std::cout << "{";
            else if (args[1] == "4" || args[1] == "6") {
                const auto data = sizedReport(2 * 1024 * 1024 + (args[1] == "4"));
                std::cout.put(data.front()).flush();
                std::cerr << "writing report\n";
                if (args[1] == "6" && args.size() == 4) SDL_Delay(1500);
                std::cout.write(data.data() + 1, data.size() - 1).flush();
                if (args.size() == 6 && args[4] == "--out") atomic_write(path(args[5]), "done");
            } else
                std::cout << reportFixture(1400);
            return args[1] == "5" ? 1 : 0;
        }
        if (args.size() > 3)
            require(args == Strings{"--device", "12", "--no-report", "--out",
                                    "cache directory/profile.json", "--cuda-backend", "12"},
                    "Calibration options");
        std::cout << "profile " << args.at(1) << " " << args.at(2) << std::endl;
        return 0;
    }
    if (args.at(0) == "--version") {
        std::cout << "ninfer-serve fixture (test)\n";
        return 0;
    }
    auto models = std::find(args.begin(), args.end(), "--models-dir");
    bool router = models != args.end();
    require(router || (args.at(0).ends_with(".ninfer") && path(args.at(0)).is_absolute()),
            "Model argument split");
    auto port = std::find(args.begin(), args.end(), "--port");
    require(port != args.end() &&
                std::find(args.begin(), args.end(), "--no-thinking") != args.end(),
            "Missing arguments");
    if (path(args[0]).filename().string().starts_with("estimate-")) {
        const auto count = std::count(args.begin(), args.end(), "--memory-plan");
        require(count == 1, "The child must always receive one explicit --memory-plan");
        if (auto config = std::find(args.begin(), args.end(), "--config"); config != args.end())
            require(readFile(path(*std::next(config))) == "memory-plan = true\n",
                    "Lost configuration source");
        if (path(args[0]).filename() == "estimate-fail.ninfer") {
            std::cerr << "\x1b[31mallocation failed\x1b[0m test-only\n";
            return 1;
        }
        if (path(args[0]).filename() == "estimate-quiet.ninfer") {
            require(std::find(args.begin(), args.end(), "off") != args.end(), "Log level lost");
            return 0;
        }
        if (path(args[0]).filename() == "estimate-inline.ninfer") {
            auto has = [&](const string& flag, const string& value) {
                auto i = std::find(args.begin(), args.end(), flag);
                return i != args.end() && ++i != args.end() && *i == value;
            };
            require(has("--log-level", "info") && has("--max-context", "4096") &&
                        has("--devices", "0,2") && has("--loop-adapter", "overlay.ninfer"),
                    "Estimate lost a launch option or suppressed the report");
        }
        std::cout
            << "2026-12-30 06:31:56.548  INFO  memory plan | Model | 1.24 s | the weights "
               "were left zero, not read\n"
            << "2026-12-30 06:31:56.549  INFO  buffers | VRAM 26.6 GiB | KV payload 1.25 GiB\n"
            << "2026-12-30 06:31:56.549  INFO  host | 12.5 GiB of pinned weights\n"
            << std::flush;
        if (path(args[0]).filename() == "estimate-long.ninfer") SDL_Delay(20000);
        std::cout << "2026-12-30 06:31:56.549  INFO  capacity | KV 8,192 tokens, bf16, explicit | "
                     "pages 128/33,554,431 | runtime 2.99 GiB | free 7.09 GiB\n"
                  << "2026-12-30 06:31:56.550  INFO  device 0 | weights 11.6 GiB | state 769 MiB | "
                     "workspace 913 MiB | expert cache 2.00 GiB\n"
                  << "2026-12-30 06:31:56.551  INFO  device 2 | weights 9.84 GiB | state 780 MiB | "
                     "workspace 815 MiB\n";
        return 0;
    }
    if (path(args[0]).filename() == "cwd.ninfer") {
        require(fs::is_regular_file("marker.txt"), "Wrong working directory");
        std::cout << "working directory verified" << std::endl;
        return 0;
    }
    if (path(args[0]).filename() == "session.ninfer") {
        std::cout << "Starting test-" << std::flush;
        SDL_Delay(50);
        std::cout << "only\ntest-only-admin" << std::flush;
        return 2;
    }
    if (path(args[0]).filename() == "qwen3_8_27b.ninfer") {
        auto value = [&](string name) {
            auto it = std::find(args.begin(), args.end(), name);
            require(it != args.end() && it + 1 != args.end(), "Missing " + name);
            return *++it;
        };
        auto root = path(args[0]).parent_path().parent_path();
        Catalog schema;
        require(value("--loop-adapter") ==
                        utf8(root / schema.file(schema.item("looped-qwen38-27b"))) &&
                    value("--draft-model") ==
                        utf8(root / schema.file(schema.item("qwen38-27b-dspine"))) &&
                    value("--spec") == "dspine" && value("--draft-tokens") == "7",
                "Wrong component arguments");
    }
    auto extra       = std::find(args.begin(), args.end(), "--stats-port");
    const auto root  = router ? path(*std::next(models)) : path(args[0]).parent_path();
    const auto model = path(args[0]).filename();
    httplib::Server server, stats;
    auto& telemetry = extra == args.end() ? server : stats;
#ifdef __linux__
    // Match configure_http_server_socket for a restart after a response
    // closed by the server. httplib enables only SO_REUSEPORT by default.
    server.set_socket_options([](socket_t socket) {
        httplib::default_socket_options(socket);
        httplib::set_socket_opt(socket, SOL_SOCKET, SO_REUSEADDR, 1);
    });
#endif
    telemetry.Get("/health", [root](auto&, httplib::Response& out) {
        if (fs::exists(root / "loading")) {
            out.status = 503;
            out.set_content(R"({"error":{"type":"service_unavailable","code":"model_loading"}})",
                            "application/json");
            return;
        }
        if (fs::exists(root / "unavailable")) {
            out.status = 503;
            out.set_content(R"({"status":"unavailable","version":"fixture"})", "application/json");
            return;
        }
        out.set_content(R"({"status":"ok","version":"fixture"})", "application/json");
    });
    server.Get("/v1", [router](const httplib::Request& req, httplib::Response& out) {
        if (req.get_header_value("Authorization") != "Bearer test-only") {
            out.status = 401;
            return;
        }
        Json index = {
            {"object", "api_base"},
            {"service", "ninfer-serve"},
            {"model", router ? "router" : "fixture"},
            {"endpoints", Json::array({{{"method", "POST"}, {"path", "/v1/responses"}}})}};
        out.set_content(index.dump(), "application/json");
    });
    server.Get("/file", [](const httplib::Request&, httplib::Response& out) {
        out.set_content("abc", "application/octet-stream");
    });
    server.Get("/tail", [](const httplib::Request&, httplib::Response& out) {
        out.set_content("def", "application/octet-stream");
    });
    server.Get("/whole", [](const httplib::Request& req, httplib::Response& out) {
        if (req.has_header("Range"))
            out.status = 416;
        else
            out.set_content("abc", "application/octet-stream");
    });
    server.Get("/interrupted", [](const httplib::Request& req, httplib::Response& out) {
        out.status = req.has_header("Range") ? 416 : 503;
    });
    server.Get("/busy", [](auto&, httplib::Response& out) { out.status = 429; });
    server.Get("/slow", [](auto&, httplib::Response& out) {
        SDL_Delay(1300);
        out.set_content("late", "text/plain");
    });
    telemetry.Get("/metrics", [root](const httplib::Request&, httplib::Response& out) {
        if (fs::exists(root / "no-gpu")) {
            out.set_content("# no NVML readings\n", "text/plain");
            return;
        }
        out.set_content("ninfer:gpu_memory_used_bytes{device=\"0\"} "
                        "1073741824\nninfer:gpu_memory_total_bytes{device=\"0\"} "
                        "8589934592\nninfer:gpu_utilization_percent{device=\"0\"} 37\n",
                        "text/plain");
    });
    std::atomic<uint64_t> samples = 0, tokens = 0;
    telemetry.Get("/v1/load", [&](const httplib::Request& req, httplib::Response& out) {
        if (req.get_header_value("Authorization") != "Bearer test-only") {
            out.status = 401;
            return;
        }
        if (fs::exists(root / "deny-load")) {
            out.status = 401;
            return;
        }
        auto count = ++samples;
        if (router && count <= 2) {
            out.status = count == 1 ? 404 : 503;
            out.set_content(count == 1 ? R"({"error":{"code":"model_not_found"}})"
                                       : R"({"error":{"code":"model_not_loaded"}})",
                            "application/json");
            return;
        }
        constexpr unsigned pattern[] = {39, 42, 38, 47, 51, 43, 35, 34, 32, 14, 0,  0,  0,  22, 26,
                                        38, 41, 46, 43, 53, 49, 41, 45, 46, 44, 32, 36, 37, 43, 42};
        tokens += count <= 2 ? 169 : 4 * pattern[(count - 3) % std::size(pattern)];
        Json report = {{"object", "ninfer.load"},
                       {"model", "fixture"},
                       {"capacity", {{"max_concurrency", 8}, {"max_pending_requests", 16}}},
                       {"requests", {{"running", 3}, {"waiting", 2}}},
                       {"uptime_seconds", 4.0 * count},
                       {"counters", {{"committed_decode_tokens", tokens.load()}}}};
        out.set_content(report.dump(), "application/json");
    });
    std::cout << "Serving test-only" << std::endl;
    auto host = std::find(args.begin(), args.end(), "--host");
    auto address =
        host == args.end() || *std::next(host) == "localhost" ? "127.0.0.1" : *std::next(host);
    std::thread separate;
    if (extra != args.end() && model != "missing-stats.ninfer") {
        int value = std::stoi(*std::next(extra));
        if (model == "missing-api.ninfer") return stats.listen(address, value) ? 0 : 1;
        if (!stats.bind_to_port(address, value)) return 1;
        separate = std::thread([&] { stats.listen_after_bind(); });
    }
    bool ok = server.listen(address, std::stoi(*++port));
    if (separate.joinable()) {
        stats.stop();
        separate.join();
    }
    return ok ? 0 : 1;
}

#ifdef __linux__
// Drive the real child window without depending on a particular window manager.
bool dialogKeys(void* data, SDL_Event* e) {
    if (e->type != SDL_EVENT_WINDOW_SHOWN) return true;
    auto& script = *static_cast<std::vector<SDL_Keycode>*>(data);
    for (auto k : script) {
        SDL_Event input{};
        input.type         = SDL_EVENT_KEY_DOWN;
        input.key.windowID = e->window.windowID;
        input.key.key      = k;
        SDL_PeepEvents(&input, 1, SDL_ADDEVENT, 0, 0);
    }
    script.clear();
    return true;
}

void exercisePrompts(App& app) {
    auto keys = dialogKeys;
    for (auto code : {StartupError::Folder, StartupError::Locked, StartupError::Settings}) {
        std::vector<SDL_Keycode> close{SDLK_RETURN};
        require(SDL_AddEventWatch(keys, &close), SDL_GetError());
        showStartupError(app.window, code, app.state.root, "ru", "dark");
        SDL_RemoveEventWatch(keys, &close);
        require(close.empty(), "Startup error did not open a dialog");
    }
    SDL_Event file{};
    file.type      = app.fileEvent;
    file.user.code = 42;
    require(SDL_PushEvent(&file), "Cannot queue picker event");
    auto prompt = [&](std::vector<SDL_Keycode> script) {
        string body;
        for (int i = 0; i < 32; ++i) body += "Модели/Каталог/" + string(128, 'X') + ".ninfer\n";
        require(SDL_AddEventWatch(keys, &script), SDL_GetError());
        int id = app.prompt("NInfer-all", body,
                            {app.t("Отмена"), app.t("Остановить сервер и выйти"),
                             app.t("Свернуть в трей")}, true);
        SDL_RemoveEventWatch(keys, &script);
        return id;
    };
    require(prompt({SDLK_RETURN}) == 0, "Enter must not stop the server");
    require(SDL_PeepEvents(&file, 1, SDL_GETEVENT, app.fileEvent, app.fileEvent) == 1 &&
                file.user.code == 42,
            "Prompt consumed picker result");
    require(prompt({SDLK_PAGEDOWN, SDLK_END, SDLK_TAB, SDLK_ESCAPE}) == 0, "Prompt escape");
    require(prompt({SDLK_RIGHT, SDLK_RETURN}) == 1, "Explicit stop choice");
    require(prompt({SDLK_LEFT, SDLK_RETURN}) == 2, "Tray choice");

    auto instance = app.server.instance();
    auto close = [&](std::vector<SDL_Keycode> script) {
        require(SDL_AddEventWatch(keys, &script), SDL_GetError());
        app.close(false);
        SDL_RemoveEventWatch(keys, &script);
        require(script.empty() && !app.quit && app.server.instance() == instance,
                "Window close skipped confirmation or stopped the running server");
    };
    close({SDLK_ESCAPE});
    require(!(SDL_GetWindowFlags(app.window) & SDL_WINDOW_HIDDEN), "Cancel hid the window");
    if (app.tray) {
        close({SDLK_TAB, SDLK_TAB, SDLK_RETURN});
        SDL_SyncWindow(app.window);
        require(SDL_GetWindowFlags(app.window) & SDL_WINDOW_HIDDEN, "Tray action did not hide");
        app.show();
        SDL_SyncWindow(app.window);
    } else {
        // With only two choices, two tabs return to Cancel.
        close({SDLK_TAB, SDLK_TAB, SDLK_RETURN});
    }
    require(!(SDL_GetWindowFlags(app.window) & SDL_WINDOW_HIDDEN), "Window not accessible");
}

void exerciseLaunchWindow(SDL_Window* window, const fs::path& dir, const Profile& profile,
                          const string& shots) {
    const auto root = dir / "start window";
    App app(window, root, "ru");
    app.state.daily  = false;
    app.state.server = dir;
    app.useVersion("ninfer-serve fixture (test)");
    app.state.draft = profile;
    app.state.store("Original");
    app.state.save();
    auto until = [&](auto done) {
        const auto limit = SDL_GetTicks() + 12000;
        while (!done() && SDL_GetTicks() < limit) {
            app.tick();
            SDL_Delay(5);
        }
        require(done(), "Launch window did not settle");
    };
    auto approve = [&](auto action) {
        std::vector<SDL_Keycode> keys{SDLK_RIGHT, SDLK_RETURN};
        require(SDL_AddEventWatch(dialogKeys, &keys), SDL_GetError());
        action();
        SDL_RemoveEventWatch(dialogKeys, &keys);
        require(keys.empty(), "Missing launch confirmation");
    };
    app.requestStart();
    require(app.server.launching() && !app.server.pid(), "Published a process before adoption");
    rejects([&] { app.requestStart(); });
    app.state.draft.values["max-concurrency"] = "6";
    app.diagnosticsTab(App::Tab::Monitor);
    {
        Display display(window, false);
        app.render(1280, 864, &display);
        require(std::none_of(
                    app.scene.strings.begin(), app.scene.strings.end(),
                    [](const auto& text) { return text == "PID 0" || text == "Нужен перезапуск"; }),
                "The pending child advertised a PID or a restart");
        require(display.present(app.scene, 1, shots + "/starting.png"), "Launch monitor");
    }
    auto ready = [&] { return !app.server.cancelling() && app.server.sample.running == 3; };
    until(ready);
    require(app.server.launch == profile && app.state.draft.values.at("max-concurrency") == "6",
            "Editing the draft changed a pending command");
    const auto approved = app.state.draft;
    approve([&] { app.requestStart(); });
    require(app.server.cancelling(), "Manual restart did not wait for the previous process");
    app.state.draft.values["max-concurrency"] = "5";
    until(ready);
    require(app.server.launch == approved && app.state.draft.values.at("max-concurrency") == "5",
            "Restart used a later edit instead of the approved command");

    // A single argument longer than Linux MAX_ARG_STRLEN passes option
    // validation but fails in the OS. The previous command must run again.
    app.state.draft.values["api-key"] = string(3 * 1024 * 1024, 'x');
    approve([&] { app.requestStart(); });
    expectFailure(TransferError::StartServer, [&] { until(ready); });
    until(ready);
    require(app.server.launch == approved && app.server.name == "Original" &&
                app.state.draft.values.at("api-key").size() == 3 * 1024 * 1024,
            "Failed manual restart lost the old process settings or the edited draft");
    app.state.draft = profile;
    app.server.stop();
    auto files  = std::make_shared<Replacement>(app.state);
    auto stage  = root / ".ninfer-stage-launch";
    auto target = root / "version";
    atomic_write(target, "previous");
    atomic_write(stage / "version", "next");
    files->prepare(stage, {{stage / "version", target}});
    files->apply();
    app.state.server = dir / "package";
    app.server.start(app.state.server, app.catalog, profile, "Original");
    app.monitor(files, profile, "Original");
    expectFailure(TransferError::StartServer, [&] { until(ready); });
    until(ready);
    require(!app.pending && !fs::exists(stage) && readFile(target) == "previous" &&
                State(root).server == dir && app.server.launch == profile,
            "Late launch failure did not restore files, settings and server");
    app.server.stop();
    files = std::make_shared<Replacement>(app.state);
    atomic_write(stage / "version", "next");
    files->prepare(stage, {{stage / "version", target}});
    files->apply();
    app.server.start(app.state.server, app.catalog, profile, "Original");
    app.monitor(files, profile, "Original");
    app.state.draft.values["max-concurrency"] = "4";
    approve([&] { app.close(true); });
    require(!app.quit && app.server.cancelling(), "Exit abandoned a pending child");
    until([&] { return app.quit; });
    require(!app.server.active() && !app.pending && readFile(target) == "previous" &&
                State(root).draft.values.at("max-concurrency") == "4",
            "Exit during creation left a process or pending update behind or discarded edits");
}
#endif

// Interactive exercise. Decline the first update, then approve the remaining prompts.
// The archive contains fixture/{ninfer-serve,help/,backends/,SHA256SUMS.txt}.
void exerciseUpdates(App& app, const fs::path& archive, const std::function<void(string)>& shot) {
    auto root  = app.state.root;
    auto item  = app.catalog.item("qwen4-35b-a3b-ud-iq4_xs");
    auto model = root / "models" / app.catalog.file(item);
    atomic_write(model, "original");
    auto wait = [&] {
        auto until = SDL_GetTicks() + 15000;
        while (SDL_GetTicks() < until) {
            app.tick();
            if (!app.task.valid() && !app.pending && app.server.sample.running == 3) return;
            SDL_Delay(10);
        }
        throw std::runtime_error("Server recovery timed out: " + app.server.log);
    };
    auto original  = app.server.launch;
    original.model = utf8(model);
    original.directory        = root;
    original.values["config"] = "live.ini";
    atomic_write(root / "live.ini", "max-context = 2048\n");
    app.server.stop();
    auto package = root / "fixture";
    extract_archive(archive, root, [](const string&) {});
    verify_package(package);
    // The restarted process can also be the old one after an unpack failure.
    // Mark only the installed tree so a rollback cannot pass for activation.
    auto marker = package / "previous-version";
    require(fs::create_directory(marker), "Cannot mark previous version");
    app.state.server = package;
    app.useVersion(check_server(package));
    app.state.save();
    app.server.start(package, app.catalog, original, "Local 1");
    wait();
    app.state.draft.values["max-concurrency"] = "6";
    auto edited                               = app.state.draft;
    auto id                                   = app.server.instance();
    auto stage                                = root / ".ninfer-stage-update";
    auto incoming                             = stage / archive.filename();
    fs::create_directory(stage);
    fs::copy_file(archive, incoming);
    std::cout << "Decline the server update" << std::endl;
    app.prepareRuntime(incoming, package, "fixture");
    require(app.prepared && app.server.instance() == id && fs::exists(incoming) &&
                !fs::exists(stage / "fixture") && !app.task.valid(),
            "Update was not deferred");
    shot("deferred");
    app.server.stop();
    app.server.start(package, app.catalog, original, "Local 2");
    wait();
    rejects([&] { app.checkInstance(id); });
    auto restarted = app.server.instance();
    atomic_write(root / "live.ini", "max-context = 8192\n");
    rejects([&] { app.checkRestart(); });
    require(app.server.instance() == restarted &&
                app.server.effective.values.at("max-context") == "2048",
            "A changed config altered the running process");
    atomic_write(root / "live.ini", "max-context = 2048\n");
    std::cout << "Apply the server update" << std::endl;
    app.applyPrepared();
    require(!app.prepared && !app.server.active() && app.installing, "Server not stopped");
    rejects([&] { app.start(); });
    wait();
    auto check = [&] {
        require(app.server.launch == original && app.server.name == "Local 2" &&
                    app.state.draft == edited && !fs::exists(stage),
                "Lost launch or draft");
    };
    check();
    require(app.server.instance() != restarted && !fs::exists(marker) &&
                fs::is_directory(package / "help") && fs::is_directory(package / "backends"),
            "The new runtime did not replace the previous package");
    std::cout << "Apply a corrupt archive, then dismiss the error" << std::endl;
    atomic_write(incoming, "bad archive");
    app.prepareRuntime(incoming, package, "invalid");
    require(!app.server.active() && app.installing, "Server not stopped on second attempt");
    wait();
    check();
    auto moved = root / "moved";
    auto live  = app.server.instance();
    app.install(moved, true);
    require(app.server.instance() == live && app.task.valid(), "Stopped before copying");
    app.job.cancel = true;
    wait();
    require(app.server.instance() == live && !app.prepared && !fs::exists(moved) &&
                !fs::exists(app.job.staging),
            "Cancelled move interrupted the server or leaked files");
    std::cout << "Defer the server move" << std::endl;
    app.install(moved, true);
    wait();
    require(app.server.instance() == live && app.prepared && !fs::exists(moved) &&
                app.state.server == package,
            "Declining the move interrupted the server");
    shot("move-ready");
    std::cout << "Approve the transfer to a different directory" << std::endl;
    app.applyPrepared();
    wait();
    check();
    require(app.server.instance() != live && !fs::exists(package) && app.state.server == moved &&
                State(root).server == moved,
            "Server move incomplete");
    std::cout << "Approve the active checkpoint update" << std::endl;
    stage = model.parent_path() / ".ninfer-stage-checkpoint";
    atomic_write(stage / model.filename(), "abc");
    item[5]      = 3;
    item[6]      = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    bool applied = false;
    auto before  = app.server.instance();
    app.prepareModels(stage, Json::array({item}), [&] { applied = true; });
    require(!applied && app.pending, "Premature model acceptance");
    wait();
    check();
    require(applied && app.server.instance() != before && fs::file_size(model) == 3,
            "Active checkpoint update failed");
    std::cout << "Approve the inactive checkpoint update" << std::endl;
    before = app.server.instance();
    item   = app.catalog.item("qwen38-27b");
    atomic_write(root / "models" / app.catalog.file(item), "original");
    atomic_write(stage / path(item[4]), "abc");
    applied = false;
    app.prepareModels(stage, Json::array({item}), [&] { applied = true; });
    require(applied && !app.pending && app.server.instance() == before,
            "Unexpected inactive checkpoint restart");

    // Complete partial files avoid loading any actual weights in this interactive test.
    auto& cat    = app.catalog;
    auto fixture = [&](string key, string hash, string data) {
        auto& row = cat.models.at(cat.graph.at(key).index);
        row[5]    = data.size();
        row[6]    = hash;
        atomic_write(root / "models" / (".ninfer-" + hash + ".part"), data);
        return row;
    };
    auto base  = fixture("qwen38-27b-iq3_s",
                         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "abc");
    auto draft = fixture("qwen38-27b-dspine",
                         "cb8379ac2098aa165029e3938a51da0bcecfc008fd6795f401178647f96c5b34", "def");
    auto bundle = cat.bundle(base, {"qwen38-27b-dspine"});
    std::cout << "Approve model and drafter download" << std::endl;
    app.acquire(bundle, false);
    wait();
    check();
    require(app.stored(base) && app.stored(draft) && !app.missingBytes(bundle) &&
                app.server.instance() == before,
            "Download changed running model or missed files");
    auto withSameDrafter = cat.bundle(item, {"qwen38-27b-dspine"});
    require(app.missingBytes(withSameDrafter) == item[5].get<uint64_t>(),
            "Shared component counted twice");
    app.acquire(bundle, true);
    wait();
    require(app.state.draft.model == utf8(root / "models" / cat.file(base)) &&
                get(app.state.draft.values, "draft-model") ==
                    utf8(root / "models" / cat.file(draft)) &&
                app.server.instance() == before && app.server.launch == original,
            "Selection or running snapshot lost");
    app.server.stop();
    auto external      = app.state.draft;
    external.directory = root / "models";
    external.values.erase("draft-model");
    external.values["config"] = "shared.ini";
    atomic_write(external.directory / "shared.ini",
                 "draft-model = " + utf8(cat.file(draft)) + "\n");
    app.server.start(app.state.server, cat, external, "Shared");
    wait();
    auto launched   = app.server.launch;
    auto instance   = app.server.instance();
    app.state.draft = edited;
    draft = fixture("qwen38-27b-dspine",
                    "50ae61e841fac4e8f9e40baf2ad36ec868922ea48368c18f9535e47db56dd7fb", "ghi");
    require(app.different(base) && app.missingBytes(cat.bundle(base, {"qwen38-27b-dspine"})) == 3,
            "Missed shared update");
    std::cout << "Approve changed drafter download and active restart" << std::endl;
    app.acquire(Json::array({draft}), false);
    wait();
    require(app.server.instance() != instance && app.server.launch == launched &&
                app.server.effective.values.at("draft-model") ==
                    utf8(external.directory / cat.file(draft)) &&
                app.state.draft == edited && !app.different(base),
            "Active shared component update");
    file_io(1, root / "models" / cat.file(draft), draft[6]);
}

// Leave the filesystem as it was when the launcher vanished. The parent starts a
// new session after each abrupt exit. No destructor in the child can repair it.
void interruptUpdate(const fs::path& root, const string& point) {
    DataLock guard(root);
    State state(root);
    auto stage                    = root / ".ninfer-stage-interrupted";
    auto dest                     = root / "runtime";
    auto component                = root / "model" / "draft.ninfer";
    state.server                  = root / "previous-runtime";
    state.digests["draft.ninfer"] = "old";
    state.draft.values["api-key"] = "transient";
    state.store("Original");
    atomic_write(dest / "version", "old");
    atomic_write(stage / "new" / "version", "new");
    atomic_write(component, "old");
    atomic_write(stage / "draft", "new");
    atomic_write(stage / "table", "new");
    Replacement update(state);
    update.prepare(stage, {{stage / "new", dest},
                           {stage / "draft", component},
                           {stage / "table", root / "table.ninfer"}});
    if (point == "planned") std::_Exit(42);
    if (point == "gap" || point == "partial") {
        fs::rename(dest, stage / "previous-0");
        if (point == "gap") std::_Exit(42);
        fs::rename(stage / "new", dest);
        fs::rename(component, stage / "previous-1");
        std::_Exit(42);
    }
    update.apply();
    state.server = dest;
    state.theme  = "dark";
    state.store("Edited");
    if (point == "checking") std::_Exit(42);
    if (point == "reversing") {
        fs::rename(root / "table.ninfer", stage / "table");
        fs::rename(component, stage / "draft");
        std::_Exit(42);
    }
    if (point == "undone") {
        update.undo();
        std::_Exit(42);
    }
    update.verified["draft.ninfer"] = "new";
    update.commit();
    if (point == "cleaning") fs::remove_all(stage / "previous-0");
    std::_Exit(42);
}

UpdateError updateFailure(UpdateError::Code expected, const fs::path& file, auto run) {
    try {
        run();
    } catch (const UpdateError& issue) {
        require(issue.code == expected && issue.file == file, "Incorrect update error or path");
        return issue;
    }
    throw std::runtime_error("Expected an update failure");
}

void exerciseRecovery(const fs::path& dir, const fs::path& self) {
    auto read = [](const fs::path& file) {
        std::ifstream input(file, std::ios::binary);
        require(input.good(), "Missing file: " + utf8(file));
        return string(std::istreambuf_iterator<char>(input), {});
    };
    for (string point : {"planned", "gap", "partial", "checking", "reversing", "undone",
                         "committed", "cleaning"}) {
        auto root = dir / path(point);
        auto exe = utf8(self), folder = utf8(root);
        const char* args[] = {exe.c_str(), "--interrupt-update", folder.c_str(), point.c_str(),
                              nullptr};
        std::unique_ptr<SDL_Process, decltype(&SDL_DestroyProcess)> proc(
            SDL_CreateProcess(args, false), SDL_DestroyProcess);
        int status = -1;
        require(proc && SDL_WaitProcess(proc.get(), true, &status) && status == 42,
                "Crash fixture: " + point);
        DataLock guard(root);
        State state(root);
        require(read(root / "settings.json").find("transient") == string::npos,
                "Saved a session secret");
        bool committed = point == "committed" || point == "cleaning";
        auto expected  = committed ? "new" : "old";
        require(Replacement::recover(state) == (!committed && point != "undone"),
                "Recovery phase: " + point);
        State opened(root);
        require(opened.replacement.is_null() && !Replacement::recover(opened) &&
                    !fs::exists(root / ".ninfer-stage-interrupted") &&
                    read(root / "runtime" / "version") == expected &&
                    read(root / "model" / "draft.ninfer") == expected &&
                    fs::exists(root / "table.ninfer") == committed &&
                    opened.server == root / (committed ? "runtime" : "previous-runtime") &&
                    opened.digests.at("draft.ninfer") == expected,
                "Inconsistent files and settings after " + point);
        if (point == "checking")
            require(opened.theme == "dark" && opened.active == "Edited", "Lost unrelated settings");
    }

    auto expectStartupError = [](StartupError::Code expected, auto launch) {
        try {
            launch();
        } catch (const StartupError& e) {
            require(e.code == expected && string(e.what()).find("sensitive") == string::npos,
                    "Incorrect or private startup message");
            return;
        }
        throw std::runtime_error("Expected startup failure");
    };
    auto blocked = dir / "occupied";
    atomic_write(blocked, "original");
    expectStartupError(StartupError::Folder, [&] { DataLock lock(blocked); });
    require(read(blocked) == "original", "Overwrote a file at the data folder path");
    auto inaccessible = dir / "inaccessible";
    fs::create_directories(inaccessible / "desktop.lock");
    expectStartupError(StartupError::Folder, [&] { DataLock lock(inaccessible); });
    auto root = dir / "conflict";
    DataLock guard(root);
    expectStartupError(StartupError::Locked, [&] { DataLock duplicate(root); });
    auto settings = root / "settings.json";
    for (string damaged : {R"({"sensitive":)", R"({"format":1,"profiles":{},"active":"sensitive"})",
                           R"({"format":100})"}) {
        atomic_write(settings, damaged);
        expectStartupError(StartupError::Settings, [&] { State failed(root); });
        require(read(settings) == damaged, "Changed damaged settings");
    }
    fs::remove(settings);
    fs::create_directory(settings);
    expectStartupError(StartupError::Settings, [&] { State failed(root); });
    fs::remove(settings);
#ifndef _WIN32
    fs::create_symlink("missing.json", settings);
    expectStartupError(StartupError::Settings, [&] { State failed(root); });
    require(fs::is_symlink(settings), "Replaced a broken settings link");
    fs::remove(settings);
#endif
    State state(root);
    auto stage = root / ".ninfer-stage-conflict";
    auto dest  = root / "model";
    atomic_write(dest, "old");
    atomic_write(stage / "model", "new");
    Replacement update(state);
    update.prepare(stage, {{stage / "model", dest}});
    update.apply();
    fs::rename(dest, root / "elsewhere");
    atomic_write(dest, "own");
    State reopened(root);
    updateFailure(UpdateError::Changed, dest, [&] { Replacement::recover(reopened); });
    for (string field : {"phase", "files", "server", "stage"}) {
        State damaged              = reopened;
        damaged.replacement[field] = Json::array({"sensitive"});
        auto error = updateFailure(UpdateError::Record, {}, [&] { Replacement::recover(damaged); });
        require(string(error.what()).find("sensitive") == string::npos,
                "Private update diagnostic");
    }
    require(read(dest) == "own" && read(stage / "previous-0") == "old",
            "Overwrote external changes");
    fs::remove(dest);
    fs::rename(root / "elsewhere", dest);
    require(Replacement::recover(reopened) && read(dest) == "old", "Recovery not retryable");

    atomic_write(root / "runtime" / "old", "old");
    atomic_write(stage / "new" / "server", "new");
    Replacement commit(reopened);
    commit.prepare(stage, {{stage / "new", root / "runtime"}});
    commit.apply();
    auto extra = stage / "previous-0" / "private";
    atomic_write(extra, "extra");
    updateFailure(UpdateError::Extra, extra, [&] { commit.commit(); });
    updateFailure(UpdateError::Extra, extra, [&] { commit.undo(); });
    require(read(extra) == "extra" && read(root / "runtime" / "server") == "new",
            "A conflict moved the installed tree");
    fs::remove(extra);
    commit.commit();
    atomic_write(extra, "keep");
    State cleanup(root);
    updateFailure(UpdateError::Extra, extra, [&] { Replacement::recover(cleanup); });
    require(read(extra) == "keep" && read(stage / "previous-0" / "old") == "old" &&
                read(root / "runtime" / "server") == "new",
            "Removed an unrecorded file");
    fs::rename(extra, root / "rescued");
    require(!Replacement::recover(cleanup) && read(root / "rescued") == "keep" &&
                !fs::exists(stage),
            "Failed to resume cleanup");

    auto missing = stage / "download";
    fs::create_directory(stage);
    Replacement retry(cleanup);
    updateFailure(UpdateError::Prepare, missing, [&] { retry.prepare(stage, {{missing, dest}}); });
    atomic_write(missing, "prepared");
    retry.prepare(stage, {{missing, dest}});
    fs::rename(missing, root / "moved");
    updateFailure(UpdateError::Changed, missing, [&] { retry.apply(); });
    require(read(dest) == "old", "Prepared file vanished after moving the original");
    fs::rename(root / "moved", missing);
    retry.undo();
    atomic_write(stage / "notes", "mine");
    updateFailure(UpdateError::Extra, stage / "notes", [&] { Replacement::recover(cleanup); });
    require(read(stage / "notes") == "mine" && !cleanup.replacement.is_null(),
            "Removed foreign file from the staging folder");
    fs::rename(stage / "notes", root / "notes");
    require(!Replacement::recover(cleanup) && !fs::exists(stage), "Failed to retry cleanup");
}

void metadataTests(const fs::path& root, const string& catalog) {
    auto entry = [](const string& body, string version = "") {
        auto digest = digestText(body);
        Json ref    = {{"manifest", string("/v1/") + (version.empty() ? "catalog/" : "releases/") +
                                        digest + ".json"}};
        if (version.empty())
            ref["sha256"] = digest;
        else
            ref["version"] = version;
        return ref;
    };
    auto manifest = [](string tag) {
        string prefix = "https://github.com/iamwavecut/ninfer-all/releases/";
        auto asset    = Json{{"name", "sample.7z"},
                             {"size", 3},
                             {"digest", "sha256:" + digestText("abc")},
                             {"browser_download_url", prefix + "download/" + tag + "/sample.7z"}};
        return Json{{"schema", 1},
                    {"tag_name", tag},
                    {"html_url", prefix + "tag/" + tag},
                    {"assets", Json::array({asset})}}
            .dump();
    };
    string tag = "2026-12-29.10", server = manifest(tag), desktop = manifest("desktop-" + tag);
    Json updates = {{"schema", 1},
                    {"server", entry(server, tag)},
                    {"desktop", nullptr},
                    {"catalog", entry(catalog)}};
    int calls    = 0;
    string sent, body = catalog;
    auto get = [&](const string& url, const string& etag) -> Response {
        ++calls;
        string host = "https://ninfer-all.selit.ski";
        if (url == host + "/v1/updates.json") {
            sent = etag;
            if (etag == "v1") return {etag, {}, true};
            return {"v1", updates.dump()};
        }
        require(etag.empty(), "Unexpected manifest validator");
        if (url == host + updates["catalog"]["manifest"].get<string>()) return {{}, body};
        if (url == host + updates["server"]["manifest"].get<string>()) return {{}, server};
        if (url == host + updates["desktop"]["manifest"].get<string>()) return {{}, desktop};
        throw std::runtime_error("Unexpected host");
    };
    auto cold = readMetadata(root, get);
    require(calls == 3 && sent.empty() && cold.catalog && cold.server && cold.desktop &&
                cold.desktop->is_null() && cold.errors.empty(),
            "Cold metadata load");
    auto restored = readMetadata(root);
    require(restored.desktop && restored.desktop->is_null() && restored.catalog && restored.server,
            "Missing null Desktop marker offline");
    require(cold.catalogChecked > 0 && cold.serverChecked > 0 && cold.desktopChecked > 0 &&
                restored.catalogChecked == cold.catalogChecked &&
                restored.serverChecked == cold.serverChecked &&
                restored.desktopChecked == cold.desktopChecked,
            "Check times lost on restart");
    const auto setTime = [&](string channel, Json time) {
        auto file = root / "checks.json";
        auto data = Json::parse(readFile(file));
        if (time.is_null())
            data.erase(channel);
        else
            data[channel]["checked"] = time;
        atomic_write(file, data.dump());
    };
    setTime("catalog", nullptr);
    setTime("server", "bad");
    setTime("desktop", uint64_t(-1));
    auto legacy = readMetadata(root);
    require(legacy.catalog && legacy.server && legacy.desktop && !legacy.catalogChecked &&
                !legacy.serverChecked && !legacy.desktopChecked && legacy.errors.empty(),
            "Invalid times hid verified contents or claimed freshness");
    auto cachedCatalog = root / "catalog-manifest.json";
    const auto earlier = fs::file_time_type::clock::now() - std::chrono::hours(48);
    fs::last_write_time(cachedCatalog, earlier);
    auto previousWrite = fs::last_write_time(cachedCatalog);
    auto warm = readMetadata(root, get);
    require(calls == 4 && warm.unchanged && sent == "v1" && warm.catalog && warm.server,
            "Conditional refresh");
    require(fs::last_write_time(cachedCatalog) == previousWrite, "304 rewrote cached catalog");
    auto renewed = readMetadata(root);
    require(renewed.catalogChecked > 0 && renewed.serverChecked > 0 && renewed.desktopChecked > 0,
            "304 did not renew all three check times");
    fs::create_directory(root / "checks.json.tmp");
    auto unwritable = readMetadata(root, get);
    require(unwritable.catalog && unwritable.server && unwritable.desktop &&
                unwritable.errors.size() == 1 &&
                unwritable.errors.front().error.code == TransferError::Cache &&
                readMetadata(root).catalogChecked == renewed.catalogChecked,
            "Unwritable check history discarded verified manifests");
    fs::remove(root / "checks.json.tmp");
    setTime("server", 100);
    setTime("desktop", 200);
    auto forced = readMetadata(root, get, true, false);
    require(calls == 7 && sent.empty() && forced.catalog && !forced.server,
            "Forced catalog refresh");
    require(fs::last_write_time(cachedCatalog) != previousWrite,
            "Explicit refresh skipped unchanged catalog");
    auto manual = readMetadata(root);
    require(manual.catalogChecked == forced.catalogChecked && manual.serverChecked == 100 &&
                manual.desktopChecked == 200 && !forced.serverChecked && !forced.desktopChecked,
            "Catalog-only refresh advanced another channel");
    setTime("catalog", 300);
    auto oldHistory    = readFile(root / "checks.json");
    updates["desktop"] = entry(desktop, tag);
    body += " ";
    auto broken = readMetadata(root, get, true);
    require(!broken.catalog && broken.errors.size() == 1 && broken.desktop && broken.server &&
                broken.desktop->at("tag_name") == "desktop-" + tag,
            "Digest or independent channel failure");
    require(broken.errors[0].channel == "catalog" &&
                broken.errors[0].error.code == TransferError::Checksum,
            "Incorrect manifest error");
    auto newHistory = readFile(root / "checks.json");
    atomic_write(root / "checks.json", oldHistory);
    auto interrupted = readMetadata(root);
    require(interrupted.desktop && interrupted.desktop->is_object() &&
                !interrupted.desktopChecked && interrupted.catalogChecked == 300 &&
                interrupted.serverChecked == 100,
            "Old date attributed to a different release");
    atomic_write(root / "checks.json", newHistory);
    auto unavailable = readMetadata(root, [](auto&, auto&) -> Response {
        throw TransferError(TransferError::Dns, "test DNS detail");
    });
    require(unavailable.errors.size() == 1 && unavailable.errors[0].channel.empty() &&
                unavailable.errors[0].error.code == TransferError::Dns,
            "Lost index lookup failure");
    auto busy = readMetadata(
        root,
        [&](const string& url, const string& etag) -> Response {
            if (url.ends_with(updates.at("server").at("manifest").get<string>()))
                throw TransferError(503, "test service detail");
            return get(url, etag);
        },
        true);
    require(!busy.server && busy.desktop && busy.errors.size() == 2 &&
                busy.errors[1].channel == "server" && busy.errors[1].error.code == 503,
            "Lost independent channel errors");
    auto offline = readMetadata(root);
    require(offline.catalog && offline.server && offline.desktop && offline.errors.empty(),
            "Lost verified cache");
    require(offline.catalogChecked == 300 && offline.serverChecked == broken.serverChecked &&
                offline.serverChecked > 100 && offline.desktopChecked == busy.desktopChecked &&
                offline.desktopChecked > 200 && !broken.catalogChecked && !busy.serverChecked,
            "Failed check moved the last successful time or lost another channel");
    body = catalog;
    server += " ";
    updates["desktop"] = entry(desktop, "2026-12-29.9");
    auto invalid       = readMetadata(root, get, true);
    require(invalid.catalog && !invalid.server && !invalid.desktop && invalid.errors.size() == 2,
            "Release hash or tag ignored");
    atomic_write(root / "catalog-manifest.json", "broken");
    require(!readMetadata(root).catalog && readMetadata(root).server, "Corrupt offline cache used");
    require(readMetadata(root, get).catalog.has_value(), "304 prevented manifest recovery");
    updates.erase("server");
    auto incomplete = readMetadata(root, get, true);
    require(incomplete.catalog && !incomplete.server && !incomplete.errors.empty(),
            "Missing release blocked catalog");
    updates["server"]       = entry(server, tag);
    auto bad                = Json::parse(body);
    bad["links"]["unknown"] = {{"models", Json::array({"qwen38-27b"})}};
    body                    = bad.dump();
    updates["catalog"]      = entry(body);
    require(!readMetadata(root, get, true).catalog && readMetadata(root).catalog,
            "Invalid graph replaced cache");
}

string earlierHelp() {
    // Older releases predate both the KV flags and the startup device profile mode.
    auto text = ninfer::serve::serve_usage_text("ninfer-serve");
    for (string field : {"kv-center", "kv-hadamard", "api-key"}) {
        const auto start = text.find("\n  --" + field + " ");
        require(start != string::npos, "Missing current flag --" + field);
        text.erase(start, text.find('\n', start + 1) - start);
    }
    text.erase(text.find("startup|off|calibrate"), string("startup|").size());
    text.erase(text.find("|round", text.find("--prefill-stall-budget-ms N")),
               string("|round").size());
    text.erase(text.find("|auto", text.find("--kv-capacity N")), string("|auto").size());
    text.erase(text.find(" | --lm-head-q6"), string(" | --lm-head-q6").size());
    text += "                                See --kv-center in later versions.\n";
    return text;
}

string newerHelp() {
    auto text = ninfer::serve::serve_usage_text("ninfer-serve");
    text.insert(text.find("\nLOGGING"), "\n  --future-limit N              an integer\n"
                                        "  --future-toggle               enable one feature\n"
                                        "  --future-plan first|second    select a plan\n"
                                        "  --future-range N N            two operands\n"
                                        "  --future-auth TOKEN           private text\n");
    text.insert(text.find("--device-profile auto|startup|off|calibrate") +
                    string("--device-profile auto|startup|off|calibrate").size(),
                "|measure");
    text.insert(text.find("--kv-center off|k|v|kv") + string("--kv-center off|k|v|kv").size(),
                "|new-mode");
    text.insert(text.find("N|round") + string("N|round").size(), "|adaptive");
    return text;
}

void exerciseHelp(const fs::path& dir, const Catalog& catalog) {
    auto root       = dir / "server help";
    auto file       = root / "help" / "ninfer-serve.txt";
    const Args args = {{"device-profile", "startup"}, {"kv-center", "k"}, {"kv-hadamard", "128"},
                       {"thinking", "off"},           {"port", "8888"},   {"api-key", "test-only"}};
    require(!ServerHelp::read(root, catalog).recognized, "Invented a help file");
    auto text = earlierHelp();
    atomic_write(file, text.substr(0, text.find("\nLOGGING")));
    require(!ServerHelp::read(root, catalog).recognized, "Partial help used");
    string crlf;
    for (auto c : text) {
        if (c == '\n') crlf += '\r';
        crlf += c;
    }
    atomic_write(file, crlf);
    auto help = ServerHelp::read(root, catalog);
    require(help.recognized && help.unlisted(args) ==
                                   Strings{"api-key", "device-profile", "kv-center", "kv-hadamard"},
            "Missed a flag or enum difference in packaged help");
    require(help.unlisted({{"device-profile", "off"}, {"thinking", "off"}}).empty(),
            "Valid switch or mode flagged");
    require(help.listed("prefill-stall-budget-ms", "120") && !help.listed("kv-capacity", "auto") &&
                !help.listed("prefill-stall-budget-ms", "round") && help.listed("lm-head-q4") &&
                !help.listed("lm-head-q6") && help.listed("embedding-q6") &&
                help.listed("host-cache-mib", "auto"),
            "Confused the numeric operand, its optional mode or a second switch");
    Profile layered;
    layered.directory = root;
    atomic_write(root / "model.ini", "model = example.ninfer\ndevice-profile = startup\n");
    layered.values["config"] = "model.ini";
    require(help.unlisted(layered.resolve(catalog).effective.values) == Strings{"device-profile"},
            "Missing inherited warning");
    layered.values["device-profile"] = "auto";
    require(help.unlisted(layered.resolve(catalog).effective.values).empty(),
            "Overridden mode still warned");
    atomic_write(file, ninfer::serve::serve_usage_text("other-path"));
    auto updated = ServerHelp::read(root, catalog);
    require(updated.recognized && updated.unlisted(args).empty(), "Stale packaged help");
    require(updated.listed("prefill-stall-budget-ms", "round") && updated.listed("lm-head-q6"),
            "The original package did not restore its mode and switches");
    require(!updated.hasExtras() && !help.listed("kv-center") &&
                !help.listed("device-profile", "startup") && help.listed("device-profile", "off"),
            "Confused removed options and retired modes");
    for (const string syntax : {"F|auto", "PATH"}) {
        const string key = "prefill-stall-budget-ms";
        auto changed     = ninfer::serve::serve_usage_text("ninfer-serve");
        changed.replace(changed.find("N|round", changed.find("--" + key)), 7, syntax);
        atomic_write(file, changed);
        auto different = ServerHelp::read(root, catalog);
        require(!different.listed(key) && different.changedSyntax(key) == syntax &&
                    different.unlisted({{key, "42"}}) == Strings{key},
                "The old integer editor survived a change of operand type");
    }
    atomic_write(file, newerHelp());
    auto next      = ServerHelp::read(root, catalog);
    Catalog active = catalog;
    next.apply(active);
    require(next.hasExtras() && active.options.size() == catalog.options.size() + 5 &&
                active.options.at("future-auth").kind == "unsupported" &&
                active.options.at("future-range").kind == "unsupported",
            "Guessed an unknown or multi-operand syntax");
    {
        const string key = "prefill-stall-budget-ms";
        const auto ini   = root / "delay.ini";
        const auto json  = root / "delay.json";
        Profile mixed;
        mixed.directory        = root;
        mixed.model            = "example.ninfer";
        mixed.values["config"] = "delay.ini";
        atomic_write(ini, "prefill-stall-budget-ms = round\n");
        require(help.unlisted(mixed.resolve(active).effective.values) == Strings{key},
                "The old package did not warn about an inherited mode");
        mixed.values["config"] += "\ndelay.json";
        atomic_write(json, R"({"prefill-stall-budget-ms":"adaptive"})");
        const auto combined = mixed.resolve(active, true);
        require(combined.effective.values.at(key) == "adaptive" &&
                    combined.sources.at(key) == utf8(json),
                "A new mode did not override the earlier file");
        mixed.values[key] = "60000";
        require(mixed.resolve(active).effective.values.at(key) == "60000",
                "Numeric override did not replace an inherited mode");
        mixed.values[key] = "60001";
        rejects([&] { mixed.resolve(active); });
        mixed.values.erase("config");
        mixed.values[key]   = "adaptive";
        const auto exported = root / "delay-export.ini";
        mixed.export_to(active, exported);
        Profile imported;
        imported.import(active, exported);
        require(imported.argv(active) ==
                    Strings{utf8(root / "example.ninfer"), "--" + key, "adaptive"},
                "A named alternative changed during export");
        updated.apply(active);
        rejects([&] { imported.resolve(active); });
        next.apply(active);
        require(imported.resolve(active).effective.values.at(key) == "adaptive",
                "Restoring the package failed to restore the saved mode");
    }
    Profile profile;
    profile.directory  = root;
    profile.model      = "demo.ninfer";
    profile.values     = {{"future-limit", "64"},
                          {"future-toggle", "on"},
                          {"future-plan", "second"},
                          {"port", "9148"},
                          {"kv-center", "new-mode"}};
    const auto command = profile.argv(active);
    require(command == Strings{"demo.ninfer", "--future-limit", "64", "--future-plan", "second",
                               "--future-toggle", "--kv-center", "new-mode", "--port", "9148"} &&
                profile.resolve(active).effective.values == profile.values,
            "The embedded parser lost an option from the package");
    auto config = root / "future.ini";
    profile.export_to(active, config);
    Profile imported;
    imported.import(active, config);
    require(imported.values == profile.values, "Extra options lost in export");
    auto disabled = root / "disabled.ini";
    atomic_write(disabled, "future-toggle = false\n");
    Profile inactive;
    inactive.import(active, disabled);
    require(inactive.argv(active) == Strings{"--no-future-toggle"} &&
                inactive.resolve(active, true).effective.values.at("future-toggle") == "off",
            "A disabled package switch did not survive INI import");
    inactive.export_to(active, disabled);
    require(readFile(disabled).find("future-toggle = \"false\"") != string::npos,
            "The INI export lost an explicit off value");
    Profile layers;
    layers.directory = root;
    layers.values    = {{"config", "future.ini"}, {"future-limit", "8"}, {"kv-center", "off"}};
    auto effective   = layers.resolve(active, true);
    require(effective.effective.values.at("future-limit") == "8" &&
                effective.inherited.at("future-limit") == "64" &&
                !effective.sources.contains("future-limit") &&
                effective.sources.at("future-plan") == utf8(config) &&
                effective.effective.values.at("kv-center") == "off",
            "Lost config precedence for a package option");
    atomic_write(config, R"({"model":"example.ninfer","future-limit":9,"kv-center":"off"})");
    layers.values.erase("future-limit");
    layers.values["kv-center"] = "new-mode";
    auto json                  = layers.resolve(active, true);
    require(json.effective.values.at("future-limit") == "9" &&
                json.effective.values.at("kv-center") == "new-mode" &&
                !json.sources.contains("kv-center"),
            "JSON or direct mode lost");
    auto oneWayHelp = newerHelp();
    oneWayHelp.erase(oneWayHelp.find("Every switch below"), string("Every switch below").size());
    atomic_write(file, oneWayHelp + "\n  --future-one-way           report and exit\n"
                                    "  --no-future-toggle         disable one feature\n");
    auto older = ServerHelp::read(root, active);
    older.apply(active);
    require(active.options.at("future-one-way").kind == "flag" &&
                !active.options.contains("no-future-toggle") &&
                inactive.argv(active) == Strings{"--no-future-toggle"},
            "Confused paired and one-way arguments");
    next.apply(active);
    auto invalid = [&](string key, string value) {
        auto wrong        = profile;
        wrong.values[key] = value;
        try {
            wrong.resolve(active);
        } catch (const std::exception&) { return true; }
        return false;
    };
    require(invalid("future-auth", "example") && invalid("future-limit", "word") &&
                invalid("future-plan", "other") && invalid("port", "65536"),
            "A malformed package or embedded option was accepted");
    updated.apply(active);
    require(active.options.size() == catalog.options.size() && invalid("future-limit", "1") &&
                profile.values.contains("future-plan"),
            "Server rollback changed the profile or retained a stale option");
    next.apply(active);
    require(profile.argv(active) == command, "Re-selecting the package lost a value");
}

void exerciseModelLimits(const fs::path& dir) {
    ModelProbe probe;
    Catalog catalog;
    const auto file = [&](string name) { return utf8(dir / (name + ".ninfer")); };
    Profile profile;
    auto model = [&](const string& name, const string& draft = "") {
        profile.model = file(name);
        profile.values.clear();
        if (!draft.empty()) profile.values = {{"draft-model", file(draft)}, {"spec", "dspine"}};
        auto until = SDL_GetTicks() + 5000;
        while (!probe.poll(profile, SDL_GetTicks())) {
            require(SDL_GetTicks() < until, "Model inspection timed out: " + name);
            SDL_Delay(1);
        }
        return probe.current(profile);
    };
    auto refuses = [&](const string& key, const string& value) {
        auto check        = profile;
        check.values[key] = value;
        try {
            probe.check(check);
        } catch (const ModelConflict& conflict) {
            require(conflict.issue.key == key, "Wrong conflicting option: " + conflict.issue.key);
            return;
        }
        throw std::runtime_error("Expected model conflict: " + key);
    };
    for (string base : {"Qwen3_5", "Qwen3_5Moe", "Qwen4", "Qwen4Exp", "Gemma4", "Flint",
                        "DeepseekV41", "Mistral5", "Inkling2", "HYV4Flash", "MuseGlimmer"}) {
        auto info = model(base);
        require(info.known() && info.native == (base == "Mistral5" ? 1048576 : 32768),
                "No native context: " + base);
        profile.values["max-concurrency"] = "64";
        probe.check(profile);
        if (base.starts_with("Qwen3_5")) {
            profile.values["max-concurrency"] = "auto";
            probe.check(profile);
            refuses("kv-dtype", "fp16");
        } else {
            refuses("max-concurrency", "auto");
            refuses("prefill-stall-budget-ms", "5");
            refuses("control-vector", "vectors.gguf");
        }
    }
    model("Qwen3_5");
    refuses("lookup-draft-tokens", "1");
    profile.values["rope-yarn"]   = "on";
    profile.values["max-context"] = "131072";
    probe.check(profile);
    refuses("max-context", "131073");
    profile.values["rope-yarn-factor"] = "2";
    profile.values["max-context"]      = "150000";
    probe.check(profile);
    model("embedded-loop");
    refuses("lora", "adapter.gguf");
    refuses("control-vector-scaled", "vector.gguf:1");
    model("Qwen3_5");
    profile.values["loop-adapter"] = file("loop");
    refuses("graft", "g=prefix.bin");
    model("embedded-edit");
    refuses("lora-scaled", "adapter.gguf:0.1");
    require(model("MuseGlimmer").accepts("lora", "adapter.gguf"), "Base Muse lost LoRA");
    model("large");
    refuses("lora", "adapter.gguf");
    require(model("Qwen4Exp").accepts("lora-scaled", "adapter.gguf:0.5"), "Qwen4 LoRA");
    model("Qwen4");
    refuses("lora", "adapter.gguf");
    refuses("expert-residency", "disk");
    refuses("spec", "mtp");
    refuses("loop-adapter", file("loop"));
    model("Edge0");
    refuses("loop-adapter", file("loop"));
    require(model("Qwen4Exp").accepts("loop-adapter", file("loop")), "Missing loop option");
    auto gemma = model("Gemma4");
    require(gemma.accepts("vision", "on") && gemma.accepts("vision-residency", "cpu"),
            "Missing Gemma vision");
    profile.values["vision-cpu"] = "on";
    probe.check(profile.resolve(catalog).effective);
    profile.values = {{"spec", "mtp"}};
    auto missing   = gemma.issues(profile);
    require(missing.size() == 1 && missing[0].key == "draft-tokens", "Missing width not reported");
    profile.values = {{"spec", "mtp"}, {"draft-tokens", "7"}};
    probe.check(profile);
    refuses("draft-tokens", "8");
    refuses("lora", "adapter.gguf");
    require(gemma.accepts("tensor-split", "1.5,2") && !gemma.accepts("tensor-split", "0,1"),
            "A zero first expert share is specific to DeepSeek");
    auto ds        = model("DeepseekV41");
    require(ds.accepts("tensor-split", "0,1"), "Empty root rejected for DeepSeek");
    profile.values = {{"spec", "dspark"},
                      {"draft-tokens", "5"},
                      {"kv-dtype", "bf16"},
                      {"max-context", "32769"},
                      {"prefill-chunk", "4224"}};
    auto issues    = ds.issues(profile);
    require(issues.size() == 2 && issues[0].warning && issues[1].warning && issues[1].limit == 4096,
            "Server warnings became hard limits");
    probe.check(profile);
    refuses("draft-tokens", "6");
    refuses("kv-dtype", "fp8");
    refuses("lookup-draft-tokens", "8");
    refuses("vision", "on");
    model("Flint");
    refuses("spec", "mtp");
    refuses("kv-dtype", "bf16p");
    model("Mistral5");
    profile.values = {{"spec", "mtp"}, {"draft-tokens", "3"}, {"max-context", "1048576"}};
    probe.check(profile);
    refuses("draft-tokens", "4");
    refuses("max-context", "1048577");
    model("HYV4Flash");
    profile.values["spec"] = "dfly2";
    refuses("draft-tokens", "6");
    refuses("kv-dtype", "int8");
    refuses("vision", "on");
    refuses("vision-cpu", "on");
    model("hy4-vision");
    refuses("vision-cpu", "on");
    {
        Profile switches;
        switches.model  = profile.model;
        switches.values = {{"vision-cpu", "on"}, {"vision-residency", "overlay"}};
        probe.check(switches.resolve(catalog).effective);
        switches.order = {"vision-residency", "vision-cpu"};
        auto reversed  = switches.resolve(catalog).effective;
        rejects([&] { probe.check(reversed); });
        switches.values = {{"vision", "on"}, {"vision-offload", "on"}, {"vision-residency", "cpu"}};
        switches.order  = {"vision-residency"};
        probe.check(switches.resolve(catalog).effective);
        switches.order.clear();
        rejects([&] { probe.check(switches); });
        switches.values = {{"vision", "on"}, {"vision-cpu", "off"}, {"vision-residency", "cpu"}};
        switches.order  = {"vision-residency", "vision-cpu"};
        probe.check(switches.resolve(catalog).effective);
    }
    profile.values = {{"vision", "on"}};
    probe.check(profile);
    for (auto mode : {"resident", "overlay", "auto"}) {
        profile.values["vision-residency"] = mode;
        probe.check(profile);
    }
    refuses("vision-residency", "cpu");
    model("MuseGlimmer");
    profile.values = {{"spec", "dflash2"}, {"draft-tokens", "15"}, {"lookup-draft-tokens", "127"}};
    probe.check(profile);
    model("Inkling2");
    profile.values = {{"spec", "dspark"}, {"draft-tokens", "7"}};
    probe.check(profile);
    refuses("draft-tokens", "8");
    // A drafter matches Inkling's visits, not its stored layer count.
    model("Inkling2", "draft-48");
    profile.values["draft-tokens"] = "5";
    probe.check(profile);
    refuses("draft-model", file("draft-40"));
    refuses("draft-model", file("pair"));
    auto q                         = model("Qwen4Exp", "draft-40");
    profile.values["draft-tokens"] = "5";
    require(profile.limits(catalog.options.at("draft-tokens"), {}, &q) == "1–5",
            "Wrong standalone draft width");
    probe.check(profile);
    refuses("draft-tokens", "6");
    profile.values = {{"spec", "dmtp"}, {"draft-model", file("pair")}, {"max-context", "262144"}};
    probe.check(profile);
    refuses("draft-tokens", "1");
    refuses("draft-tokens", "8");
    refuses("max-context", "262145");
    refuses("draft-model", file("wrong"));
    refuses("embedding-residency", "host");
    refuses("draft-model", file("draft-40"));
    {
        auto pair                       = profile;
        pair.values["draft-tokens"]     = "3";
        pair.values["vision-cpu"]       = "on";
        pair.values["vision-residency"] = "resident";
        rejects([&] { pair.argv(catalog); });
        pair.values["vision"] = "off";
        pair.order            = {"vision-cpu", "vision"};
        probe.check(pair.resolve(catalog).effective);

        // A configuration file can enable Vision independently of the direct draft settings.
        atomic_write(dir / "vision.ini", "vision-cpu = true\nvision-residency = resident\n");
        auto layered                   = profile;
        layered.values["draft-tokens"] = "3";
        layered.values["config"]       = utf8(dir / "vision.ini");
        auto combined                  = layered.resolve(catalog).effective;
        rejects([&] { probe.check(combined); });
        layered.values["vision-residency"] = "auto";
        probe.check(layered.resolve(catalog).effective);
    }

    for (auto file : {"draft-40", "pair", "table", "loop"}) {
        auto wrong    = model(file);
        auto problems = wrong.issues(profile);
        require(problems.size() == 1 && problems.front().key == "model", "Component used as base");
        rejects([&] { probe.check(profile); });
    }
    // The configuration file owns a relative path. A profile override takes precedence.
    atomic_write(dir / "launch.ini", "model = Gemma4.ninfer\nmax-concurrency = auto\n");
    Profile layered;
    layered.directory        = dir;
    layered.values["config"] = "launch.ini";
    rejects([&] { probe.check(layered.resolve(catalog).effective.absolute(catalog)); });
    layered.values["max-concurrency"] = "4";
    probe.check(layered.resolve(catalog).effective.absolute(catalog));
    model("action");
    probe.check(profile);
    refuses("memory-plan", "on");
    require(!model("Future").known() && !model("bad").known(), "Invented constraints");
    profile.values["max-concurrency"] = "auto";
    probe.check(profile);
    // Name, timestamp and size stay the same. The artifact ID and architecture change.
    auto target = dir / "Qwen3.8-27B.ninfer";
    fs::copy_file(dir / "Qwen3_5.ninfer", target, fs::copy_options::overwrite_existing);
    auto when = fs::last_write_time(target);
    auto info = model("Qwen3.8-27B");
    require(info.qwen35(), "Misread the local model");
    profile.values["max-concurrency"] = "auto";
    probe.check(profile);
    fs::copy_file(dir / "Flint.ninfer", target, fs::copy_options::overwrite_existing);
    fs::last_write_time(target, when);
    refuses("max-concurrency", "auto");
    profile.model = file("Gemma4");
    require(!probe.current(profile).known(), "Stale limits visible for a new selection");
    probe.poll(profile, SDL_GetTicks());
    require(model("Qwen4").family == ModelInfo::Qwen4, "Wrong result after a rapid model switch");
}

// Signed fixtures contain "simulation" and a test license. The disposable
// issuer's public key is part of desktop_test only. No signing tool is needed.
const string testIssuer      = "2ce6e9c61b3b1614ed9dd46e53050b669643748858cd7b817795a24bf9dcd062";
constexpr auto updateVersion = "2026-12-30.10";

Json launcherRelease(const fs::path& root, const string& target, bool damaged = false) {
    const bool zip    = target == "windows-x64";
    const string name = "NInfer-all-" + target + "-aabbcc112233" + (zip ? ".zip" : ".tar.gz");
    const string hex =
        zip ? "504b0304140000000800000021007b46dacb0c0000000a000000120000006e696e6665722d646573"
              "6b746f702e6578652bcecc2dcd492cc9cccf0300504b030414000000080000002100eda359fe0e00"
              "00000c000000100000006c6963656e7365732f4c4943454e53452b492d2e51c8c94c4ecd2b4e0500"
              "504b01021403140000000800000021007b46dacb0c0000000a000000120000000000000000000000"
              "8001000000006e696e6665722d6465736b746f702e657865504b0102140314000000080000002100"
              "eda359fe0e0000000c00000010000000000000000000000080013c0000006c6963656e7365732f4c"
              "4943454e5345504b050600000000020002007e000000780000000000"
            : "1f8b0800000000000013edd3410ac2301085e11ea517109392f602d285206e3c41d108c19a4a27bd"
              "7fab08423703a222e5ff3613c223d9cc8b219e7dbf3a79b9a4ee967d859954ce3de6643e8db1c5eb"
              "7cbfb7a6b236cb8df6f0270c929a7efa5ecb2d9484ebd0362974514b6289da70f451bcac77db4dbd"
              "3fd45afe1d7affddbcff6559d0ff5f485e52fe5c022d0b000000000000000000000080ff3302a982"
              "886b00280000";
    string archive;
    for (size_t i = 0; i < hex.size(); i += 2)
        archive.push_back(char(std::stoi(hex.substr(i, 2), nullptr, 16)));
    string proof =
        digestText("simulation") + "\n" +
        (zip ? "6da36fa23aa28e0c9a59d2de3de0649dab8b55e468856e564cdf74a886482d030531bf3e7a8577df"
               "a1952a2303e90a96d7c8a590cd37c6861984abd102bbc00e"
             : "294f4725462d080596ef7c3ddaf17ea3373bcde3e5c8e7c24b7ef0635805b320d85c7e28b05274b2"
               "443e7c3f5e57ad28fe103eb783849e703272c1d5e1c06304") +
        "\n";
    if (damaged) proof[65] = 'f';
    // Complete partial files exercise the real download and digest checks offline.
    auto seed = [&](string file, const string& data) -> Json {
        auto hash =
            file == name
                ? string(zip ? "9ac46e1a60fbc639129cb37130d4ccca3fc052c009131c9fbe331c2d7f9154b9"
                             : "485d3240131853f85f162b2bcb849c7143e9b754af93580a18e7142958a1be91")
                : digestText(data);
        atomic_write(root / "launcher" / target / (".ninfer-" + hash + ".part"), data);
        return {{"name", file},
                {"digest", "sha256:" + hash},
                {"size", data.size()},
                {"browser_download_url", "https://invalid.invalid/" + file}};
    };
    return {{"tag_name", string("desktop-") + updateVersion},
            {"assets", {seed(name, archive), seed(name + ".sig", proof)}}};
}

void awaitUpdate(LauncherUpdates& updates) {
    auto until = SDL_GetTicks() + 5000;
    while (!updates.poll()) {
        require(SDL_GetTicks() < until && updates.busy(), "Missing desktop transfer");
        SDL_Delay(1);
    }
}

void exerciseLauncher(const fs::path& dir) {
    for (string target : {"linux-x64", "windows-x64"}) {
        const auto root = dir / target;
        DesktopBuild build{"2026-12-30.9", target, testIssuer};
        LauncherUpdates updates(root, build);
        auto release = launcherRelease(root, target);
        auto other   = launcherRelease(root, target == "linux-x64" ? "windows-x64" : "linux-x64");
        require(!LauncherUpdates(root, {build.version, target, {}}).supported(release) &&
                    !updates.supported(other) && updates.automatic(release),
                "Wrong desktop target");
        auto invalid = release;
        invalid["assets"].erase(1);
        require(!updates.supported(invalid), "Unsigned desktop offered");
        invalid = release;
        invalid["assets"].push_back(release.at("assets").front());
        require(!updates.supported(invalid), "Ambiguous desktop offered");
        invalid             = release;
        invalid["tag_name"] = "desktop-2026-12-30.8";
        require(!updates.supported(invalid), "Desktop downgrade");
        invalid["tag_name"] = "desktop-2026-12-30.11";
        updates.start(invalid);
        awaitUpdate(updates);
        require(updates.failure && updates.failure->code == TransferError::Signature,
                "Reused signature for another release");
        updates.start(launcherRelease(root, target, true));
        awaitUpdate(updates);
        require(updates.failure && updates.failure->code == TransferError::Signature &&
                    updates.queued().empty(),
                "Changed signature accepted");
        updates.start(launcherRelease(root, target));
        auto deadline = SDL_GetTicks() + 5000;
        while (!fs::exists(updates.job.staging / "app") && SDL_GetTicks() < deadline) SDL_Delay(1);
        require(fs::exists(updates.job.staging / "app"), "Launcher did not finish its download");
        updates.cancel();
        awaitUpdate(updates);
        require(!updates.failure && updates.queued().empty() && !updates.automatic(release),
                "Cancelled desktop download restarted");
        // Both downloads must still be present. The original URLs are unreachable.
        updates.start(release);
        awaitUpdate(updates);
        require(!updates.failure && updates.queued() == updateVersion &&
                    LauncherUpdates(root, build).queued() == updateVersion,
                "Desktop update not persisted");
        updates.cancel();
        require(!updates.automatic(release) && updates.queued().empty(),
                "Cancelled install persisted");
        auto folder = root / "launcher" / target;
        auto file   = folder / "selection.json";
        updates.start(launcherRelease(root, target));
        awaitUpdate(updates);
        auto record = Json::parse(std::ifstream(file));
        auto slot   = folder / path("slot-" + record["next"]["sha256"].get<string>());
        auto binary = slot / (target == "windows-x64" ? "ninfer-desktop.exe" : "ninfer-desktop");
        require(fs::is_regular_file(slot / "licenses/LICENSE"), "Missing package notices");
        atomic_write(binary, "changed");
        bool restored = false;
        {
            DataLock held(root);
            rejects([&] { updates.dispatch({}, restored); });
        }
        auto settings = root / "settings.json";
        atomic_write(settings, R"({"format":1,"profiles":{},"active":"missing"})");
        bool invalidSettings = false;
        try {
            updates.dispatch({}, restored);
        } catch (const StartupError& e) { invalidSettings = e.code == StartupError::Settings; }
        require(invalidSettings && Json::parse(std::ifstream(file)) == record &&
                    Json::parse(std::ifstream(settings)).at("active") == "missing",
                "Tried the queued update with damaged settings");
        fs::remove(settings);
        require(!updates.dispatch({}, restored) && restored && !fs::exists(slot) &&
                    !updates.automatic(release),
                "Changed staged program did not roll back");
        State state(root);
        state.autoLauncher                 = true;
        state.active                       = "Saved";
        state.profiles[state.active].model = "snapshot";
        state.save();
        std::ifstream input(root / "settings.json", std::ios::binary);
        record["trial"] = string(std::istreambuf_iterator<char>(input), {});
        input.close();
        atomic_write(file, record.dump());
        atomic_write(root / "settings.json", "interrupted");
        restored = false;
        require(!updates.dispatch({}, restored) && restored &&
                    State(root).draft.model == "snapshot" && State(root).autoLauncher,
                "Interrupted trial lost the settings snapshot");
        restored = false;
        require(!updates.dispatch({}, restored) && !restored, "Repeated failed trial");
        atomic_write(folder / "recovery.json", record.dump());
        atomic_write(file, "{");
        atomic_write(root / "settings.json", "interrupted");
        require(!updates.dispatch({}, restored) && restored &&
                    State(root).draft.model == "snapshot" && !fs::exists(folder / "recovery.json"),
                "Interrupted trial with a damaged selection lost settings");
        for (auto damaged : {"", R"({"next":{}})"}) {
            atomic_write(file, damaged);
            restored = false;
            require(!LauncherUpdates(root, build).dispatch({}, restored) && restored &&
                        State(root).draft.model == "snapshot",
                    "Broken selection prevented startup");
        }
        updates.start(launcherRelease(root, target));
        awaitUpdate(updates);
        require(!updates.failure, "Cannot stage confirmed update");
        record          = Json::parse(std::ifstream(file));
        record["trial"] = nullptr;
        atomic_write(file, record.dump());
        DesktopBuild installed{updateVersion, target, testIssuer};
        require(!LauncherUpdates(root, installed).opened(updateVersion),
                "First launch reported an unexpected rollback");
        require(Json::parse(std::ifstream(folder / "recovery.json")) ==
                    Json{{"current", record.at("next")}},
                "Recovery kept trial state after acceptance");
        for (auto damaged : {false, true}) {
            if (damaged)
                atomic_write(file, "{");
            else
                fs::remove(file);
            require(!LauncherUpdates(root, installed).opened(updateVersion) && fs::exists(binary),
                    "Lost the confirmed desktop selection");
        }
        atomic_write(file, "{");
        atomic_write(folder / "recovery.json", "");
        restored = false;
        require(!updates.dispatch({}, restored) && restored && fs::exists(binary),
                "Unreadable records removed the installed desktop");
        restored = false;
        require(!updates.dispatch({}, restored) && !restored && fs::exists(binary),
                "Reopening removed an unrecognized desktop");
        updates.start(launcherRelease(root, target));
        awaitUpdate(updates);
        require(!updates.failure && updates.queued() == updateVersion && fs::exists(binary),
                "Cannot reinstall a desktop with unreadable records");
    }
}

void exerciseText() {
    const string shortPath = "C:\\NInfer-all";
    require(fitPath(shortPath, 300, 13) == shortPath && fitPath(shortPath, 1, 13).empty(),
            "Short or very narrow folder display");
    const string cluster = "é";
    string longName;
    for (int i = 0; i < 80; ++i) longName += cluster;
    for (int width : {95, 140, 180, 240}) {
        const auto shown = fitPath(longName + ".ini", width, 13);
        const auto cut   = shown.find("…");
        require(cut != string::npos && shown.ends_with(".ini") && textWidth(shown, 13) <= width,
                "A compact path did not fit or lost its extension");
        for (auto part : {shown.substr(0, cut), shown.substr(cut + string("…").size())}) {
            while (part.starts_with(cluster)) part.erase(0, cluster.size());
            require(part.empty() || part == ".ini", "Split a composed character in a folder name");
        }
    }
    const string share = R"(\\Office\Shared\archives\experimental\very-long-subfolder\NInfer-all)";
    auto unc           = fitPath(share, 232, 13);
    require(unc.starts_with(R"(\\Office)") && unc.ends_with(R"(\NInfer-all)") &&
                textWidth(unc, 13) <= 232,
            "Lost the network host or last directory");
    const string leaf = "qwen4-experimental-Q4-2026.12.30.ninfer";
    const auto room   = textWidth("/data/…/" + leaf, 13) + 2;
    const auto label  = fitPath("/data/" + string(160, 'a') + "/" + leaf, room, 13);
    require(label.starts_with("/data/") && label.ends_with("/" + leaf) &&
                textWidth(label, 13) <= room,
            "An intermediate directory displaced a wide filename");
    TextField field;
    auto press = [&](SDL_Keycode code, SDL_Keymod mod = 0) {
        SDL_KeyboardEvent e{};
        e.key = code;
        e.mod = mod;
        require(field.key(e), "Unhandled text key");
    };
    field.reset("Дé👩‍💻京");
    press(SDLK_HOME);
    press(SDLK_RIGHT);
    press(SDLK_DELETE);
    require(field.text() == "Д👩‍💻京", "Delete split a combining sequence");
    press(SDLK_RIGHT);
    press(SDLK_BACKSPACE);
    require(field.text() == "Д京", "Backspace split a joined emoji");
    press(SDLK_Z, SDL_KMOD_CTRL);
    field.replace("文");
    require(field.text() == "Д👩‍💻文京", "Undo lost the insertion point");
    press(SDLK_END, SDL_KMOD_SHIFT);
    field.replace("!");
    press(SDLK_Z, SDL_KMOD_CTRL);
    press(SDLK_Y, SDL_KMOD_CTRL);
    require(field.text() == "Д👩‍💻文!", "Redo lost a range replacement");
    press(SDLK_HOME, SDL_KMOD_SHIFT);
    field.replace("один два три");
    press(SDLK_LEFT, SDL_KMOD_CTRL);
    press(SDLK_BACKSPACE, SDL_KMOD_CTRL);
    require(field.text() == "один три", "Word deletion");
    press(SDLK_HOME);
    press(SDLK_RIGHT, SDL_KMOD_CTRL | SDL_KMOD_SHIFT);
    field.replace("раз ");
    require(field.text() == "раз три", "Word selection");
    field.reset("one", true, true);
    field.replace("two");
    press(SDLK_Z, SDL_KMOD_CTRL);
    require(field.text() == "two", "Password history retained");
    field.reset();
    press(SDLK_Z, SDL_KMOD_CTRL);
    require(field.text().empty(), "History survived opening a different field");
}

void exerciseDownloads(const fs::path& dir, const string& base) {
    auto root  = dir / "volumes";
    auto stage = root / ".ninfer-stage-parts";
    fs::create_directories(stage);
#ifdef _WIN32
    const string target = "windows-x64";
    const string file = "ninfer-windows-x64-cuda12.9-13.5-0123456789ab.7z";
#else
    const string target = "linux-x64";
    const string file = "ninfer-linux-x64-cuda12.9-13.5-0123456789ab.tar.zst";
#endif
    const auto a = digestText("abc"), b = digestText("def");
    const auto first  = root / (".ninfer-" + a + ".part"),
               second = root / (".ninfer-" + b + ".part");
    auto volume       = [&](string suffix, string hash, string url) {
        return Json{{"name", file + suffix},
                    {"size", uint64_t(3)},
                    {"digest", "sha256:" + hash},
                    {"browser_download_url", base + url}};
    };
    auto release = Json{
        {"tag_name", "2026-12-29.6"},
        {"assets", Json::array({volume(".002", b, "/interrupted"), volume(".001", a, "/file")})}};
    Job failed;
    expectFailure(TransferError::NoPackage, [&] { ServerPackage::select(release, "linux-arm64"); });
    expectFailure(TransferError::NoPackage, [&] {
        ServerPackage::select(release, target == "windows-x64" ? "linux-x64" : "windows-x64");
    });
    expectFailure(TransferError::Metadata, [&] {
        auto broken = release;
        broken["assets"].erase(1);
        ServerPackage::select(broken, target);
    });
    expectFailure(TransferError::Metadata,
                  [&] { downloadCached("", root, "bad digest", 3, failed); });
#ifndef _WIN32
    fs::create_symlink("missing.part", first);
    expectFailure(TransferError::LocalFile,
                  [&] { ServerPackage::select(release, target).space(root); });
    require(fs::is_symlink(first), "Preview changed a partial file");
    fs::remove(first);
#endif
    const auto fresh = ServerPackage::select(release, target).space(root / "not created");
    require(fresh.download == 6 && fresh.required == 18 && fresh.available &&
                !fs::exists(root / "not created"),
            "Inspecting a new destination created it");
    auto both         = release;
    auto windows      = volume("", a, "/file");
    windows["name"]   = "ninfer-windows-x64-cuda12.9-13.5-0123456789ab.7z";
    auto linuxPart    = volume("", a, "/file");
    linuxPart["name"] = "ninfer-linux-x64-cuda12.9-13.5-0123456789ab.tar.zst";
    linuxPart["size"] = 5;
    both["assets"]    = Json::array({windows, linuxPart});
    const auto win    = ServerPackage::select(both, "windows-x64");
    const auto debian = ServerPackage::select(both, "linux-x64");
    require(win.bytes == 3 && win.filename.ends_with(".7z") && debian.bytes == 5 &&
                debian.filename.ends_with(".tar.zst") && win.cuda == "CUDA 12.9 / 13.5" &&
                debian.cuda == win.cuda,
            "Wrong package size or platform");
    auto other = linuxPart;
    other["name"] = "ninfer-linux-x64-cuda12.9-13.4-0123456789ab.tar.zst";
    auto singleCuda = linuxPart;
    singleCuda["name"] = "ninfer-linux-x64-cuda13.5-sm75-80-86-89-120a-0123456789ab.tar.zst";
    auto offer = both;
    offer["assets"] = Json::array({singleCuda, other});
    const auto package = ServerPackage::select(offer, "linux-x64");
    require(package.cuda == "CUDA 12.9 / 13.4" && package.filename == other["name"].get<string>(),
            "The server release determines CUDA versions independently of Desktop");
    offer["assets"].push_back(linuxPart);
    expectFailure(TransferError::Metadata, [&] { ServerPackage::select(offer, "linux-x64"); });
    for (auto os : {"windows-x64", "linux-x64"}) {
        auto split = both;
        for (auto& asset : split["assets"]) asset["name"] = asset["name"].get<string>() + ".001";
        auto next = split["assets"];
        for (auto asset : next) {
            asset["name"] =
                asset["name"].get<string>().substr(0, asset["name"].get<string>().size() - 1) + "2";
            asset["digest"] = "sha256:" + b;
            split["assets"].push_back(asset);
        }
        auto selected = ServerPackage::select(split, os);
        require(selected.parts.size() == 2 &&
                    selected.bytes == (string(os) == "windows-x64" ? 6 : 10),
                "Incorrect sum for platform volumes");
    }
    expectFailure(503, [&] { ServerPackage::select(release, target).fetch(stage, failed); });
    fs::remove_all(stage);
    file_io(1, first, a);
    require(failed.total == 6 && failed.bytes == 3 && !fs::exists(second),
            "Lost completed first volume");
    fs::create_directories(stage);
    release["assets"] = Json::array({volume(".002", b, "/tail"), volume(".001", a, "/missing")});
    atomic_write(second, "d");
    uint64_t available = 14;
    reserveArchive(available, root, a, 3);
    reserveArchive(available, root, b, 3);
    const auto estimate = ServerPackage::select(release, target).space(root);
    require(!available && estimate.download == 2 && estimate.required == 14,
            "Counted saved bytes twice");
    Job resumed;
    auto archive = ServerPackage::select(release, target).fetch(stage, resumed);
    file_io(1, archive, digestText("abcdef"));
    fs::remove_all(stage);
    file_io(1, first, a);
    file_io(1, second, b);
    fs::create_directories(stage);
    release["assets"][0]["browser_download_url"] = base + "/missing";
    Job reopened;
    auto cached = ServerPackage::select(release, target);
    require(cached.space(root).download == 0 && cached.space(root).required == 12,
            "Cached volumes credited twice");
    file_io(1, cached.fetch(stage, reopened), digestText("abcdef"));
    reopened.acceptArchives();
    require(archive == stage / file && resumed.total == 6 && resumed.bytes == 6 &&
                !fs::exists(first) && !fs::exists(second),
            "Resumed archive mismatch");
    fs::remove(archive);
    atomic_write(first, "bad");
    Job damaged;
    expectFailure(TransferError::Checksum,
                  [&] { ServerPackage::select(release, target).fetch(stage, damaged); });
    require(!fs::exists(archive) && !fs::exists(first), "Accepted corrupt cached volume");
    release["assets"][1]["size"] = UINT64_MAX;
    Job full;
    expectFailure(TransferError::Space,
                  [&] { ServerPackage::select(release, target).fetch(stage, full); });
    Job shortFile;
    auto hash = digestText("abcd");
    expectFailure(TransferError::Size,
                  [&] { download(base + "/file", stage / "short", hash, 4, shortFile); });
    file_io(1, root / (".ninfer-" + hash + ".part"), a);
    require(!fs::exists(stage / "short"), "Activated truncated download");
    Job single;
    release["assets"] = Json::array({volume("", a, "/file")});
    file_io(1, ServerPackage::select(release, target).fetch(stage, single), a);
    require(single.bytes == 3 && single.total == 3, "Single archive mismatch");
    fs::remove_all(stage);
    file_io(1, first, a);
    fs::create_directories(stage);
    release["assets"][0]["browser_download_url"] = base + "/missing";
    Job retry;
    // A copy on a filesystem without hard links must preserve unrelated
    // destinations, discard incomplete output, and keep the verified input.
    const auto copied = stage / "copy";
    retry.copy(first, copied, 3);
    file_io(1, copied, a);
    atomic_write(copied, "personal");
    expectFailure(TransferError::Write, [&] { retry.copy(first, copied, 3); });
    require(readFile(copied) == "personal", "Overwrote existing destination");
    fs::remove(copied);
    expectFailure(TransferError::LocalFile, [&] { retry.copy(first, copied, 4); });
    require(!fs::exists(copied) && !retry.bytes, "Incomplete copy left behind");
    expectFailure(TransferError::Size, [&] { retry.copy(first, copied, 2); });
    require(!fs::exists(copied), "Oversized source accepted");
    retry.cancel = true;
    rejects([&] { retry.copy(first, copied, 3); });
    rejects([&] { retry.verify(first, a); });
    require(!fs::exists(copied), "Cancelled copy left behind");
    retry.cancel = false;
    file_io(1, ServerPackage::select(release, target).fetch(stage, retry), a);
    retry.acceptArchives();
    require(!fs::exists(first), "Kept accepted server download");

    // Send half of a resumed file, observe progress before EOF, then cancel.
    constexpr size_t block = 64 * 1024;
    const string content(4 * block, 'x');
    hash               = digestText(content);
    const auto pending = root / (".ninfer-" + hash + ".part");
    atomic_write(pending, content.substr(0, block));
    Job transfer;
    httplib::Server receiver;
    int port = receiver.bind_to_any_port("127.0.0.1");
    require(port > 0, "Cannot start download fixture");
    const auto url = "http://127.0.0.1:" + std::to_string(port) + "/data";
    receiver.Get("/data", [&](auto&, httplib::Response& out) {
        out.set_content_provider(content.size(), "application/octet-stream",
                                 [&](size_t offset, size_t length, httplib::DataSink& sink) {
                                     if (offset != block)
                                         return sink.write(content.data() + offset, length);
                                     if (!sink.write(content.data() + offset, block)) return false;
                                     auto until = SDL_GetTicks() + 5000;
                                     while (transfer.bytes < 2 * block && SDL_GetTicks() < until)
                                         SDL_Delay(2);
                                     transfer.cancel = true;
                                     return true;
                                 });
    });
    std::thread listener([&] { receiver.listen_after_bind(); });
    try {
        rejects([&] { download(url, stage / "data", hash, content.size(), transfer); });
        require(transfer.cancel && transfer.bytes == 2 * block &&
                    fs::file_size(pending) == 2 * block && !fs::exists(stage / "data"),
                "Wrong in-flight progress or cancelled prefix");
        Job next;
        download(url, stage / "data", hash, content.size(), next);
        next.acceptArchives();
        require(next.bytes == content.size() && !fs::exists(pending),
                "Wrong progress after cancellation");
        file_io(1, stage / "data", hash);
    } catch (...) {
        receiver.stop();
        listener.join();
        throw;
    }
    receiver.stop();
    listener.join();
}

void resetProfiles(const fs::path& dir, const Catalog& catalog) {
    auto root = dir / "reset profile";
    fs::create_directories(root);
    State state(root);
    auto& p     = state.draft;
    p.directory = dir;
    p.model     = "current.ninfer";
    p.values    = {{"port", "9012"},
                   {"api-key", "forgotten"},
                   {"admin-token", "keep"},
                   {"lora", "a.gguf\nb.gguf"},
                   {"lora-scaled", "c.gguf:0.5"},
                   {"config", "first.ini\nlast.ini"}};
    p.order     = {"lora", "lora-scaled", "lora", "port"};
    state.store("Local");
    const auto disk     = readFile(root / "settings.json");
    p.values["port"]    = "9007";
    const auto original = p;
    state.resetOptions({"port", "lora-scaled", "api-key", "absent", "port"});
    require(state.resetCount() == 3 && !p.values.contains("port") &&
                !p.values.contains("lora-scaled") && !p.values.contains("api-key") &&
                p.order == Strings{"lora", "lora"} && p.values.at("admin-token") == "keep",
            "Reset escaped its section or left stale argument slots");
    p.values["admin-token"] = "replacement";
    state.undoReset();
    require(p.values.at("admin-token") == "replacement", "Undo replaced a live session answer");
    p.values["admin-token"] = "keep";
    require(p.saved() == original.saved() &&
                p.argv(catalog, true) == original.argv(catalog, true) &&
                p.missingKey() == "api-key" && p.values.at("admin-token") == "keep" &&
                !state.resetCount() && readFile(root / "settings.json") == disk,
            "Undo lost an edit, reordered adapters, recovered a secret or wrote to disk");
    state.resetOptions({"config"});
    require(p.model == original.model && p.directory == dir && p.values.contains("lora"),
            "Resetting layers changed the model or directory");
    state.undoReset();
    require(p.saved() == original.saved(), "Lost layer order");
    state.resetOptions({"port"});
    p.values["port"] = "9013";
    state.undoReset();
    require(p.values.at("port") == "9013" && !state.resetCount(), "Stale undo replaced an edit");
    state.resetOptions({"port"});
    state.store("Copy");
    require(!state.resetCount(), "Save kept undo history");
    state.load("Local");
    state.resetOptions({"port"});
    state.load("Copy");
    state.undoReset();
    require(!p.values.contains("port"), "Undo crossed profiles");
    state.resetOptions({"lora"});
    state.revert();
    require(!state.resetCount() && p == state.profiles.at("Copy"), "Revert kept undo history");
}

void resumeDraft(const fs::path& dir, const Catalog& catalog) {
    auto root = dir / "session draft";
    auto file = root / "settings.json";
    State prefs(root);
    prefs.saveDraft(catalog);
    require(!fs::exists(file), "Empty session wrote settings");
    prefs.draft.values["port"] = "9000";
    prefs.saveDraft(catalog);
    require(State(root).dirty(catalog) && State(root).draft == prefs.draft,
            "First run lost the draft");
    prefs.store("Serving");
    const auto saved      = prefs.profiles;
    prefs.draft.model     = "current.ninfer";
    prefs.draft.directory = dir / path("Мои модели");
    prefs.draft.values    = {{"config", "base.ini\\nlocal.ini"}, {"lora", "a.gguf\\nb.gguf"},
                             {"lora-scaled", "c.gguf:0.25"},     {"thinking", "off"},
                             {"api-key", "private-one"},         {"admin-token", "private-two"}};
    prefs.draft.order     = {"config", "config", "lora", "lora-scaled", "lora"};
    prefs.language        = "ja";
    prefs.theme           = "light";
    prefs.saveDraft(catalog);
    State opened(root);
    require(opened.profiles == saved && opened.active == "Serving" && opened.dirty(catalog) &&
                opened.draft == prefs.draft.saved() && opened.draft.missingKey() == "api-key" &&
                opened.language == "system" && opened.theme == "system" &&
                readFile(file).find("private-") == string::npos,
            "Draft changed the profile, stored secrets or persisted launch overrides");
    opened.language = "ru";
    opened.save();
    require(State(root).draft == opened.draft, "Preferences dropped a restored draft");
    opened.resetOptions({"lora", "lora-scaled", "api-key", "admin-token"});
    const auto previous = readFile(file);
    fs::create_directory(root / "settings.json.tmp");
    rejects([&] { opened.saveDraft(catalog); });
    require(readFile(file) == previous && opened.resetCount() == 4,
            "Write failure lost the previous draft or current edits");
    fs::remove(root / "settings.json.tmp");
    opened.saveDraft(catalog);
    State reset(root);
    require(reset.draft == opened.draft && !reset.resetCount() && reset.profiles == saved,
            "Reset did not replace the previous draft");
    reset.revert();
    reset.saveDraft(catalog);
    require(!State(root).dirty(catalog) && State(root).draft == saved.at("Serving"),
            "Reverted draft reappeared");
    reset.resetOptions({"port"});
    reset.saveDraft(catalog);
    State cleared(root);
    require(cleared.dirty(catalog) && cleared.draft == Profile{} && cleared.profiles == saved,
            "Reset to defaults was confused with loading the saved profile");
    cleared.activate("Default", false, false);
    State switched(root);
    require(switched.active == "Default" && !switched.dirty(catalog),
            "Draft followed the profile switch");
    switched.activate("Serving", false, false);
    require(State(root).draft == saved.at("Serving"), "Discarded draft returned on switch back");
    switched.draft.values["port"] = "9010";
    switched.saveDraft(catalog);
    State edited(root);
    edited.store("Copy");
    State copy(root);
    require(!copy.dirty(catalog) && copy.draft == edited.draft &&
                copy.profiles.at("Serving") == saved.at("Serving"),
            "Saving a restored draft replaced the original profile");
}

void compareProfiles(const fs::path& dir, const Catalog& catalog) {
    auto root = dir / "typed profiles";
    fs::create_directories(root);
    State state(root);
    auto& p     = state.draft;
    p.model     = "test.ninfer";
    p.directory = dir;
    p.values = {{"top-p", "0.90"},          {"port", "8080"},    {"seed", "18446744073709551614"},
                {"api-key", "session-one"}, {"model-id", "001"}, {"config", "base.ini\nlast.ini"}};
    state.store("Local");
    const auto disk   = readFile(root / "settings.json");
    const auto launch = p;
    p.values["port"]  = "08080";
    p.values["top-p"] = "9e-1";
    require(!state.dirty(catalog) && !p.changes(catalog, launch, Profile::Compare::Running).count(),
            "Numeric spelling changed a profile or active session");
    p.values["api-key"] = "session-two";
    require(!state.dirty(catalog) &&
                p.changes(catalog, launch, Profile::Compare::Running).keys == Strings{"api-key"},
            "Confused session keys with disk markers");
    p.values["seed"]          = "18446744073709551615";
    p.values["model-id"]      = "1";
    p.values["config"]        = "last.ini\nbase.ini";
    p.values["expert-direct"] = "auto";
    p.values.erase("port");
    p.model = "another.ninfer";
    p.directory.clear();
    auto edits = state.changes(catalog);
    require(edits.count() == 7 && edits.model && edits.directory &&
                edits.keys == Strings{"config", "expert-direct", "model-id", "seed", "port"},
            "Lost a source, explicit default, identifier, removed field or full-width seed");
    state.revert();
    require(!state.dirty(catalog) && p.saved() == launch.saved() &&
                p.values.at("api-key") == "session-two" && readFile(root / "settings.json") == disk,
            "Restoring draft changed disk or discarded a session value");
    p.values.erase("api-key");
    p.values["admin-token"] = "temporary";
    require(state.changes(catalog).count() == 2, "Session prompt presence must be saved");
    state.revert();
    require(p.missingKey() == "api-key" && !p.values.contains("admin-token"),
            "Revert recovered a forgotten secret or kept an added key");

    RegionalFormats region;
    region.decimal = ",";
    auto same      = [&](const string& key, const string& before, const string& input,
                         const string& expected) {
        const auto& option = catalog.options.at(key);
        auto after         = region.argument(option, input);
        require(after == expected && option.equivalent(before, after),
                "Numeric list comparison " + key);
    };
    same("devices", "1, 2", "01 , 02", "01,02");
    same("copies", "0;2,3", "00 ; 02 , 3", "00;02,3");
    same("tensor-split", "1,2.50", "1.0, 2.5", "1.0,2.5");
    same("stage-layers", "02,3", " 2, 03 ", "2,03");
    same("batch-draft-tokens", "04,0", "4, 00", "4,00");
    same("post-thinking-sampler", "temp=0.50,top_k=8", "top_k=08, temp=5e-1", "top_k=08,temp=5e-1");
    same("post-thinking-sampler", "temp=1\ntop_p=0.5", "temp=1.0 \n top_p=0.50",
         "temp=1.0\ntop_p=0.50");
    const auto& sampler = catalog.options.at("post-thinking-sampler");
    require(!sampler.equivalent("top_k=0,temp=0", "top_k=0") &&
                !sampler.equivalent("temp=0\ntop_p=0", "top_p=0\ntemp=0") &&
                !sampler.equivalent("temp=nan", "temp=NaN"),
            "Sampler comparison lost an explicit override or a repeated flag");
    same("control-vector-layer-range", "2 4", "02   4", "02   4");
    require(!catalog.options.at("copies").equivalent("0;2,3", "0,2;3") &&
                !catalog.options.at("devices").equivalent("1,2", "2,1") &&
                !catalog.options.at("stage-layers").equivalent("2,", "2") &&
                !catalog.options.at("tensor-split").equivalent("1,2", "1, 2") &&
                !catalog.options.at("batch-draft-tokens").equivalent("01,16", "1,16") &&
                !catalog.options.at("top-p").equivalent("nan", "NaN") &&
                region.argument(catalog.options.at("devices"), "1 2, 3") == "1 2,3" &&
                region.argument(catalog.options.at("lora"), "a, b") == "a, b",
            "A malformed number, different grouping or path compared equal");
    Profile adapters;
    adapters.values     = {{"lora", "a.gguf\nb.gguf"}, {"lora-scaled", "c.gguf:0.5"}};
    const auto original = adapters;
    adapters.order      = {"lora", "unused", "lora", "lora-scaled"};
    require(!adapters.changes(catalog, original).count(), "Stale slots counted as edits");
    adapters.order  = {"lora", "lora-scaled", "lora"};
    const auto diff = adapters.changes(catalog, original);
    require(diff.count() == 1 && diff.keys.empty() && diff.currentOrder == adapters.order &&
                adapters.argv(catalog) != original.argv(catalog),
            "Missed interleaved adapter IDs");
    adapters.values["lora"] = "a.gguf";
    require(adapters.changes(catalog, original).count() == 1,
            "Removing one repetition also reported a reorder");

    auto& saved  = state.profiles.at(state.active);
    saved        = {};
    saved.values = {{"top-p", "0.9"}, {"port", "9100"}};
    p            = saved;
    p.order      = {"top-p", "port"};
    require(!state.dirty(catalog) && !p.changes(catalog, saved, Profile::Compare::Running).count(),
            "Moving a port relative to a sampler changed the launch");
    saved.values     = {{"lora", "a.gguf\nb.gguf"},
                        {"lora-scaled", "c.gguf:0.5"},
                        {"port", "9100"},
                        {"control-vector", "a.vec"},
                        {"control-vector-scaled", "b.vec:0.5"}};
    saved.order      = {"control-vector", "control-vector-scaled", "lora", "lora-scaled", "lora"};
    p                = saved;
    p.order          = {"port", "control-vector-scaled", "control-vector", "lora", "lora-scaled"};
    p.values["lora"] = "a.gguf";
    state.revertOption(catalog, "lora");
    edits = state.changes(catalog);
    require(edits.count() == 1 &&
                edits.currentOrder == Strings{"control-vector-scaled", "control-vector"},
            "Reverting a removed adapter changed another list");
    state.revertOrder(catalog, edits.savedOrder);
    require(!state.dirty(catalog), "Failed to restore vector order");
    p.values.erase("lora-scaled");
    p.order.clear();
    state.revertOption(catalog, "lora-scaled");
    require(!state.dirty(catalog) && p.argv(catalog) == saved.argv(catalog),
            "Lost the scale slot on restoring an adapter");
    saved.values = {{"no-ngram-table", "on"}};
    saved.order.clear();
    p.values = {{"ngram-table", "test.table"}};
    state.revertOption(catalog, "no-ngram-table");
    require(!state.dirty(catalog) && p.argv(catalog) == Strings{"--no-ngram-table"},
            "Restored a conflicting pair of table options");
    saved.values = {{"post-thinking", "off"}, {"post-thinking-top-p", "0.5"}};
    p            = saved;
    p.order      = {"post-thinking-top-p", "post-thinking"};
    require(state.changes(catalog).count() == 1, "Lost sampler reset order");
    saved.values = {{"vision", "off"}, {"vision-cpu", "on"}};
    p            = saved;
    p.order      = {"vision-cpu", "vision"};
    require(state.changes(catalog).count() == 1, "Lost vision CPU override order");
}

void checkPalette() {
    auto luminance = [](Ink rgb) {
        double sum = .05;
        for (auto weight : {.0722, .7152, .2126}) {
            double c = (rgb % 256) / 255.;
            sum += weight * (c < .04045 ? c / 12.92 : std::pow((c + .055) / 1.055, 2.4));
            rgb /= 256;
        }
        return sum;
    };
    auto visible = [&](Ink a, Ink b, double ratio) {
        auto x = luminance(a), y = luminance(b);
        return std::max(x, y) >= ratio * std::min(x, y);
    };
    Palette p;
    for (bool dark : {false, true}) {
        for (bool high : {false, true}) {
            Appearance source;
            source.contrast = high;
            p.apply(dark, source);
            require(p.accent == p.text, "Missing OS accent invented a colour");
            for (Ink color : {0, 0xffffff, 0x008f82, 0x48cb97, 0x3584e4, 0xff2288, 0x11ff00,
                              0x101010, 0x7237ac, 0xffbe44, 0xe7e7e7}) {
                source.accent = color;
                p.apply(dark, source);
                require(visible(p.accent, p.panel, 3) && visible(p.accent, p.onAccent, 4.5) &&
                            visible(p.button, p.buttonText, 4.5) &&
                            visible(p.selection, p.text, 4.5),
                        "Unreadable selection or button");
                for (auto surface : {p.panel, p.back, p.side, p.raised, p.tint, p.edited, p.well})
                    require(visible(p.link, surface, 4.5), "Unreadable accent text");
                if (!high && (color == (dark ? 0xffffff : 0) || color == 0x3584e4))
                    require(p.accent == color, "Readable system accent changed");
            }
        }
    }
    Appearance system;
    system.contrast = true;
    system.colors =
        ContrastColors{0x141d2a, 0xffefdc, 0x040608, 0xefffff, 0xf0cd75, 0x161100, 0x98f6ff};
    p.apply(true, system, true);
    require(p.panel == 0x141d2a && p.text == 0xffefdc && p.button == 0x040608 &&
                p.buttonText == 0xefffff && p.accent == 0xf0cd75 && p.onAccent == 0x161100 &&
                p.link == 0x98f6ff,
            "The application neutral override replaced forced system colours");
}

void exercise(const fs::path& dir, const fs::path& self, const string& shots,
              const fs::path& archive) {
    exerciseText();
    exerciseLauncher(dir / "desktop updates");
    require(selectLanguage({"pl_PL.UTF-8", "zh-Hant-CN", "ja-JP"}) == "ja" &&
                selectLanguage({"zh-TW", "pt-BR"}) == "pt" &&
                selectLanguage({"zh_HK", "de-CH"}) == "de" &&
                selectLanguage({"zh-Hans-HK", "ja"}) == "zh" &&
                selectLanguage({"ru_RU.UTF-8", "en"}) == "ru" &&
                selectLanguage({"pl", "zh-MO"}) == "en",
            "Wrong interface language or Chinese script");
#ifdef __linux__
    // LC_TIME can include the weekday or the ordinal day in a short date.
    // The catalog must show the same date as a local timestamp at noon.
    std::tm leapDay{};
    leapDay.tm_year  = 2024 - 1900;
    leapDay.tm_mon   = 1;
    leapDay.tm_mday  = 29;
    leapDay.tm_hour  = 12;
    leapDay.tm_isdst = -1;
    const auto noon  = std::mktime(&leapDay);
    require(regionalTimestamp(noon).starts_with(regionalDate("2024-02-29") + " "),
            "Publication date disagrees with local calendar on leap day");
#endif
    RegionalFormats regional;
    regional.separator = " ";
    regional.groups    = {3};
    require(regional.number(UINT64_MAX) == "18 446 744 073 709 551 615",
            "Lost precision or narrow space in a localized integer");
    regional.separator = ",";
    regional.groups    = {3, 2};
    require(regional.number(12345678) == "1,23,45,678", "Secondary group size");
    regional.groups = {3, 0};
    require(regional.number(12345678) == "12345,678", "Grouping stop");
    regional.groups.clear();
    require(regional.number(12345678) == "12345678", "Missing grouping rule");
    require(regional.elapsed(0) == "00:00:00" && regional.elapsed(97564) == "27:06:04",
            "Elapsed time wrapped at midnight");
    regional.afterHours   = "時";
    regional.afterMinutes = "分";
    regional.afterSeconds = "秒";
    require(regional.elapsed(34496) == "09時34分56秒", "Lost duration units");
    regional.percentSuffix = " %";
    require(regional.percent(85) == "85 %", "Missing percent space");
    regional.percentPrefix = "%";
    regional.percentSuffix.clear();
    require(regional.percent(85) == "%85", "Percent position");
    require(newerRelease("ninfer-serve 2026-12-29.9+build", "2026-12-29.10") &&
                !newerRelease("ninfer-serve 2026-12-29.11+build", "2026-12-29.9"),
            "Release ordering");
    for (string extension : {".7z", ".tar.zst"}) {
        auto file = "ninfer-0123456789ab" + extension;
        auto hash = string(64, 'a');
        require(archiveParts(file, {{file, hash}}).front().first == file &&
                    archiveParts(file, {{file + ".001", hash}}).front().first == file + ".001" &&
                    archiveParts(file, {{file + ".002", hash}, {file + ".001", hash}}).size() == 2,
                "Archive layout");
        rejects([&] { archiveParts(file, {{file, hash}, {file + ".002", hash}}); });
        rejects([&] { archiveParts(file, {{file + ".002", hash}}); });
        rejects([&] { archiveParts(file, {{file + ".001", hash}, {file, hash}}); });
    }
    Catalog catalog;
    require(!catalog.models.empty() && !catalog.routes.empty(), "Missing catalog");
    resetProfiles(dir, catalog);
    compareProfiles(dir, catalog);
    resumeDraft(dir, catalog);
    require(wrapText("GPU 使用量。", textWidth("GPU 使用量", 13) + 1, 13, false) ==
                Strings{"GPU 使用", "量。"},
            "Mixed text left the GPU name or final punctuation on a separate line");
    require(wrapText("GPU メモリの上限", textWidth("GPU メモリ", 13) + 1, 13, false) ==
                Strings{"GPU メモリ", "の上限"},
            "Kana did not wrap after a Latin name");
    for (const auto& [key, opt] : catalog.options) {
        require(opt.hint.size() == 8 && opt.details.size() == 8 && !opt.help.empty(),
                "Missing option help for " + key);
        for (const auto& hint : opt.hint) {
            const auto lines = wrapText(hint, 582, 13, false, 3);
            require(!lines.empty() && lines.size() <= 2,
                    "Editor hint does not fit: " + key + " " + hint);
        }
    }
    {
        ModelInfo info;
        auto initial = [&](string key, const Args& args = {}) {
            return info.baseline(catalog.options.at(key), args);
        };
        require(initial("max-pending-requests") == "16" &&
                    initial("max-pending-requests", {{"max-concurrency", "32"}}) == "32" &&
                    initial("kv-lease-growth", {{"max-concurrency", "8"}}) == "off" &&
                    initial("kv-lease-growth", {{"max-concurrency", "9"}}) == "on" &&
                    initial("kv-lease-growth", {{"max-concurrency", "auto"}}).empty() &&
                    initial("prefill-stall-budget-ms", {{"max-concurrency", "9"}}) == "round" &&
                    initial("ngram-ram-mib", {{"ngram-residency", "ram-hot"}}) == "4096",
                "Computed server defaults");
        require(initial("cache-taps-per-request", {{"host-cache-mib", "0"}}) == "2" &&
                    initial("cache-taps-per-request", {{"host-cache-mib", "auto"}}) == "8" &&
                    initial("cache-tap-ladder", {{"prefill-chunk", "8192"}}) == "16384" &&
                    initial("cache-tap-min-gap", {{"prefill-chunk", "8192"}}) == "8192",
                "Hybrid cache defaults");
        for (auto name :
             {"model-id", "stage-layers", "spec", "post-thinking-temperature", "prefill-chunk",
              "kv-capacity", "request-log-jsonl", "draft-tree", "seed", "cuda-graph"})
            require(initial(name).empty(), string("Prose entered a field for ") + name);
        for (const auto& [key, option] : catalog.options) {
            if (option.base.empty() || option.kind == "flag") continue;
            Profile sample;
            sample.values[key] = option.base;
            sample.argv(catalog, true);
        }
        Profile sample;
        sample.values = {{"default-reasoning-effort", "xhigh"},
                         {"model-id", "auto"},
                         {"expert-residency", "host"},
                         {"prefill-tail", "full"}};
        auto args     = sample.argv(catalog, true);
        for (auto token : {"xhigh", "auto", "host", "full"})
            require(std::find(args.begin(), args.end(), token) != args.end(),
                    "Missing literal argument");
        sample.values["default-reasoning-effort"] = "Very high";
        rejects([&] { sample.argv(catalog, true); });
    }
    const auto& seed      = catalog.options.at("seed");
    const auto& frequency = catalog.options.at("frequency-penalty");
    regional.groups       = {3, 2};
    regional.decimal      = ".";
    require(regional.argument(seed, "1,23,45,678") == "12345678" &&
                regional.argument(seed, "123,45,678") != "12345678",
            "Grouped paste");
    regional.separator = " ";
    regional.groups    = {3};
    regional.decimal   = ",";
    require(regional.display(seed, "18446744073709551615") == "18 446 744 073 709 551 615" &&
                regional.argument(seed, "18 446 744 073 709 551 615") == "18446744073709551615" &&
                regional.argument(seed, "12 34") != "1234",
            "Localized seed");
    require(regional.display(frequency, "-0.0123400e-3") == "-0,0123400e-3" &&
                regional.argument(frequency, "-0,0123400e-3") == "-0.0123400e-3",
            "Decimal fidelity");
    regional.separator = ".";
    require(regional.argument(frequency, "-1.234,500") == "-1234.500" &&
                regional.argument(frequency, "1.234") == "1.234" &&
                regional.argument(seed, "1.234") == "1234",
            "Decimal or grouping");
    for (string field : {"host", "api-key", "port", "stats-port", "device", "lora-scaled", "config",
                         "post-thinking-sampler", "devices", "batch-draft-tokens"}) {
        const auto& opt = catalog.options.at(field);
        for (string raw : {"1.234", "12000", "1,25", "0,1,2", "d:/v1.0/model:0.9"})
            require(regional.display(opt, raw) == raw && regional.argument(opt, raw) == raw,
                    "Unexpected number conversion for --" + field);
    }
    for (const auto& [key, good, bad] : std::vector<std::tuple<string, string, string>>{
             {"batch-draft-tokens", "15,0", "0,16"},
             {"stage-layers", "1,24", "1,0"},
             {"tensor-split", "0,1.5", "0,0"},
             {"tensor-split", "1,2", "1,nan"},
             {"post-thinking-sampler", "top_k=64,temp=0,top_p=1", "top_k=65"},
             {"post-thinking-sampler", "min_p=0,presence=-1,frequency=0.2", "top_p=1.1"},
             {"post-thinking-sampler", "top_k=0", "frequency=inf"}}) {
        Profile p;
        p.values[key] = good;
        require(p.argv(catalog) == Strings{"--" + key, good}, "Changed --" + key);
        p.values[key] = bad;
        try {
            p.argv(catalog);
            throw std::logic_error("Accepted invalid --" + key);
        } catch (const OptionError& error) {
            require(error.key == key && error.reason &&
                        string(error.what()).find(bad) == string::npos,
                    "Expected a specific option error without input text for --" + key);
        }
    }
    Profile typed;
    const auto& step = catalog.options.at("progress-anchor-tokens");
    require(step.base.empty() && typed.argv(catalog).empty(),
            "Leave the progress interval to the selected cache");
    for (auto value : {"0", "2048"}) {
        Profile explicitInterval;
        explicitInterval.values["long-anchor-spacing"] = value;
        require(explicitInterval.argv(catalog) == Strings{"--long-anchor-spacing", value},
                "Preserve explicit message spacing without selecting another cache");
        explicitInterval.values.clear();
        explicitInterval.values["progress-anchor-tokens"] = value;
        require(explicitInterval.argv(catalog) == Strings{"--progress-anchor-tokens", value},
                "Preserve the explicit interval without selecting another cache");
    }
    require(typed.validNumber(step, "0") && !typed.validNumber(step, "1") &&
                !typed.validNumber(step, "255") && typed.validNumber(step, "256") &&
                typed.limits(step).starts_with("0 / 256–"),
            "Progress anchor interval must be disabled or at least 256");
    for (auto [key, val] : Args{{"seed", "18446744073709551616"},
                                {"expert-route-bias", "-0.1"},
                                {"temperature", "-1"},
                                {"post-thinking-temperature", "-1"},
                                {"loop-cd-omega", "nan"},
                                {"loop-halt-threshold", "0.999999999"},
                                {"draft-min-joint-p", "1.1"},
                                {"draft-min-p", "P"},
                                {"draft-confidence", "C"},
                                {"expert-dma-share", "2"},
                                {"mtp-attention-window", "1.3"},
                                {"gpu-clock-floor", "1.5"},
                                {"decision-max-cot-share", "-1"},
                                {"draft-tree", "32"},
                                {"prefill-chunk", "129"},
                                {"lookup-draft-tokens", "128"},
                                {"peer-prefill-span-chunks", "9"},
                                {"pending-timeout-ms", "0"},
                                {"max-request-mib", "0"}}) {
        typed.values = {{key, val}};
        rejects([&] { typed.argv(catalog); });
    }
    typed.values = {{"seed", "18446744073709551615"}, {"top-p", "0.750"},
                    {"loop-cd-omega", "-1.25"},       {"loop-halt-threshold", "0.99"},
                    {"expert-dma-share", "auto"},     {"decision-max-cot-share", "off"},
                    {"mtp-attention-window", "auto"}, {"prefill-tail", "full"}};
    typed.argv(catalog);
    typed.export_to(catalog, dir / "numeric.ini");
    Profile roundTrip;
    roundTrip.import(catalog, dir / "numeric.ini");
    require(roundTrip == typed, "INI changed numeric argument syntax");
    Inventory cards{13000,
                    {{12, "NVIDIA GeForce RTX 5090", 120},
                     {1, "Old card", 52},
                     {2, "NVIDIA GeForce RTX 3090", 86},
                     {0, "NVIDIA Tesla P40", 61}}};
    auto supported = compatibleDevices(cards, {}, "auto");
    require(supported.devices.size() == 3 && supported.devices[0].ordinal == 0 &&
                supported.devices[1].ordinal == 2 && supported.devices[2].ordinal == 12,
            "CUDA ordering and filter");
    require(compatibleDevices(cards, {}, "12").devices.size() == 2 &&
                compatibleDevices(cards, {}, "13").devices.front().ordinal == 2,
            "Forced backend");
    auto older   = cards;
    older.driver = 12090;
    require(compatibleDevices(older, {}, "13").devices.empty() &&
                compatibleDevices(older, {}, "auto").devices.size() == 2,
            "Driver compatibility");
    auto rootDir = dir / "portable";
    auto backend = rootDir / "backends" / "cuda12";
    fs::create_directories(backend);
#ifdef _WIN32
    atomic_write(backend / "ninfer-runtime.dll", "fixture");
#else
    atomic_write(backend / "libninfer-runtime.so", "fixture");
#endif
    require(compatibleDevices(cards, rootDir, "auto").devices.empty(), "Missing manifest");
    atomic_write(backend / "architectures.txt", "86 89");
    auto subset = compatibleDevices(cards, rootDir, "auto");
    require(subset.devices.size() == 1 && subset.devices[0].ordinal == 2, "Packaged architectures");
    require(compatibleDevices(cards, rootDir, "13").devices.empty(), "Missing runtime");
    State state(dir);
    auto& p     = state.draft;
    p.model     = utf8(dir / "fixture.ninfer");
    p.values    = {{"thinking", "off"}, {"no-ngram-table", "on"}, {"max-concurrency", "8"},
                   {"port", "65535"},   {"api-key", "test-only"}, {"admin-token", "other-secret"}};
    auto masked = p.argv(catalog, true);
    for (auto k : {"--no-thinking", "--no-ngram-table", "<redacted>"})
        require(std::count(masked.begin(), masked.end(), k) > 0, k);
    require(std::find(masked.begin(), masked.end(), "test-only") == masked.end(),
            "Secret in preview");
    for (auto value : {"0", "65536", "1.5", "8080 "})
        rejects([&] {
            auto copy           = p;
            copy.values["port"] = value;
            copy.argv(catalog);
        });
    for (auto value : {"auto", "1", "64"}) {
        auto copy                      = p;
        copy.values["max-concurrency"] = value;
        copy.argv(catalog);
    }
    rejects([&] {
        auto copy                      = p;
        copy.values["max-concurrency"] = "65";
        copy.argv(catalog);
    });
    rejects([&] {
        auto copy                  = p;
        copy.values["ngram-table"] = "table";
        copy.argv(catalog);
    });
    require(endpoint({{"host", "::"}, {"stats-port", "9100"}}, true) == "http://[::1]:9100",
            "IPv6 URL");
    require(listener({{"host", "0.0.0.0"}}) == "0.0.0.0:8080" &&
                endpoint({{"host", "0.0.0.0"}}) == "http://127.0.0.1:8080" &&
                endpoint({{"host", "fe80::a%en0"}}) == "http://[fe80::a%25en0]:8080",
            "Listener vs client");
    require(endpoint({{"host", "user@localhost"}}).empty() &&
                endpoint({{"port", "08080"}, {"stats-port", "8080"}}).empty() &&
                endpoint({{"port", "65536"}}).empty() && endpoint({{"host", ":::"}}).empty(),
            "Invalid address");
    require(routeUrl("/{response}", "  ").empty() && routeUrl("/{response}", "a/b").empty() &&
                routeUrl("/{slot}?action=save", "-1").empty() &&
                routeUrl("/{slot}?action=save", "0") == "/0?action=save" &&
                routeUrl("/{model}", "a/b?") == "/a%2Fb%3F",
            "Route arguments");
    for (string flag : {"admin-token", "slot-save-path", "model-suspend", "webui-mcp-proxy"})
        require(!routeBlock({}, flag).empty() && routeBlock({{flag, "on"}}, flag).empty(),
                "Availability: " + flag);
    require(!routeBlock({{"webui", "off"}}, "webui").empty() &&
                !routeBlock({}, "unsupported").empty(),
            "Disabled actions");
    auto logFile = dir / "events.jsonl";
    string event =
        R"({"artifact_type":"ninfer_serve_request_log","event":"request_done","request":{"request_id":123},"result":{"prompt_tokens":12,"completion_tokens":9,"secret":"omit"}})";
    atomic_write(logFile, string(140000, 'x') + "\n" + event + "\n{bad}\n" +
                              R"({"artifact_type":"ninfer_serve_request_log","event":"omit"})" +
                              "\n" + event);
    auto events = requestEvents(logFile);
    require(events.size() == 1 && events[0].find("#123") != string::npos &&
                events[0].find("omit") == string::npos,
            "Request log tail");
    state.theme    = "dark";
    state.language = "ru";
    state.server   = dir;
    state.store("Local 1");
    State loaded(dir);
    require(!state.dirty(catalog) && loaded.theme == "dark" && loaded.language == "ru" &&
                loaded.active == "Local 1" && loaded.server == dir,
            "Preferences");
    auto stored     = Json::parse(std::ifstream(dir / "settings.json"));
    const auto& row = stored.at("profiles").at("Local 1");
    require(loaded.draft.missingKey() == "api-key" &&
                loaded.draft.values.at("admin-token").empty() &&
                !row.at("args").contains("api-key") && !row.at("args").contains("admin-token") &&
                stored.dump().find("test-only") == string::npos &&
                stored.dump().find("other-secret") == string::npos,
            "Persisted credentials");
    require(loaded.draft.argv(catalog, true) == masked, "Session markers lost in preview");
    rejects([&] { loaded.draft.argv(catalog); });
    auto session              = loaded.draft;
    session.values["api-key"] = "test-only";
    require(session.missingKey() == "admin-token", "Second key not required");
    rejects([&] { session.argv(catalog); });
    session.values["admin-token"] = "other-secret";
    require(session.argv(catalog) == p.argv(catalog), "Session values changed the launch");
    session.values["api-key"] = "test-only\ninvalid";
    try {
        session.argv(catalog);
        throw std::logic_error("Multiline session value accepted");
    } catch (const std::runtime_error& error) {
        require(string(error.what()).find("test-only") == string::npos, "Session value in error");
    }
    {
        const auto folder = dir / "profile changes";
        State prefs(folder);
        prefs.draft = p;
        prefs.store("Serving");
        prefs.draft.values["port"] = "9090";
        fs::create_directory(folder / "settings.json.tmp");
        rejects([&] { prefs.activate("New", true, true); });
        require(prefs.active == "Serving" && prefs.dirty(catalog) &&
                    !prefs.profiles.contains("New") &&
                    State(folder).draft.values.at("port") == "65535",
                "Failed write lost the active draft or changed the saved profile");
        fs::remove(folder / "settings.json.tmp");
        prefs.activate("New", true, true);
        State reopened(folder);
        require(reopened.active == "New" && reopened.draft == Profile{} &&
                    reopened.profiles.at("Serving").values.at("port") == "9090" &&
                    reopened.profiles.at("Serving").values.at("api-key").empty() &&
                    reopened.profiles.at("Serving").values.at("admin-token").empty(),
                "Profile switch did not commit both selections without credentials");
        reopened.draft.values["port"] = "8888";
        reopened.activate("Serving", false, false);
        require(State(folder).profiles.at("New") == Profile{}, "Discarded draft was saved");
    }
    auto ini = dir / "config.ini";
    p.export_to(catalog, ini);
    Profile imported;
    imported.import(catalog, ini);
    auto withoutKeys = loaded.draft;
    withoutKeys.values.erase("api-key");
    withoutKeys.values.erase("admin-token");
    require(imported == withoutKeys, "INI round trip");
    loaded.draft.export_to(catalog, dir / "session.ini");
    imported.import(catalog, dir / "session.ini");
    require(imported == withoutKeys, "Session prompts leaked into INI");
    atomic_write(dir / "incomplete.json", R"({"api-key":"test-only)");
    try {
        imported.import(catalog, dir / "incomplete.json");
        throw std::logic_error("Accepted incomplete JSON");
    } catch (const std::invalid_argument& e) {
        require(string(e.what()).find("test-only") == string::npos &&
                    string(e.what()).find("incomplete.json") != string::npos &&
                    imported == withoutKeys,
                "Invalid JSON exposed a session value or changed the draft");
    }
    atomic_write(dir / "options.json", R"({"port":9001,"thinking":false})");
    imported.import(catalog, dir / "options.json");
    require(imported.values.at("thinking") == "off" && imported.values.at("port") == "9001",
            "JSON options");
    Profile layered;
    layered.values["config"] = utf8(dir / "options.json");
    require(layered.resolve(catalog, true).effective.values.at("port") == "9001", "Config network");
    layered.values["port"] = "9100";
    require(layered.resolve(catalog, true).effective.values.at("port") == "9100",
            "Network precedence");
    atomic_write(dir / "gpu.ini", "device-profile = startup\ndevice = 2\ndevice-profile-path = "
                                  "custom.json\ncuda-backend = 12\n");
    layered.values["config"] += "\n" + utf8(dir / "gpu.ini");
    auto settings = layered.resolve(catalog, true).effective.values;
    require(settings.at("device-profile") == "startup" && settings.at("device") == "2" &&
                settings.at("device-profile-path") == "custom.json" &&
                settings.at("cuda-backend") == "12",
            "GPU configuration layers");
    layered.values["device-profile"] = "off";
    layered.values["devices"]        = "2,0";
    settings                         = layered.resolve(catalog, true).effective.values;
    require(settings.at("device-profile") == "off" && !settings.contains("device"),
            "GPU overrides");
    {
        auto folder = dir / path("Профиль A");
        atomic_write(folder / "base.ini",
                     "model = original.ninfer\nlora = stale.gguf\nlora = old.gguf\n"
                     "ngram-table = old.table\ndevice = 1\nport = 9000\napi-key = config-private\n"
                     "spec = dspine\ndraft-model = old.ninfer\ndraft-tokens = 5\n");
        atomic_write(
            folder / "overrides.json",
            R"({"artifact":"Модель 7.ninfer","lora-scaled":"first.gguf:0.9","port":9999,"no-ngram-table":true,"devices":"2,3","control-vector":"move.gguf","control-vector-layer-range":"2  4"})");
        Profile draft;
        draft.directory = folder;
        draft.values    = {{"config", "base.ini\noverrides.json"},
                           {"port", "9500"},
                           {"spec", "none"},
                           {"stats-port", "9999"}};
        auto resolved   = draft.resolve(catalog, true);
        require(resolved.inheritedSources.at("port").ends_with("overrides.json") &&
                    resolved.effective.lanes() == 64,
                "Superseded draft settings constrained the profile");
        require(catalog.options.at("top-p").equivalent("0.90", "0.9") &&
                    !seed.equivalent("18446744073709551614", "18446744073709551615"),
                "Typed override comparison");
        const auto& merged = resolved.effective;
        require(
            merged.model == "Модель 7.ninfer" && resolved.modelSource == "overrides.json" &&
                resolved.inherited.at("port") == "9999" && !resolved.sources.contains("port") &&
                merged.values.at("port") == "9500" && merged.values.at("stats-port") == "9999" &&
                merged.values.at("devices") == "2,3" && !merged.values.contains("device") &&
                merged.values.at("control-vector-layer-range") == "2 4" &&
                merged.values.contains("no-ngram-table") &&
                !merged.values.contains("ngram-table") && !merged.values.contains("lora") &&
                merged.values.at("lora-scaled") == "first.gguf:0.9" &&
                !merged.values.contains("draft-model") && !merged.values.contains("draft-tokens"),
            "Layer precedence, conflicts and grouped replacements");
        require(merged.values.at("api-key") == "set" && resolved.inherited.at("api-key") == "set" &&
                    draft.resolve(catalog).effective.values.at("api-key") == "config-private",
                "Configuration key masking");
        atomic_write(folder / "first.gguf", "first");
        atomic_write(folder / "old.gguf", "old");
        auto expanded = merged.absolute(catalog);
        require(in_use(expanded, folder / "first.gguf") && !in_use(expanded, folder / "old.gguf"),
                "Inactive adapter required a restart");
        draft.export_to(catalog, dir / "combined.ini");
        Profile combined;
        combined.import(catalog, dir / "combined.ini");
        expanded.values.erase("api-key");
        require(combined.values == expanded.values &&
                    combined.model == utf8(folder / path("Модель 7.ninfer")),
                "Portable flattened profile");
        {
            const auto file = folder / "sampling.ini";
            atomic_write(file,
                         "model = base.ninfer\npost-thinking-sampler = temp=0.7\n"
                         "post-thinking-top-k = 4\npost-thinking-sampler = top_k=0,min_p=0\n");
            Profile sampling, linkedProfile;
            sampling.import(catalog, file);
            linkedProfile.values["config"] = utf8(file);
            const auto initial             = sampling.argv(catalog);
            require(initial == Strings{"base.ninfer", "--post-thinking-sampler", "temp=0.7",
                                       "--post-thinking-top-k", "4", "--post-thinking-sampler",
                                       "top_k=0,min_p=0"} &&
                        linkedProfile.resolve(catalog).effective.values == sampling.values,
                    "Repeated answer settings changed on import");
            sampling.export_to(catalog, file);
            sampling.import(catalog, file);
            auto exported    = initial;
            exported.front() = utf8(folder / "base.ninfer");
            require(sampling.argv(catalog) == exported, "Answer settings lost order on export");
            atomic_write(file, "post-thinking-sampler = top_k=65\n");
            for (bool linked : {true, false}) {
                try {
                    if (linked)
                        linkedProfile.resolve(catalog, true);
                    else
                        sampling.import(catalog, file);
                    throw std::logic_error("Accepted a bad sampler in a configuration file");
                } catch (const OptionError& e) {
                    require(e.key == "post-thinking-sampler" && e.reason &&
                                sampling.argv(catalog) == exported,
                            "Import changed the draft or lost the offending option");
                }
            }
        }
        auto repeated = folder / "vision.ini";
        Profile fromFile, importedVision;
        fromFile.values["config"] = utf8(repeated);
        atomic_write(repeated, "model = base.ninfer\nvision-cpu = true\nvision-cpu = false\n");
        importedVision.import(catalog, repeated);
        auto enabled = fromFile.resolve(catalog, true);
        require(importedVision.argv(catalog) ==
                        Strings{"base.ninfer", "--vision", "--no-vision-cpu"} &&
                    enabled.effective.values == importedVision.values &&
                    enabled.inherited == importedVision.values &&
                    enabled.sources.at("vision") == utf8(repeated) &&
                    enabled.inheritedSources.at("vision") == utf8(repeated),
                "Turning off CPU placement lost implicit Vision or its source");
        atomic_write(
            repeated,
            "model = base.ninfer\nvision-cpu = true\nvision = false\nvision-cpu = false\n");
        importedVision.import(catalog, repeated);
        require(importedVision.vision().enabledBy.empty() &&
                    fromFile.resolve(catalog).effective.vision().enabledBy.empty(),
                "Repeated CPU switch overrode an explicit Vision disable");
        atomic_write(folder / "mixed.ini",
                     "model = base.ninfer\nlora-scaled = first.gguf:1\nlora = second.gguf\n"
                     "lora-scaled = third.gguf:0.6\nmodel-id = \"  name  \"\n");
        Profile mixed;
        mixed.import(catalog, folder / "mixed.ini");
        State prefs(dir / "layers");
        prefs.draft = mixed;
        prefs.store("mixed");
        auto reopened = State(prefs.root).draft;
        require(reopened.directory == folder &&
                    reopened.argv(catalog) == Strings{"base.ninfer", "--lora-scaled",
                                                      "first.gguf:1", "--lora", "second.gguf",
                                                      "--lora-scaled", "third.gguf:0.6",
                                                      "--model-id", "  name  "},
                "Interleaved LoRA IDs after save");
        auto withFile             = reopened;
        withFile.values["config"] = "mixed.ini";
        auto pinned               = [&](const string& key) {
            auto preview = withFile.resolve(catalog, true);
            return preview.pinned(catalog.options.at(key), withFile.values.at(key),
                                  preview.inherited.at(key));
        };
        require(pinned("lora") && pinned("lora-scaled"), "Equal adapter list was not pinned");
        withFile.order.clear();
        require(!pinned("lora") && !pinned("lora-scaled") && pinned("model-id"),
                "Interleaved adapter order confused with inherited order");
        reopened.export_to(catalog, dir / "mixed.ini");
        combined.import(catalog, dir / "mixed.ini");
        require(combined.argv(catalog) == mixed.absolute(catalog).argv(catalog),
                "INI moved adapter IDs");
        mixed.values["model-id"] = "false";
        rejects([&] { mixed.export_to(catalog, dir / "mixed.ini"); });
        combined.import(catalog, dir / "mixed.ini");
        require(combined.values.at("model-id") == "  name  ",
                "Invalid export overwrote a good file");
        draft.values.erase("port");
        auto byPort = draft.resolve(catalog).effective;
        require(!byPort.values.contains("port") && byPort.values.at("stats-port") == "9999",
                "Later stats port conflicted with an earlier listener");
        auto adapters = reopened.bindings(catalog, folder);
        require(adapters.size() == 3 && adapters[0].file == "first.gguf" &&
                    adapters[1].file == "second.gguf" && adapters[2].file == "third.gguf",
                "Adapter ID order changed in the preview");
        atomic_write(folder / "table.ini",
                     "model = folder/base.ninfer\nno-ngram-table = true\nngram-table = "
                     "selected.table\nport = 9000\nmax-context = 2048\n");
        Profile narrow;
        narrow.directory = folder;
        narrow.values = {{"config", "table.ini"}, {"stats-port", "8080"}, {"kv-capacity", "4096"}};
        auto resolvedTable = narrow.resolve(catalog).effective;
        require(resolvedTable.absolute(catalog).model == utf8(folder / "folder/base.ninfer") &&
                    resolvedTable.values.at("ngram-table") == "selected.table" &&
                    !resolvedTable.values.contains("no-ngram-table") &&
                    resolvedTable.values.at("stats-port") == "8080",
                "Later table assignment or config-dependent defaults lost");
        rejects([&] { narrow.export_to(catalog, folder / "table.ini"); });
        narrow.export_to(catalog, dir / "table-export.ini");
        combined.import(catalog, dir / "table-export.ini");
        require(combined.values.at("ngram-table") == utf8(folder / "selected.table"),
                "Table export");
        draft.values["port"] = "9999";
        rejects([&] { draft.resolve(catalog); });
    }
    atomic_write(dir / "abc", "abc");
    file_io(1, dir / "abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    rejects([&] { file_io(1, dir / "abc", string(64, '0')); });
    size_t recipes = 0;
    for (const auto& file :
         fs::directory_iterator(path(CATALOG_FILE).parent_path().parent_path() / "configs")) {
        if (file.path().extension() != ".ini") continue;
        ++recipes;
        Profile recipe;
        recipe.directory        = file.path().parent_path().parent_path();
        recipe.values["config"] = utf8(file.path());
        auto linked             = recipe.resolve(catalog).effective;
        Profile editable;
        editable.import(catalog, file.path());
        editable.directory = recipe.directory;
        require(editable.resolve(catalog).effective == linked,
                "Import changed " + utf8(file.path()));
    }
    require(recipes > 0, "Missing launch configurations");
    std::ifstream catalog_file(CATALOG_FILE, std::ios::binary);
    string text((std::istreambuf_iterator<char>(catalog_file)), {});
    std::cerr << "Package recovery\n";
    exerciseRecovery(dir / "recovery", self);
    metadataTests(dir / "metadata", text);
    auto parsed = Json::parse(text);
    Catalog remote;
    remote.setModels(std::move(parsed));
    require(remote.models == catalog.models, "Catalog mismatch");
    std::pair<string, size_t> previous;
    for (auto i : catalog.newest) {
        auto& link = catalog.links(catalog.models[i]);
        std::pair current{link.published, link.sequence};
        require(!current.first.empty() && !link.family.empty() &&
                    (previous.first.empty() || current < previous),
                "Missing publication metadata or wrong order");
        previous = current;
    }
    require(digestText(text) == catalog.catalogDigest, "Embedded catalog hash");
    auto data     = Json::parse(text);
    auto sample   = data.at("artifacts").front();
    auto other    = sample;
    other["id"]   = "second";
    other["file"] = "second.ninfer";
    Json day      = {{"id", sample.at("id")}, {"date", "2026-02-28"}, {"family", "Qwen3.8"}};
    Json pair     = {{"schema", 1},
                     {"artifacts", Json::array({sample, other})},
                     {"links", Json::object()},
                     {"tables", Json::object()},
                     {"published", Json::array({day})}};
    Catalog sorted;
    rejects([&] { sorted.setModels(pair); });
    pair["published"].push_back(day);
    rejects([&] { sorted.setModels(pair); });
    auto& publication   = pair["published"][1];
    publication["id"]   = "second";
    publication["date"] = "2026-02-29";
    rejects([&] { sorted.setModels(pair); });
    publication["date"] = "2026-02-28";
    sorted.setModels(pair);
    require(sorted.models.at(sorted.newest.front())[0] == "second", "Same-day release order");
    publication["date"] = "2026-02-26";
    sorted.setModels(pair);
    require(sorted.models.at(sorted.newest.front())[0] == sample.at("id"),
            "Dates lost after refresh");
    for (auto& [key, link] : catalog.companions.at("links").items()) {
        for (auto& model : link.at("models")) {
            auto base   = catalog.item(model);
            auto bundle = catalog.bundle(base, {key});
            Profile combo;
            combo.attach(catalog, bundle, dir);
            require(combo.values.contains(catalog.item(key)[1] == "adapter" ? "loop-adapter"
                                          : link.contains("spec")           ? "draft-model"
                                                                            : "lora"),
                    "Missing linked file");
        }
    }
    auto base    = catalog.item("qwen4-35b-a3b-ud-iq4_xs");
    auto qwen    = catalog.item("qwen38-27b");
    auto loop    = catalog.item("looped-qwen38-27b");
    auto drafter = catalog.item("qwen38-27b-dspine");
    require(catalog.file(qwen) == path("qwen38-27b/qwen3_8_27b.ninfer") &&
                catalog.file(loop).parent_path() == path("_shared/looped-qwen38-27b") &&
                catalog.file(drafter).parent_path() == path("_shared/qwen38-27b-dspine"),
            "Model directory ownership");
    require(catalog.bundle(qwen, {}).size() == 1 && catalog.bundle(base, {}).size() == 2,
            "Default files");
    Profile first, second;
    first.attach(catalog, catalog.bundle(qwen, {"qwen38-27b-dspine", "looped-qwen38-27b"}), dir);
    second.attach(catalog, catalog.bundle(catalog.item("qwen38-27b-iq3_s"), {"qwen38-27b-dspine"}),
                  dir);
    require(first.model != second.model &&
                first.values.at("draft-model") == second.values.at("draft-model") &&
                first.values.at("loop-adapter") == utf8(dir / catalog.file(loop)),
            "Shared drafter");
    auto reduced                                    = Json::parse(text);
    reduced["links"]["qwen38-27b-dspine"]["models"] = Json::array({"qwen38-27b"});
    remote.setModels(std::move(reduced));
    require(remote.links(drafter).owners.size() == 1 &&
                remote.file(drafter) == catalog.file(drafter),
            "Reassigned shared file after refresh");
    remote.setModels(Json::parse(text));
    State legacy(dir / "old");
    auto flat    = legacy.root / "models";
    auto oldFile = flat / path(qwen[4]), oldDraft = flat / path(drafter[4]);
    atomic_write(oldFile, "abc");
    atomic_write(oldDraft, "def");
    legacy.draft.model                 = utf8(oldFile);
    legacy.draft.values["draft-model"] = utf8(oldDraft);
    legacy.digests[qwen[4]]            = "known";
    legacy.digests[drafter[4]]         = "known";
    legacy.store("Old");
    auto move = legacy.unorganized(catalog);
    require(move.size() == 2, "Missing prior downloads");
    atomic_write(flat / catalog.file(drafter), "existing");
    rejects([&] { legacy.organize(catalog, move); });
    require(fs::exists(oldFile) && fs::exists(oldDraft) && !fs::exists(flat / catalog.file(qwen)),
            "Lost unsorted files");
    fs::remove(flat / catalog.file(drafter));
    legacy.organize(catalog, move);
    require(!fs::exists(oldFile) && !fs::exists(oldDraft) &&
                fs::exists(flat / catalog.file(qwen)) && fs::exists(flat / catalog.file(drafter)) &&
                legacy.draft.model == utf8(flat / catalog.file(qwen)) &&
                legacy.draft.values.at("draft-model") == utf8(flat / catalog.file(drafter)) &&
                legacy.unorganized(catalog).empty() && State(legacy.root).draft == legacy.draft,
            "Organize older model downloads");
    auto prior = catalog.file(qwen).parent_path() / catalog.file(loop).filename();
    atomic_write(flat / prior, "abc");
    legacy.draft.values["loop-adapter"] = utf8(flat / prior);
    legacy.digests[utf8(prior)]         = "known";
    legacy.store("Private");
    legacy.organize(catalog, legacy.unorganized(catalog));
    require(!fs::exists(flat / prior) && fs::exists(flat / catalog.file(loop)) &&
                State(legacy.root).draft.values.at("loop-adapter") ==
                    utf8(flat / catalog.file(loop)),
            "Shared overlay migration");
    rejects([&] { catalog.bundle(catalog.item("flash-next-coder-iq1_m"), {"looped-flash-next"}); });
    auto alt = catalog.bundle(base, {"qwen4-35b-a3b-ngram-q8_0"});
    require(alt.size() == 2 && alt[1][0] == "qwen4-35b-a3b-ngram-q8_0", "Table substitution");
    rejects(
        [&] { catalog.bundle(base, {"qwen4-35b-a3b-ngram-q8_0", "qwen4-35b-a3b-ngram-iq4_nl"}); });
    for (auto invalid : {"../test", "qwen38-27b", "QWEN38-27B"}) {
        auto bad                  = Json::parse(text);
        bad["artifacts"][1]["id"] = invalid;
        rejects([&] { remote.setModels(bad); });
        require(remote.models == catalog.models, "Lost catalog after invalid refresh");
    }
    Profile combo;
    combo.attach(catalog,
                 catalog.bundle(base, {"qwen4-35b-a3b-dmtp", "qwen4-35b-a3b-openuncensored"}), dir);
    require(combo.values.contains("ngram-table") && combo.values.contains("lora") &&
                combo.values.at("spec") == "dmtp",
            "Drafter and table set");
    rejects([&] { catalog.bundle(base, {"looped-qwen4-35b-a3b", "qwen4-35b-a3b-dmtp"}); });
    rejects([&] {
        auto invalid                   = combo;
        invalid.values["loop-adapter"] = "loop.ninfer";
        invalid.argv(catalog);
    });
    auto lora                    = catalog.item("qwen4-35b-a3b-openuncensored");
    auto scaled                  = combo;
    scaled.values["lora-scaled"] = scaled.values.at("lora") + ":0.5,local.gguf:2";
    scaled.values["lora"]        = "one.gguf,two.gguf";
    auto retain                  = scaled;
    scaled.attach(
        catalog, catalog.bundle(base, {"qwen4-35b-a3b-dmtp", "qwen4-35b-a3b-openuncensored"}), dir);
    require(scaled == retain, "Scaled LoRA duplicated or lost");
    scaled.setPart(catalog, dir, lora, false);
    require(scaled.values.at("lora-scaled") == "local.gguf:2" &&
                scaled.values.at("lora") == retain.values.at("lora"),
            "Local files lost");
    Profile localParts;
    localParts.directory = dir;
    localParts.values    = {{"lora-scaled", utf8(catalog.file(lora)) + ":0.4\nlast.gguf:0.2"},
                            {"lora", "middle.gguf"},
                            {"loop-adapter", utf8(catalog.file(loop))}};
    localParts.order     = {"lora-scaled", "lora", "lora-scaled"};
    localParts.setPart(catalog, dir, lora, false);
    localParts.setPart(catalog, dir, loop, false);
    auto remaining = localParts.bindings(catalog, dir);
    require(remaining.size() == 2 && remaining[0].file == "middle.gguf" &&
                remaining[1].file == "last.gguf",
            "Removing a relative component lost adapter IDs");
    for (auto& row : catalog.models)
        require(catalog.identify(dir, utf8(dir / catalog.file(row))) == row[0].get<string>(),
                "Unrecognized managed path");
    require(catalog.identify(dir, utf8(dir / catalog.file(qwen).filename())).empty(),
            "Guessed model by filename");
    {
        Profile files;
        files.model  = "combined.ninfer";
        files.values = {{"lora", "repeat.gguf,repeat.gguf"},
                        {"lora-scaled", R"(D:\dir\a.gguf:0.2)"
                                        "\nlast.gguf:2"},
                        {"control-vector", "red.gguf,blue.gguf"},
                        {"control-vector-layer-range", "2  8"},
                        {"graft", "g=one=two.bin\nh=other.bin"},
                        {"default-graft", "g"},
                        {"api-key", ""},
                        {"banned-script", "Han\nArabic"}};
        files.order  = {"lora-scaled", "control-vector", "lora", "lora-scaled"};
        auto rows    = files.bindings(catalog, dir);
        require(rows[0].file == R"(D:\dir\a.gguf)" && rows[0].scale == "0.2" &&
                    rows[4].index == 2 && rows[5].index == 3 && rows[6].alias == "g" &&
                    rows[6].file == "one=two.bin",
                "Lost component identity");
        auto second  = rows[4];
        second.scale = "-0.25";
        files.changeBinding(catalog, second, FileEdit::Update);
        files.changeBinding(catalog, second, FileEdit::Up);
        files.changeBinding(catalog, rows[3], FileEdit::Down);
        files.changeBinding(catalog, rows[3], FileEdit::Remove);
        auto extra = rows[3];
        extra.file = "added.gguf";
        files.changeBinding(catalog, extra, FileEdit::Add);
        require(files.values.at("lora") == "added.gguf" &&
                    files.values.at("lora-scaled") == R"(D:\dir\a.gguf:0.2)"
                                                      "\nrepeat.gguf:-0.25\nlast.gguf:2" &&
                    files.values.at("control-vector") == "red.gguf,blue.gguf" &&
                    files.missingKey() == "api-key" &&
                    files.values.at("banned-script") == "Han\nArabic",
                "Editing one adapter changed an unrelated file or setting");
        auto graft  = rows[6];
        graft.alias = "new";
        files.changeBinding(catalog, graft, FileEdit::Update);
        require(files.values.at("graft") == "new=one=two.bin\nh=other.bin" &&
                    files.values.at("default-graft") == "new",
                "Graft rename lost the default");
        files.changeBinding(catalog, graft, FileEdit::Remove);
        require(!files.values.contains("default-graft") &&
                    files.values.at("graft") == "h=other.bin",
                "Removed graft still selected");
        files.changeBinding(catalog, rows[1], FileEdit::Remove);
        require(files.values.at("control-vector") == "blue.gguf" &&
                    vectorLayers(files.values.at("control-vector-layer-range")) ==
                        Strings{"2", "8"},
                "Layer range did not survive partial removal");
        for (auto bad : {"0 1", "3 2", "1 4294967296", "5", "1 x", "2 3 4"}) {
            files.values["control-vector-layer-range"] = bad;
            rejects([&] { files.argv(catalog, true); });
        }
        files.changeBinding(catalog, rows[1], FileEdit::Remove);
        require(!files.values.contains("control-vector-layer-range"), "Orphaned layer range");
        files.values.erase("api-key");
        files.values.erase("banned-script");
        auto effective = files.resolve(catalog).effective;
        auto finalRows = effective.bindings(catalog, dir);
        require(finalRows.size() == 5 && finalRows[0].file == R"(D:\dir\a.gguf)" &&
                    finalRows[1].scale == "-0.25" && finalRows[2].file == "last.gguf" &&
                    finalRows.back().file == "added.gguf",
                "Server parser changed adapter IDs");
    }
    {
        Profile local;
        local.model                 = "local.ninfer";
        local.values["draft-model"] = "draft.ninfer";
        rejects([&] { local.validateBundle(catalog, dir); });
        local.values["spec"] = "dspine";
        local.validateBundle(catalog, dir);
        for (auto width : {"1", "2", "7", "8", "15"}) {
            auto changed                   = local;
            changed.values["draft-tokens"] = width;
            changed.setPart(catalog, dir, catalog.item("qwen4-35b-a3b-dmtp"), true);
            require(changed.values.at("draft-tokens") == (string(width) == "2" ? "2" : "7"),
                    "DMTP width transition");
        }
        local.values.erase("draft-model");
        rejects([&] { local.validateBundle(catalog, dir); });
        local.values = {{"lora", "a,b,c,d\ne,f"}, {"lora-scaled", "g:0,h:1"}};
        local.validateBundle(catalog, dir);
        const auto unchanged = local;
        rejects([&] { local.setPart(catalog, dir, lora, true); });
        auto file = local.bindings(catalog, dir).front();
        rejects([&] { local.changeBinding(catalog, file, FileEdit::Add); });
        require(local == unchanged, "Ninth LoRA changed the profile");
        local.values["lora-scaled"] += ",i:1";
        rejects([&] { local.validateBundle(catalog, dir); });
        local.changeBinding(catalog, file, FileEdit::Remove);
        local.validateBundle(catalog, dir);
    }
    auto noWidth = first;
    noWidth.values.erase("draft-tokens");
    auto defaultArgs = noWidth.argv(catalog);
    auto drafts      = std::find(defaultArgs.begin(), defaultArgs.end(), "--draft-tokens");
    require(drafts != defaultArgs.end() && drafts + 1 != defaultArgs.end() && drafts[1] == "7",
            "Missing DSpine width");
    for (string option : {"lora", "lora-scaled", "control-vector", "graft"}) {
        auto invalid           = first;
        invalid.values[option] = "local";
        rejects([&] { invalid.attach(catalog, catalog.bundle(qwen, {"looped-qwen38-27b"}), dir); });
    }
    auto width                   = first;
    width.values["draft-tokens"] = "5";
    width.attach(catalog, catalog.bundle(qwen, {"qwen38-27b-dspine"}), dir);
    require(width.values.at("draft-tokens") == "5", "Draft width overwritten");
    State saved(dir / "profiles");
    saved.draft = combo;
    saved.store("Bundle");
    require(State(saved.root).draft == combo, "Component paths lost after reopen");
    combo.replaceModel("different.ninfer");
    require(combo.values.empty(), "Stale file references");
    rejects([&] { catalog.bundle(base, {"qwen38-27b-dspine"}); });
    rejects([&] {
        auto bad                    = data;
        bad["artifacts"][0]["file"] = "../foo.ninfer";
        remote.setModels(bad);
    });
    auto stage = dir / ".ninfer-stage-test";
    atomic_write(stage / "new", "v2");
    atomic_write(dir / "original", "v1");
    State replacementOwner(dir / "replace-owner");
    Replacement update(replacementOwner);
    update.prepare(stage, {{stage / "new", dir / "original"}});
    update.apply();
    require(in_use(Profile{utf8(dir / "original"), {}}, dir / "original") &&
                !in_use(p, dir / "original"),
            "Active checkpoint");
    rejects([&] { update.prepare(stage, {{stage / "missing", dir / "other"}}); });
    update.undo();
    string old;
    std::ifstream(dir / "original") >> old;
    require(old == "v1" && fs::exists(stage / "new"), "Failed rollback");
    Replacement::cleanup(replacementOwner);
    auto package = dir / "package";
    atomic_write(executable(package), "abc");
    atomic_write(package / "SHA256SUMS.txt",
                 "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad  " +
                     utf8(executable(package).filename()) + "\n");
    verify_package(package);
    {
        auto source = dir / "move-source";
        auto stage  = dir / ".ninfer-stage-copy";
        auto copy   = stage / "server";
        auto file   = executable(source);
        auto help   = source / "help" / path("Путь к файлу.txt");
        atomic_write(file, "abc");
        atomic_write(help, "help");
        fs::create_directory(source / "empty");
#ifndef _WIN32
        fs::permissions(file, fs::perms::owner_exec, fs::perm_options::add);
        fs::permissions(source, fs::perms::owner_all);
        fs::permissions(source / "help",
                        fs::perms::owner_all | fs::perms::group_read | fs::perms::group_exec);
#endif
        auto manifest = source / "SHA256SUMS.txt";
        atomic_write(manifest, digestText("abc") + "  " + utf8(file.filename()) + "\n" +
                                   digestText("help") + "  help/Путь к файлу.txt\n");
        auto bytes = fs::file_size(manifest) + 7;
        require(packageBytes(source) == bytes, "Move size excludes part of the package");
        auto inspect = [&](const fs::path& target) {
            App::Destination check{nullptr, source, utf8(target)};
            check.inspect();
            return check;
        };
        auto next    = dir / "missing parent" / "new server";
        auto preview = inspect(next);
        require(preview.issue.empty() && preview.disk && preview.disk->required == bytes &&
                    !fs::exists(next.parent_path()),
                "Incorrect move preview or early writes");
        for (auto target : {source, source / "foo" / "server", package, path("relative")})
            require(!inspect(target).issue.empty(), "Unsafe server destination");
        Job job;
        StagedFiles files;
        fs::create_directory(stage);
        auto before = files.copyPackage(source, copy, job);
        require(fs::is_directory(copy / "empty") && packageBytes(copy) == bytes,
                "Incomplete package copy");
#ifndef _WIN32
        for (auto relative : {path("."), path("help"), file.filename()})
            require(fs::status(source / relative).permissions() ==
                        fs::status(copy / relative).permissions(),
                    "Copy lost source permissions");
#endif
        auto previous = dir / "old-server";
        fs::rename(source, previous);
        atomic_write(previous / "personal", "keep");
        updateFailure(UpdateError::Extra, previous / "personal", [&] { before.discard(previous); });
        require(fs::exists(previous / "personal"), "Cleanup adopted a new file after rename");
        fs::remove(previous / "personal");
        fs::rename(previous, source);
        atomic_write(help, "edit");
        updateFailure(UpdateError::Changed, help, [&] { before.check(source); });
        auto personal = copy / "personal";
        atomic_write(personal, "keep");
        updateFailure(UpdateError::Extra, personal, [&] { files.discard(stage); });
        require(fs::exists(personal), "Discard removed an unrelated file");
        fs::remove(personal);
        files.discard(stage);
        fs::create_directory(stage);
        expectFailure(TransferError::Checksum, [&] { files.copyPackage(source, copy, job); });
        files.discard(stage);
        require(!fs::exists(stage) && fs::exists(file) && fs::exists(help),
                "Failed move left partial files or removed the source");
        atomic_write(source / "personal", "keep");
        require(!inspect(next).issue.empty(), "Preview accepted unlisted files");
    }
    atomic_write(package / "user-file", "keep");
    expectFailure(TransferError::ServerFiles, [&] { verify_package(package); });
    expectFailure(TransferError::PackageContents,
                  [&] { verify_package(package, PackageSource::Download); });
    require(fs::is_regular_file(package / "user-file"), "Verification removed a user file");
    auto damagedArchive = dir / "bad.tar.zst";
    atomic_write(damagedArchive, "invalid");
    expectFailure(TransferError::Archive,
                  [&] { extract_archive(damagedArchive, package, [](const string&) {}); });
    expectFailure(TransferError::MissingServer, [&] { Server{}.start(dir, catalog, p, "Absent"); });
    expectFailure(TransferError::StartCalibrator, [&] { Server{}.calibrate(package, "1", false); });
    fs::copy_file(self, executable(dir));
    require(check_server(dir) == "ninfer-serve fixture (test)", "Version query");
    exerciseHelp(dir, catalog);
    {
        WindowFit placement;
        const SDL_Point large{1440, 960}, small{1024, 720}, manual{1241, 822};
        auto constrained = placement.size(1, manual, small, 1, true);
        require(constrained.x + (large.x - manual.x) / 2 <= small.x &&
                    constrained.y + (large.y - manual.y) / 2 <= small.y,
                "Clipped after a scale change");
        auto again    = placement.size(1, constrained, small, 1, true);
        auto restored = placement.size(1, again, large, 1, true);
        require(restored.x == manual.x && restored.y == manual.y, "Lost floating size");
        placement.size(1, manual, small, 1, true);
        auto edited = placement.size(1, {922, 642}, large, 1, true);
        require(edited.x == 922 && edited.y == 642, "Overrode a manual resize");
        auto other = placement.size(2, manual, small, 1, true);
        auto back  = placement.size(1, other, large, 1, true);
        require(back.x == other.x && back.y == other.y, "Resize loop at display boundary");
        auto tile = placement.size(2, {1022, 718}, small, 1, true);
        require(tile.x == 1022 && tile.y == 718, "Resized a compositor tile");
        auto frame = placement.size(3, {1280, 864}, {1280, 864}, 1.f, false);
        require(frame.x < 1280 && frame.y < 864, "No room for window decorations");
        auto desktop = placement.size(3, {1920, 1080}, {1280, 720}, 1.5f, false);
        require(desktop.x <= 1280 - 30 && desktop.y <= 720 - 84, "Clipped scaled window frame");
    }
    for (auto [width, height, osScale] : {std::tuple{800, 521, 1.f},
                                          {1024, 688, 1.f},
                                          {1366, 680, 1.25f},
                                          {1920, 1040, 1.5f},
                                          {2560, 1440, 2.f}}) {
        const float scale = layoutScale(width, height, osScale);
        require(scale > 0 && scale <= osScale && width / scale >= 1019.99f &&
                    height / scale >= 659.99f,
                "Clipped minimum layout");
        if (width >= 1020 * osScale && height >= 660 * osScale)
            require(scale == osScale, "Reduced text size despite enough room");
    }
    fs::copy_file(self, dir / ("ninfer-calibrate" + executable(dir).extension().string()));
    Server calibration;
    calibration.calibrate(dir, "2", false);
    auto timeout = SDL_GetTicks() + 5000;
    while (calibration.active() && SDL_GetTicks() < timeout) {
        calibration.poll();
        SDL_Delay(10);
    }
    require(!calibration.active() && calibration.log.find("profile 2 --no-report") != string::npos,
            "Local-only calibration");
    calibration.calibrate(dir, "12", false, "cache directory/profile.json", "12");
    timeout = SDL_GetTicks() + 5000;
    while (calibration.active() && SDL_GetTicks() < timeout) {
        calibration.poll();
        SDL_Delay(10);
    }
    require(calibration.exitStatus == 0 && !calibration.active() &&
                calibration.log.find("profile 12 --no-report") != string::npos,
            "Custom profile cache");
    std::cerr << "Calibration output and cancellation\n";
    exerciseReport(dir, calibration);
    atomic_write(dir / "help" / "ninfer-calibrate.txt",
                 "usage: ninfer-calibrate [--print|--print-report] [--report|--no-report]\n");
    httplib::Server reserved;
    auto port = reserved.bind_to_any_port("127.0.0.1");
    require(port > 0, "Cannot reserve port");
    p.values["port"] = std::to_string(port);
    auto expectListenError = [&](const Profile& draft, ListenError::Code code, string key,
                                 string number = {}) {
        Server probe;
        try {
            probe.start(dir, catalog, draft, "Unavailable listener");
        } catch (const ListenError& error) {
            require(!probe.active() && error.code == code && error.key == key &&
                        error.port == number,
                    "Incorrect listener failure: " + string(error.what()));
            return;
        }
        throw std::runtime_error("Server started with invalid listener settings");
    };
    expectListenError(p, ListenError::Busy, "port", std::to_string(port));
    {
        const auto single =
            MemoryPlanSummary::read("2026-12-30 09:00:00.001  \x1b[32mINFO \x1b[0m device 12 | "
                                    "weights 4.25 GiB | state 2 MiB | workspace 32 B\r\n"
                                    "device 0 | weights 9 GiB | state 1 MiB | workspace unknown\n");
        require(single.devices.size() == 1 && single.devices[0].number == "12" &&
                    single.devices[0].workspace == "32 B" && single.pinned.empty(),
                "Color, CRLF or unknown output in memory estimate");
        require(!single.approximateBuffers({{"device", "12"}}) && single.kv.empty(),
                "Partial report produced a total");
        const string rows =
            "capacity | KV 2,048 tokens, bf16, explicit | pages 1/2 | runtime 2 GiB | free 1 GiB\n"
            "device 3 | weights 4.25 GiB | state 384 MiB | workspace 128 MiB | expert cache 256 "
            "MiB\n"
            "device 1 | weights 1.50 GiB | state 256 MiB | workspace 256 MiB\n";
        const Args pair{{"devices", "3,1"}};
        const auto rounded = MemoryPlanSummary::read(rows);
        require(rounded.tokens == 2048 && rounded.kv.empty() && rounded.vram.empty() &&
                    rounded.approximateBuffers(pair) == (7ULL << 30) &&
                    !rounded.approximateBuffers({{"devices", "3,1,2"}}) &&
                    !MemoryPlanSummary::read(rows + "KV host tier | last 1 pages\n")
                         .approximateBuffers(pair),
                "Rounded allocation sizes, missing ranks or host pages misreported");
        auto draft                  = p;
        draft.model                 = utf8(dir / "estimate-ok.ninfer");
        draft.values["memory-plan"] = "on";
        auto command                = draft.argv(catalog, true);
        require(std::count(command.begin(), command.end(), "--memory-plan") == 1 &&
                    std::find(command.begin(), command.end(), "on") == command.end(),
                "A one-way flag takes no value");
        auto copies             = draft;
        copies.values["copies"] = "0;1";
        rejects([&] { copies.resolve(catalog); });
        auto router = draft;
        router.model.clear();
        router.values["models-dir"] = utf8(dir);
        rejects([&] { router.resolve(catalog); });
        auto noModel = draft;
        noModel.model.clear();
        rejects([&] { noModel.resolve(catalog); });
        auto config = dir / "plan.ini";
        draft.values.erase("memory-plan");
        draft.values["config"] = utf8(config);
        atomic_write(config, "memory-plan = true\n");
        auto pinned                  = draft;
        pinned.values["memory-plan"] = "on";
        // The flag moves from the file layer to the command line. The order
        // of the other arguments (including repeated adapters) must be identical.
        auto otherArgs = [&](const Profile& source) {
            auto args = source.resolve(catalog).effective.argv(catalog, true);
            require(std::erase(args, "--memory-plan") == 1, "Missing or duplicate effective mode");
            return args;
        };
        require(otherArgs(pinned) == otherArgs(draft),
                "Pinning the inherited launch mode changed effective settings");
        Server child;
        rejects([&] { child.start(dir, catalog, draft, "Restart"); });
        require(!child.active(), "Restart triggered a measurement");
        child.start(dir, catalog, draft, "From file", LaunchMode::MemoryPlan);
        auto deadline = SDL_GetTicks() + 5000;
        while (child.active() && SDL_GetTicks() < deadline) {
            child.poll();
            SDL_Delay(5);
        }
        auto report = MemoryPlanSummary::read(child.log);
        require(!child.active() && child.exitStatus == 0 && report.devices.size() == 2 &&
                    report.devices[0].cache == "2.00 GiB" && report.devices[1].cache.empty() &&
                    report.tokens == 8192 && report.pinned == "12.5 GiB" &&
                    report.available == "7.09 GiB" && report.vram == "26.6 GiB" &&
                    report.kv == "1.25 GiB",
                "INI plan with occupied port: " + child.log);
        atomic_write(config, "# removed\n");
        rejects([&] { child.start(dir, catalog, draft, "Stale action", LaunchMode::MemoryPlan); });
        require(!child.active(), "Stale measurement started a listener");
        draft.values.erase("config");
        draft.model                 = utf8(dir / "estimate-long.ninfer");
        draft.values["memory-plan"] = "on";
        std::cerr << "Memory plan cancellation\n";
        child.start(dir, catalog, draft, "Cancel", LaunchMode::MemoryPlan);
        while (SDL_GetTicks() - child.started < 650) {
            child.poll();
            SDL_Delay(10);
        }
        require(child.active() && child.log.find("host |") != string::npos && child.rates.empty() &&
                    child.sample.phase == Sample::Phase::Starting,
                "Measurement lost output or probed API");
        child.stop();
        require(!child.active() && !child.exitStatus, "Cancellation reported success");
    }
    auto invalid                 = p;
    invalid.values["stats-port"] = "0" + std::to_string(port);
    expectListenError(invalid, ListenError::SamePort, "stats-port");
    invalid = p;
    for (auto host : {"http://127.0.0.1", "*", "[::1]"}) {
        invalid.values["host"] = host;
        expectListenError(invalid, ListenError::InvalidHost, "host");
    }
    auto config    = dir / "listeners.ini";
    auto inherited = p;
    inherited.values.erase("port");
    inherited.values["config"] = utf8(config);
    atomic_write(config, "port = " + std::to_string(port) + "\nstats-port = 0\n");
    expectListenError(inherited, ListenError::Busy, "port", std::to_string(port));
    atomic_write(config, "port = 9000\nstats-port = 9000\n");
    expectListenError(inherited, ListenError::SamePort, "stats-port");
    inherited.values["stats-port"] = "0";
    require(listenPort(inherited.resolve(catalog).effective.values) == 9000,
            "An explicit metrics override did not resolve the file conflict");
    reserved.stop();
    auto awaitCreation = [](Server& child) {
        const auto limit = SDL_GetTicks() + 10000;
        while (child.launching() && SDL_GetTicks() < limit) {
            child.poll();
            SDL_Delay(2);
        }
        require(!child.launching(), "Process creation did not finish");
    };
    {
        Server child;
        std::cerr << "Server and profiler startup failures\n";
        child.start(package, catalog, p, "Invalid executable");
        require(child.active() && !child.pid(), "Published an invalid process");
        expectFailure(TransferError::StartServer, [&] { awaitCreation(child); });
        require(!child.active() && child.network.empty() && child.launch.values.empty(),
                "Failed start retained the launch or credentials");
        atomic_write(calibrationTool(package), "invalid");
        child.calibrate(package, "1", true);
        expectFailure(TransferError::StartCalibrator, [&] { awaitCreation(child); });
        require(!child.active() && !child.report.available(),
                "Failed calibration prepared a report");
        fs::remove(calibrationTool(package));

        std::cerr << "Cancellation during startup\n";
        child.calibrate(dir, "6", true);
        rejects([&] { child.calibrate(dir, "2", false); });
        require(child.requestStop() && child.cancelling(), "Cannot cancel process creation");
        auto end = SDL_GetTicks() + 10000;
        while (child.active() && SDL_GetTicks() < end) {
            child.poll();
            SDL_Delay(5);
        }
        require(!child.active() && !child.exitStatus && !child.report.available(),
                "An early cancellation leaked a process or a report");
    }
#ifdef __linux__
    // Only the wildcard overlaps this address. A client loopback check would miss it.
    httplib::Server secondAddress;
    int external = secondAddress.bind_to_any_port("127.0.0.2");
    require(external > 0, "Cannot reserve second loopback address");
    auto wildcard           = p;
    wildcard.values["host"] = "0.0.0.0";
    wildcard.values["port"] = std::to_string(external);
    expectListenError(wildcard, ListenError::Busy, "port", std::to_string(external));
    secondAddress.stop();
#endif
    {
        Server probe;
        auto pending = p.saved();
        rejects([&] { probe.start(dir, catalog, pending, "Missing credentials"); });
        require(!probe.active(), "Launched without a required session value");
        auto working      = p;
        working.model     = utf8(dir / "cwd.ninfer");
        working.directory = dir / path("Профиль A");
        atomic_write(working.directory / "marker.txt", "check");
        working.values["config"] = "mixed.ini";
        std::cerr << "Working directory and session data\n";
        probe.start(dir, catalog, working, "Paths");
        auto until = SDL_GetTicks() + 5000;
        while (probe.active() && SDL_GetTicks() < until) {
            probe.poll();
            SDL_Delay(5);
        }
        require(!probe.active() && probe.log.find("working directory verified") != string::npos,
                "Child directory: " + probe.log);
        auto failure                  = p;
        failure.model                 = utf8(dir / "session.ninfer");
        failure.values["admin-token"] = "test-only-admin";
        probe.start(dir, catalog, failure, "Session");
        auto deadline = SDL_GetTicks() + 5000;
        while (probe.active() && SDL_GetTicks() < deadline) {
            probe.poll();
            SDL_Delay(5);
        }
        require(!probe.active() && probe.exitStatus == 2 && probe.status() == "Сбой сервера" &&
                    probe.log.find("Starting <redacted>") != string::npos &&
                    probe.log.find("<redacted>\nExit 2") != string::npos &&
                    probe.log.find("test-only") == string::npos &&
                    probe.log.find("-admin") == string::npos,
                "Partial line or overlapping keys in log");
    }
    auto awaitSample = [](Server& child, auto accept) {
        auto until = SDL_GetTicks() + 6000;
        while (child.active() && SDL_GetTicks() < until) {
            if (child.poll() && accept(child.sample)) return;
            SDL_Delay(10);
        }
        throw std::runtime_error("Missing sample: " + child.status() + " " + child.log +
                                 (child.sample.error ? child.sample.error->what() : ""));
    };
    {
        httplib::Server reserve;
        int statsPort = reserve.bind_to_any_port("127.0.0.1");
        require(statsPort > 0 && statsPort != port, "Cannot reserve stats port");
        auto separate                 = p;
        separate.values["stats-port"] = std::to_string(statsPort);
        expectListenError(separate, ListenError::Busy, "stats-port", std::to_string(statsPort));
        reserve.stop();
        // Another process binds one of the two ports after preflight. It must not
        // receive a request, even if the child serves valid health on the other one.
        for (bool main : {false, true}) {
            Server child;
            auto paused  = separate;
            paused.model = utf8(dir / (main ? "missing-api.ninfer" : "missing-stats.ninfer"));
            std::cerr << "Conflicting listener, main=" << main << "\n";
            child.start(dir, catalog, paused, "Late bind");
            httplib::Server foreign;
            std::atomic<int> hits = 0;
            foreign.set_pre_routing_handler([&](auto&, httplib::Response& out) {
                ++hits;
                out.set_content(R"({"status":"ok","version":"fixture"})", "application/json");
                return httplib::Server::HandlerResponse::Handled;
            });
            require(foreign.bind_to_port("127.0.0.1", main ? port : statsPort),
                    "Late port reservation");
            std::thread run([&] { foreign.listen_after_bind(); });
            try {
                awaitSample(child, [](const Sample& s) { return s.error || s.healthy(); });
            } catch (...) {
                foreign.stop();
                run.join();
                throw;
            }
            foreign.stop();
            run.join();
            require(!hits && !child.sample.healthy() && child.sample.error &&
                        child.sample.error->code == TransferError::Listener,
                    "Foreign listener was probed");
            child.stop();
        }
        Server child;
        separate.values["host"] = "localhost";
        atomic_write(dir / "loading", "1");
        std::cerr << "Separate API and metrics ports\n";
        child.start(dir, catalog, separate, "Two ports");
        awaitSample(child, [](const Sample& s) { return s.phase == Sample::Phase::Loading; });
        require(!child.sample.error && child.sample.running < 0 && !child.sample.healthy(),
                "Loading is not ready");
        fs::remove(dir / "loading");
        awaitSample(child, [](const Sample& s) { return s.running >= 0; });
        require(child.sample.rate < 0 && !child.sample.advertised.empty(),
                "First sample or main index");
        atomic_write(dir / "deny-load", "1");
        awaitSample(child, [](const Sample& s) { return s.phase == Sample::Phase::NoLoad; });
        require(!child.sample.healthy() && child.sample.error && child.sample.error->code == 401 &&
                    !child.sample.confirms("ninfer-serve fixture (test)", "fixture", false) &&
                    child.sample.gpus.empty() && child.sample.running < 0,
                "Accepted health without a load report");
        fs::remove(dir / "deny-load");
        atomic_write(dir / "unavailable", "1");
        awaitSample(child, [](const Sample& s) { return s.phase == Sample::Phase::Unavailable; });
        require(child.sample.error && child.sample.error->code == 503 && child.sample.running < 0 &&
                    child.sample.gpus.empty() && child.sample.advertised.empty() &&
                    child.sample.rate < 0,
                "Unavailable model kept stale readings");
        atomic_write(dir / "no-gpu", "1");
        fs::remove(dir / "unavailable");
        awaitSample(child, [](const Sample& s) { return s.running >= 0; });
        require(child.sample.healthy() && child.sample.rate < 0 && child.sample.gpus.empty() &&
                    !child.sample.advertised.empty(),
                "Recovery or missing NVML");
        child.stop();
        fs::remove(dir / "no-gpu");
        auto router = p;
        router.model.clear();
        router.values["models-dir"] = utf8(dir);
        std::cerr << "On-demand server\n";
        child.start(dir, catalog, router, "On demand");
        for (int i = 0; i < 2; ++i) {
            awaitSample(child, [](const Sample& s) { return s.phase != Sample::Phase::Starting; });
            require(child.sample.phase == Sample::Phase::IdleRouter && child.sample.running < 0 &&
                        child.sample.confirms("ninfer-serve fixture (test)", "", true) &&
                        !child.sample.confirms("ninfer-serve fixture.1 (test)", "", true) &&
                        !child.sample.confirms("ninfer-serve fixture (test)", "", false),
                    "Idle router health: " + child.log);
        }
        awaitSample(child, [](const Sample& s) { return s.running >= 0; });
        require(child.sample.model == "fixture" && child.sample.rate < 0, "Router observation");
        child.stop();
    }
    for (int round = 0; round < 2; round++) {
        std::cerr << "Server lifecycle, round " << round + 1 << "\n";
        auto lease = std::make_unique<DataLock>(dir);
        Server child(lease->input());
        child.start(dir, catalog, p, "Local 1");
        lease.reset(); // The worker must hold the lease until the child inherits it.
        rejects([&] { DataLock duplicate(dir); });
        awaitCreation(child);
        require(child.pid() != 0, "Process creation returned without the child");
        rejects([&] { DataLock duplicate(dir); });
        awaitSample(child, [](const Sample& s) { return s.rate >= 0; });
        auto s = child.sample;
        for (int reset = 0; reset < 4; ++reset) {
            auto now = s;
            ++now.uptime;
            if (reset == 0) now.tokens--;
            if (reset == 1) now.model = "replacement";
            if (reset == 2) now.uptime = 0;
            now.compare(s);
            require(now.rate == (reset == 3 ? 0 : -1), "Counter reset or idle interval");
        }
        require(s.healthy() && s.running == 3 && s.capacity == 8 && s.waiting == 2 &&
                    s.queue == 16 && s.rate == 42.25,
                string("Load probe ") + (s.error ? s.error->what() : "") + " " + child.log);
        require(s.advertised == Strings{"POST /v1/responses"}, "Authenticated index");
        require(child.rates == std::vector<double>{42.25} &&
                    s.confirms("ninfer-serve fixture (test)", "fixture", false) &&
                    !s.confirms("ninfer-serve fixture.1 (test)", "fixture", false) &&
                    !s.confirms("ninfer-serve fixture (test)", "other", false),
                "Unexpected restart acceptance");
        require(s.gpus.at("0").used == 1073741824 && s.gpus.at("0").total == 8589934592. &&
                    s.gpus.at("0").utilization == 37,
                "GPU telemetry");
        require(child.log.find("Serving <redacted>") != string::npos, "Log masking");
        if (!round) {
            const string digest =
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
            atomic_write(dir / (".ninfer-" + digest + ".part"), "a");
            fs::create_directory(stage);
            Job job;
            download(endpoint(p.values) + "/file", stage / "out", digest, 3, job);
            job.acceptArchives();
            require(job.bytes == 3 && fs::file_size(stage / "out") == 3, "Resume download");
            const auto base    = endpoint(p.values);
            std::cerr << "Resumable downloads\n";
            exerciseDownloads(dir, base);
            const auto partial = dir / (".ninfer-" + digest + ".part");
            atomic_write(partial, "x");
            Job restart;
            expectFailure(
                404, [&] { download(base + "/missing", stage / "again", digest, 3, restart); });
            require(fs::file_size(partial) == 1 && restart.bytes == 0,
                    "HTTP error lost partial file");
            expectFailure(
                503, [&] { download(base + "/interrupted", stage / "again", digest, 3, restart); });
            require(fs::file_size(partial) == 1 && restart.bytes == 0,
                    "Rejected range and failed retry lost partial file");
            download(base + "/whole", stage / "again", digest, 3, restart);
            require(restart.bytes == 3 && fs::file_size(stage / "again") == 3,
                    "Rejected range did not restart from byte zero");
            expectFailure(TransferError::Checksum,
                          [&] { file_io(1, stage / "again", digestText("xyz")); });
            Job oversized;
            expectFailure(TransferError::Size, [&] {
                download(base + "/file", stage / "short", digestText("ab"), 2, oversized);
            });
            require(oversized.bytes <= 2 && !fs::exists(stage / "short"),
                    "Download exceeded the expected size");
            expectFailure(401, [&] { request(base + "/v1/load"); });
            expectFailure(429, [&] { metadataRequest(base + "/busy", ""); });
            expectFailure(TransferError::Timeout, [&] { request(base + "/slow"); });
        }
        require(child.name == "Local 1" && child.launch == p, "Launch snapshot");
        child.stop();
        require(!child.active(), "Child still alive");
        if (!round) {
            // Windows can retry a refused TCP connection past the 900 ms probe
            // deadline. Check that the port can be bound again independently.
            child.checkListeners(p.values);
            try {
                request(endpoint(p.values) + "/health");
                throw std::runtime_error("Stopped server answered a health request");
            } catch (const TransferError& e) {
                require(e.code == TransferError::Connection || e.code == TransferError::Timeout,
                        "Unexpected response after stopping the server: " + string(e.what()));
            }
        }
        DataLock released(dir);
    }
    if (!shots.empty()) {
        SDL_SetHint(SDL_HINT_IME_IMPLEMENTED_UI, "composition");
        require(SDL_InitSubSystem(SDL_INIT_VIDEO), SDL_GetError());
        auto* window = SDL_CreateWindow("Launcher fixture", 1280, 864, 0);
        require(window != nullptr, SDL_GetError());
#ifdef __linux__
        if (SDL_GetPointerProperty(SDL_GetWindowProperties(window),
                                   SDL_PROP_WINDOW_WAYLAND_SURFACE_POINTER, nullptr)) {
            Display software(window, false);
            Scene sample;
            sample.box(0, 0, 1280, 864, 0x224466);
            // Do not pump releases between commits. A stalled compositor must
            // apply backpressure even if all frames have identical dimensions.
            for (int i = 0; i < 3; ++i)
                require(software.present(sample, 1), "Could not queue Wayland frame");
            sample.box(0, 0, 640, 432, 0x995522);
            require(!software.present(sample, 1), "Overwrote a pending Wayland frame");
            require(software.present(sample, 1, shots + "/busy-capture.png"),
                    "Wayland backpressure prevented a local capture");
            const auto deadline = SDL_GetTicks() + 3000;
            do {
                SDL_PumpEvents();
                require(SDL_GetTicks() < deadline, "No Wayland frame after release");
                SDL_Delay(5);
            } while (!software.present(sample, 1));
        }
        {
            exerciseLaunchWindow(window, dir, p, shots);
            auto root = dir / "restore on quit";
            {
                App first(window, root, "ru");
                first.state.close                = "exit";
                first.state.draft.values["port"] = "9100";
                first.state.store("Local");
                first.state.draft.values["port"] = "9200";
                auto close                       = [&](SDL_EventType type, bool expected) {
                    std::vector<SDL_Keycode> cancel{SDLK_ESCAPE};
                    require(SDL_AddEventWatch(dialogKeys, &cancel), SDL_GetError());
                    SDL_Event event{};
                    event.type = type;
                    first.event(event);
                    SDL_RemoveEventWatch(dialogKeys, &cancel);
                    require(first.quit == expected && cancel.empty() != expected,
                            "Wrong exit prompt for draft persistence");
                };
                fs::create_directory(root / "settings.json.tmp");
                close(SDL_EVENT_QUIT, false);
                require(first.state.draft.values.at("port") == "9200" &&
                            !State(root).dirty(first.catalog),
                        "Cancelling exit discarded the draft or saved the profile");
                fs::remove(root / "settings.json.tmp");
                close(SDL_EVENT_WINDOW_CLOSE_REQUESTED, true);
            }
            App restored(window, root);
            require(restored.state.dirty(restored.catalog) &&
                        restored.state.draft.values.at("port") == "9200" &&
                        restored.state.profiles.at("Local").values.at("port") == "9100" &&
                        restored.notice == "Черновик восстановлен" && !restored.server.active(),
                    "Restart lost unsaved options, updated the saved profile or launched a server");
            Display display(window, false);
            restored.render(1280, 864, &display);
            require(display.present(restored.scene, 1, shots + "/restored-draft-ru.png"),
                    "Cannot draw restored draft");
            restored.state.revert();
            restored.close(true);
            require(restored.quit && !State(root).dirty(restored.catalog),
                    "Quitting from the tray retained reverted edits");
        }
#endif
        {
            App app(window, dir, {}, {"2026-12-30.9", "linux-x64", testIssuer});
            auto finishCheck = [](App& window) {
                if (!window.verifying) return;
                require(window.verifying->result.wait_for(std::chrono::seconds(15)) ==
                            std::future_status::ready,
                        "Version check timed out");
                window.pollVersion();
            };
            require(app.verifying && app.version.empty(), "Version check blocked window startup");
            rejects([&] { app.start(); });
            rejects([&] { app.connect(dir); });
            {
                Display display(window, false);
                app.render(1280, 864, &display);
                require(std::none_of(app.targets.begin(), app.targets.end(),
                                     [](auto& target) {
                                         return target.id == "install-server" ||
                                                target.id == "start-server";
                                     }),
                        "Offered installation or launch before checking the saved server");
                require(display.present(app.scene, 1, shots + "/checking-version.png"),
                        "Version check");
            }
            app.editor("port", true);
            app.field.reset("47820");
            finishCheck(app);
            require(app.verifying && app.editKey == "port" && app.field.text() == "47820",
                    "Startup version replaced an open editor");
            app.dismissEntry();
            finishCheck(app);
            require(app.version == "ninfer-serve fixture (test)", "Missing startup version");
            if (app.tray) {
                // A missing icon on an otherwise live panel must not require
                // a panel restart. Exercise the recovered menu's actual action.
                SDL_DestroyTray(app.tray);
                app.tray = nullptr;
                app.refreshTray();
                require(app.tray, "No retry on an available tray host");
                app.hideToTray();
                require(SDL_GetWindowFlags(window) & SDL_WINDOW_HIDDEN, "Tray did not hide window");
                int count    = 0;
                auto entries = SDL_GetTrayEntries(SDL_GetTrayMenu(app.tray), &count);
                require(entries && count && entries[0], "Recovered tray has no show action");
                SDL_ClickTrayEntry(const_cast<SDL_TrayEntry*>(entries[0]));
                require(!(SDL_GetWindowFlags(window) & SDL_WINDOW_HIDDEN),
                        "Recovered tray could not show the window");
            }
            app.state.daily = false;
            app.state.draft = p;
#ifdef __linux__
            {
                // A desktop with neither a portal nor Zenity still needs to
                // connect a server, export a profile and open an editor.
                const auto initial = app.state;
                const auto version = app.version;
                auto package       = dir / path("Сервер 1");
                fs::create_directories(package);
                fs::copy_file(self, executable(package));
                auto failedPicker = [&](int kind) {
                    SDL_SetHint(SDL_HINT_FILE_DIALOG_DRIVER, "none");
                    app.choose(kind);
                    SDL_ResetHint(SDL_HINT_FILE_DIALOG_DRIVER);
                    SDL_Event reply{};
                    require(SDL_PeepEvents(&reply, 1, SDL_GETEVENT, app.fileEvent, app.fileEvent) ==
                                1,
                            "Picker failure was ignored");
                    app.event(reply);
                    require(!app.modal.empty(), "Missing manual path field");
                };
                auto enter = [&](const fs::path& value) {
                    app.field.reset(utf8(value));
                    app.render(1280, 864);
                    SDL_Event key{};
                    key.type    = SDL_EVENT_KEY_DOWN;
                    key.key.key = SDLK_RETURN;
                    app.event(key);
                };
                auto empty = dir / "empty-install";
                fs::create_directories(empty);
                // Simulate an external replacement during the health check.
                // A failed rollback must not loop, launch the changed set, or lose the draft.
                auto stage   = dir / ".ninfer-stage-check";
                auto changed = dir / path("Модели") / (string(156, 'a') + ".ninfer");
                atomic_write(stage / "candidate", "candidate");
                atomic_write(changed, "original");
                auto trial = std::make_shared<Replacement>(app.state);
                trial->prepare(stage, {{stage / "candidate", changed}});
                trial->apply();
                fs::rename(changed, dir / "moved-candidate");
                atomic_write(changed, "foreign");
                app.monitor(trial, app.state.draft, "trial");
                auto conflict =
                    updateFailure(UpdateError::Changed, changed, [&] { app.rollback(); });
                require(!app.pending && !app.server.active() && app.state.draft == initial.draft,
                        "Blocked rollback discarded the draft or kept polling");
                app.tick();
                updateFailure(UpdateError::Pending, {}, [&] { app.start(); });
                updateFailure(UpdateError::Pending, {}, [&] { app.connect(package); });
                updateFailure(UpdateError::Pending, {}, [&] { app.install(package, true); });
                require(readFile(changed) == "foreign" &&
                            readFile(stage / "previous-0") == "original",
                        "Rollback conflict lost a file");
                Display preview(window, false);
                std::set<string> archiveErrors, conflicts, invalid;
                for (auto lang : {"ru", "en", "de", "es", "fr", "pt", "zh", "ja"}) {
                    app.state.language = lang;
                    app.theme();
                    app.render(1020, 660);
                    require(std::none_of(app.targets.begin(), app.targets.end(),
                                         [](const auto& t) {
                                             return t.id == "start-server" ||
                                                    t.id == "install-server";
                                         }),
                            "Offered a launch from a conflicted folder");
                    if (app.state.language == "ru" || app.state.language == "ja") {
                        app.render(1280, 864);
                        require(preview.present(app.scene, 1, shots + "/recover-" + lang + ".png"),
                                "Recovery status");
                    }
                    string reason = app.failureText(conflict);
                    require(conflicts.insert(reason).second && reason.ends_with(utf8(changed)) &&
                                reason.find("Update interrupted") == string::npos &&
                                reason.find("settings.json") != string::npos,
                            "Missing localized recovery advice or truncated path");
                    auto record = app.failureText(UpdateError(UpdateError::Record, {}));
                    require(invalid.insert(record).second &&
                                record.ends_with(utf8(dir / "settings.json")) &&
                                record.find("replacement") != string::npos,
                            "Missing localized record error");
                }
                fs::remove(changed);
                fs::rename(dir / "moved-candidate", changed);
                auto extra = stage / "notes.txt";
                atomic_write(extra, "keep");
                auto recovery =
                    std::find_if(app.targets.begin(), app.targets.end(),
                                 [](const auto& target) { return target.id == "recover-update"; });
                require(recovery != app.targets.end(), "Missing recovery action");
                recovery->click();
                require(app.cleanupError && readFile(changed) == "original" &&
                            readFile(extra) == "keep" && app.state.draft == initial.draft &&
                            !app.server.active(),
                        "Cleanup failure reversed the rollback or lost a file");
                app.notice.clear();
                app.state.language = "ru";
                app.theme();
                app.nav(3);
                app.render(1280, 864);
                require(preview.present(app.scene, 1, shots + "/recover-cleanup.png"),
                        "Cleanup warning");
                auto again =
                    std::find_if(app.targets.begin(), app.targets.end(), [&](const auto& target) {
                        return target.id == app.t("Повторить очистку");
                    });
                require(again != app.targets.end(), "Missing cleanup retry");
                fs::rename(extra, dir / "notes.txt");
                again->click();
                require(!app.cleanupError && app.state.replacement.is_null() &&
                            !fs::exists(stage) && readFile(dir / "notes.txt") == "keep" &&
                            readFile(changed) == "original",
                        "Could not retry cleanup");

                auto candidate = stage / "download";
                atomic_write(candidate, "prepared");
                bool applied = false;
                app.offer({stage, "test", "", [&] { applied = true; }}, {"download"});
                applied = false;
                atomic_write(extra, "mine");
                updateFailure(UpdateError::Extra, extra, [&] { app.discardPrepared(); });
                updateFailure(UpdateError::Extra, extra, [&] { app.applyPrepared(); });
                require(!applied && app.prepared && readFile(extra) == "mine" &&
                            readFile(candidate) == "prepared",
                        "Deferred update removed a foreign file");
                fs::rename(extra, dir / "personal.txt");
                fs::rename(candidate, dir / "verified");
                atomic_write(candidate, "replaced");
                updateFailure(UpdateError::Changed, candidate, [&] { app.discardPrepared(); });
                require(readFile(candidate) == "replaced", "Removed a changed staged file");
                fs::remove(candidate);
                fs::rename(dir / "verified", candidate);
                app.discardPrepared();
                require(!fs::exists(stage) && !app.prepared, "Could not discard verified files");
                app.nav(0);
                failedPicker(1);
                rejects([&] { enter(path("relative")); });
                require(app.state.server == initial.server && !app.modal.empty(),
                        "Invalid folder changed the server");
                auto invalidConfig = dir / "unfinished.json";
                atomic_write(invalidConfig, R"({"api-key":"test-only)");
                std::set<string> badOptions, badFiles;
                for (auto lang : {"ru", "en", "de", "es", "fr", "pt", "zh", "ja"}) {
                    app.state.language = lang;
                    app.theme();
                    auto failure = [&](auto action) -> string {
                        try {
                            action();
                        } catch (const std::exception& e) {
                            auto message = app.failureText(e);
                            require(message.find("test-only") == string::npos &&
                                        string(e.what()).find("test-only") == string::npos,
                                    "Exposed a session key in a validation error");
                            return message;
                        }
                        throw std::logic_error("Missing input validation");
                    };
                    Profile invalid;
                    const auto fileError =
                        failure([&] { invalid.import(app.catalog, invalidConfig); });
                    require(
                        fileError.ends_with(utf8(invalidConfig)) &&
                            badFiles.insert(fileError).second &&
                            fileError.starts_with(app.t("Проверьте формат JSON в файле настроек.")),
                        "Missing localized JSON error");
                    invalid.values = {{"config", utf8(invalidConfig)}};
                    require(failure([&] { invalid.export_to(app.catalog, invalidConfig); })
                                .starts_with(app.t("Для экспорта выберите другой файл. Этот файл "
                                                   "используется в профиле.")),
                            "Untranslated export conflict");
                    invalid.values = {{"api-key", "test-only\nsecond"}};
                    require(failure([&] { invalid.argv(app.catalog); }).ends_with("--api-key"),
                            "Missing key name");
                    invalid.values = {{"device", "0"}, {"devices", "0,1"}};
                    auto badDevice = failure([&] { invalid.argv(app.catalog); });
                    require(badDevice.ends_with("--device · --devices") &&
                                badOptions.insert(badDevice).second,
                            "Missing translated device conflict");
                    invalid.values = {{"port", "70000"}};
                    auto badPort   = failure([&] { invalid.argv(app.catalog); });
                    require(badPort.starts_with(app.t("Проверьте число и допустимые пределы.")) &&
                                badPort.ends_with("--port 1–65535"),
                            "Missing localized port limits");
                    const auto previous   = app.formats;
                    app.formats.groups    = {3};
                    app.formats.separator = " ";
                    const auto& tail      = app.catalog.options.at("prefill-tail");
                    auto rejected         = dir / "wrong-value.ini";
                    atomic_write(rejected, "api-key = test-only\nprefill-tail = 12\n");
                    auto message = failure([&] { invalid.import(app.catalog, rejected); });
                    require(message.find(tail.titles.at(app.language)) != string::npos &&
                                message.find(tail.hint.at(app.language)) != string::npos &&
                                message.find("128–16 777 216") != string::npos &&
                                message.find(app.optionText(tail, "exact", app.formats)) !=
                                    string::npos &&
                                message.find(app.optionText(tail, "full", app.formats)) !=
                                    string::npos &&
                                message.find(" / exact / full") == string::npos,
                            "Import help lost localized range or named modes");
                    atomic_write(rejected, "max-context = 16384\nkv-capacity = 4096\n");
                    message = failure([&] { invalid.import(app.catalog, rejected); });
                    require(message.find("--kv-capacity 16 384–2 147 483 647") != string::npos &&
                                message.find(app.t("Авто")) != string::npos &&
                                invalid.values == Args{{"port", "70000"}},
                            "Import used the open draft's limits or changed the destination");
                    atomic_write(rejected, "vision = test-only\n");
                    message = failure([&] { invalid.import(app.catalog, rejected); });
                    require(message.find(app.t("Обработка изображений")) != string::npos &&
                                message.find("--vision") != string::npos,
                            "Switch error lost the setting name");
                    rejected = dir / "wrong-value.json";
                    atomic_write(rejected, R"({"expert-residency":"test-only"})");
                    message               = failure([&] { invalid.import(app.catalog, rejected); });
                    const auto& placement = app.catalog.options.at("expert-residency");
                    for (auto value : {"host", "device", "disk"})
                        require(message.find(app.optionText(placement, value, app.formats)) !=
                                        string::npos &&
                                    message.find(value) != string::npos,
                                "Missing localized choices or file syntax");
                    invalid.values    = {{"prefill-stall-budget-ms", "60001"}};
                    message           = failure([&] { invalid.argv(app.catalog); });
                    const auto& stall = app.catalog.options.at("prefill-stall-budget-ms");
                    require(message.find("0–60 000") != string::npos &&
                                message.find(app.optionText(stall, "round", app.formats)) !=
                                    string::npos,
                            "Untranslated stall interval");
                    invalid.values = {{"port", "70000"}};
                    require(failure([&] { invalid.argv(app.catalog); }).ends_with("--port 1–65535"),
                            "Grouping changed the port syntax");
                    app.formats = previous;
                    invalid.values.clear();
                    require(failure([&] { invalid.resolve(app.catalog); })
                                .starts_with(app.t(
                                    "Выберите модель или задайте папку либо список моделей.")),
                            "Missing model prompt");
                    invalid.model      = "fixture.ninfer";
                    invalid.values     = {{"ui-config-file", utf8(invalidConfig)}};
                    const auto uiError = failure([&] { invalid.resolve(app.catalog); });
                    require(uiError.starts_with(app.t("Проверьте формат JSON в файле настроек.")) &&
                                uiError.find("--ui-config-file") != string::npos &&
                                uiError.ends_with(utf8(invalidConfig)),
                            "Missing WebUI JSON error or path");
                    invalid.values    = {{"vision", "off"}, {"vision-residency", "cpu"}};
                    auto conflictText = failure([&] { invalid.resolve(app.catalog); });
                    require(conflictText.starts_with(app.t("Проверьте сочетание параметров.")) &&
                                conflictText.find("--vision-residency") != string::npos,
                            "Missing server conflict labels");
                    require(app.optionLimits(app.catalog.options.at("lora-scaled"), app.formats) ==
                                app.t("Файл и вес через двоеточие"),
                            "Untranslated file format");
                    string reason;
                    try {
                        extract_archive(damagedArchive, empty, [](const string&) {});
                    } catch (const std::exception& e) { reason = app.failureText(e); }
                    require(!reason.empty() && reason != app.t("Ошибка запроса") &&
                                archiveErrors.insert(reason).second && fs::is_empty(empty),
                            "Missing localized archive error or partial extraction");
                    try {
                        app.install("relative", false);
                    } catch (const std::exception& e) { reason = app.failureText(e); }
                    require(
                        reason ==
                            app.t("Укажите полный путь к папке. Корень диска использовать нельзя."),
                        "Untranslated install path error");
                    try {
                        app.install(initial.server, true);
                    } catch (const std::exception& e) { reason = app.failureText(e); }
                    require(reason == app.t("Выберите отдельную папку вне папки сервера."),
                            "Move into the same server folder was not explained");
                    try {
                        enter(empty);
                        finishCheck(app);
                    } catch (const std::exception& e) { reason = app.failureText(e); }
                    require(reason.find("ninfer-serve") != string::npos &&
                                reason.find("not found") == string::npos &&
                                reason == app.t("Выберите папку с файлом ninfer-serve.") &&
                                app.state.server == initial.server && !app.modal.empty(),
                            "Invalid installation lost the path or the localized explanation");
                }
                app.state.language = initial.language;
                app.theme();
                atomic_write(executable(empty), "not executable");
                string denied;
                try {
                    enter(empty);
                    finishCheck(app);
                } catch (const std::exception& e) { denied = app.failureText(e); }
                std::vector<SDL_Keycode> closeError{SDLK_ESCAPE};
                require(SDL_AddEventWatch(dialogKeys, &closeError), SDL_GetError());
                app.showError(denied);
                SDL_RemoveEventWatch(dialogKeys, &closeError);
                require(closeError.empty() && app.manualPath == 1 &&
                            app.field.text() == utf8(empty) &&
                            denied.find("ninfer-serve") != string::npos &&
                            denied != app.t("Выберите папку с файлом ninfer-serve.") &&
                            app.state.server == initial.server && !app.modal.empty(),
                        "Cannot distinguish a missing server from a failed version check");
                enter(package);
                require(app.verifying && !app.modal.empty(), "Folder check closed the path editor");
                app.verifying->result.wait();
                SDL_Event cancelCheck{};
                cancelCheck.type    = SDL_EVENT_KEY_DOWN;
                cancelCheck.key.key = SDLK_ESCAPE;
                app.event(cancelCheck);
                finishCheck(app);
                require(app.modal.empty() && app.state.server == initial.server &&
                            app.version == version,
                        "A cancelled check changed the active folder");
                failedPicker(1);
                enter(package);
                app.field.reset(utf8(empty));
                finishCheck(app);
                require(!app.modal.empty() && app.state.server == initial.server &&
                            app.field.text() == utf8(empty),
                        "Replaced an edited path");
                enter(package);
                finishCheck(app);
                require(app.modal.empty() && State(dir).server == package &&
                            app.version == check_server(package),
                        "Connect by directory");
                auto ini = package / path("Мой профиль.ini");
                failedPicker(3);
                enter(ini);
                require(fs::is_regular_file(ini), "Manual export");
                atomic_write(ini, "port = 9123");
                failedPicker(3);
                std::vector<SDL_Keycode> cancel{SDLK_ESCAPE};
                require(SDL_AddEventWatch(dialogKeys, &cancel), SDL_GetError());
                enter(ini);
                SDL_RemoveEventWatch(dialogKeys, &cancel);
                require(cancel.empty() && !app.modal.empty() && fs::file_size(ini) == 11,
                        "Overwrite without confirmation");
                SDL_Event esc{};
                esc.type    = SDL_EVENT_KEY_DOWN;
                esc.key.key = SDLK_ESCAPE;
                app.event(esc);
                auto rejected = package / "invalid.ini";
                atomic_write(rejected, "prefill-tail = 12\n");
                failedPicker(2);
                for (auto lang : {"ru", "en", "de", "es", "fr", "pt", "zh", "ja"}) {
                    app.state.language = lang;
                    app.theme();
                    auto attempt = [&](std::vector<SDL_Keycode> keys) {
                        try {
                            enter(rejected);
                        } catch (const OptionError& error) {
                            require(SDL_AddEventWatch(dialogKeys, &keys), SDL_GetError());
                            app.showError(error);
                            SDL_RemoveEventWatch(dialogKeys, &keys);
                            require(keys.empty(), "Missing value error dialog");
                            return;
                        }
                        throw std::logic_error("Imported an invalid value");
                    };
                    attempt({SDLK_ESCAPE});
                    require(app.sheet == App::Sheet::None, "Cancel opened a guide");
                    attempt({SDLK_TAB, SDLK_RETURN});
                    app.render(1020, 660);
                    const auto& option = app.catalog.options.at("prefill-tail");
                    require(app.sheet == App::Sheet::Reference && !app.referenceOriginal &&
                                app.referenceKey == option.name &&
                                app.referenceLines ==
                                    wrapText(option.details.at(app.language), 684, 14, false),
                            "Import error opened the wrong guide");
                    for (auto mode : {"exact", "full"}) {
                        const auto label =
                            app.optionText(option, mode, app.formats) + " (" + mode + ")";
                        require(std::any_of(app.scene.strings.begin(), app.scene.strings.end(),
                                            [&](const auto& text) {
                                                return text.find(label) != string::npos;
                                            }),
                                "Guide lost the name or file syntax of a mode");
                    }
                    if (app.state.language == "ru" || app.state.language == "ja") {
                        app.render(1280, 864, &preview);
                        require(
                            preview.present(app.scene, 1, shots + "/value-help-" + lang + ".png"),
                            "Cannot capture import help");
                    }
                    app.event(esc);
                    require(!app.modal.empty() && app.manualPath == 2 &&
                                app.field.text() == utf8(rejected) &&
                                app.state.draft == initial.draft,
                            "Import help lost input or changed the draft");
                }
                enter(ini);
                require(app.modal.empty() && app.sheet == App::Sheet::Import &&
                            app.state.draft == initial.draft,
                        "Corrected import path skipped review");
                app.event(esc);
                app.state.language = "ru";
                app.theme();
                failedPicker(8);
                enter(ini);
                require(app.state.draft.directory == package &&
                            get(app.state.draft.values, "config") == utf8(ini),
                        "Manual config path");
                app.state.draft = initial.draft;
                app.prompt("Перенести сервер", utf8(package), "Перенести сервер", [] {});
                failedPicker(4);
                require(app.field.text() == utf8(package), "Browse lost the move destination");
                app.event(esc);
                auto part = package / path("Проверка адаптера.ninfer");
                atomic_write(part, "fixture");
                failedPicker(10);
                app.field.reset(utf8(part));
                app.render(1280, 864);
                require(preview.present(app.scene, 1, shots + "/manual-path.png"), "Path dialog");
                enter(part);
                require(app.inputDetail == utf8(part.filename()) && app.field.text() == "1" &&
                            !app.modal.empty(),
                        "Manual path closed the component editor");
                app.event(esc);
                app.state   = initial;
                app.useVersion(version);
                app.state.save();
                fs::remove_all(package);
            }
#endif
            app.state.store("Local 1");
            app.state.load("Local 1");
            app.start();
            require(!app.server.active() && app.editKey == "api-key",
                    "Expected the first session prompt before starting");
            app.render(1280, 864);
            auto send = [&](SDL_Keycode key, SDL_Keymod mod = 0) {
                SDL_Event e{};
                e.type    = SDL_EVENT_KEY_DOWN;
                e.key.key = key;
                e.key.mod = mod;
                app.event(e);
                app.render(1280, 864);
            };
            send(SDLK_RETURN);
            require(!app.modal.empty() && app.state.draft.missingKey() == "api-key",
                    "Empty input removed a key");
            auto type = [&](const char* text) {
                SDL_Event input{};
                input.type      = SDL_EVENT_TEXT_INPUT;
                input.text.text = text;
                app.event(input);
                app.render(1280, 864);
            };
            auto compose = [&](const char* text, int start, int length) {
                SDL_Event input{};
                input.type        = SDL_EVENT_TEXT_EDITING;
                input.edit.text   = text;
                input.edit.start  = start;
                input.edit.length = length;
                app.event(input);
                app.render(1280, 864);
            };
            auto visible = [&](const string& text) {
                return std::any_of(app.scene.strings.begin(), app.scene.strings.end(),
                                   [&](const auto& run) { return run.find(text) != string::npos; });
            };
            require(!SDL_TextInputActive(window), "External input method enabled for a key");
            send(SDLK_KP_3);
            require(app.field.text() == "3", "Direct key entry");
            send(SDLK_A, SDL_KMOD_CTRL);
            require(SDL_SetClipboardText("test-only"), "Window test needs a working clipboard");
            send(SDLK_V, SDL_KMOD_CTRL);
            require(app.field.text() == "test-only", "Cannot paste the session key");
            compose("編集中", 1, 1);
            type("stale text");
            require(!visible("test-only") && !visible("編") && !visible("集") && !visible("中") &&
                        visible("••••"),
                    "Session field exposed text");
            require(!app.field.composing(), "Session field accepted IME events");
            send(SDLK_A, SDL_KMOD_CTRL);
            require(SDL_SetClipboardText("before"), "Window test needs a working clipboard");
            send(SDLK_C, SDL_KMOD_CTRL);
            send(SDLK_X, SDL_KMOD_CTRL);
            require(app.field.text() == "test-only" && !visible("test-only"), "Cut a session key");
            char* previous = SDL_GetClipboardText();
            require(previous && string(previous) == "before", "Copied a session value");
            SDL_free(previous);
            send(SDLK_RETURN);
            app.start();
            require(!app.server.active() && app.editKey == "admin-token", "Missing admin prompt");
            require(SDL_SetClipboardText("other-secret"), "Window test needs a working clipboard");
            send(SDLK_V, SDL_KMOD_CTRL);
            send(SDLK_RETURN);
            require(app.state.draft == p && !app.state.dirty(app.catalog),
                    "Session edit changed the profile");
#ifdef __linux__
            {
                auto previousHelp = app.serverHelp;
                const auto folder = dir / "review-help";
                atomic_write(folder / "help" / "ninfer-serve.txt", earlierHelp());
                app.serverHelp = ServerHelp::read(folder, app.catalog);
                auto review    = [&](std::vector<SDL_Keycode> script) {
                    require(SDL_AddEventWatch(dialogKeys, &script), SDL_GetError());
                    app.requestStart();
                    SDL_RemoveEventWatch(dialogKeys, &script);
                    require(script.empty(), "Started without reviewing an unlisted option");
                };
                review({SDLK_RETURN});
                require(!app.server.active() && app.state.draft == p &&
                            !app.state.dirty(app.catalog),
                        "Default action started the server or discarded the draft");
                review({SDLK_TAB, SDLK_RETURN});
                require(app.server.active(), "Explicit approval did not start the server");
                app.serverHelp = std::move(previousHelp);
            }
#else
            app.start();
#endif
            auto until = SDL_GetTicks() + 5000;
            while (SDL_GetTicks() < until && app.server.sample.rate < 0) {
                app.tick();
                SDL_Delay(10);
            }
            require(app.server.sample.running == 3, "UI load did not arrive");
            Display display(window, false);
            auto shot = [&](string file) {
                app.render(1280, 864, &display);
                require(display.present(app.scene, 1, shots + "/" + file + ".png"),
                        "Cannot draw scenario");
            };
            shot("running");
            {
                auto before        = app.state;
                app.state.language = "ru";
                app.theme();
                app.state.draft.values = {{"device", "0"}, {"devices", "0,1"}};
                app.nav(1);
                shot("device-conflict-ru");
                require(std::any_of(app.scene.strings.begin(), app.scene.strings.end(),
                                    [](const auto& text) {
                                        return text.starts_with(
                                                   "Выберите один из двух параметров.") &&
                                               text.ends_with("--device · --devices");
                                    }),
                        "Missing conflict on the changes page");
                app.state = before;
                app.theme();
                app.nav(0);
                app.render(1280, 864);
            }
            // Compare the actual right-aligned slot with a free-standing label.
            // CPUI and CUI can give the same digits different advances.
            auto checkDigits = [&](const string& name, const string& value, float width, float size,
                                   bool bold) {
                Scene probe;
                probe.box(0, 0, 1280, 864, 0xffffff);
                probe.text(20, 20, 400, value, 0, size, bold);
                probe.endText(420 - width, 420, 60, value, 0, size, bold);
                auto file = shots + "/" + name + ".png";
                require(display.present(probe, 1, file), "Digit sample capture");
                std::unique_ptr<SDL_Surface, decltype(&SDL_DestroySurface)> image(
                    SDL_LoadPNG(file.c_str()), SDL_DestroySurface);
                require(image != nullptr, SDL_GetError());
                auto bounds = [&](int top) {
                    int first = 500, last = -1;
                    for (int x = 0; x < 460; ++x)
                        for (int y = top; y < top + 25; ++y) {
                            Uint8 r, g, b, a;
                            require(SDL_ReadSurfacePixel(image.get(), x, y, &r, &g, &b, &a),
                                    "Digit pixels");
                            if (r < 160) {
                                first = std::min(first, x);
                                last  = std::max(last, x);
                            }
                        }
                    return std::pair{last - first, last};
                };
                auto [inkWidth, end] = bounds(60);
                require(end >= 417 && end < 420 && std::abs(inkWidth - bounds(20).first) <= 1,
                        "Clipped digit in " + name);
            };
            checkDigits("monitor-address", "127.0.0.1:64343", 400, 13, false);
            // Full-width glyphs occupy one em, with optical tracking from CUI.
            for (bool bold : {false, true})
                for (auto glyph : {"中", "文", "日", "本", "語"})
                    require(std::abs(textWidth(glyph, 16, bold) - 16) < .3f,
                            "Language picker glyphs are missing");
#ifdef __linux__
            exercisePrompts(app);
#endif
            auto target = [&](const string& id) {
                for (auto& item : app.targets)
                    if (item.id == id) return item;
                throw std::runtime_error("Missing action: " + id);
            };
            auto click = [&](const string& id, bool releaseOutside = false) {
                auto button = target(id);
                const auto scale = windowScale(window) / SDL_GetWindowPixelDensity(window);
                SDL_Event e{};
                e.type          = SDL_EVENT_MOUSE_BUTTON_DOWN;
                e.button.button = SDL_BUTTON_LEFT;
                e.button.x      = (button.x + 8) * scale;
                e.button.y      = (button.y + button.h / 2) * scale;
                app.event(e);
                if (id == "new-profile" && app.matches.size() > 7) {
                    const bool motion = app.system.motion;
                    app.system.motion = true;
                    // Keep the button pressed as the profile popup slides into place.
                    for (int ms = 0; ms <= 130; ++ms) {
                        app.transition = SDL_GetTicks() - ms;
                        app.render(app.w, app.h);
                        require(app.pressed >= 0 && size_t(app.pressed) < app.targets.size() &&
                                    app.targets[app.pressed].id == id,
                                "New profile lost the click during the opening animation at " +
                                    std::to_string(ms) + " ms");
                    }
                    app.system.motion = motion;
                }
                app.render(app.w, app.h);
                e.type = SDL_EVENT_MOUSE_BUTTON_UP;
                if (releaseOutside) e.button.x = 0;
                app.event(e);
                app.render(app.w, app.h);
            };
            auto key = [&](SDL_Keycode code) {
                SDL_Event e{};
                e.type    = SDL_EVENT_KEY_DOWN;
                e.key.key = code;
                app.event(e);
                app.render(1280, 864);
            };
            auto copied = [&](string expected) {
                char* data   = SDL_GetClipboardText();
                string value = data ? data : "";
                SDL_free(data);
                require(value == expected,
                        "Unexpected clipboard: " + value + " expected " + expected);
            };
            auto hasTarget = [&](string id) {
                return std::any_of(app.targets.begin(), app.targets.end(),
                                   [&](auto& t) { return t.id == id; });
            };
            {
                const auto initial  = app.state;
                const auto previous = app.formats;
                const auto running  = app.server.instance();
                app.state.language  = "ru";
                app.theme();
                app.nav(0);
                app.state.draft.values["max-concurrency"] = "08";
                app.render(1280, 864);
                require(!hasTarget("unsaved") && !hasTarget(app.t("Нужен перезапуск")),
                        "Integer padding alone requires a save or restart");
                click("saved");
                require(app.page == 1 && app.filterDiff == 2 && visible("Нет изменений") &&
                            !hasTarget("revert-profile"),
                        "Wrong saved profile status");
                app.nav(0);
                app.state.draft.values["api-key"] = "different-session-value";
                app.render(1280, 864);
                require(!hasTarget("unsaved") && hasTarget(app.t("Нужен перезапуск")),
                        "Session value must only affect restart");
                app.state.active                = "Local";
                auto& saved                     = app.state.profiles[app.state.active];
                saved                           = initial.draft.saved();
                saved.model                     = "Qwen3.8-27B.ninfer";
                saved.values["port"]            = "8100";
                app.state.draft.model           = "Qwen4-35B-A3B.ninfer";
                app.state.draft.values["port"]  = "9001";
                app.state.draft.values["top-p"] = "0.95";
                app.state.draft.values.erase("thinking");
                app.state.draft.values.erase("admin-token");
                app.formats.decimal = ",";
                app.render(1280, 864);
                require(visible("Не сохранено · 5"), "Incorrect header edit count");
                click("unsaved");
                require(app.page == 1 && app.filterDiff == 2 && hasTarget("revert-port") &&
                            hasTarget("revert-model") && !hasTarget("revert-max-concurrency") &&
                            !hasTarget("revert-api-key") && visible("0,95") && visible("8100"),
                        "Unsaved page omitted an edit or included equal values");
                for (string lang : {"ru", "en", "de", "es", "fr", "pt", "zh", "ja"}) {
                    app.state.language = lang;
                    app.theme();
                    app.render(1020, 660);
                    require(visible(app.t("Не сохранено") + " · 5") &&
                                visible(app.t("Сохранено")) && visible(app.t("Черновик")) &&
                                !visible("different-session-value") && !visible("test-only") &&
                                !visible("other-secret"),
                            "Wrong comparison labels or exposed session text: " + lang);
                    auto last = target("filter-2"), all = target("revert-profile");
                    require(last.x + last.w <= all.x || last.y + last.h <= all.y,
                            "Filters overlap revert action: " + lang);
                    for (const auto& item : app.scene.items)
                        if (item.text && item.bold && item.size == 13 && item.y >= 80 &&
                            item.y < app.top && item.x >= app.side)
                            require(textWidth(item.text, 13, true) <= item.w,
                                    "Clipped comparison control " + lang + " " + item.text);
                    if (lang == "ru" || lang == "de") shot("profile-edits-" + lang);
                }
                app.state.language = "ru";
                app.theme();
                app.render(1280, 864);
                click("reference-port");
                require(app.sheet == App::Sheet::Reference && app.referenceKey == "port",
                        "Saved comparison lost help");
                key(SDLK_ESCAPE);
                click("revert-port");
                click("revert-thinking");
                click("revert-top-p");
                require(app.state.draft.values.at("port") == "8100" &&
                            app.state.draft.values.at("thinking") == "off" &&
                            !app.state.draft.values.contains("top-p") &&
                            visible("Не сохранено · 2"),
                        "Reverted the wrong profile values");
#ifdef __linux__
                auto answer = [&](std::vector<SDL_Keycode> script) {
                    require(SDL_AddEventWatch(dialogKeys, &script), SDL_GetError());
                    click("revert-profile");
                    SDL_RemoveEventWatch(dialogKeys, &script);
                    require(script.empty(), "Missing revert confirmation");
                };
                answer({SDLK_ESCAPE});
                require(visible("Не сохранено · 2"), "Cancelling reverted the profile");
                answer({SDLK_TAB, SDLK_RETURN});
                require(!hasTarget("unsaved") && !hasTarget("revert-profile") &&
                            app.state.draft.model == saved.model &&
                            app.state.draft.missingKey() == "admin-token" &&
                            app.state.draft.values.at("api-key") == "different-session-value",
                        "Revert lost session state or left edits");
                shot("profile-clean-ru");
                app.state.draft.values.erase("no-ngram-table");
                app.render(1280, 864);
                require(visible("Отключить при запуске"), "Table disable flag read as enabled");
                click("revert-no-ngram-table");
#endif
                app.state.draft        = saved;
                app.state.draft.values = {{"lora", "a.gguf\nb.gguf"},
                                          {"lora-scaled", "c.gguf:0.5"}};
                saved                  = app.state.draft;
                app.state.draft.order  = {"lora", "lora-scaled", "lora"};
                app.render(1280, 864);
                require(hasTarget("revert-order") && visible("Не сохранено · 1"),
                        "No undo for adapter order");
                shot("profile-order-ru");
                click("revert-order");
                require(!hasTarget("unsaved") &&
                            app.state.draft.argv(app.catalog) == saved.argv(app.catalog),
                        "Adapter order was not restored");
                require(app.server.instance() == running && app.server.launch == initial.draft,
                        "Comparing edits affected the active server");
                app.state      = initial;
                app.formats    = previous;
                app.filterDiff = 0;
                app.theme();
                app.nav(0);
                app.render(1280, 864);
            }
            {
                const auto initial = app.state;
                const auto running = app.server.instance();
                const bool expert  = app.expert;
                app.state.language = "ru";
                app.theme();
                app.nav(0);
                app.expert        = false;
                auto& draft       = app.state.draft;
                auto& args        = draft.values;
                args              = {{"port", "9007"},
                                     {"host", "127.0.0.1"},
                                     {"max-context", "4096"},
                                     {"vision", "off"},
                                     {"api-key", "never-display-this"}};
                const auto before = draft;
                app.render(1280, 864);
                click("reset-section-Вычисления");
                require(app.sheet == App::Sheet::Reset &&
                            app.resetReview.keys == Strings{"max-context", "vision"} &&
                            !hasTarget("reset-all"),
                        "Basic reset leaked to another group");
                shot("reset-basic-ru");
                key(SDLK_ESCAPE);
                require(app.sheet == App::Sheet::None && draft == before &&
                            !hasTarget("undo-reset"),
                        "Escape committed a reset");
                click("reset-section-Вычисления");
                click("confirm-reset");
                require(args.size() == 3 && args.at("port") == "9007" &&
                            !hasTarget("reset-section-Вычисления"),
                        "Wrong basic reset");
                click("undo-reset");
                require(draft == before && !hasTarget("undo-reset"), "Undo lost draft values");
                app.expert = true;
                app.nav(0);
                app.render(1280, 864);
                require(
                    std::none_of(app.targets.begin(), app.targets.end(),
                                 [](const auto& t) { return t.id.starts_with("reset-section-"); }),
                    "Common shortcuts have no single reset scope");
                click("reset-max-context");
                require(!args.contains("max-context") && hasTarget("undo-reset"), "No row undo");
                send(SDLK_Z, SDL_KMOD_CTRL);
                require(draft == before, "Keyboard undo did not restore the row");
                app.query = "--port";
                app.render(1280, 864);
                click("reset-section-Сервер и API");
                require(app.resetReview.keys.size() == 3 &&
                            app.resetReview.keys.front() == "port" &&
                            app.resetReview.hidden == Strings{"api-key", "host"} &&
                            !hasTarget("reset-max-context"),
                        "Search hid part of the reset scope");
                for (string lang : {"ru", "en", "de", "es", "fr", "pt", "zh", "ja"}) {
                    app.state.language = lang;
                    app.theme();
                    app.render(1020, 660);
                    require(visible(app.t("Вне поиска") + " · 2") &&
                                visible(app.t("Сбросить") + " · 3") && visible("--api-key") &&
                                visible("--host") && !visible("never-display-this") &&
                                visible(app.t("После отмены сброса ключи нужно ввести заново.")),
                            "Untranslated reset scope or secret in preview: " + lang);
                    require(std::any_of(app.scene.items.begin(), app.scene.items.end(),
                                        [&](const auto& item) {
                                            return item.text && item.alignEnd &&
                                                   item.y >= app.top && item.y < app.bottom &&
                                                   string(item.text) == "9007" &&
                                                   textWidth(item.text, 13, true) <= item.w;
                                        }),
                            "Missing current value in reset preview: " + lang);
                    const auto cancel = target("cancel-reset"), apply = target("confirm-reset");
                    require(cancel.x + cancel.w <= apply.x && apply.x + apply.w <= 1020 &&
                                apply.y >= app.bottom && apply.y + apply.h <= 660,
                            "Clipped reset footer: " + lang);
                    if (lang == "ru" || lang == "ja") shot("reset-search-" + lang);
                }
                app.state.language = "ru";
                app.theme();
                app.render(1280, 864);
                click("cancel-reset");
                require(draft == before && app.query == "--port", "Cancel lost a searched draft");
                click("reset-section-Сервер и API");
                key(SDLK_RETURN);
                require(draft == before && app.sheet == App::Sheet::Reset,
                        "Enter confirmed without a focus");
                click("confirm-reset");
                require(args.size() == 2 && args.at("max-context") == "4096" &&
                            args.at("vision") == "off" &&
                            !hasTarget("reset-section-Сервер и API") && hasTarget("undo-reset"),
                        "Search reset changed unrelated settings");
                shot("reset-undo-ru");
                for (string lang : {"en", "de", "es", "fr", "pt", "zh", "ja", "ru"}) {
                    app.state.language = lang;
                    app.theme();
                    app.render(1020, 660);
                    auto undo = target("undo-reset");
                    int lines = 0;
                    for (const auto& item : app.scene.items) {
                        if (!item.text || item.icon || item.x >= app.side || item.y < undo.y ||
                            item.y >= undo.y + undo.h)
                            continue;
                        require(textWidth(item.text, item.size, item.bold) <= item.w,
                                "Clipped undo label: " + lang);
                        ++lines;
                    }
                    require(lines == 2 && visible(app.t("Отменить сброс")),
                            "Missing undo label: " + lang);
                }
                app.render(1280, 864);
                click("undo-reset");
                require(draft.saved() == before.saved() && draft.missingKey() == "api-key",
                        "Forgotten key restored or unrelated draft lost");
                app.query                  = "device";
                args["device"]             = "0";
                args["device-state-slots"] = "1";
                args["prefix-reuse"]       = "on";
                app.render(1280, 864);
                click("reset-section-Кэш префиксов");
                require(std::find(app.resetReview.keys.begin(), app.resetReview.keys.end(),
                                  "device") == app.resetReview.keys.end() &&
                            visible("--prefix-reuse"),
                        "Cross-section results were reset together");
                args["prefix-reuse"] = "off";
                click("confirm-reset");
                require(args.at("prefix-reuse") == "off" && !hasTarget("undo-reset"),
                        "Confirmed a stale preview");
                app.notice.clear();
                app.expert = false;
                app.nav(0);
                draft = before;
                app.render(1280, 864);
                app.scroll = app.destination = app.max_scroll;
                app.render(1280, 864);
                click("reset-all");
                require(app.resetReview.keys.size() == before.values.size(),
                        "Basic global reset missed overrides");
                key(SDLK_ESCAPE);
                app.nav(1);
                app.filterDiff   = 1;
                const auto layer = dir / "reset-test.ini";
                atomic_write(layer, "port = 9007\n");
                args["config"]      = utf8(layer);
                args["seed"]        = "11";
                args["top-p"]       = "0.9";
                args["top-k"]       = "20";
                args["temperature"] = "0.8";
                args["min-p"]       = "0.05";
                args["lora"]        = "a.gguf\nb.gguf";
                args["lora-scaled"] = "c.gguf:0.5";
                draft.order         = {"lora", "lora-scaled", "lora"};
                const auto layered  = draft.saved();
                app.render(1280, 864);
                require(!app.previewFailed && app.preview.inherited.at("port") == "9007" &&
                            app.preview.pinned(app.catalog.options.at("port"), args.at("port"),
                                               app.preview.inherited.at("port")) &&
                            !hasTarget("reset-port"),
                        "File value should be pinned");
                click("reset-all");
                require(app.resetReview.keys.size() == args.size() && app.max_scroll > 0 &&
                            visible(app.t(
                                "Файлы настроек будут отключены. Сами файлы останутся на диске.")),
                        "Global reset hid pinned values or layer removal");
                shot("reset-all-ru");
                key(SDLK_END);
                app.scroll = app.destination = app.max_scroll;
                app.render(1280, 864);
                require(visible("--vision"), "Bottom of reset list unreachable");
                click("confirm-reset");
                require(args.empty() && draft.order.empty() && draft.model == layered.model &&
                            draft.directory == layered.directory &&
                            readFile(layer) == "port = 9007\n" &&
                            app.server.instance() == running && app.server.launch == initial.draft,
                        "Global reset touched the model, layer file or process");
                click("undo-reset");
                require(draft == layered && draft.missingKey() == "api-key",
                        "Cannot recover pre-reset unsaved options and layer order");
                fs::remove(layer);
                app.state      = initial;
                app.filterDiff = 0;
                app.expert     = expert;
                app.theme();
                app.nav(0);
                app.render(1280, 864);
            }
            {
                const auto initial  = app.state;
                const auto running  = app.server.instance();
                auto& draft         = app.state.draft;
                const auto source   = dir / "base.ini";
                const auto imported = dir / "office.ini";
                const auto json     = dir / "portable.json";
                auto base           = [&](int port) {
                    atomic_write(
                        source, "model = Qwen3.8-27B.ninfer\nport = " + std::to_string(port) +
                                    "\napi-key = old-private\ntop-p = 0.90\nmax-concurrency = 2\n");
                };
                base(8100);
                atomic_write(
                    imported,
                    "model = Qwen3.8-27B.ninfer\napi-key = new-private\nport = 9100\n"
                    "max-concurrency = 4\ntop-p = 0.9\nvision = false\nauto-prefix-grid = true\n");
                draft           = {};
                draft.directory = dir;
                draft.values    = {{"config", "base.ini"},
                                   {"max-concurrency", "8"},
                                   {"vision", "on"},
                                   {"seed", "8"}};
                app.state.resetOptions({"seed"});
                const auto old                          = draft;
                app.state.profiles.at(app.state.active) = old;
                auto openImport                         = [&](const fs::path& file) {
                    app.chosen(2, utf8(file));
                    app.render(1280, 864);
                    require(app.sheet == App::Sheet::Import && app.importReview,
                            "Import skipped review");
                };
                openImport(imported);
                key(SDLK_RETURN);
                require(app.importReview && app.importReview->changes.count() == 5 &&
                            !app.importReview->changes.directory &&
                            !app.importReview->changes.model && !app.importReview->fileView &&
                            app.importReview->rows() == 8,
                        "Wrong number of file settings or launch changes");
                for (string lang : {"ru", "en", "de", "es", "fr", "pt", "zh", "ja"}) {
                    app.state.language = lang;
                    app.theme();
                    app.render(1020, 660);
                    require(
                        visible(app.t("Что изменится") + " · 5") &&
                            visible(app.t("Параметры файла") + " · 8") &&
                            visible(app.t("Ключ из файла")) && !visible("new-private") &&
                            !visible("old-private") && visible("base.ini") &&
                            visible(app.t("Задано в профиле")) && !visible("--top-p") &&
                            visible("8100") && visible("9100") &&
                            visible(app.t(
                                "Файлы настроек будут отключены. Сами файлы останутся на диске.")),
                        "Lost import sources, secret mask or locale: " + lang);
                    auto cancel = target("cancel-import"), replace = target("confirm-import");
                    require(cancel.x + cancel.w <= replace.x && replace.x + replace.w <= 1020 &&
                                replace.y >= app.bottom && replace.y + replace.h <= 660,
                            "Import actions overlap: " + lang);
                    if (lang == "ru" || lang == "ja") shot("import-review-" + lang);
                }
                app.state.language = "ru";
                app.theme();
                app.render(1280, 864);
                key(SDLK_TAB);
                key(SDLK_TAB);
                key(SDLK_RIGHT);
                require(app.importReview->fileView && visible("Qwen3.8-27B.ninfer") &&
                            visible("--top-p") && !visible("new-private") &&
                            !visible("old-private"),
                        "File tab omits unchanged settings or shows credentials");
                shot("import-file-ru");
                key(SDLK_ESCAPE);
                require(!app.importReview && draft == old && app.state.resetCount() == 1,
                        "Dismissed import lost reset history");
                openImport(imported);
                base(8300);
                click("confirm-import");
                require(app.importReview && draft == old && visible("8300") &&
                            visible(app.t("Настройки изменились. Проверьте список ещё раз.")),
                        "Linked file changed without a new review");
                atomic_write(source,
                             "model = Qwen3.8-27B.ninfer\nport = 8300\n"
                             "api-key = replaced-private\ntop-p = 0.90\nmax-concurrency = 2\n");
                click("confirm-import");
                require(app.importReview && draft == old && !visible("replaced-private") &&
                            app.importReview->incoming.missingKey() == "api-key",
                        "Only a linked key changed but the old review was applied");
                click("confirm-import");
                require(!app.importReview && app.state.resetCount() == 0 &&
                            draft.values.at("api-key") == "new-private" &&
                            !draft.values.contains("config") && draft.directory == dir &&
                            app.state.profiles.at(app.state.active) == old &&
                            readFile(source).find("8300") != string::npos,
                        "Import persisted the replacement or lost the session key");
                atomic_write(json, R"({"port":9001,"admin-token":"json-private"})");
                draft = old;
                fs::remove(source);
                openImport(json);
                require(!hasTarget("import-changes") && visible("--admin-token") &&
                            visible("9001") && !visible("json-private") &&
                            visible(app.t("Не удалось сравнить параметры запуска. Проверьте "
                                          "настройки в файле перед импортом.")),
                        "Broken baseline presented as a valid comparison");
                shot("import-unavailable-ru");
                click("cancel-import");
                draft                                   = {};
                app.state.profiles.at(app.state.active) = draft;
                openImport(json);
                atomic_write(json, R"({"port":9002,"admin-token":"other-private"})");
                click("confirm-import");
                require(app.importReview && draft.values.empty() && visible("9002") &&
                            !visible("other-private"),
                        "Changed file bypassed review");
                atomic_write(json, R"({"port":9002,"admin-token":"updated-private"})");
                click("confirm-import");
                require(app.importReview && draft.values.empty() && !visible("updated-private"),
                        "Only the imported key changed but the old review was applied");
                click("confirm-import");
                require(!app.importReview && draft.values.at("port") == "9002" &&
                            draft.values.at("admin-token") == "updated-private",
                        "Reviewed JSON differs from the imported settings");
                atomic_write(imported,
                             "model = test.ninfer\nlora = a.gguf\nlora-scaled = b.gguf:0.5\n"
                             "lora = c.gguf\nport = 8000\ntop-k = 30\nseed = 11\ntop-p = 0.9\n"
                             "max-concurrency = 2\nvision = true\nauto-prefix-grid = true\napi-key = "
                             "tail-private\n");
                openImport(imported);
                require(visible(app.t("В черновике")) && !visible(app.t("Задано в профиле")),
                        "Import presented a draft value as saved");
                click("import-file");
                require(visible("a.gguf") && visible("b.gguf:0.5") && visible("c.gguf") &&
                            app.max_scroll > 0,
                        "Missing repeated assignments");
                key(SDLK_END);
                app.scroll = app.destination = app.max_scroll;
                app.render(1280, 864);
                require(visible("--api-key") && !visible("tail-private"),
                        "Missing final masked file row");
#ifdef __linux__
                auto answerImport = [&](std::vector<SDL_Keycode> script) {
                    require(SDL_AddEventWatch(dialogKeys, &script), SDL_GetError());
                    click("confirm-import");
                    SDL_RemoveEventWatch(dialogKeys, &script);
                    require(script.empty(), "Import skipped unsaved changes prompt");
                };
                answerImport({SDLK_ESCAPE});
                require(app.importReview && draft.values.at("port") == "9002",
                        "Cancelled a dirty import");
                answerImport({SDLK_TAB, SDLK_RETURN});
                require(!app.importReview && State(dir).draft.values.at("port") == "9002" &&
                            readFile(dir / "settings.json").find("private") == string::npos &&
                            draft.values.at("lora") == "a.gguf\nc.gguf" &&
                            draft.entries(app.catalog)[1].first == "lora-scaled",
                        "Saved the wrong profile or reordered imported adapters");
                openImport(json);
                answerImport({SDLK_TAB, SDLK_TAB, SDLK_RETURN});
                require(!app.importReview && draft.values.at("port") == "9002" &&
                            !State(dir).draft.values.contains("lora"),
                        "Discard saved unsaved changes");
#endif
                require(app.server.instance() == running && app.server.launch == initial.draft,
                        "Import interrupted the running server");
                fs::remove(imported);
                fs::remove(json);
                app.state = initial;
                app.state.save();
                app.theme();
                app.nav(0);
                app.render(1280, 864);
            }
            {
                auto initial  = app.state;
                auto instance = app.server.instance();
                auto pid      = app.server.pid();
                httplib::Server occupied;
                int busy = occupied.bind_to_any_port("127.0.0.1");
                require(busy > 0, "Cannot reserve port for restart");
                app.state.draft.values["memory-plan"] = "on";
                app.state.language                    = "ru";
                app.theme();
                app.nav(0);
                app.render(1280, 864);
                require(!hasTarget("start-plan") && !hasTarget(app.t("Нужен перезапуск")) &&
                            visible(app.t("Для расчёта сначала остановите сервер.")),
                        "Plan offers a server restart");
                rejects([&] { app.requestStart(LaunchMode::MemoryPlan); });
                rejects([&] { app.requestStart(LaunchMode::Estimate); });
                rejects([&] { app.requestStart(); });
                require(app.server.pid() == pid && !app.planner.active(),
                        "Plan stopped a living server");
                for (auto& item : app.scene.items)
                    if (item.text && item.text == app.t("Для расчёта сначала остановите сервер."))
                        require(item.y + item.size + 10 <= app.h, "Clipped running server hint");
                shot("memory-plan-running-server");
                app.state.draft.values.erase("memory-plan");
                app.state.draft.values["stats-port"] = std::to_string(busy);
                app.state.language                   = "ru";
                app.state.theme                      = "dark";
                app.theme();
                app.nav(0);
                app.render(1280, 864);
                click("Нужен перезапуск");
                require(app.editKey == "stats-port" && app.field.text() == std::to_string(busy) &&
                            visible("Порт уже занят") && visible("--stats-port"),
                        "Busy metrics port did not open the correct editor");
                shot("metrics-busy");
                key(SDLK_RETURN);
                require(app.editKey == "stats-port", "Accepted the rejected port without an edit");
                app.field.reset("0" + std::to_string(port));
                key(SDLK_RETURN);
                require(app.editKey == "stats-port" && visible("разные порты"),
                        "Accepted the API port as a metrics port");
                shot("port-conflict");
                app.field.reset("0");
                key(SDLK_RETURN);
                require(app.modal.empty() && app.state.draft.values.at("stats-port") == "0" &&
                            app.server.pid() == pid && app.server.instance() == instance &&
                            Json::parse(request(endpoint(p.values) + "/health")).at("status") ==
                                "ok",
                        "Editing a busy port interrupted the original server");
                app.server.checkListeners(app.state.draft.values);
#ifdef __linux__
                auto changed    = app.state.draft.values;
                changed["host"] = "0.0.0.0";
                app.server.checkListeners(changed);
                httplib::Server neighbor;
                require(neighbor.bind_to_port("127.0.0.2", port),
                        "Cannot reserve adjacent listener");
                rejects([&] { app.server.checkListeners(changed); });
                changed["host"] = "127.0.0.2";
                rejects([&] { app.server.checkListeners(changed); });
                neighbor.stop();
#endif
                occupied.stop();
                app.state = std::move(initial);
                app.theme();
            }
            {
                auto before         = app.state;
                const auto instance = app.server.instance();
                auto file           = dir / "DeepSeek-V4.1-Flash.ninfer";
                // A tiny v3 directory with a real component table, one payload byte and no weights.
                const string directory =
                    R"({"components":{"text":{"config":{"architectures":["DeepseekV41ForCausalLM"],"max_position_embeddings":131072}},"dspark":{"config":{"block_size":5}}},"objects":[{"id":"test","kind":"resource","encoding":"raw_bytes_v1","offset":0,"bytes":1}],"files":[{"path":null,"payload_bytes":1}],"bindings":{},"uses":[]})";
                string data("NINFER\0\3", 8);
                for (int i = 0; i < 8; i++)
                    data.push_back(char(uint64_t(directory.size()) >> (8 * i)));
                data.resize(32);
                data += directory;
                data.resize(4097);
                atomic_write(file, data);
                app.state.draft                           = {};
                app.state.draft.model                     = utf8(file);
                app.state.draft.values["max-concurrency"] = "auto";
                app.state.language                        = "ru";
                app.state.theme                           = "dark";
                app.theme();
                app.nav(0);
                app.render(1280, 864);
                auto deadline = SDL_GetTicks() + 5000;
                while (!app.modelInfo().known()) {
                    app.tick();
                    require(SDL_GetTicks() < deadline, "No model preview");
                    SDL_Delay(5);
                }
                shot("model-conflict");
                auto& lanes = app.catalog.options.at("max-concurrency");
                require(app.optionLimits(lanes, app.formats) == "1–64" &&
                            hasTarget("model-issue") && !hasTarget("vision"),
                        "Incompatible automatic count or Vision offered");
                try {
                    click("Нужен перезапуск");
                    throw std::runtime_error("Restart ignored incompatible profile");
                } catch (const ModelConflict& conflict) {
                    require(conflict.issue.key == "max-concurrency" &&
                                app.failureText(conflict).find("вручную") != string::npos,
                            "Wrong model conflict");
                }
                require(app.server.active() && app.server.instance() == instance &&
                            app.state.draft.values.at("max-concurrency") == "auto",
                        "Restart changed process or draft");
                app.render(1280, 864);
                click("model-issue");
                require(app.editKey == "max-concurrency" &&
                            std::find(app.choices.begin(), app.choices.end(), "auto") ==
                                app.choices.end(),
                        "Incompatible option in picker");
                app.field.reset("4");
                key(SDLK_RETURN);
                require(!hasTarget("model-issue") &&
                            app.state.draft.values.at("max-concurrency") == "4",
                        "Conflict still visible after correction");
                app.state.draft.values["spec"]         = "dspark";
                app.state.draft.values["draft-tokens"] = "6";
                app.render(1280, 864);
                click("model-issue");
                require(app.editKey == "draft-tokens" && app.choices.size() == 5 &&
                            app.choices.back() == "5" &&
                            app.modelInfo().baseline(app.catalog.options.at("draft-tokens"),
                                                     app.draftSettings()) == "5",
                        "Wrong edit target or width");
                shot("model-draft-limit");
                key(SDLK_RETURN);
                require(app.editKey == "draft-tokens", "Applied unsupported draft width");
                app.field.reset("5");
                app.render(1280, 864);
                app.field.reset("6");
                key(SDLK_RETURN);
                require(app.editKey == "draft-tokens", "Stale Enter accepted an invalid width");
                app.field.reset("5");
                key(SDLK_RETURN);
                app.state.theme = "light";
                app.theme();
                shot("model-compatible");
                require(!hasTarget("model-issue") &&
                            app.state.draft.values.at("draft-tokens") == "5",
                        "Draft width correction");
                auto savedVersion = app.version;
                app.state.server  = dir / "old-package";
                atomic_write(app.state.server / "help" / "ninfer-serve.txt", earlierHelp());
                app.useVersion("ninfer-serve 2026-12-29.1");
                app.state.draft.values["device-profile"] = "startup";
                shot("server-help");
                auto mismatches = app.launchIssues();
                require(hasTarget("model-issue") && mismatches.size() == 1 &&
                            mismatches.front().fromHelp && mismatches.front().warning,
                        "Missing advisory on a server with older option choices");
                auto note = app.helpNote(app.serverHelp, {{"api-key", "test-only"}});
                require(note.find("--api-key") != string::npos &&
                            note.find("test-only") == string::npos,
                        "Restart note included a credential");
                click("model-issue");
                require(app.page == 4 && app.tab == App::Tab::GPU, "Wrong device mode editor");
                app.render(1280, 864);
                require(!hasTarget("mode-startup") && hasTarget("mode-off"),
                        "Retired device mode was offered");
                const auto withModel   = app.state.draft;
                const string delay     = "prefill-stall-budget-ms";
                app.state.draft        = {};
                app.state.draft.values = {{"max-concurrency", "12"}, {delay, "round"}};
                app.nav(0);
                app.expert = true;
                app.query  = "--kv-capacity";
                app.render(1280, 864);
                require(!hasTarget("automatic-kv-capacity") && hasTarget("kv-capacity"),
                        "A number-only option still had the Auto shortcut");
                app.query = "--" + delay;
                app.render(1280, 864);
                click("model-issue");
                key(SDLK_RETURN);
                require(app.editKey == delay && app.choices.empty() &&
                            app.field.text() == "round" && visible("нет этого режима") &&
                            !visible("По умолчанию · Один шаг генерации") &&
                            app.helpNote(app.serverHelp, app.state.draft.values)
                                .ends_with("--" + delay),
                        "The retired delay was offered, accepted or presented as the default");
                shot("package-number");
                app.field.reset("12");
                atomic_write(app.state.server / "help" / "ninfer-serve.txt", newerHelp());
                app.useVersion("ninfer-serve 2099-01-01.1");
                require(app.field.text() == "12" && app.choices == Strings{"round", "adaptive"},
                        "Changing package erased text or retained the old editor choices");
                app.field.reset("adaptive");
                key(SDLK_RETURN);
                require(app.editKey.empty() && app.state.draft.values.at(delay) == "adaptive" &&
                            app.server.instance() == instance,
                        "The editor did not apply the package's new mode to the draft");
                app.state.draft = withModel;
                app.query.clear();
                app.diagnosticsTab(App::Tab::GPU);
                app.server.launch.values["future-limit"] = "16";
                try {
                    app.connect(dir);
                    finishCheck(app);
                    throw std::runtime_error(
                        "Restart allowed an argument from a different package");
                } catch (const InputError& e) {
                    require(e.subject == "--future-limit" && app.server.instance() == instance &&
                                app.server.active() && app.catalog.options.contains("future-limit"),
                            "A rejected server change interrupted the previous version");
                }
                app.server.launch.values.erase("future-limit");
                app.render(1280, 864);
                require(hasTarget("mode-measure"), "Added GPU mode missing");
                click("mode-measure");
                require(app.state.draft.values.at("device-profile") == "measure",
                        "Added mode ignored");
                app.nav(0);
                app.expert = true;
                app.query.clear();
                app.group                              = "В этой версии";
                app.state.draft.values["future-limit"] = "32";
                shot("version-options");
                require(hasTarget("reset-future-limit") && hasTarget("future-toggle=on") &&
                            !hasTarget("future-auth"),
                        "Missing package editor or unsafe text field");
                click("future-toggle=on");
                require(app.state.draft.values.at("future-toggle") == "on", "Package flag ignored");
                click("reset-future-limit");
                require(!app.state.draft.values.contains("future-limit"), "Package reset ignored");
                app.openReference("future-limit");
                app.useVersion({});
                require(app.referenceKey.empty() &&
                            app.state.draft.values.contains("future-toggle"),
                        "Stale package reference or lost draft");
                app.expert = false;
                app.group.clear();
                app.state = std::move(before);
                app.useVersion(savedVersion);
                require(app.serverHelp.unlisted({{"device-profile", "startup"}}).empty(),
                        "Reverted package kept earlier diagnostics");
                app.theme();
                app.nav(0);
                app.render(1280, 864);
            }
            {
                const auto initial     = app.state;
                const auto instance    = app.server.instance();
                const auto launch      = app.server.launch;
                const auto runningName = app.server.name;
                app.state.load("Local 1");
                app.render(1280, 864);
                click("Нужен перезапуск");
                require(app.editKey == "api-key", "Restart stopped before checking keys");
                shot("session-prompt");
                key(SDLK_ESCAPE);
                require(app.server.instance() == instance &&
                            app.state.draft.missingKey() == "api-key",
                        "Cancel interrupted the running server");
                app.editor("api-key");
                app.render(1280, 864);
                click("Убрать из профиля");
                require(app.state.dirty(app.catalog) && !app.state.draft.values.contains("api-key"),
                        "Explicit removal did not clear the session requirement");
                app.state              = initial;
                app.state.draft.model = "Qwen3.8-27B.ninfer";
                app.state.store("Qwen 27B · DSpine");
                app.editor("port");
                app.render(1280, 864);
                key(SDLK_TAB);
                key(SDLK_SPACE);
                type(" ");
                require(app.field.text() == "8080" && !SDL_TextInputActive(window),
                        "Space replaced the focused preset");
                send(SDLK_TAB, SDL_KMOD_SHIFT);
                require(SDL_TextInputActive(window), "Tab did not return to the field");
                type("9001");
                require(app.field.text() == "9001", "Editor did not regain keyboard focus");
                key(SDLK_ESCAPE);
                const auto savedCount = app.state.profiles.size();
                app.createProfile(false);
                type("Qwen3.8 27B · Сценарии для кода");
                SDL_Rect area{};
                int offset = 0;
                require(SDL_GetTextInputArea(window, &area, &offset) && area.w > offset &&
                            offset > 0,
                        "Missing candidate position");
                auto point = [&](SDL_EventType kind, float dx, int clicks = 1) {
                    auto x  = area.x + dx * windowScale(window) / SDL_GetWindowPixelDensity(window);
                    float y = area.y + area.h / 2;
                    SDL_Event e{};
                    e.type = kind;
                    if (kind == SDL_EVENT_MOUSE_MOTION) {
                        e.motion.x = x;
                        e.motion.y = y;
                    } else {
                        e.button.x      = x;
                        e.button.y      = y;
                        e.button.button = SDL_BUTTON_LEFT;
                        e.button.clicks = clicks;
                    }
                    app.event(e);
                };
                point(SDL_EVENT_MOUSE_BUTTON_DOWN, 0);
                point(SDL_EVENT_MOUSE_MOTION, textWidth("Qwen3.8", 14));
                point(SDL_EVENT_MOUSE_BUTTON_UP, textWidth("Qwen3.8", 14));
                send(SDLK_C, SDL_KMOD_CTRL);
                copied("Qwen3.8");
                auto x = textWidth("Qwen3.8 27B · Сц", 14);
                point(SDL_EVENT_MOUSE_BUTTON_DOWN, x, 2);
                point(SDL_EVENT_MOUSE_BUTTON_UP, x, 2);
                send(SDLK_X, SDL_KMOD_CTRL);
                copied("Сценарии");
                require(app.field.text() == "Qwen3.8 27B ·  для кода", "Double click or cut");
                send(SDLK_V, SDL_KMOD_CTRL);
                key(SDLK_END);
                for (int i = 0; i < 8; i++) send(SDLK_LEFT, SDL_KMOD_SHIFT);
                shot("input-selection");
                send(SDLK_C, SDL_KMOD_CTRL);
                copied("для кода");
                require(SDL_GetTextInputArea(window, &area, &offset), "Lost editor position");
                const int startOffset = offset;
                compose("日本語", 0, 3);
                require(SDL_GetTextInputArea(window, &area, &offset) && offset > startOffset,
                        "Candidate position stayed at the beginning of the selected preedit");
                compose("日本語", 1, 2);
                shot("input-composition");
                key(SDLK_RETURN);
                require(app.field.composing() && visible("日") && visible("本語") &&
                            app.field.text() == "Qwen3.8 27B · Сценарии для кода" &&
                            app.state.profiles.size() == savedCount && !app.modal.empty(),
                        "Preedit changed a profile");
                SDL_Event lost{};
                lost.type = SDL_EVENT_WINDOW_FOCUS_LOST;
                app.event(lost);
                require(!app.field.composing(), "Composition kept after focus loss");
                compose("東京", 2, 0);
                type("東京");
                require(!app.field.composing() && app.field.text() == "Qwen3.8 27B · Сценарии 東京",
                        "IME commit did not replace the selection exactly once");
                key(SDLK_ESCAPE);
                app.prompt("Файл модели", "", "Выбрать модель", [] {});
                type("/mnt/Архив/Модели/Qwen3.8/Локальные эксперименты/Конфигурации/вариант "
                     "12/модель-27B.ninfer");
                shot("input-long");
                require(visible("модель-27B.ninfer") && !visible("/mnt/Архив"), "Lost filename");
                key(SDLK_HOME);
                require(visible("/mnt/Архив") && SDL_GetTextInputArea(window, &area, &offset) &&
                            offset == 0,
                        "Home did not reveal the start of the path");
                key(SDLK_END);
                key(SDLK_LEFT);
                require(visible("модель-27B.ninfer"),
                        "Moving inside a long path lost the filename");
                key(SDLK_ESCAPE);
                app.render(1280, 864);
                shot("profile-title");
                require(std::any_of(app.scene.items.begin(), app.scene.items.end(),
                                    [&](const Item& i) {
                                        return i.text && i.y < app.top &&
                                               string(i.text).find(app.state.active) !=
                                                   string::npos;
                                    }),
                        "Short profile name clipped with spare room in the header");
                {
                    const auto previous = app.state;
                    app.state.active    = "Default";
                    for (string lang : {"ru", "en", "de", "es", "fr", "pt", "zh", "ja"}) {
                        app.state.language = lang;
                        app.theme();
                        app.render(1020, 660, &display);
                        const auto picker = target("choose-profile");
                        const auto name   = app.profileTitle(app.state.active);
                        require(std::any_of(app.scene.items.begin(), app.scene.items.end(),
                                            [&](const Item& i) {
                                                return i.text && i.y >= picker.y &&
                                                       i.y < picker.y + picker.h &&
                                                       i.x >= picker.x &&
                                                       i.x < picker.x + picker.w &&
                                                       string(i.text).ends_with(name);
                                            }),
                                "Default profile clipped in compact header for " + lang);
                        const auto title = app.t("Запуск сервера");
                        require(std::any_of(app.scene.items.begin(), app.scene.items.end(),
                                            [&](const Item& i) {
                                                return i.text && i.y < app.top && i.x >= app.left &&
                                                       i.x < picker.x && i.text == title;
                                            }),
                                "Server title clipped in compact header for " + lang);
                    }
                    app.state = previous;
                    app.theme();
                }
                app.state.store("Рабочий");
                app.state.profiles.clear();
                app.state.profiles["Рабочий"]            = app.state.draft.saved();
                app.state.profiles["Для кода"].model     = "Qwen4-35B-A3B.ninfer";
                app.state.profiles["Эксперименты"].model = "Gemma 4 26B.ninfer";
                app.render(1280, 864);
                click("choose-profile");
                shot("profile-picker");
                compose("КОДА", 4, 0);
                require(app.matches.size() == 3 && app.field.text().empty(),
                        "Preedit filtered the profile list");
                key(SDLK_ESCAPE);
                require(!app.field.composing() && app.sheet == App::Sheet::Profiles,
                        "Preedit closed the list");
                type("КХОДА");
                key(SDLK_HOME);
                key(SDLK_RIGHT);
                key(SDLK_DELETE);
                require(app.matches.size() == 1 && app.matches.front().key == "Для кода",
                        "Profile name lookup");
                key(SDLK_ESCAPE);
                require(app.matches.size() == 3 && app.sheet == App::Sheet::Profiles,
                        "Escape did not clear the profile search");
                key(SDLK_ESCAPE);
                require(app.sheet == App::Sheet::None, "Escape did not close the profile search");
                for (int i = 0; i < 97; ++i)
                    app.state.profiles["Local " + std::to_string(i)].model = "draft.ninfer";
                click("choose-profile");
                app.render(1020, 660);
                require(app.matches.size() == 100 && app.max_scroll > 0, "Large profile list");
                key(SDLK_PAGEDOWN);
                require(app.profileCursor == 7, "Wrong page size in the profile list");
                key(SDLK_END);
                require(app.destination == app.max_scroll, "Cannot reach the last profile");
                app.scroll = app.destination;
                shot("profile-list");
                type("No results");
                key(SDLK_RETURN);
                require(app.sheet == App::Sheet::Profiles && app.matches.empty(),
                        "Empty match selected");
                key(SDLK_ESCAPE);
                type("35b");
                shot("profile-search");
                key(SDLK_RETURN);
                require(app.state.active == "Для кода" && State(dir).active == "Для кода",
                        "Select the first matching model");
                click("choose-profile");
                type("Рабоч");
                click("profile-Рабочий");
                require(app.state.active == "Рабочий", "Mouse selection");
                click("save-menu");
                key(SDLK_DOWN);
                key(SDLK_RETURN);
                type("Сравнение");
                key(SDLK_RETURN);
                require(app.state.active == "Сравнение" &&
                            app.state.draft == app.state.profiles.at("Рабочий"),
                        "Copy profile");
                app.state.draft.values["port"] = "9013";
#ifdef __linux__
                auto answer = [&](string action, std::vector<SDL_Keycode> script) {
                    require(SDL_AddEventWatch(dialogKeys, &script), SDL_GetError());
                    key(SDLK_RETURN);
                    SDL_RemoveEventWatch(dialogKeys, &script);
                    require(script.empty(),
                            "Missing draft prompt for " + action +
                                ", matches=" + std::to_string(app.matches.size()) +
                                ", cursor=" + std::to_string(app.profileCursor) +
                                ", modal=" + std::to_string(!app.modal.empty()) +
                                ", dirty=" + std::to_string(app.state.dirty(app.catalog)));
                };
                app.render(1280, 864);
                click("choose-profile");
                type("Gemma");
                require(app.sheet == App::Sheet::Profiles && app.matches.size() == 1 &&
                            app.matches.front().key == "Эксперименты",
                        "Cannot find destination after editing");
                answer("cancel switch", {SDLK_ESCAPE});
                require(app.state.active == "Сравнение" && app.state.dirty(app.catalog) &&
                            app.sheet == App::Sheet::Profiles,
                        "Cancel lost edits");
                answer("save before switch", {SDLK_RIGHT, SDLK_RETURN});
                require(State(dir).profiles.at("Сравнение").values.at("port") == "9013" &&
                            app.state.active == "Эксперименты",
                        "Save before switching");
                app.state.draft.values["port"] = "9015";
                app.render(1280, 864);
                click("choose-profile");
                click("new-profile");
                type("Чистый");
                answer("discard before creation", {SDLK_LEFT, SDLK_RETURN});
                require(app.state.active == "Чистый" && app.state.draft == Profile{} &&
                            !State(dir).profiles.at("Эксперименты").values.contains("port"),
                        "Discard before creating empty profile");
#endif
                require(app.server.instance() == instance && app.server.name == runningName &&
                            app.server.launch == launch,
                        "Profile edits changed the running server");
                app.state = initial;
                app.state.save();
                app.nav(0);
                app.render(1280, 864);
            }
            app.state.draft.values["port"] = "9999";
            click("api-addresses");
            shot("clients-running");
            click("openai-base");
            copied(endpoint(p.values) + "/v1");
            click("anthropic-base");
            copied(endpoint(p.values));
            click("diag-1");
            {
                const auto previous = app.state.language;
                for (string lang : {"ru", "en", "de", "es", "fr", "pt", "zh", "ja"}) {
                    app.state.language = lang;
                    app.theme();
                    const auto title = app.t("Применить шаблон");
                    for (const string& term : {string("Apply template"), title}) {
                        app.query = term;
                        app.render(1280, 864);
                        const auto& text = app.scene.strings;
                        require(hasTarget("POST /apply-template") &&
                                    std::find(text.begin(), text.end(), title) != text.end(),
                                "Cannot find localized route for " + lang);
                    }
                    if (lang == "ru") {
                        app.query = "llama.cpp";
                        shot("routes-ru");
                        click("POST /apply-template");
                        copied(endpoint(p.values) + "/apply-template");
                    }
                }
                app.query.clear();
                app.state.language = previous;
                app.theme();
                app.render(1280, 864);
            }
            click("double-prefix");
            click("route-search");
            app.field.reset("responses");
            key(SDLK_RETURN);
            require(!hasTarget("POST /v1/responses/compact") &&
                        !hasTarget("POST /v1/responses/{response}/cancel"),
                    "Unsupported method");
            click("GET /v1/responses/{response}");
            app.field.reset("abc #?%");
            shot("identifier");
            key(SDLK_RETURN);
            copied(endpoint(p.values) + "/v1/v1/responses/abc%20%23%3F%25");
            click("route-search");
            app.field.reset("shutdown");
            key(SDLK_RETURN);
            click("POST /shutdown");
            copied(endpoint(p.values) + "/shutdown");
            click("diag-2");
            shot("logs-running");
            click("diag-3");
            click("diag-4");
            require(!hasTarget("measure-start"), "Calibration while running");
            click("mode-startup");
            require(app.server.active() && !app.server.network.contains("device-profile"),
                    "Changed active profiling mode");
            app.state.draft = p;
            app.nav(2);
            shot("recent");
            {
                const auto previous = app.state.language;
                const auto decimal  = app.formats.decimal;
                app.formats.decimal = ",";
                for (string lang : {"ru", "en", "de", "fr", "es", "pt", "zh", "ja"}) {
                    app.state.language = lang;
                    app.theme();
                    auto name = [&](const string& id) {
                        return app.modelTitle(app.catalog.item(id));
                    };
                    const auto mouse       = app.t("управление мышью");
                    const auto recommended = app.t("рекомендуем");
                    const auto drafter     = app.t("Драфтер") + " DFly2.1";
                    for (auto bits : {"2", "2.4"}) {
                        const string id = string("hy41-flash-orbitquant-stq-") + bits + "bit";
                        auto count      = string(bits) == "2" ? "2 " : "2,4 ";
                        require(name(id) == "Hy4.1-flash OrbitQuant STQ · " + string(count) +
                                                app.t("бит") + " · " + app.t("Изображения") +
                                                " · " + drafter,
                                "Missing images, drafter or localized bit depth for " + id);
                    }
                    app.query = app.t("Изображения") + " · " + drafter;
                    app.render(1020, 660);
                    require(hasTarget("details-hy41-flash-orbitquant-stq-2bit") &&
                                hasTarget("details-hy41-flash-orbitquant-stq-2.4bit") &&
                                visible("2,4 " + app.t("бит")) && visible(drafter),
                            "Clipped or unsearchable variant in " + lang);
                    require(name("qwen38-27b-dspine") == "DSpine" &&
                                name("looped-qwen38-27b") == "v3.1.2" &&
                                name("looped-deepseek-v41-flash-1214-titus") == "Jason Titus" &&
                                name("hy41-flash-engram") == "Engram" &&
                                name("edge0-ngram-fp8") == "FP8 (" + recommended + ")",
                            "Lost component identity or recommendation");
                    require(name("nemochonk-flash-uncensored")
                                    .ends_with("(" + app.t("в разработке") + ")") &&
                                name("qwen38-27b").find(app.t("официальная версия")) !=
                                    string::npos &&
                                name("dexter-1-int8").ends_with(mouse + " (" + recommended + ")"),
                            "Untranslated catalog qualifier");
                    auto external = app.catalog.item("dexter-1-int8");
                    external[9]   = "Example, 2.4 bits, with DFly2.1 drafts";
                    require(app.modelTitle(external) ==
                                "Example · 2,4 " + app.t("бит") + " · " + drafter,
                            "Assigned Vision to a model with a drafter only");
                    external[9]   = "Example 3.2, custom build";
                    require(app.modelTitle(external) == external[9].get<string>(),
                            "Changed an unknown model name");
                    for (auto& row : app.catalog.models)
                        require(!app.modelTitle(row).empty(), "Empty catalog title");
                    auto file = [&](const string& id) {
                        return app.fileTitle(app.catalog.item(id));
                    };
                    require(
                        file("hy41-flash-engram").ends_with("Engram · Hy4.1-flash") &&
                            file("deepseek-v41-flash-engram")
                                .ends_with("Engram · DeepSeek-V4.1-Flash") &&
                            file("deepseek-v41-flash-1214-engram")
                                .ends_with("Engram · DeepSeek-V4.1-Flash-1214") &&
                            file("looped-flash-next") ==
                                app.t("Адаптер Loop") + " · Qwen3.8-Flash-Next" &&
                            file("qwen38-27b-dspine").starts_with(app.t("Драфтер") + " · DSpine") &&
                            file("hy41-flash-engram-orbitquant").ends_with("2,4 " + app.t("бит")),
                        "Ambiguous component outside a model card");
                    for (const auto& text :
                         {string("mouse control"), string("УПРАВЛЕНИЕ МЫШЬЮ"), mouse}) {
                        app.query = text;
                        app.render(1020, 660);
                        require(hasTarget("details-dexter-1-int8") &&
                                    hasTarget("details-dexter-1-bf16"),
                                "Cannot search for a catalog title in " + lang);
                    }
                    if (lang == "ru" || lang == "ja") shot("catalog-search-" + lang);
                }
                app.query.clear();
                app.state.language  = previous;
                app.formats.decimal = decimal;
                app.theme();
                app.render(1280, 864);
            }
            click("catalog-order");
            key(SDLK_DOWN);
            key(SDLK_DOWN);
            key(SDLK_RETURN);
            require(app.state.catalogOrder == "family" && State(dir).catalogOrder == "family",
                    "Catalog order not saved");
            auto latest = catalog.models.at(catalog.newest.front());
            auto family = catalog.links(latest).family;
            click("family-" + family);
            require(!app.collapsed.empty(), "Family did not collapse");
            shot("collapsed");
            app.query = family;
            app.render(1280, 864);
            target("details-" + latest[0].get<string>());
            app.query.clear();
            app.render(1280, 864);
            click("family-" + family);
            app.catalogTab = 2;
            app.query      = "qwen38-27b";
            shot("library");
            click("details-qwen38-27b");
            require(app.page == 8 && app.extras.empty(), "Unexpected optional files");
            click("include-looped-qwen38-27b");
            click("include-qwen38-27b-dspine");
            require(app.extras.size() == 2 && app.state.draft == p, "Toggles changed draft");
            click("owners-qwen38-27b-dspine");
            require(app.group == "qwen38-27b-dspine", "Missing shared model list");
            shot("qwen38-options");
            key(SDLK_ESCAPE);
            require(app.page == 2 && app.catalogTab == 2 && app.query == "qwen38-27b",
                    "Lost catalog filter");
            app.nav(7);
            app.notice.clear();
            {
                const auto saved          = app.server.sample.version;
                const string label        = "2026-12-30.10";
                app.server.sample.version = "ninfer-serve " + label;
                app.render(1020, 660, &display);
                const auto& items = app.scene.items;
                auto row          = std::find_if(items.begin(), items.end(), [&](const Item& item) {
                    return item.text && item.alignEnd && item.text == label;
                });
                require(row != items.end(), "Missing server version");
                checkDigits("about-version", label, row->w, row->size, row->bold);
                const auto scale  = windowScale(window) / SDL_GetWindowPixelDensity(window);
                const auto button = target("server-version");
                const float end   = row->x + row->w;
                auto edge         = [&](size_t i) {
                    return end - display.advance(label, 14, app.scene.japanese, true) +
                           display.advance(label.substr(0, i), 14, app.scene.japanese, true);
                };
                auto drag = [&](float from, float to, bool motion) {
                    SDL_Event e{};
                    e.type          = SDL_EVENT_MOUSE_BUTTON_DOWN;
                    e.button.button = SDL_BUTTON_LEFT;
                    e.button.x      = from * scale;
                    e.button.y      = (button.y + button.h / 2) * scale;
                    app.event(e);
                    if (motion) {
                        SDL_Event m{};
                        m.type     = SDL_EVENT_MOUSE_MOTION;
                        m.motion.x = to * scale;
                        m.motion.y = e.button.y;
                        app.event(m);
                        app.render(1020, 660, &display);
                    }
                    e.type     = SDL_EVENT_MOUSE_BUTTON_UP;
                    e.button.x = to * scale;
                    app.event(e);
                };
                auto copy = [&](const string& value) {
                    send(SDLK_C, SDL_KMOD_CTRL);
                    copied(value);
                };
                drag(edge(5), edge(10), true);
                copy("12-30");
                app.render(1020, 660, &display);
                drag(edge(label.size()), edge(11), false);
                copy("10");
                app.render(1020, 660, &display);
                drag(edge(4), 0, true);
                copy("2026");
                send(SDLK_END);
                send(SDLK_LEFT, SDL_KMOD_SHIFT);
                send(SDLK_LEFT, SDL_KMOD_SHIFT);
                send(SDLK_X, SDL_KMOD_CTRL);
                copied("2026");
                send(SDLK_V, SDL_KMOD_CTRL);
                send(SDLK_BACKSPACE);
                send(SDLK_DELETE, SDL_KMOD_SHIFT);
                copy("10");
                send(SDLK_HOME, SDL_KMOD_SHIFT);
                copy(label);
                send(SDLK_HOME);
                send(SDLK_RIGHT, SDL_KMOD_SHIFT);
                copy("2");
                send(SDLK_A, SDL_KMOD_CTRL);
                copy(label);
                require(!SDL_TextInputActive(window), "Version started an editor");
                app.server.sample.version = "ninfer-serve " + app.launcher.build.version;
                app.render(1280, 864, &display);
                require(!app.selectedVersion, "Selection survived a server version change");
                click("server-version");
                auto previousTheme = app.state.theme;
                app.state.theme    = "light";
                app.theme();
                shot("about-same");
                require(std::count_if(items.begin(), items.end(),
                                      [&](const Item& item) {
                                          return !item.text && item.color == app.p.selection;
                                      }) == 1,
                        "Identical versions share a selection");
                key(SDLK_ESCAPE);
                require(!app.selectedVersion, "Escape left the version selected");
                click("server-version");
                send(SDLK_TAB, SDL_KMOD_SHIFT);
                require(app.focus >= 0 && app.targets[app.focus].id == "version",
                        "Shift+Tab after a click skipped the launcher version");
                click("version");
                key(SDLK_TAB);
                require(app.focus >= 0 && app.targets[app.focus].id == "server-version",
                        "Tab after a click skipped the server version");
                key(SDLK_RETURN);
                copy(app.launcher.build.version);
                key(SDLK_TAB);
                require(!app.selectedVersion, "Tab left the version selected");
                click("server-version");
                key(SDLK_HOME);
                for (int i = 0; i < 4; ++i) send(SDLK_RIGHT, SDL_KMOD_SHIFT);
                app.state.theme = "dark";
                app.theme();
                shot("about-selection");
                copy("2026");
                const auto installed = app.version;
                app.server.sample.version.clear();
                app.version.clear();
                app.render(1280, 864, &display);
                require(!hasTarget("server-version") && !app.selectedVersion,
                        "Missing server has a selectable version");
                send(SDLK_C, SDL_KMOD_CTRL);
                copied("2026");
                app.version     = installed;
                app.state.theme = previousTheme;
                app.theme();
                app.server.sample.version = saved;
            }
            shot("about-running");
            click("license", true);
            require(app.sheet == App::Sheet::None, "Drag outside activated a link");
            click("license");
            require(app.sheet == App::Sheet::License && app.max_scroll > 0, "Missing license");
            key(SDLK_ESCAPE);
            click("version");
            send(SDLK_C, SDL_KMOD_CTRL);
            copied("2026-12-30.9");
            app.nav(6);
            require(!app.selectedVersion, "Selection survived opening settings");
            {
                const auto server = app.state.server;
                const auto lang   = app.state.language;
                app.state.server.clear();
                app.render(1020, 660);
                require(!hasTarget(app.t("Скопировать путь")), "Empty server path can be copied");
                auto pathValue   = path("/home/Local/Проекты/模型とアダプター/Настройки локального "
                                        "сервера/Архив сборок/Сервер для работы с "
                                        "текстом/Пользовательские настройки/NInfer-all-2026.12.30");
                app.state.server = pathValue;
                for (auto code : {"ru", "en", "de", "es", "fr", "pt", "zh", "ja"}) {
                    app.state.language = code;
                    app.theme();
                    app.render(1020, 660);
                    auto copy = app.t("Скопировать путь");
                    require(hasTarget(copy) && visible("NInfer-all-2026.12.30") &&
                                std::any_of(app.scene.items.begin(), app.scene.items.end(),
                                            [&](const auto& item) {
                                                if (!item.text) return false;
                                                string line = item.text;
                                                return line.starts_with("/home/") &&
                                                       line.find("…") != string::npos &&
                                                       line.ends_with("/NInfer-all-2026.12.30") &&
                                                       textWidth(line, item.size, item.bold) <=
                                                           item.w;
                                            }),
                            string("Clipped server path in ") + code);
                    if (app.state.language == "ru") {
                        app.focus = -1;
                        for (size_t i = 0; i < app.targets.size(); ++i) {
                            key(SDLK_TAB);
                            if (app.focus >= 0 && app.targets.at(app.focus).id == copy) break;
                        }
                        require(app.focus >= 0 && app.targets.at(app.focus).id == copy,
                                "Copy path is not a tab stop");
                        key(SDLK_RETURN);
                    } else {
                        require(SDL_SetClipboardText("previous"), "Cannot stage clipboard");
                        click(copy);
                    }
                    copied(utf8(pathValue));
                    app.notice.clear();
                }
                app.state.server   = server;
                app.state.language = lang;
                app.focus          = -1;
                app.theme();
            }
            app.render(1280, 864);
            auto originalFormats = app.formats;
            click("Язык приложения");
            key(SDLK_TAB);
            key(SDLK_DOWN);
            key(SDLK_RETURN);
            require(app.state.language == "ru" && app.menuItems.empty(), "Dropdown navigation");
            require(app.formats == originalFormats, "Language change affected regional settings");
            auto saved                     = app.state.draft;
            auto generation                = app.server.instance();
            auto oldFocus                  = app.focus;
            {
                auto original     = app.system;
                auto mode         = app.state.theme;
                auto neutral      = app.state.neutral;
                app.state.theme   = "system";
                app.state.neutral = false;
                app.system        = {};
                app.system.dark   = true;
                app.system.accent = 0x48cb97;
                app.system.motion = false;
                app.theme();
                app.render(1280, 864);
                require(app.dark() && app.p.accent == 0x48cb97 && app.focus == oldFocus &&
                            app.state.draft == saved && app.sheet == App::Sheet::Settings &&
                            app.server.active() && app.server.instance() == generation,
                        "Theme change interrupted the settings or active server");
                app.state.theme   = "light";
                app.system.accent = 0;
                app.theme();
                require(!app.dark() && app.p.accent == 0, "Manual theme overwrote black accent");
                app.state.neutral = true;
                app.theme();
                auto gray         = app.p.accent;
                app.system.accent = 0x72549a;
                app.theme();
                require(!app.dark() && app.p.accent == gray && gray != 0,
                        "A system change replaced the neutral override");
                app.system        = original;
                app.state.theme   = mode;
                app.state.neutral = neutral;
                app.theme();
            }
            app.locale                     = "unsupported";
            app.formats.decimal            = "test";
            app.displayDates["2026-12-31"] = "stale";
            SDL_Event change{};
            change.type = SDL_EVENT_LOCALE_CHANGED;
            app.event(change);
            require(app.formats == originalFormats && app.displayDates.empty() &&
                        app.interfaceLanguage() == "ru" && app.locale == preferred_language() &&
                        app.state.draft == saved && app.focus == oldFocus &&
                        app.server.instance() == generation && app.sheet == App::Sheet::Settings,
                    "Regional change lost the draft or override");
            shot("region");
            // Copy feedback must not cover the update setting when the user
            // opens preferences before it expires.
            for (const auto& item : app.scene.items)
                if (item.text && item.text == app.notice)
                    require(item.y >= app.bottom || item.x < app.left,
                            "Status message covered a settings control");
            {
                app.formats.numbers   = "de-DE";
                app.formats.dates     = "en-HK";
                app.formats.example   = "Thursday, December 31, 2026";
                app.formats.separator = ".";
                app.formats.decimal   = ",";
                app.formats.groups    = {3};
                app.render(1020, 660, &display);
                for (const auto& text : {app.t("Числа") + " · de-DE", app.t("Дата") + " · en-HK",
                                         string("12.345,67"), app.formats.example})
                    require(std::any_of(app.scene.items.begin(), app.scene.items.end(),
                                        [&](const auto& item) {
                                            return item.text && item.text == text &&
                                                   textWidth(item.text, item.size, item.bold) <=
                                                       item.w;
                                        }),
                            "Regional setting clipped a caption or example");
                app.formats = originalFormats;
                app.render(1280, 864, &display);
            }
            app.state.language = "system";
            auto preferred     = preferred_language();
            app.locale         = preferred == "ja" ? "fr" : "ja";
            app.theme();
            app.event(change);
            require(app.interfaceLanguage() == preferred && app.state.draft == saved &&
                        app.server.instance() == generation && app.sheet == App::Sheet::Settings,
                    "System language did not follow the device");
            app.state.language = "ru";
            app.theme();
            click("Без акцента");
            click("Светлая");
            require(!app.dark() && State(dir).neutral, "Appearance not applied");
            for (float height : {660.f, 679.f, 720.f, 800.f}) {
                app.render(1020, height);
                require(app.max_scroll == 0 && target("daily-releases").h == 42 &&
                            target("Язык приложения").h == 38 && target("close-panel").h == 36,
                        "Settings clipped a control within the supported window size");
            }
            app.render(1020, 580);
            require(app.max_scroll > 0, "Short settings sheet cannot scroll");
            app.scroll = app.destination = app.max_scroll;
            app.render(1020, 580);
            require(target("daily-releases").h == 42, "Last setting cannot scroll into view");
            app.render(1020, 660);
            require(app.scroll == 0 && app.destination == 0 && target("Язык приложения").h == 38,
                    "Settings kept a stale scroll offset after resize");
            key(SDLK_ESCAPE);
            require(app.page == 7 && app.sheet == App::Sheet::None && app.server.active() &&
                        app.state.draft == p,
                    "Lost context under settings");
            click("open-updates");
            require(app.page == 3, "About link missed");
            {
                app.render(1280, 864);
                require(std::find(app.scene.strings.begin(), app.scene.strings.end(),
                                  app.t("Встроенный каталог")) != app.scene.strings.end(),
                        "Offline first launch did not identify the bundled catalog");
                click("auto-launcher");
                require(State(dir).autoLauncher, "Opt-in was not saved");
                Metadata received;
                received.desktop = launcherRelease(dir, "linux-x64");
                app.useMetadata(std::move(received));
                require(app.launcher.busy(), "Missing background launcher update");
                awaitUpdate(app.launcher);
                require(app.launcher.queued() == updateVersion && app.state.draft == saved &&
                            app.server.instance() == generation && app.server.active(),
                        "Preparing the launcher interrupted the active server or draft");
                app.notice.clear();
                shot("launcher-running");
                click("Отменить обновление");
                click("auto-launcher");
                app.desktopRelease = nullptr;
                require(!State(dir).autoLauncher, "Opt-out was not saved");
            }
            app.diagnosticsTab(App::Tab::Monitor);
            app.notice.clear();
            app.state.neutral = false;
            app.theme();
            auto stateShot = [&](const string& flag, Sample::Phase phase) {
                atomic_write(dir / flag, "1");
                awaitSample(app.server, [&](const Sample& s) { return s.phase == phase; });
                shot("monitor-" + flag);
                fs::remove(dir / flag);
            };
            stateShot("loading", Sample::Phase::Loading);
            stateShot("unavailable", Sample::Phase::Unavailable);
            stateShot("deny-load", Sample::Phase::NoLoad);
            awaitSample(app.server, [](const Sample& s) { return s.rate >= 0; });
            require(app.server.rates.size() == 1, "Stale throughput history");
            if (archive.empty()) {
                for (size_t i = 0; i < Server::historyLimit; ++i)
                    awaitSample(app.server, [](const Sample& s) { return s.rate >= 0; });
                require(app.server.rates.size() == Server::historyLimit,
                        "Unbounded throughput history");
            }
            shot("monitor");
            app.state.theme = "dark";
            app.theme();
            shot("monitor-dark");
            {
                const auto previous    = app.state.language;
                const auto sample      = app.server.sample;
                const auto formats     = app.formats;
                app.formats.groups     = {3};
                app.formats.separator  = " ";
                app.server.sample.gpus = {{"0", {100, 87123. * 1048576, 98304. * 1048576}}};
                const auto rates       = app.server.rates;
                for (auto& value : app.server.rates) value *= 250;
                app.server.rates.back() = app.server.sample.rate = 12345;
                for (string lang : {"ru", "en", "de", "fr", "es", "pt", "zh", "ja"}) {
                    app.state.language = lang;
                    app.theme();
                    auto fits = [&](const string& text) {
                        auto label = std::find_if(
                            app.scene.items.begin(), app.scene.items.end(),
                            [&](const auto& item) { return item.text && text == item.text; });
                        require(label != app.scene.items.end() &&
                                    textWidth(text, label->size, label->bold) <= label->w,
                                "Missing or clipped reading in " + lang + " " + text);
                    };
                    const auto rate = "12 345 " + app.t("ток/с");
                    app.nav(0);
                    app.render(1020, 660);
                    fits("GPU 0");
                    fits("VRAM · " + app.t("МиБ"));
                    fits("87 123 / 98 304");
                    fits(rate);
                    fits(app.t("Генерация"));
                    if (lang == "ru" || lang == "ja" || lang == "fr") shot("status-units-" + lang);
                    app.diagnosticsTab(App::Tab::Monitor);
                    app.render(1020, 660);
                    fits(rate);
                    if (lang == "ru") shot("monitor-units-ru");
                }
                app.server.rates   = rates;
                app.server.sample  = sample;
                app.formats        = formats;
                app.state.language = previous;
                app.theme();
                app.render(1280, 864);
            }
            auto countLabel = [&](const string& text) {
                return std::count(app.scene.strings.begin(), app.scene.strings.end(), app.t(text));
            };
            require(countLabel("Монитор") == 1 && countLabel("Занято мест") == 1 &&
                        countLabel("Нужен перезапуск") == 0,
                    "Monitor repeated its own controls");
            auto beforePort                = app.state.draft;
            app.state.draft.values["port"] = "19033";
            app.render(1020, 660);
            require(target(app.t("Нужен перезапуск")).x >
                        target("api-addresses").x + target("api-addresses").w,
                    "Restart overlaps the API shortcut");
            app.state.draft = beforePort;
            app.state.theme = "light";
            app.theme();
            auto part = catalog.item("qwen4-35b-a3b-openuncensored");
            auto file = utf8(catalog.file(part));
            atomic_write(dir / "models" / path(file), "local fixture");
            app.state.digests[file] = part[6];
            require(!app.different(part), "False checkpoint notification");
            app.state.digests[file] = "old";
            require(app.different(part), "Missing checkpoint notification");
            auto original     = app.server.launch;
            app.expectedModel = app.server.sample.model;
            auto pending      = std::make_shared<Replacement>(app.state);
            pending->prepare({}, {});
            app.monitor(pending, original, "Local 1");
            app.deadline = 0;
            app.tick();
            require(!app.pending && app.server.active() && app.server.launch == original,
                    "Health timeout recovery");
            if (!archive.empty()) exerciseUpdates(app, archive, shot);
            app.server.stop();
            if (archive.empty()) {
                auto before = app.state;
                httplib::Server busy;
                int number = busy.bind_to_any_port("127.0.0.1");
                require(number > 0, "Cannot reserve port for start");
                app.notice.clear();
                app.state.draft = p;
                app.state.draft.values.erase("port");
                auto file = dir / "occupied.ini";
                atomic_write(file, "port = " + std::to_string(number) + "\n");
                app.state.draft.values["config"] = utf8(file);
                app.state.theme                  = "light";
                app.nav(0);
                for (string lang : {"ru", "en", "de", "es", "fr", "pt", "zh", "ja"}) {
                    app.state.language = lang;
                    app.theme();
                    app.render(1280, 864);
                    click("start-server");
                    auto warning = app.listenMessage(ListenError::Busy);
                    require(app.editKey == "port" && app.field.text() == std::to_string(number) &&
                                !warning.empty() &&
                                visible(wrapText(warning, 150, 13, false).front()) &&
                                !visible("test-only") && !app.server.active(),
                            "Missing localized start error for " + lang);
                    if (lang == "ru" || lang == "ja") shot("port-busy-" + lang);
                    key(SDLK_ESCAPE);
                }
                app.editor("host");
                app.field.reset("https://localhost:9000");
                app.render(1280, 864);
                key(SDLK_RETURN);
                require(app.editKey == "host", "Accepted a URL as a host name");
                key(SDLK_ESCAPE);
                auto priorExpert   = app.expert;
                app.expert         = true;
                app.state.language = "ru";
                app.state.theme    = "dark";
                app.theme();
                app.nav(0);
                app.state.draft                = p;
                app.state.draft.model          = utf8(dir / "estimate-ok.ninfer");
                app.state.draft.values["port"] = std::to_string(number);
                {
                    const auto original = app.state.draft;
                    auto& form          = app.state.draft;
                    app.expert          = false;
                    form.model.clear();
                    app.render(1280, 864);
                    require(!hasTarget("estimate-memory"), "Cannot measure without a model");
                    form.model                  = utf8(dir / "estimate-inline.ninfer");
                    form.values["log-level"]    = "off";
                    form.values["max-context"]  = "4096";
                    form.values["devices"]      = "0,2";
                    form.values["loop-adapter"] = "overlay.ninfer";
                    const auto saved            = form;
                    const auto runtime          = app.version;
                    app.version.clear();
                    app.render(1280, 864);
                    require(hasTarget("estimate-install") && !hasTarget("estimate-memory"),
                            "Missing runtime should lead to installation");
                    app.version = runtime;
                    shot("estimate-ready");
                    auto finish = [&] {
                        const auto end = SDL_GetTicks() + 5000;
                        while (app.planner.active() && SDL_GetTicks() < end) {
                            app.tick();
                            SDL_Delay(10);
                        }
                        app.render(1280, 864);
                        require(!app.planner.active() && app.page == 0 && !app.server.active(),
                                "A setup estimate left the form or started a listener");
                    };
                    click("estimate-memory");
                    require(hasTarget("stop-plan") && !hasTarget("estimate-memory"),
                            "Cannot cancel the estimate from setup");
                    finish();
                    require(app.planner.exitStatus == 0 && form == saved &&
                                hasTarget("start-server") && hasTarget("estimate-report") &&
                                !visible("test-only"),
                            "Estimate damaged the draft or changed the launch mode: " +
                                app.planner.log);
                    shot("estimate-basic");
                    app.expert = true;
                    for (string lang : {"ru", "en", "de", "es", "fr", "pt", "zh", "ja"}) {
                        app.state.language = lang;
                        app.theme();
                        app.render(1020, 660);
                        require(visible("26" + app.formats.decimal + "6 " + app.t("ГиБ")) &&
                                    visible("1" + app.formats.decimal + "25 " + app.t("ГиБ")) &&
                                    visible(app.number(8192)) && visible(app.t("KV-кэш")) &&
                                    visible(app.t("Рассчитать память")),
                                "Missing localized setup estimate: " + lang);
                        if (lang == "ru" || lang == "ja") shot("estimate-expert-" + lang);
                    }
                    app.state.language = "ru";
                    app.theme();
                    app.render(1280, 864);
                    click("estimate-report");
                    require(app.page == 4 && hasTarget("copy-plan") && visible("GPU 2"),
                            "No device breakdown for the estimate");
                    shot("estimate-report");
                    app.nav(0);
                    form.values["max-context"] = "8192";
                    app.render(1280, 864);
                    require(!hasTarget("estimate-report") &&
                                !visible("26" + app.formats.decimal + "6"),
                            "Stale estimate after a context change");
                    form = saved;
                    app.render(1280, 864);
                    click("estimate-memory");
                    form.values.erase("loop-adapter");
                    finish();
                    require(!hasTarget("estimate-report"),
                            "Stale estimate after an adapter edit in flight");
                    form = saved;
                    app.render(1280, 864);
                    click("estimate-memory");
                    finish();
                    require(hasTarget("estimate-report"), "Repeat estimate missing");
                    atomic_write(path(form.model), "replacement");
                    const auto until = SDL_GetTicks() + 5000;
                    while (app.estimate && SDL_GetTicks() < until) {
                        app.tick();
                        SDL_Delay(20);
                    }
                    app.render(1280, 864);
                    require(!hasTarget("estimate-report"), "Replaced file kept its estimate");
                    form       = original;
                    form.model = utf8(dir / "estimate-fail.ninfer");
                    app.render(1280, 864);
                    click("estimate-memory");
                    finish();
                    require(visible(app.t("Не удалось рассчитать память")) &&
                                hasTarget("estimate-report") && hasTarget("estimate-memory") &&
                                !visible("test-only"),
                            "Estimate error or retry missing");
                    shot("estimate-error");
                    form = original;
                }
                app.query                      = "--memory-plan";
                app.render(1280, 864);
                click("memory-plan");
                require(hasTarget("start-plan") && !hasTarget("start-server") &&
                            !hasTarget("api-addresses"),
                        "A one-shot launch offers an API");
                shot("memory-plan-setup");
                click("reference-memory-plan");
                require(visible("Рассчитать память") && visible("--copies") &&
                            !app.referenceOriginal,
                        "Missing estimate instructions");
                shot("memory-plan-help");
                key(SDLK_ESCAPE);
                auto estimate = app.state.draft;
                auto waitPlan = [&] {
                    auto until = SDL_GetTicks() + 5000;
                    while (app.planner.active() && SDL_GetTicks() < until) {
                        app.tick();
                        SDL_Delay(10);
                    }
                    app.render(1280, 864);
                    require(!app.server.active() && !app.planner.active() && app.page == 4 &&
                                app.tab == App::Tab::Log,
                            "One-shot job did not finish in the log");
                };
                click("start-plan");
                require(app.planner.active() && !app.server.active() && hasTarget("stop-plan"),
                        "Missing memory plan process");
                rejects([&] { app.start(); });
                rejects([&] { app.connect(dir); });
                waitPlan();
                require(app.planner.exitStatus == 0 && app.state.draft == estimate &&
                            hasTarget("copy-plan") && app.planSummary.devices.size() == 2 &&
                            !visible("test-only"),
                        "Plan result or profile changed: " + app.planner.log);
                for (string lang : {"ru", "en", "de", "es", "fr", "pt", "zh", "ja"}) {
                    app.state.language = lang;
                    app.theme();
                    app.render(1020, 660);
                    require(visible(app.t("Расчёт завершён")) && visible(app.number(8192)) &&
                                visible("GPU 2") && visible(regionalTimestamp(app.planStarted)) &&
                                visible("11" + app.formats.decimal + "6 " + app.t("ГиБ")) &&
                                !visible("weights 11") && !visible("test-only"),
                            "Missing localized plan: " + lang);
                    for (auto& item : app.scene.items) {
                        if (!item.text || item.y < app.top || item.x < app.left) continue;
                        const string label = item.text;
                        if (item.y >= app.bottom || label == app.t("Рабочая память") ||
                            label == app.t("Кэш экспертов") || label == app.t("Токены в KV-кэше") ||
                            label == app.t("Копировать отчёт"))
                            require(textWidth(label, item.size, item.bold) <= item.w + 0.5f,
                                    "Clipped plan control: " + lang + " " + label);
                    }
                    if (lang == "ru" || lang == "ja") shot("memory-plan-" + lang);
                }
                app.state.language = "ru";
                app.theme();
                app.render(1280, 864);
                click("copy-plan");
                copied(app.planner.log);
                click("plan-details");
                require(visible("weights 11.6 GiB"), "Original memory plan unavailable");
                click("leave-plan");
                require(!app.state.draft.values.contains("memory-plan") &&
                            hasTarget("start-server"),
                        "Cannot return to serving");
                app.state.draft       = estimate;
                app.state.draft.model = utf8(dir / "estimate-fail.ninfer");
                app.render(1280, 864);
                click("start-plan");
                waitPlan();
                require(app.planner.exitStatus == 1 && visible(app.t("Подробности ошибки")) &&
                            !visible("allocation failed"),
                        "Raw server text replaced localized error");
                shot("memory-plan-error");
                click("plan-details");
                require(visible("allocation failed") && !visible("\x1b") && visible("<redacted>") &&
                            !visible("test-only") && app.planSummary.devices.empty(),
                        "Stale plan or unmasked error");
                shot("memory-plan-error-details");
                app.state.draft.model               = utf8(dir / "estimate-quiet.ninfer");
                app.state.draft.values["log-level"] = "off";
                click("start-plan");
                waitPlan();
                require(visible("--log-level info") && !hasTarget("copy-plan"),
                        "Missing quiet log hint");
                app.state.draft       = estimate;
                app.state.draft.model = utf8(dir / "estimate-long.ninfer");
                app.render(1280, 864);
                click("start-plan");
                shot("memory-plan-wait");
#ifdef __linux__
                std::vector<SDL_Keycode> cancel{SDLK_RIGHT, SDLK_RETURN};
                require(SDL_AddEventWatch(dialogKeys, &cancel), SDL_GetError());
                click("stop-plan");
                SDL_RemoveEventWatch(dialogKeys, &cancel);
                require(cancel.empty() && app.planner.cancelling() &&
                            visible(app.t("Отмена операции…")),
                        "A pending measurement ignored cancellation");
                waitPlan();
                require(!app.planner.active() && visible(app.t("Расчёт остановлен")),
                        "Could not cancel measurement");
#else
                app.planner.stop();
#endif
                app.state.draft = p;
                atomic_write(file, "memory-plan = true\n");
                app.state.draft.values["config"] = utf8(file);
                app.render(1280, 864);
                require(hasTarget("start-plan") && visible(app.t("Файлы настроек")),
                        "Missing inherited plan");
                click("leave-plan");
                require(app.page == 9 && app.state.draft.values.contains("config"),
                        "Changed an INI flag silently");
                app.expert = priorExpert;
                app.notice.clear();
                busy.stop();
                app.state = std::move(before);
                app.theme();
                app.state.draft.values = {{"host", "::"}, {"port", "9321"}, {"stats-port", "9100"}};
                app.nav(4);
                app.render(1280, 864);
                click("diag-1");
                click("route-port");
                key(SDLK_DOWN);
                key(SDLK_DOWN);
                key(SDLK_RETURN);
                click("GET /v1/load");
                copied("http://[::1]:9100/v1/load");
                require(hasTarget("GET /health") && hasTarget("GET /metrics") &&
                            hasTarget("GET /stats") && !hasTarget("GET /v1/stats") &&
                            !hasTarget("POST /v1/responses"),
                        "Statistics port");
                app.interfaces     = {{"Test", "::1"}, {"Extra", "fd00::7"}};
                app.nextInterfaces = SDL_GetTicks() + 30000;
                app.render(1280, 864);
                click("interfaces");
                key(SDLK_DOWN);
                key(SDLK_RETURN);
                click("GET /health");
                copied("http://[fd00::7]:9100/health");
                app.interfaces.pop_back();
                app.render(1280, 864);
                click("GET /health");
                copied("http://[::1]:9100/health");
                {
                    const auto motion = app.system.motion;
                    app.system.motion = false;
                    for (int i = 1; i <= 48; ++i)
                        app.interfaces.push_back(
                            {"enp" + std::to_string(i) + "s0", "fd00::" + std::to_string(i)});
                    app.render(1280, 864);
                    click("interfaces");
                    auto before = app.destination;
                    key(SDLK_END);
                    app.render(1020, 660);
                    require(visible("enp48s0   ·   fd00::48") && app.destination == before,
                            "End did not reveal the last interface in the open list");
                    key(SDLK_RETURN);
                    click("GET /health");
                    copied("http://[fd00::48]:9100/health");
                    click("interfaces");
                    require(visible("enp48s0   ·   fd00::48"), "Current interface outside list");
                    auto rightOffset = app.w - app.thumbX;
                    app.render(1020, 660);
                    auto listTop = app.trackTop;
                    require(app.w - app.thumbX == rightOffset, "Lost the right menu anchor");
                    key(SDLK_ESCAPE);
                    app.render(1020, 660);
                    auto source = target("interfaces");
                    require(listTop >= source.y + source.h && listTop < source.y + source.h + 24,
                            "Menu covered the wrapped interface selector");
                    // Lower down the page the same list must fit fewer rows.
                    app.render(1280, 864);
                    app.selectInterface(320);
                    app.render(1280, 864);
                    auto oldRows = app.menuRows;
                    app.render(1020, 660);
                    require(app.menuRows < oldRows && app.menuScroll == app.menuLimit,
                            "A shorter menu hid the current choice");
                    key(SDLK_UP);
                    key(SDLK_RETURN);
                    require(app.interfaceHost == "fd00::47", "Up did not step from the selection");
                    click("interfaces");
                    key(SDLK_HOME);
                    key(SDLK_PAGEDOWN);
                    shot("interfaces-scroll");
                    key(SDLK_PAGEUP);
                    key(SDLK_RETURN);
                    require(app.interfaceHost == "::1", "Lost the first interface");
                    auto scrollList = [&](float amount) {
                        SDL_Event e{};
                        e.type    = SDL_EVENT_MOUSE_WHEEL;
                        e.wheel.y = amount;
                        app.event(e);
                        app.render(1280, 864);
                    };
                    const auto scale = windowScale(window) / SDL_GetWindowPixelDensity(window);
                    auto pointer     = [&](Uint32 type, float x, float y) {
                        SDL_Event e{};
                        e.type = type;
                        if (type == SDL_EVENT_MOUSE_MOTION) {
                            e.motion.x = x * scale;
                            e.motion.y = y * scale;
                        } else {
                            e.button.button = SDL_BUTTON_LEFT;
                            e.button.x      = x * scale;
                            e.button.y      = y * scale;
                        }
                        app.event(e);
                        app.render(1280, 864);
                    };
                    click("interfaces");
                    scrollList(-.125f);
                    require(!app.menuItems.empty() && app.menuScroll > 0 &&
                                app.menuScroll == app.menuDestination && app.destination == before,
                            "Reduced motion dropped a fractional scroll or scrolled the page");
                    const auto smallStep = app.menuScroll;
                    scrollList(-.125f);
                    require(std::abs(app.menuScroll - 2 * smallStep) < .001f,
                            "Lost wheel precision");
                    // Let go outside the track, after dragging beyond the bottom of the list.
                    auto edge = app.thumbX - 7;
                    pointer(SDL_EVENT_MOUSE_BUTTON_DOWN, edge, app.thumbTop + 6);
                    pointer(SDL_EVENT_MOUSE_MOTION, edge - 85, app.trackBottom + 8);
                    pointer(SDL_EVENT_MOUSE_BUTTON_UP, edge - 85, app.trackBottom + 8);
                    require(app.menuScroll == app.menuLimit && visible("enp48s0   ·   fd00::48") &&
                                app.interfaceHost == "::1" && !app.dragging,
                            "Drag selected an interface");
                    app.render(1020, 660);
                    require(app.menuScroll > 0, "Resize undid manual scrolling");
                    app.render(1280, 864);
                    pointer(SDL_EVENT_MOUSE_BUTTON_DOWN, edge, app.trackTop + 5);
                    pointer(SDL_EVENT_MOUSE_BUTTON_UP, edge, app.trackTop + 5);
                    require(app.menuScroll < app.menuLimit && app.menuScroll > 0,
                            "Track did not page up");
                    key(SDLK_HOME);
                    const auto inside = edge - 70;
                    const auto second = app.trackTop + 54;
                    pointer(SDL_EVENT_MOUSE_BUTTON_DOWN, inside, second);
                    scrollList(-1);
                    pointer(SDL_EVENT_MOUSE_BUTTON_UP, inside, second);
                    require(!app.menuItems.empty() && app.interfaceHost == "::1",
                            "Wheel during press chose a different row");
                    key(SDLK_HOME);
                    pointer(SDL_EVENT_MOUSE_BUTTON_DOWN, inside, second);
                    app.render(1020, 660);
                    pointer(SDL_EVENT_MOUSE_BUTTON_UP, inside, second);
                    require(!app.menuItems.empty() && app.interfaceHost == "::1",
                            "Resize during press chose an interface");
                    app.system.motion = true;
                    scrollList(-8);
                    require(app.menuScroll == 0 && app.menuDestination > 0,
                            "Missing scroll easing");
                    double previous = 0;
                    for (int n = 0; n < 180 && app.animating; ++n) {
                        SDL_Delay(6);
                        app.scrollFrame();
                        require(app.menuScroll >= previous && app.menuScroll <= app.menuDestination,
                                "List overshot its destination");
                        previous = app.menuScroll;
                    }
                    require(!app.animating && app.menuScroll == app.menuDestination &&
                                app.destination == before,
                            "List did not settle independently");
                    app.render(1280, 864);
                    pointer(SDL_EVENT_MOUSE_BUTTON_DOWN, edge, app.thumbTop + 8);
                    SDL_Event lost{};
                    lost.type = SDL_EVENT_WINDOW_FOCUS_LOST;
                    app.event(lost);
                    pointer(SDL_EVENT_MOUSE_MOTION, edge, app.trackBottom);
                    require(!app.dragging && app.menuScroll == previous, "Stuck scrollbar capture");
                    key(SDLK_ESCAPE);
                    require(app.interfaceHost == "::1" && app.menuItems.empty() &&
                                app.destination == before,
                            "Cancelling a list changed the page");
                    app.interfaces.resize(1);
                    app.system.motion = motion;
                }
                app.state.draft.values["host"] = "bad host";
                app.render(1020, 660);
                require(!hasTarget("GET /health"), "Invalid host copied");
                app.state.draft   = p;
                app.state.theme   = "dark";
                app.state.neutral = false;
                app.theme();
                app.notice.clear();
                app.diagnosticsTab(App::Tab::GPU);
                app.hardware = {0, {}, "Драйвер NVIDIA не найден"};
                app.gpuCacheKey.clear();
                app.render(1280, 864);
                require(!hasTarget("measure-start") && !hasTarget("measure-device"),
                        "No driver actions");
                app.hardware = cards;
                app.gpuCacheKey.clear();
                app.render(1280, 864);
                for (string mode : {"auto", "off", "calibrate", "startup"}) {
                    click("mode-" + mode);
                    require(app.state.draft.values.at("device-profile") == mode, "Mode mismatch");
                    auto arguments = app.state.draft.argv(catalog);
                    auto it = std::find(arguments.begin(), arguments.end(), "--device-profile");
                    require(it != arguments.end() && it + 1 != arguments.end() && it[1] == mode,
                            "Profile argument");
                }
                require(app.serverHelp.reportPreview, "Did not recognize report support");
                app.serverHelp.reportPreview = false;
                app.render(1280, 864);
                require(!hasTarget("measure-preview") && hasTarget("measure-start"),
                        "Unsupported preview or missing local mode");
                app.serverHelp.reportPreview = true;
                app.render(1280, 864);
                click("measure-preview");
                require(app.prepareReport, "Report opt-in");
                click("diag-3");
                click("diag-4");
                require(!app.prepareReport, "Consent survived navigation");
                click("measure-device");
                require(app.menuItems.size() == 3 && app.menuItems[1].starts_with("GPU 2") &&
                            app.menuItems[2].ends_with("NVIDIA GeForce RTX 5090"),
                        "Visible device names");
                SDL_Delay(145);
                shot("gpu-menu");
                auto leftOffset = app.targets.at(1).x;
                app.render(1020, 660);
                require(app.targets.at(1).x == leftOffset, "GPU list moved away from its button");
                key(SDLK_DOWN);
                key(SDLK_RETURN);
                require(app.measureId == "2" && !app.prepareReport &&
                            !app.state.draft.values.contains("device"),
                        "One-shot device leaked to profile");
                shot("gpu-selected");
                click("mode-reset");
                require(!app.state.draft.values.contains("device-profile"), "Mode reset");
#ifdef __linux__
                {
                    std::atomic<int> requests = 0;
                    auto& report              = app.calibrator.report;
                    report       = CalibrationReport([&](auto&, auto&, auto& proof, auto& data) {
                        ++requests;
                        if (proof.empty())
                            return ninfer::calibrate::ReportResponse{
                                200, Json{{"ticket", string(64, 'a')}}.dump()};
                        require(data == reportFixture(1400), "Wrong report");
                        if (requests == 2) throw TransferError(503, "offline");
                        return ninfer::calibrate::ReportResponse{201, R"({"accepted":true})"};
                    });
                    auto respond = [&](string id, bool yes) {
                        std::vector<SDL_Keycode> keys;
                        if (yes) keys.push_back(SDLK_RIGHT);
                        keys.push_back(SDLK_RETURN);
                        require(SDL_AddEventWatch(dialogKeys, &keys), SDL_GetError());
                        click(id);
                        SDL_RemoveEventWatch(dialogKeys, &keys);
                        require(keys.empty(), "Missing consent prompt");
                    };
                    auto complete = [&] {
                        auto limit = SDL_GetTicks() + 6000;
                        while ((app.calibrator.active() || report.busy()) &&
                               SDL_GetTicks() < limit) {
                            app.tick();
                            SDL_Delay(4);
                        }
                        app.notice.clear();
                        app.render(1280, 864);
                    };
                    auto prepare = [&] {
                        click("measure-preview");
                        respond("measure-start", true);
                        complete();
                        require(report.available() && !app.prepareReport && requests == 0,
                                "Early submission");
                    };
                    prepare();
                    click("report-discard");
                    require(!report.available() && !report.accepted && !requests,
                            "Discard sent data");
                    prepare();
                    shot("gpu-report");
                    click("report-json");
                    click("report-copy");
                    copied(reportFixture(1400));
                    app.notice.clear();
                    shot("gpu-json");
                    string full;
                    for (auto& line : app.reportLines) full += line;
                    require(Json::parse(full).dump() == report.json(),
                            "Preview lost report values");
                    app.scroll = app.destination = app.max_scroll;
                    app.render(1280, 864);
                    require(hasTarget("report-back") && hasTarget("report-copy") &&
                                !hasTarget("report-submit"),
                            "Long JSON hid the review actions");
                    click("report-back");
                    require(app.scroll == 0 && hasTarget("report-submit"),
                            "Failed to return to the report");
                    click("report-json");
                    key(SDLK_ESCAPE);
                    require(report.available() && hasTarget("report-submit"),
                            "Escape discarded the report");
                    for (string lang : {"ru", "en", "de", "fr", "es", "pt", "zh", "ja"}) {
                        app.state.language = lang;
                        app.theme();
                        app.render(1020, 660);
                        app.scroll = app.destination = app.max_scroll;
                        app.render(1020, 660);
                        require(target("report-json").x + target("report-json").w <
                                        target("report-discard").x &&
                                    target("report-discard").x + target("report-discard").w <
                                        target("report-submit").x,
                                "Overlapping report actions: " + lang);
                        app.scroll = app.destination = 0;
                    }
                    app.state.language = "ru";
                    app.theme();
                    app.render(1280, 864);
                    respond("report-submit", false);
                    require(requests == 0 && report.available() && !report.busy(),
                            "Default sent report");
                    respond("report-submit", true);
                    complete();
                    require(report.failure && requests == 2, "Unconfirmed submission");
                    app.state.theme = "light";
                    app.theme();
                    shot("gpu-retry");
                    click("diag-3");
                    click("diag-4");
                    require(report.available() && requests == 2, "Automatic retry");
                    respond("report-submit", true);
                    complete();
                    require(report.accepted && requests == 4 && !report.available() &&
                                !hasTarget("report-submit"),
                            "Retry did not complete");
                    app.state.theme = "dark";
                    app.theme();
                    report = CalibrationReport();
                }
#endif
                string simplified;
                for (string lang : {"ru", "en", "de", "fr", "es", "pt", "zh", "ja"}) {
                    app.state.language = lang;
                    app.theme();
                    app.render(1020, 660);
                    for (string mode : {"auto", "startup", "off", "calibrate"})
                        require(app.modeTitle(mode) != mode, "CLI mode leaked");
                    require(hasTarget("mode-startup"), "Missing GPU controls");
                    if (lang == "zh" || lang == "ja") {
                        shot("gpu-" + lang);
                        // These shared Han characters have different regional forms.
                        // Draw identical text on the same display across a language switch.
                        Scene sample;
                        sample.japanese = app.scene.japanese;
                        sample.box(0, 0, 1280, 864, 0xffffff);
                        sample.text(32, 32, 580, "言語直返入送", 0x111111, 44);
                        auto file = shots + "/han-" + lang + ".png";
                        require(display.present(sample, 1, file), "Han sample capture");
                        std::ifstream input(path(file), std::ios::binary);
                        string pixels(std::istreambuf_iterator<char>(input), {});
                        require(!pixels.empty(), "Empty Han sample");
                        if (lang == "zh") simplified = pixels;
                        else require(simplified != pixels, "Language change kept Chinese forms");
                    }
                }
                app.state.language = "ru";
                app.theme();
                app.nav(0);
                app.expert = false;
                app.render(1280, 864);
                click("device");
                key(SDLK_UP);
                key(SDLK_RETURN);
                require(app.state.draft.values.at("device") == "12" && app.measureId == "2",
                        "Incorrect CUDA ordinal");
                shot("gpu-setup");
                app.expert = true;
                app.state.draft.values.erase("device");
                {
                    // One change in Images is also counted in Frequent and in the navigation.
                    const auto saved = app.state.draft;
                    auto& values     = app.state.draft.values;
                    values           = {{"vision", "on"}};
                    for (size_t count : {1, 12, 100}) {
                        for (const auto& [key, option] : app.catalog.options) {
                            if (values.size() == count) break;
                            if (!option.base.empty() && option.kind != "flag")
                                values.emplace(key, option.base);
                        }
                        auto digits = std::to_string(count);
                        shot("count-" + digits);
                        size_t checked = 0;
                        for (const auto& item : app.scene.items) {
                            if (!item.text || digits != item.text || item.color != app.p.link ||
                                !item.bold || item.size != 12)
                                continue;
                            const auto width =
                                display.advance(digits, item.size, app.scene.japanese, true);
                            for (const auto& bg : app.scene.items) {
                                if (bg.text || bg.color != app.p.tint || bg.x > item.x ||
                                    bg.y > item.y || bg.x + bg.w < item.x || bg.y + bg.h < item.y)
                                    continue;
                                const auto left  = item.x - bg.x;
                                const auto right = bg.x + bg.w - item.x - width;
                                if (left >= 4 && std::abs(left - right) <= 1 && item.w >= width) {
                                    ++checked;
                                    break;
                                }
                            }
                        }
                        require(checked >= (count == 1 ? 3u : 1u),
                                "Unbalanced or clipped change count " + digits);
                    }
                    app.state.draft = saved;
                }
                {
                    const auto draft      = app.state.draft;
                    const auto formats    = app.formats;
                    app.state.draft       = {};
                    app.state.draft.model = utf8(dir / "fixture.ninfer");
                    app.formats.decimal   = ",";
                    app.formats.separator = " ";
                    app.formats.groups    = {3};
                    auto& values          = app.state.draft.values;
                    auto findOption       = [&](const string& name) {
                        app.query  = "--" + name;
                        app.focus  = -1;
                        app.scroll = app.destination = 0;
                        app.render(1280, 864);
                    };
                    auto focused = [&] {
                        return app.focus >= 0 && app.focus < int(app.targets.size())
                                   ? app.targets[app.focus].id
                                   : string{};
                    };
                    auto reach = [&](string id) {
                        app.focus = -1;
                        for (size_t i = 0; i < app.targets.size(); ++i) {
                            key(SDLK_TAB);
                            if (focused() == id) return;
                        }
                        throw std::runtime_error("Unreachable with Tab: " + id);
                    };
                    app.expert = false;
                    app.render(1280, 864);
                    reach("thinking");
                    key(SDLK_SPACE);
                    require(focused() == "thinking" && values.at("thinking") == "off",
                            "Section reset moved focus off the switch");
                    key(SDLK_SPACE);
                    require(focused() == "thinking" && values.at("thinking") == "on" &&
                                app.modal.empty(),
                            "Space opened a token editor");
                    values.clear();
                    app.expert = true;
                    findOption("auto-prefix-grid");
                    click("reference-auto-prefix-grid");
                    require(visible("Сетка общих префиксов") && visible("запросы") &&
                                values.empty(),
                            "Opening localized switch help changed its value");
                    shot("option-help-ru");
                    key(SDLK_ESCAPE);
                    click("auto-prefix-grid");
                    require(values.at("auto-prefix-grid") == "on" && app.modal.empty(),
                            "Clicking switch label opened an editor");
                    values.clear();
                    findOption("log-colours");
                    require(!hasTarget("log-colours=auto") && !hasTarget("reset-log-colours"),
                            "Offered auto for an on/off option");
                    reach("log-colours=on");
                    key(SDLK_RIGHT);
                    require(values.at("log-colours") == "off" && focused() == "log-colours=off",
                            "Conditional mode lost focus");
                    click("reset-log-colours");
                    require(values.empty(), "Reset wrote a conditional value");
                    values["log-colours"] = "unknown";
                    findOption("log-colours");
                    reach("log-colours=on");
                    key(SDLK_SPACE);
                    require(values.at("log-colours") == "on", "Could not correct unknown mode");
                    click("reset-log-colours");
                    findOption("expert-direct");
                    reach("expert-direct=auto");
                    key(SDLK_SPACE);
                    require(values.at("expert-direct") == "auto" && visible(app.t("Закреплено")),
                            "Explicit auto was not pinned");
                    key(SDLK_RIGHT);
                    key(SDLK_TAB);
                    require(focused() == "reference-expert-direct",
                            "Extra stops inside mode group");
                    send(SDLK_TAB, SDL_KMOD_SHIFT);
                    require(focused() == "expert-direct=on" && values.at("expert-direct") == "on",
                            "Back tab lost the selected mode");
                    key(SDLK_LEFT);
                    key(SDLK_LEFT);
                    require(values.at("expert-direct") == "off", "Could not wrap to off");
                    values["thinking"] = "off";
                    app.nav(1);
                    app.filterDiff = 0;
                    app.render(1280, 864);
                    reach("reset-expert-direct");
                    key(SDLK_SPACE);
                    key(SDLK_SPACE);
                    require(values.size() == 1 && values.at("thinking") == "off",
                            "Reset moved Space onto a different setting");
                    values.clear();
                    app.nav(0);

                    for (const auto& [name, option] : app.catalog.options) {
                        if (option.binary()) {
                            findOption(name);
                            const bool paired = hasTarget(name + "=on");
                            for (string choice : {"on", "off"}) {
                                if (paired)
                                    click(name + "=" + choice);
                                else {
                                    click(name);
                                    if (values.at(name) != choice) click(name);
                                }
                                Strings expected{app.state.draft.model, "--" + name};
                                if (option.kind != "switch")
                                    expected.push_back(choice);
                                else if (choice == "off")
                                    expected.back() = "--no-" + name;
                                require(app.state.draft.argv(app.catalog, true) == expected &&
                                            !hasTarget(name + "=auto"),
                                        "Wrong switch: " + name);
                            }
                        } else if (option.numeric() != Option::Numeric::Text &&
                                   !option.choiceTitles.empty()) {
                            findOption(name);
                            const bool automatic = option.choiceTitles.contains("auto");
                            if (automatic)
                                click("automatic-" + name);
                            else {
                                click(name);
                                key(SDLK_HOME);
                                key(SDLK_RETURN);
                            }
                            const auto selected = values.at(name);
                            require(automatic ? selected == "auto"
                                              : option.choiceTitles.contains(selected),
                                    "Expected a named mode: " + name);
                            click("custom-" + name);
                            require(app.editKey == name && app.field.text().empty(),
                                    "Named mode in number field: " + name);
                            key(SDLK_RETURN);
                            require(app.editKey == name && values.at(name) == selected,
                                    "Empty number changed the launch mode: " + name);
                            const bool real     = option.numeric() == Option::Numeric::Real;
                            const string number = real                        ? "0.5"
                                                  : name == "max-concurrency" ? "4"
                                                                              : "8192";
                            app.field.reset(real ? "0,5" : number);
                            key(SDLK_RETURN);
                            require(app.modal.empty() &&
                                        app.state.draft.argv(app.catalog, true) ==
                                            Strings{app.state.draft.model, "--" + name, number},
                                    "Custom argument: " + name);
                            click("custom-" + name);
                            require(!app.field.text().empty(), "Lost number in editor: " + name);
                            key(SDLK_ESCAPE);
                        } else
                            continue;
                        click("reset-" + name);
                        require(values.empty(), "Reset left an argument: " + name);
                    }
                    findOption("kv-resident");
                    click("kv-resident");
                    require(app.menuItems.front() == "Все токены", "Missing localized token count");
                    key(SDLK_HOME);
                    key(SDLK_RETURN);
                    require(values.at("kv-resident") == "all", "Lost the second named mode");
                    auto file = dir / "modes.ini";
                    atomic_write(file, "log-colours = off\nmax-concurrency = 2\n");
                    values = {{"config", utf8(file)}};
                    findOption("log-colours");
                    click("log-colours");
                    require(values.at("log-colours") == "on", "Failed to override file switch");
                    click("reset-log-colours");
                    findOption("max-concurrency");
                    click("automatic-max-concurrency");
                    click("custom-max-concurrency");
                    shot("option-number-ru");
                    key(SDLK_ESCAPE);
                    click("reset-max-concurrency");
                    require(values.size() == 1 &&
                                app.draftSettings().at("max-concurrency") == "2" &&
                                app.draftSettings().at("log-colours") == "off",
                            "Reset did not restore file settings");
                    values = {{"expert-cache-mib", "auto"},
                              {"expert-direct", "on"},
                              {"expert-dma-share", "0.5"}};
                    for (string lang : {"ru", "en", "de", "es", "fr", "pt", "zh", "ja"}) {
                        app.state.language = lang;
                        app.theme();
                        app.query = "--expert-direct";
                        app.render(1020, 660);
                        for (string mode : {"auto", "on", "off"}) {
                            const auto& opt  = app.catalog.options.at("expert-direct");
                            const auto label = app.optionText(opt, mode, app.formats);
                            require(target("expert-direct=" + mode).w >=
                                        textWidth(label, 13, true) + 6,
                                    "Clipped mode " + lang + " " + mode);
                        }
                        app.query = "--expert-cache-mib";
                        app.render(1020, 660);
                        const auto automatic = target("automatic-expert-cache-mib");
                        const auto custom    = target("custom-expert-cache-mib");
                        require(automatic.x + automatic.w <= custom.x &&
                                    custom.x + custom.w <= target("expert-cache-mib").x &&
                                    visible(app.t("Задать…")),
                                "Clipped custom value " + lang);
                        if (lang == "ru" || lang == "pt") {
                            app.query = "--expert-";
                            shot("option-modes-" + lang);
                        }
                        auto fits = [&](string name, string value) {
                            values[name] = value;
                            app.query    = "--" + name;
                            app.render(1020, 660);
                            const auto box = target("custom-" + name);
                            const auto text =
                                app.optionText(app.catalog.options.at(name), value, app.formats);
                            require(std::any_of(app.scene.items.begin(), app.scene.items.end(),
                                                [&](const auto& item) {
                                                    return item.text && text == item.text &&
                                                           item.x >= box.x &&
                                                           item.x + textWidth(text, 13, true) <=
                                                               box.x + box.w;
                                                }),
                                    "Truncated mode or grouped number: " + name + " " + lang);
                            values.erase(name);
                        };
                        fits("kv-resident", "all");
                        fits("expert-cache-mib", "17592186044415");
                        values["expert-cache-mib"] = "auto";
                    }
                    app.formats        = formats;
                    app.state.draft    = draft;
                    app.state.language = "ru";
                    app.theme();
                    app.nav(0);
                }
                {
                    const auto previous   = app.formats;
                    const auto draft      = app.state.draft;
                    app.formats.decimal   = ",";
                    app.formats.separator = " ";
                    app.formats.groups    = {3};
                    const auto language   = app.state.language;
                    auto checkUnits       = [&](string lang, string bytes, string kib, string mib,
                                                string gib) {
                        app.state.language = lang;
                        app.theme();
                        require(app.amount(665) == "665 " + bytes &&
                                    app.amount(91077) == "88,9 " + kib &&
                                    app.amount(1U << 20) == "1,0 " + mib &&
                                    app.amount(24ULL << 30) == "24,0 " + gib,
                                "Size unit or regional decimal for " + lang);
                    };
                    checkUnits("ru", "Б", "КиБ", "МиБ", "ГиБ");
                    checkUnits("fr", "o", "Kio", "Mio", "Gio");
                    checkUnits("en", "B", "KiB", "MiB", "GiB");
                    app.state.language = language;
                    app.theme();
                    app.query             = "--max-context";
                    app.render(1280, 864);
                    click("max-context");
                    require(app.menuItems.front() == "8 192", "Preset not localized");
                    key(SDLK_HOME);
                    key(SDLK_DOWN);
                    key(SDLK_RETURN);
                    require(app.state.draft.values.at("max-context") == "16384",
                            "Preset changed CLI");
                    app.editor("max-context");
                    app.field.reset("32 768");
                    app.render(1280, 864);
                    key(SDLK_RETURN);
                    require(app.state.draft.values.at("max-context") == "32768", "Pasted count");
                    app.query = "--top-p";
                    app.render(1280, 864);
                    click("top-p");
                    app.field.reset("1,5");
                    shot("numeric-invalid");
                    key(SDLK_RETURN);
                    require(!app.modal.empty() && !app.state.draft.values.contains("top-p"),
                            "Invalid probability accepted");
                    app.field.reset("0,750");
                    app.formats = previous;
                    shot("numeric-edit");
                    key(SDLK_RETURN);
                    require(app.modal.empty() && app.state.draft.values.at("top-p") == "0.750",
                            "Open field reinterpreted after a locale switch");
                    app.query = "--no-ngram-table";
                    app.render(1280, 864);
                    const auto beforeHelp = app.state.draft.values;
                    click("reference-no-ngram-table");
                    require(app.sheet == App::Sheet::Reference && app.modal.empty() &&
                                app.state.draft.values == beforeHelp,
                            "Flag help changed the draft");
                    key(SDLK_ESCAPE);
                    require(app.query == "--no-ngram-table" && !SDL_TextInputActive(window),
                            "Closing flag help entered edit mode");
                    bool present = app.state.draft.values.contains("no-ngram-table");
                    click("no-ngram-table");
                    require(app.modal.empty() &&
                                app.state.draft.values.contains("no-ngram-table") != present,
                            "One-way flag opened a text field");
                    app.state.draft = draft;
                }
                {
                    const auto previous = app.group;
                    for (auto lang : {"ru", "en", "de", "es", "fr", "pt", "zh", "ja"}) {
                        app.state.language = lang;
                        app.theme();
                        const auto& label =
                            app.catalog.options.at("stats-port").titles.at(app.language);
                        for (const auto& term :
                             {label, string("ПОРТ МЕТРИК"), string("metrics port"),
                              string("stats port"), string("--stats-port")}) {
                            app.query = term;
                            app.render(1020, 660);
                            require(hasTarget("stats-port") &&
                                        std::find(app.scene.strings.begin(),
                                                  app.scene.strings.end(),
                                                  label) != app.scene.strings.end(),
                                    "Missing translated title for " + term);
                        }
                        for (auto name :
                             {"prefill-tail", "kv-resident", "loop-halt-threshold",
                              "post-thinking-sampler", "max-context", "max-concurrency"}) {
                            app.editor(name);
                            app.render(1020, 660);
                            const auto prefix = app.t("По умолчанию") + " · ";
                            const auto input  = target("text-input");
                            bool foundDefault = false, foundRange = false;
                            for (const auto& item : app.scene.items) {
                                if (!item.text || item.y >= input.y || item.color != app.p.link ||
                                    !item.bold || item.size != 13)
                                    continue;
                                const string label = item.text;
                                require(!label.ends_with("…") &&
                                            textWidth(label, 13, true) <= item.w,
                                        string("Clipped editor detail for ") + name + " " + lang +
                                            " " + label);
                                if (label.starts_with(prefix)) foundDefault = true;
                                if (label == "128–" + app.editFormats.number(16777216))
                                    foundRange = true;
                            }
                            require(foundDefault, string("Missing default for ") + name);
                            if (string(name) == "prefill-tail")
                                require(foundRange && app.choices == Strings{"exact", "full"},
                                        "Expected numeric range apart from named modes");
                            key(SDLK_ESCAPE);
                        }
                        {
                            const auto saved = app.state.draft;
                            for (const auto& [name, bad] :
                                 Args{{"stage-layers", "0,1"},
                                      {"tensor-split", "1,0"},
                                      {"batch-draft-tokens", "0,16"},
                                      {"post-thinking-sampler", "temp=secret"}}) {
                                app.editor(name);
                                app.field.reset(bad);
                                app.render(1020, 660);
                                const auto& opt    = app.catalog.options.at(name);
                                const auto issue   = OptionError(opt, {}, opt.compoundError(bad));
                                const auto message = app.failureText(issue);
                                require(
                                    issue.reason &&
                                        message.find(app.t(issue.reason)) != string::npos &&
                                        message.find("secret") == string::npos &&
                                        wrapText(app.t(issue.reason), 582, 13, false, 3).size() <=
                                            2 &&
                                        !hasTarget(app.t("Применить значение")),
                                    "Unusable validation for --" + name + " " + lang);
                                key(SDLK_RETURN);
                                require(app.editKey == name &&
                                            app.state.draft.values == saved.values,
                                        "Enter committed an invalid list");
                                key(SDLK_ESCAPE);
                            }
                            app.editor("post-thinking-sampler");
                            app.field.reset("top_k=65, temp=0.5,top_k=8");
                            app.render(1020, 660);
                            for (auto k :
                                 {"temp", "top_p", "top_k", "min_p", "presence", "frequency"})
                                require(hasTarget(string("sampler-") + k),
                                        "Missing answer setting");
                            click("sampler-top_k");
                            type("16");
                            require(app.field.text() == "top_k=16, temp=0.5,top_k=8",
                                    "Skipped an invalid earlier value");
                            click("sampler-top_k");
                            type("24");
                            send(SDLK_Z, SDL_KMOD_CTRL);
                            require(app.field.text() == "top_k=16, temp=0.5,top_k=8",
                                    "Undo of an answer field changed its neighbors");
                            click("sampler-top_k");
                            type("0");
                            click("sampler-frequency");
                            type("-1");
                            click(app.t("Документация"));
                            key(SDLK_ESCAPE);
                            require(app.field.text() == "top_k=16, temp=0.5,top_k=0,frequency=-1",
                                    "Lost an answer field on return from help");
                            key(SDLK_RETURN);
                            require(app.modal.empty() &&
                                        app.state.draft.values.at("post-thinking-sampler") ==
                                            "top_k=16,temp=0.5,top_k=0,frequency=-1",
                                    "Saving the answer settings changed the wrong value");
                            app.state.draft = saved;
                        }
                        {
                            const auto saved = app.state.draft;
                            const auto file  = dir / "answer-order.ini";
                            atomic_write(file, "model = base.ninfer\npost-thinking-sampler = "
                                               "top_k=10,frequency=0\n"
                                               "post-thinking-top-k = 20\n");
                            app.state.draft.import(app.catalog, file);
                            auto checkAnswer = [&](int expected) {
                                auto args      = app.state.draft.argv(app.catalog);
                                string program = "ninfer-serve";
                                std::vector<char*> raw{program.data()};
                                for (auto& arg : args) raw.push_back(arg.data());
                                const auto options =
                                    ninfer::serve::parse_serve_options(int(raw.size()), raw.data());
                                const auto& sample = options.post_thinking_overrides;
                                require(sample && sample->top_k == expected &&
                                            sample->frequency_penalty == 0,
                                        "The server did not receive the selected answer settings");
                            };
                            checkAnswer(20);
                            app.editor("post-thinking-sampler");
                            app.render(1020, 660);
                            click("sampler-top_k");
                            type("30");
                            app.render(1020, 660);
                            click(app.t("Применить последним"));
                            checkAnswer(30);
                            app.editor("post-thinking-top-k");
                            app.field.reset("40");
                            app.render(1020, 660);
                            click(app.t("Применить последним"));
                            checkAnswer(40);
                            app.state.draft = saved;
                        }
                        app.query = "--gpu-clock-floor";
                        app.render(1280, 864);
                        click("reference-gpu-clock-floor");
                        const auto& clock = app.catalog.options.at("gpu-clock-floor");
                        auto shown        = [&](const string& text) {
                            return std::find(app.scene.strings.begin(), app.scene.strings.end(),
                                             text) != app.scene.strings.end();
                        };
                        const auto& hint = clock.hint.at(app.language);
                        const auto detail =
                            wrapText(clock.details.at(app.language), 684, 14, false);
                        const auto original = wrapText(clock.help, 684, 14, false);
                        const auto source   = app.t("Оригинал на английском");
                        const auto back     = app.t("К описанию параметра");
                        require(app.sheet == App::Sheet::Reference &&
                                    app.referenceLines == detail &&
                                    shown(wrapText(hint, 684, 15, false).front()) &&
                                    shown(detail.front()) && shown(source),
                                "Missing localized flag help");
                        click(source);
                        require(app.referenceLines == original && shown(back) &&
                                    std::any_of(
                                        app.scene.strings.begin(), app.scene.strings.end(),
                                        [&](const auto& line) {
                                            return line.starts_with("--gpu-clock-floor   ·   " +
                                                                    source) &&
                                                   line.find(app.t("По умолчанию")) != string::npos;
                                        }),
                                "Missing original reference");
                        click(back);
                        require(app.referenceLines == detail && shown(source),
                                "Lost localized help");
                        if (app.state.language == "ru" || app.state.language == "ja")
                            shot("reference-" + app.state.language);
                        key(SDLK_ESCAPE);
                        for (auto page : {2, 0}) {
                            app.nav(page);
                            app.render(1280, 864);
                            click(page ? "model-search" : "option-search");
                            const string term = page ? "qwen" : "--auto-prefix-grid";
                            app.field.reset(term);
                            app.render(1280, 864);
                            require(shown(app.t("Найти")) && !shown("OK"),
                                    "Untranslated search button");
                            if (app.state.language == "ru" && !page) shot("option-search-ru");
                            click(app.t("Найти"));
                            require(app.modal.empty() && app.query == term, "Search lost query");
                        }
                        app.render(1020, 660);
                        click("reference-auto-prefix-grid");
                        const auto& branch = app.catalog.options.at("auto-prefix-grid");
                        require(shown(source) && !app.referenceOriginal &&
                                    app.referenceLines ==
                                        wrapText(branch.details.at(app.language), 684, 14, false),
                                "Prefix grid opened in the wrong language");
                        if (app.state.language == "ru" || app.state.language == "ja")
                            shot("auto-prefix-grid-" + app.state.language);
                        click(source);
                        require(shown(back) &&
                                    app.referenceLines == wrapText(branch.help, 684, 14, false),
                                "Original prefix grid help unavailable");
                        click(back);
                        require(shown(source) && !app.referenceOriginal,
                                "Cannot return to translated anchor help");
                        key(SDLK_ESCAPE);
                        for (const auto& [key, option] : app.catalog.options) {
                            app.openReference(key);
                            app.render(1020, 660);
                            require(
                                shown(source) && !app.referenceOriginal &&
                                    !app.referenceLines.empty() &&
                                    app.referenceLines ==
                                        wrapText(option.details.at(app.language), 684, 14, false) &&
                                    shown(app.referenceLines.front()),
                                "Missing localized help for " + key + " " + lang);
                            string heading;
                            for (const auto& item : app.scene.items) {
                                if (!item.text || item.color != app.p.link || item.size != 13 ||
                                    !item.bold || item.y < app.top || item.y >= app.bottom)
                                    continue;
                                require(textWidth(item.text, item.size, true) <= item.w,
                                        "Clipped help line for " + key + " " + lang + " " +
                                            item.text);
                                heading += item.text;
                            }
                            require(heading.starts_with("--" + key + "   ·   ") &&
                                        heading.find(app.t("По умолчанию")) != string::npos &&
                                        heading.find("   ·   English") == string::npos,
                                    "Missing help heading for " + key + " " + lang + " " + heading);
                            if (key == "port")
                                require(heading.find("8080") != string::npos &&
                                            heading.find("1–65535") != string::npos,
                                        "Port bounds or default missing");
                            if (((key == "max-concurrency" || key == "ngram-table" ||
                                  key == "draft-model" || key == "post-thinking") &&
                                 app.state.language == "ru") ||
                                (key == "kv-capacity" && app.state.language == "ja") ||
                                (key == "max-pending-requests" && app.state.language == "ru")) {
                                app.query = "--" + key;
                                shot(key + "-" + app.state.language);
                            }
                            if (key == "device-profile") {
                                for (auto mode : {"auto", "startup", "off", "calibrate"})
                                    require(shown(mode) && shown(app.modeTitle(mode)) &&
                                                textWidth(app.modeTitle(mode), 14, true) <= 212,
                                            "Missing or clipped GPU mode in reference");
                                if (app.state.language == "ru" || app.state.language == "ja")
                                    shot("profile-reference-" + app.state.language);
                            }
                            send(SDLK_ESCAPE);
                        }
                        {
                            const auto saved = app.state.draft;
                            auto& profile              = app.state.profiles.at(app.state.active);
                            const auto originalProfile = profile;
                            profile.values             = {{"port", "8100"}, {"admin-token", ""}};
                            const auto file  = fs::absolute(path(shots)) / "reference.ini";
                            atomic_write(file, "port = 9001\napi-key = file-private\n");
                            app.state.draft.values = {{"config", utf8(file)},
                                                      {"port", "9101"},
                                                      {"admin-token", "session-private"},
                                                      {"max-concurrency", "1"}};
                            auto summary           = [&](const string& name) {
                                app.query = "--" + name;
                                app.openReference(name);
                                app.render(1020, 660);
                                string all;
                                for (const auto& line : app.scene.strings) all += line + "\n";
                                for (const auto& item : app.scene.items)
                                    if (item.text && item.top == app.top && item.bold &&
                                        item.size == 13)
                                        require(textWidth(item.text, 13, true) <= item.w,
                                                "Clipped source " + name + " " + lang);
                                require(all.find("file-private") == string::npos &&
                                            all.find("session-private") == string::npos,
                                        "Unmasked secret in help");
                                return all;
                            };
                            const auto port = summary("port");
                            require(port.find(app.t("Из файла настроек") + "   9001") !=
                                            string::npos &&
                                        port.find(app.t("В черновике") + "   9101") != string::npos,
                                    "Missing file and draft overrides " + string(lang));
                            if (app.state.language == "ru" || app.state.language == "de")
                                shot("port-" + app.state.language);
                            send(SDLK_ESCAPE);
                            require(summary("max-concurrency").find(app.t("Закреплено") + "   1") !=
                                        string::npos,
                                    "Pinned default lost in reference");
                            send(SDLK_ESCAPE);
                            require(summary("api-key").find(app.t("Из файла настроек")) !=
                                        string::npos,
                                    "Missing key source");
                            send(SDLK_ESCAPE);
                            require(summary("admin-token").find(app.t("Задано в профиле")) !=
                                        string::npos,
                                    "Missing token source");
                            send(SDLK_ESCAPE);
                            app.state.draft = saved;
                            profile         = originalProfile;
                            fs::remove(file);
                            app.query = "--gpu-clock-floor";
                        }
                        app.editor("gpu-clock-floor");
                        app.render(1020, 660);
                        require(shown(wrapText(hint, 582, 13, false).front()),
                                "Missing editor hint");
                        if (app.state.language == "ru" || app.state.language == "ja")
                            shot("clock-" + app.state.language);
                        app.field.reset("1730");
                        app.render(1280, 864, &display);
                        click(app.t("Документация"));
                        app.state.language = string(lang) == "en" ? "de" : "en";
                        app.theme();
                        require(app.referenceLines ==
                                    wrapText(clock.details.at(app.language), 684, 14, false),
                                "Open reference kept the previous language");
                        app.state.language = lang;
                        app.theme();
                        app.render(1280, 864);
                        click(source);
                        require(app.referenceOriginal, "Cannot open the original from the editor");
                        app.state.language = string(lang) == "ru" ? "ja" : "ru";
                        app.theme();
                        app.render(1020, 660);
                        require(!app.referenceOriginal &&
                                    app.referenceLines ==
                                        wrapText(clock.details.at(app.language), 684, 14, false) &&
                                    shown(app.referenceLines.front()),
                                "The English original survived a change of language");
                        if (string(lang) == "en") shot("reference-language-switch-ru");
                        key(SDLK_ESCAPE);
                        app.render(1020, 660);
                        require(shown(clock.titles.at(app.language)) &&
                                    shown(app.t("Применить значение")) &&
                                    app.field.text() == "1730",
                                "Editor labels or draft lost on a language change");
                        if (string(lang) == "en") shot("editor-language-switch-ru");
                        app.render(1280, 864);
                        click(app.t("Документация"));
                        require(app.sheet == App::Sheet::Reference,
                                "Cannot reopen documentation after switching languages");
                        app.state.language = lang;
                        app.theme();
                        app.render(1280, 864);
                        click(source);
                        key(SDLK_ESCAPE);
                        require(app.field.text() == "1730" && app.editKey == "gpu-clock-floor" &&
                                    SDL_TextInputActive(window),
                                "Lost editor when closing original help");
                        key(SDLK_ESCAPE);
                        app.render(1020, 660);
                        const auto beforeReset                    = app.state.draft;
                        app.state.draft.values["gpu-clock-floor"] = "1730";
                        app.render(1020, 660);
                        const auto reset = app.t("Сбросить раздел");
                        require(std::any_of(app.scene.items.begin(), app.scene.items.end(),
                                            [&](const auto& item) {
                                                return item.text && reset == item.text &&
                                                       item.w >= textWidth(reset, 13, true);
                                            }),
                                "Reset label clipped");
                        app.state.draft = beforeReset;
                        app.query = "--no-cuda-graph";
                        app.render(1020, 660);
                        require(std::find(app.scene.strings.begin(), app.scene.strings.end(),
                                          "--cuda-graph") != app.scene.strings.end(),
                                "Missing negative switch");
                        const auto draft     = app.state.draft;
                        auto& values         = app.state.draft.values;
                        const auto& identity = app.catalog.options.at("model-id");
                        for (string literal : {"unset", "none", "off", "auto", "on"})
                            require(app.optionText(identity, literal, app.formats) == literal,
                                    "Model ID translated as a setting");
                        for (auto name :
                             {"post-thinking-temperature", "stage-layers", "request-log-jsonl"}) {
                            values.erase(name);
                            app.editor(name);
                            require(app.field.text().empty(),
                                    string("Invalid field preset for ") + name);
                            key(SDLK_ESCAPE);
                        }
                        values.erase("suspend-snapshot");
                        app.query = "--suspend-snapshot";
                        app.render(1280, 864);
                        click("suspend-snapshot");
                        key(SDLK_RETURN);
                        require(app.menuItems.empty() && !values.contains("suspend-snapshot"),
                                "Confirming the default added an override");
                        click("suspend-snapshot");
                        require(app.menuItems.size() == 2 && app.menuSelected == 0 &&
                                    app.menuTokens == Strings{"pageable", "pinned"} &&
                                    app.menuItems[1] != "pinned",
                                "Expected named memory choices " + string(lang) + " " +
                                    Json(app.menuItems).dump());
                        app.render(1020, 660);
                        require(std::all_of(app.targets.begin(), app.targets.end(),
                                            [&](const auto& target) {
                                                return target.x >= 0 &&
                                                       target.x + target.w <= app.w &&
                                                       target.y >= 0 &&
                                                       target.y + target.h <= app.h;
                                            }),
                                "Menu beyond window");
                        if (app.state.language == "ru" || app.state.language == "ja")
                            shot("memory-" + app.state.language);
                        key(SDLK_DOWN);
                        key(SDLK_RETURN);
                        require(values.at("suspend-snapshot") == "pinned",
                                "Translated value in profile");
                        auto argv = app.state.draft.saved().argv(app.catalog, true);
                        require(std::find(argv.begin(), argv.end(), "pinned") != argv.end(),
                                "Translated value in launch arguments");
                        click("suspend-snapshot");
                        require(app.menuSelected == 1 && app.menuItems.size() == 3,
                                "Missing current choice or reset");
                        key(SDLK_DOWN);
                        key(SDLK_RETURN);
                        require(!values.contains("suspend-snapshot"), "Menu reset wrote a default");
                        app.state.draft = draft;
                        app.query.clear();
                        app.group = "Модели и сон";
                        if (app.state.language == "ru" || app.state.language == "ja")
                            shot("options-" + app.state.language);
                    }
                    app.state.language = "ru";
                    app.theme();
                    app.query = "--expert-residency";
                    app.render(1280, 864);
                    click("expert-residency");
                    require(app.menuItems.size() >= 3 && app.menuItems[1] == "Оперативная память",
                            "Missing expert location");
                    shot("expert-residency");
                    key(SDLK_ESCAPE);
                    app.editor("expert-residency");
                    shot("expert-location");
                    app.field.reset("Диск");
                    key(SDLK_RETURN);
                    require(!app.modal.empty() && app.field.text() == "Диск",
                            "Accepted a translated literal");
                    app.field.reset("disk");
                    click(app.t("Документация"));
                    require(app.sheet == App::Sheet::Reference && !app.referenceLines.empty(),
                            "Missing technical reference");
                    key(SDLK_END);
                    key(SDLK_ESCAPE);
                    require(app.sheet == App::Sheet::None && app.editKey == "expert-residency" &&
                                app.field.text() == "disk",
                            "Reference lost the pending edit");
                    key(SDLK_ESCAPE);
                    app.query = "--prefill-tail";
                    app.editor("prefill-tail");
                    shot("prefill-tail");
                    key(SDLK_ESCAPE);
                    const auto& skip = app.catalog.options.at("expert-tail-skip");
                    const auto& bias = app.catalog.options.at("expert-route-bias");
                    require(!app.state.draft.validNumber(skip, "0") &&
                                app.state.draft.validNumber(skip, "1") &&
                                app.state.draft.validNumber(skip, "9") &&
                                !app.state.draft.validNumber(skip, "10") &&
                                app.state.draft.validNumber(bias, "0"),
                            "Skip rank and bias have different off states");
                    app.query = "--expert-tail-skip";
                    app.editor("expert-tail-skip");
                    shot("expert-skip");
                    key(SDLK_ESCAPE);
                    app.query = "--expert-host-mib";
                    app.editor("expert-host-mib");
                    app.render(1280, 864);
                    click(app.t("Документация"));
                    shot("option-reference");
                    key(SDLK_ESCAPE);
                    key(SDLK_ESCAPE);
                    app.query = "порт метрик";
                    app.render(1280, 864);
                    click("stats-port");
                    require(app.editKey == "stats-port" &&
                                std::find(app.scene.strings.begin(), app.scene.strings.end(),
                                          "Порт метрик") != app.scene.strings.end(),
                            "Option editor lost its title");
                    shot("option-editor");
                    key(SDLK_ESCAPE);
                    app.group = previous;
                }
                app.query = "--devices";
                app.render(1280, 864);
                click("devices");
                key(SDLK_DOWN);
                key(SDLK_RETURN);
                require(std::none_of(app.menuItems.begin(), app.menuItems.end(),
                                     [](auto& label) { return label.starts_with("GPU 12"); }),
                        "No common CUDA backend");
                key(SDLK_DOWN);
                key(SDLK_DOWN);
                key(SDLK_RETURN);
                key(SDLK_UP);
                key(SDLK_RETURN);
                require(app.state.draft.values.at("devices") == "0,2", "Ordered devices");
                app.state.draft.values.erase("devices");
                app.query = "--copies";
                app.render(1280, 864);
                click("copies");
                key(SDLK_DOWN);
                key(SDLK_RETURN);
                require(app.menuItems.front().starts_with("GPU 2"), "Duplicate card in copies");
                key(SDLK_DOWN);
                key(SDLK_DOWN);
                key(SDLK_RETURN);
                key(SDLK_DOWN);
                key(SDLK_RETURN);
                key(SDLK_UP);
                key(SDLK_RETURN);
                require(app.state.draft.values.at("copies") == "0;2", "Replica groups");
                app.state.draft.values.erase("copies");
                for (auto action : {"device-profile", "edit-device-profile"}) {
                    app.nav(0);
                    app.query = "профиль видеокарты";
                    app.render(1280, 864);
                    click(action);
                    require(app.tab == App::Tab::GPU && app.page == 4, "Profile help from expert");
                }
                app.expert = false;
                app.nav(0);
                app.state.draft = p;
                app.notice.clear();
                app.state.draft.model.clear();
                app.state.draft.values.erase("no-ngram-table");
                app.state.theme   = "dark";
                app.state.neutral = false;
                app.theme();
                auto root    = dir / "models";
                auto install = [&](string name) {
                    auto& row = app.catalog.models.at(app.catalog.graph.at(name).index);
                    row[5]    = 3;
                    row[6]    = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
                    atomic_write(root / app.catalog.file(row), "abc");
                };
                auto finish = [&] {
                    auto deadline = SDL_GetTicks() + 5000;
                    while (app.task.valid() && SDL_GetTicks() < deadline) {
                        app.tick();
                        SDL_Delay(5);
                    }
                    require(!app.task.valid(), "Model selection timeout");
                    app.render(1280, 864);
                };
                for (auto name : {"qwen38-27b", "qwen38-27b-dspine", "looped-qwen38-27b"})
                    install(name);
                {
                    const auto draft      = app.state.draft;
                    auto previous         = app.formats;
                    app.formats.decimal   = ",";
                    app.formats.separator = " ";
                    auto& files           = app.state.draft;
                    files                 = {};
                    files.model           = "Qwen3.8-27B.ninfer";
                    files.values          = {{"lora", "adapters/style.gguf,adapters/tone.gguf"},
                                             {"control-vector-scaled", "vectors/focus.gguf:-0.25"},
                                             {"graft", "chat=grafts/dialog.bin"}};
                    app.nav(8);
                    app.render(1280, 864);
                    click("add-component");
                    require(app.menuItems.front().starts_with("LoRA") &&
                                app.menuItems.front().ends_with("2 / 8") &&
                                app.menuItems.size() == 6,
                            "File types");
                    key(SDLK_ESCAPE);
                    click("file-lora-1");
                    auto before = files;
                    app.field.reset("nan");
                    key(SDLK_RETURN);
                    require(!app.modal.empty() && files == before, "Accepted a non-finite scale");
                    app.field.reset("0,75");
                    SDL_Delay(165);
                    shot("component-scale");
                    key(SDLK_RETURN);
                    require(files.values.at("lora") == "adapters/style.gguf" &&
                                files.values.at("lora-scaled") == "adapters/tone.gguf:0.75",
                            "Localized LoRA edit");
                    click("more-lora-1");
                    key(SDLK_DOWN);
                    key(SDLK_RETURN);
                    const auto moved = files.bindings(catalog, root);
                    require(std::any_of(moved.begin(), moved.end(),
                                        [](const auto& file) {
                                            return file.family() == "lora" && file.index == 0 &&
                                                   file.file == "adapters/tone.gguf";
                                        }),
                            "LoRA move");
                    click("file-control-vector-0");
                    require(app.field.text() == "-0,25", "Vector scale");
                    key(SDLK_ESCAPE);
                    click(app.t("Изменить диапазон"));
                    app.field.reset("5 1");
                    key(SDLK_RETURN);
                    require(!app.modal.empty() &&
                                !files.values.contains("control-vector-layer-range"),
                            "Descending range");
                    app.field.reset("2 8");
                    key(SDLK_RETURN);
                    require(files.values.at("control-vector-layer-range") == "2 8", "Layer range");
                    click("more-graft-0");
                    key(SDLK_DOWN);
                    key(SDLK_RETURN);
                    click("file-graft-0");
                    app.field.reset("a=b");
                    key(SDLK_RETURN);
                    require(!app.modal.empty() && files.values.at("default-graft") == "chat",
                            "Invalid name");
                    app.field.reset("support");
                    key(SDLK_RETURN);
                    require(files.values.at("default-graft") == "support", "Default graft");
                    shot("component-files");
                    for (string scale : {"× 0,75", "× -0,25"})
                        require(std::any_of(app.scene.items.begin(), app.scene.items.end(),
                                            [&](const auto& item) {
                                                return item.text &&
                                                       string(item.text).ends_with(scale) &&
                                                       textWidth(item.text, item.size, item.bold) <=
                                                           item.w;
                                            }),
                                "Scale clipped: " + scale);
                    click("lora-init-without-apply");
                    require(files.values.at("lora-init-without-apply") == "on",
                            "Inactive at startup");
                    app.state.theme = "light";
                    app.theme();
                    shot("component-light");
                    click("more-lora-1");
                    SDL_Delay(150);
                    shot("component-actions");
                    key(SDLK_DOWN);
                    key(SDLK_DOWN);
                    key(SDLK_DOWN);
                    key(SDLK_RETURN);
                    require(!files.values.contains("lora") && files.values.contains("lora-scaled"),
                            "File removal");
                    app.state.theme = "dark";
                    app.theme();
                    app.chosen(10, "adapters/extra.gguf");
                    app.render(1280, 864);
                    key(SDLK_RETURN);
                    require(files.values.at("lora") == "adapters/extra.gguf",
                            "Adding at scale one");
                    rejects([&] { app.chosen(11, "a,b.gguf"); });
                    rejects([&] { app.chosen(10, utf8(root / catalog.file(qwen))); });
                    app.chosen(14, "draft.ninfer");
                    app.render(1280, 864);
                    require(app.menuItems.front().starts_with("DSpine"), "Missing draft mode");
                    key(SDLK_DOWN);
                    key(SDLK_RETURN);
                    require(files.values.at("spec") == "dspine" &&
                                files.values.at("draft-model") == "draft.ninfer" &&
                                files.values.at("draft-tokens") == "7",
                            "Draft pairing");
                    files.values["draft-tokens"] = "15";
                    app.chosen(14, "pair.ninfer");
                    app.render(1280, 864);
                    require(app.menuItems.back().find("15 → 7") != string::npos,
                            "Missing DMTP width change");
                    key(SDLK_DOWN);
                    key(SDLK_DOWN);
                    key(SDLK_RETURN);
                    require(files.values.at("spec") == "dmtp" &&
                                files.values.at("draft-tokens") == "7",
                            "Kept incompatible DSpine width");
                    files.values["lora"] = "a,b,c,d,e,f,g";
                    rejects([&] { app.chosen(10, "ninth.gguf"); });
                    files = {};
                    atomic_write(dir / "parts.ini",
                                 "model = base.ninfer\nlora-scaled = base.gguf:1.2\n");
                    app.chosen(8, utf8(dir / "parts.ini"));
                    app.render(1280, 864);
                    click("source-lora-0");
                    require(app.page == 9 && !files.values.contains("lora-scaled"),
                            "Inherited adapter");
                    app.nav(8);
                    app.chosen(10, "new.gguf");
                    require(app.page == 9 && !files.values.contains("lora"),
                            "Replaced inherited list");
                    app.nav(0);
                    app.formats = previous;
                    files       = draft;
                }
                shot("setup-empty");
                click("launch-model");
                require(app.menuItems.front().starts_with("Qwen3.8-27B"),
                        "Installed model missing");
                key(SDLK_DOWN);
                key(SDLK_RETURN);
                finish();
                require(app.state.draft.model == utf8(root / catalog.file(qwen)),
                        "Wrong base selection");
                click("launch-looped-qwen38-27b");
                finish();
                click("launch-qwen38-27b-dspine");
                finish();
                auto selected = app.state.draft;
                require(app.selectedExtras(qwen).size() == 2 &&
                            get(selected.values, "draft-tokens") == "7",
                        "Missing components");
                app.state.store("Local 1");
                require(State(dir).draft == selected.saved(), "Selection lost");
                {
                    auto direct = app.state.draft;
                    auto folder = dir / "models";
                    auto rel    = [&](const string& key) {
                        return utf8(catalog.file(catalog.item(key)));
                    };
                    atomic_write(folder / "base.ini",
                                 "model = " + rel("qwen38-27b") +
                                     "\nmax-context = 16384\nport = 9080\nthinking = "
                                     "false\nloop-adapter = " +
                                     rel("looped-qwen38-27b") + "\n");
                    Json extra = {{"spec", "dspine"},
                                  {"draft-tokens", 5},
                                  {"draft-model", rel("qwen38-27b-dspine")},
                                  {"max-context", 32768}};
                    atomic_write(folder / "draft.json", extra.dump());
                    app.state.draft = {};
                    app.chosen(8, utf8(folder / "base.ini"));
                    app.chosen(8, utf8(folder / "draft.json"));
                    app.state.draft.values["port"]        = "9100";
                    app.state.draft.values["max-context"] = "32768";
                    shot("layers-setup");
                    require(!app.previewFailed && app.draftLaunch().model == selected.model &&
                                app.selectedExtras(qwen).size() == 2 &&
                                app.preview.inherited.at("max-context") == "32768" &&
                                app.preview.inherited.at("port") == "9080" &&
                                !app.state.draft.values.contains("draft-model"),
                            "Layered model preview");
                    target("source-qwen38-27b-dspine");
                    require(app.optionLimits(catalog.options.at("max-concurrency"), app.formats)
                                .starts_with("1–8"),
                            "Inherited drafter did not limit the concurrency field");
                    click("open-layers");
                    shot("layers-order");
                    app.state.theme = "light";
                    app.theme();
                    shot("layers-light");
                    app.state.theme = "dark";
                    app.theme();
                    click("layer-1");
                    key(SDLK_DOWN);
                    key(SDLK_RETURN);
                    require(app.preview.inherited.at("max-context") == "16384",
                            "Move configuration up");
                    app.nav(1);
                    app.filterDiff = 1;
                    shot("layers-changed");
                    app.state.draft.values.erase("max-context");
                    require(app.draftSettings().at("max-context") == "16384",
                            "Reset to inherited value");
#ifdef __linux__
                    extra["admin-token"] = "file-token";
                    atomic_write(folder / "draft.json", extra.dump());
                    auto attached   = app.state.draft;
                    app.nextPreview = 0;
                    app.nav(9);
                    app.render(1280, 864);
                    std::vector<SDL_Keycode> approve = {SDLK_TAB, SDLK_RETURN};
                    require(SDL_AddEventWatch(dialogKeys, &approve), SDL_GetError());
                    click("detach-layers");
                    SDL_RemoveEventWatch(dialogKeys, &approve);
                    require(approve.empty() && !app.state.draft.values.contains("config") &&
                                app.state.draft.missingKey() == "admin-token" &&
                                app.draftLaunch().model == selected.model &&
                                fs::exists(folder / "draft.json"),
                            "Detach did not preserve the selection and key prompt");
                    click("launch-qwen38-27b-dspine");
                    require(!app.state.draft.values.contains("draft-model"),
                            "Relative component still attached");
                    app.state.draft = attached;
                    app.nav(9);
                    app.render(1280, 864);
                    click("layer-0");
                    key(SDLK_UP);
                    key(SDLK_RETURN);
                    require(app.state.draft.values.at("config") == utf8(folder / "base.ini") &&
                                !app.draftSettings().contains("draft-model"),
                            "Removed layer retained its settings");
                    app.state.draft = attached;
#endif
                    fs::remove(folder / "draft.json");
                    app.nextPreview = 0;
                    app.nav(0);
                    app.render(1280, 864);
                    require(app.previewFailed, "Missing layer retained stale values");
                    rejects([&] { app.start(); });
                    require(!app.server.active(), "Invalid layers started a server");
                    app.state.draft = direct;
                    app.filterDiff  = 0;
                    app.render(1280, 864);
                }
                shot("setup-qwen");
                require(target("port").h == 34, "Setup clipped the port control");
                app.render(1020, 660);
                require(app.max_scroll > 0, "Short setup cannot scroll");
                app.scroll = app.destination = app.max_scroll;
                app.render(1020, 660);
                require(target("port").h == 34, "Scrolled setup clipped port");
                app.scroll = app.destination = 0;
                app.render(1280, 864);
                app.start();
                auto deadline = SDL_GetTicks() + 5000;
                while (app.server.active() && app.server.sample.running < 0 &&
                       SDL_GetTicks() < deadline) {
                    app.tick();
                    SDL_Delay(5);
                }
                require(app.server.sample.running == 3 && app.server.launch == selected,
                        "Bundle launch failed");
                // The running form replaces the estimate actions. Click the
                // current control, not a target left over from before start().
                app.render(1280, 864);
                require(!hasTarget("estimate-memory") && !hasTarget("estimate-report"),
                        "Running bundle still offers a memory estimate");
                click("launch-qwen38-27b-dspine");
                require(!app.state.draft.values.contains("draft-model") &&
                            !app.state.draft.values.contains("draft-tokens") &&
                            app.server.launch == selected,
                        "Draft change affected running instance");
                shot("setup-running");
                app.server.stop();
                for (auto name : {"qwen4-35b-a3b-ud-iq4_xs", "qwen4-35b-a3b-ngram-bf16",
                                  "qwen4-35b-a3b-ngram-q8_0", "qwen4-35b-a3b-dmtp",
                                  "qwen4-35b-a3b-openuncensored"})
                    install(name);
                app.state.draft.replaceModel("");
                app.changeModel(utf8(root / catalog.file(base)));
                finish();
                click("launch-table");
                key(SDLK_DOWN);
                key(SDLK_DOWN);
                key(SDLK_RETURN);
                finish();
                click("launch-qwen4-35b-a3b-dmtp");
                finish();
                click("launch-qwen4-35b-a3b-openuncensored");
                finish();
                auto& launch = app.state.draft;
                launch.validateBundle(app.catalog, root);
                require(
                    get(launch.values, "ngram-table") ==
                            utf8(root / catalog.file(catalog.item("qwen4-35b-a3b-ngram-q8_0"))) &&
                        get(launch.values, "spec") == "dmtp" && launch.values.contains("lora"),
                    "Wrong setup arguments");
                require(std::none_of(app.targets.begin(), app.targets.end(),
                                     [](auto& t) { return t.id == "launch-looped-qwen4-35b-a3b"; }),
                        "Loop enabled with DMTP");
                auto local                  = launch;
                local.values["ngram-table"] = utf8(dir / "missing.ninfer");
                rejects([&] { local.validateBundle(app.catalog, root); });
                shot("setup-qwen4");
                click("launch-model");
                SDL_Delay(150);
                shot("setup-picker");
                key(SDLK_ESCAPE);
                app.expert = true;
                shot("setup-expert");
                fs::remove(path(launch.values.at("ngram-table")));
                rejects([&] { app.start(); });
                require(!app.server.active(), "Incomplete bundle launched");
                app.nav(3);
                const string assetName = "ninfer-linux-x64-cuda12.9-13.5-0123456789ab.tar.zst";
                const string digest    = digestText("archive");
                const uint64_t assetSize =
                    std::min<uint64_t>(1342177280, fs::space(dir).available / 5);
                Json pkg = {
                    {"tag_name", "2026-12-29.6"},
                    {"assets",
                     Json::array({Json{{"name", assetName},
                                       {"size", uint64_t(assetSize)},
                                       {"browser_download_url", "http://127.0.0.1:1/missing"},
                                       {"digest", "sha256:" + digest}}})}};
                Metadata available;
                available.server = pkg;
                app.useMetadata(std::move(available), true);
                app.state.daily = true;
                app.nextCheck   = SDL_GetTicks() + 86400000;
                {
                    auto installed = app.state.server;
                    auto draft     = app.state.draft;
                    app.state.server.clear();
                    app.version.clear();
                    app.notice.clear();
                    auto waitDisk = [&] {
                        auto limit = SDL_GetTicks() + 5000;
                        while (!app.destinationReady() && SDL_GetTicks() < limit) {
                            app.tick();
                            SDL_Delay(1);
                        }
                        require(app.destinationReady(), "No destination estimate");
                        app.render(1020, 660);
                    };
                    auto fresh = dir / path("Новая папка") / "server";
                    auto portable    = dir / "NInfer-all" / "server";
                    app.state.server = portable;
                    app.version      = "ninfer-serve 2026-12-29.5";
                    atomic_write(executable(portable), "abc");
                    atomic_write(portable / "SHA256SUMS.txt",
                                 digestText("abc") + "  " + utf8(executable(portable).filename()) +
                                     "\n");
                    for (auto lang : {"ru", "en", "de", "es", "fr", "pt", "zh", "ja"}) {
                        app.state.language = lang;
                        app.theme();
                        app.reviewDestination(true);
                        app.chosen(4, utf8(fresh));
                        waitDisk();
                        require(app.destinationInfo.disk && app.destinationInfo.issue.empty() &&
                                    app.destinationInfo.disk->required == packageBytes(portable) &&
                                    hasTarget(app.t("Подготовить перенос")),
                                "Missing move preview or localized action");
                        if (app.state.language == "ru" || app.state.language == "ja")
                            shot("move-" + app.state.language);
                        app.field.reset(utf8(portable / "nested"));
                        key(SDLK_RETURN);
                        waitDisk();
                        require(!app.modal.empty() && !app.task.valid() &&
                                    !app.destinationInfo.issue.empty() &&
                                    !fs::exists(portable / "nested"),
                                "Stale input started a move");
                        if (app.state.language == "ru") shot("move-nested");
                        key(SDLK_ESCAPE);
                    }
                    app.version.clear();
                    app.state.server.clear();
                    for (auto lang : {"ru", "en", "de", "es", "fr", "pt", "zh", "ja"}) {
                        app.state.language = lang;
                        app.theme();
                        app.render(1280, 864);
                        click("review-package");
                        app.chosen(4, utf8(fresh));
                        waitDisk();
                        require(app.destinationInfo.disk &&
                                    app.destinationInfo.disk->download == assetSize &&
                                    app.destinationInfo.disk->required == 3 * assetSize &&
                                    !fs::exists(fresh.parent_path()),
                                "Wrong first-install preview or unexpected disk writes");
                        for (auto label :
                             {"Свободно", "Нужно на диске", "К загрузке", "Папка сервера"}) {
                            auto text = app.t(label);
                            auto it   = std::find_if(app.scene.items.begin(), app.scene.items.end(),
                                                     [&](const auto& item) {
                                                       return item.text && text == item.text &&
                                                              item.size <= 13;
                                                     });
                            require(it != app.scene.items.end() &&
                                        textWidth(text, it->size, it->bold) <= it->w,
                                    "Missing or clipped space estimate for " + text);
                        }
                        require(hasTarget(app.t("Скачать и установить")) ||
                                    app.destinationInfo.disk->available <
                                        app.destinationInfo.disk->required,
                                "Missing first install action");
                        if (app.state.language == "ru" || app.state.language == "ja")
                            shot("install-" + app.state.language);
                        // A new value and Enter can arrive in the same frame.
                        app.field.reset("relative");
                        key(SDLK_RETURN);
                        waitDisk();
                        require(!app.modal.empty() && !app.task.valid() &&
                                    !app.destinationInfo.issue.empty() &&
                                    !hasTarget(app.t("Скачать и установить")),
                                "Stale selection started a download");
                        key(SDLK_ESCAPE);
                    }
                    app.state.language = "ru";
                    app.theme();
                    app.render(1280, 864);
                    click("review-package");
                    app.chosen(4, utf8(dir));
                    waitDisk();
                    require(!app.destinationInfo.disk && !app.destinationInfo.issue.empty(),
                            "Nonempty folder accepted");
                    shot("install-occupied");
                    // The previous volume can still be waiting on a disconnected share.
                    std::promise<App::Destination> delayed;
                    app.inspecting.push_back({app.destinationInfo, delayed.get_future()});
                    app.chosen(4, utf8(fresh));
                    waitDisk();
                    require(app.destinationInfo.disk && app.destinationInfo.issue.empty(),
                            "Path correction did not recover");
                    delayed.set_value({});
                    app.tick();
                    require(app.destinationReady() && app.destinationInfo.disk,
                            "Older folder replaced current estimate");
                    key(SDLK_ESCAPE);
                    require(app.state.server.empty() && app.state.draft == draft &&
                                !app.task.valid() && !fs::exists(fresh.parent_path()),
                            "Cancelled installation changed local state");
                    const auto previous         = app.release;
                    auto tooBig                 = pkg;
                    tooBig["assets"][0]["size"] = uint64_t(fs::space(dir).capacity / 2 + 1);
                    Metadata huge;
                    huge.server = tooBig;
                    app.useMetadata(std::move(huge), true);
                    app.render(1280, 864);
                    click("review-package");
                    app.chosen(4, utf8(fresh));
                    waitDisk();
                    require(app.destinationInfo.disk &&
                                app.destinationInfo.issue == "Недостаточно места на диске",
                            "Insufficient space was not reported");
                    key(SDLK_RETURN);
                    require(!app.modal.empty() && !app.task.valid(),
                            "Disk check bypassed with Enter");
                    shot("install-full");
                    key(SDLK_ESCAPE);
                    app.release      = previous;
                    app.state.server = installed;
                }
                app.version = "ninfer-serve 2026-12-29.5";
                shot("updates");
                click("review-package");
                {
                    auto deadline = SDL_GetTicks() + 5000;
                    while (!app.destinationReady() && SDL_GetTicks() < deadline) {
                        app.tick();
                        SDL_Delay(1);
                    }
                    require(app.destinationReady() && app.destinationInfo.disk &&
                                app.destinationInfo.issue.empty(),
                            "Existing installation rejected");
                    shot("update-folder");
                    Metadata missing;
                    missing.server = pkg;
                    (*missing.server)["assets"][0]["name"] =
                        "ninfer-windows-x64-cuda12.9-13.5-0123456789ab.7z";
                    app.useMetadata(std::move(missing), true);
                    key(SDLK_RETURN);
                    require(!app.release && !app.task.valid() && !app.modal.empty(),
                            "Removed package was still offered");
                    key(SDLK_ESCAPE);
                    require(!hasTarget("review-package") && hasTarget(app.t("Повторить проверку")),
                            "Incompatible release kept an install action");
                    Metadata restored;
                    restored.server = pkg;
                    app.useMetadata(std::move(restored), true);
                }
                {
                    std::promise<fs::path> result;
                    app.job.staging.clear();
                    app.task       = result.get_future();
                    app.status     = {.artifact = app.catalog.item("dexter-1-int8")};
                    app.job.total  = uint64_t(15) << 30;
                    app.job.bytes  = uint64_t(9) << 30;
                    app.job.cancel = false;
                    shot("resume");
                    app.status = {.artifact = app.catalog.item("deepseek-v41-flash-1214-engram")};
                    shot("component-progress");
                    require(std::find(app.scene.strings.begin(), app.scene.strings.end(),
                                      app.t("Таблица n-грамм") +
                                          " · Engram · DeepSeek-V4.1-Flash-1214") !=
                                app.scene.strings.end(),
                            "Missing table owner during transfer");
                    app.status = {.artifact = app.catalog.item("dexter-1-int8")};
                    for (auto lang : {"ru", "en", "de", "es", "fr", "pt", "zh", "ja"}) {
                        app.state.language = lang;
                        app.theme();
                        auto checkStep = [&](const char* label) {
                            app.render(1020, 660);
                            require(std::any_of(app.scene.strings.begin(), app.scene.strings.end(),
                                                [&](const auto& text) {
                                                    return text.starts_with("Dexter-1 0.8B INT8") &&
                                                           text.find(app.t("управление мышью")) !=
                                                               string::npos;
                                                }),
                                    "Language switch kept previous catalog text in file progress");
                            auto prefix = app.t(label) + "   ·   " + app.formats.percent(60);
                            for (const auto& item : app.scene.items) {
                                if (!item.text || !string(item.text).starts_with(prefix)) continue;
                                require(textWidth(item.text, item.size) <= item.w,
                                        "Clipped progress for " + string(lang) + " " + label);
                                return;
                            }
                            throw std::runtime_error("Missing progress for " + string(lang) + " " +
                                                     label);
                        };
                        checkStep("Скачивание");
                        for (auto [phase, label] :
                             {std::pair{Job::Progress::Verify, "Проверка SHA-256"},
                              std::pair{Job::Progress::Copy, "Копирование"},
                              std::pair{Job::Progress::Assemble, "Сборка архива"}}) {
                            Job::Step step(app.job, phase, uint64_t(5) << 30);
                            step.advance(uint64_t(3) << 30);
                            checkStep(label);
                            auto cancel = phase == Job::Progress::Verify ? "Отменить проверку"
                                          : phase == Job::Progress::Copy ? "Отменить копирование"
                                                                         : "Отменить сборку";
                            require(hasTarget(app.t(cancel)) &&
                                        !hasTarget(app.t("Отменить загрузку")),
                                    "Wrong cancel action during local step");
                            if (phase == Job::Progress::Verify &&
                                (app.state.language == "ru" || app.state.language == "ja"))
                                shot("verify-" + app.state.language);
                        }
                        checkStep("Скачивание");
                        require(hasTarget(app.t("Отменить загрузку")), "Missing cancel action");
                    }
                    app.status     = {"Установка сервера", "2026-12-30.1"};
                    app.installing = true;
                    app.job.total = app.job.bytes = 0;
                    {
                        Job::Step step(app.job, Job::Progress::Extract, 0);
                        step.advance(uint64_t(2) << 30);
                        for (auto lang : {"ru", "en", "de", "es", "fr", "pt", "zh", "ja"}) {
                            app.state.language = lang;
                            app.theme();
                            app.render(1020, 660);
                            auto detail =
                                app.t("Распаковано") + "   ·   " + app.amount(uint64_t(2) << 30);
                            require(
                                !hasTarget("start-server") && !hasTarget("install-server") &&
                                    !hasTarget("installation-progress") &&
                                    visible(app.t("После установки запустите сервер вручную.")) &&
                                    hasTarget(app.t("Отменить распаковку")) &&
                                    std::any_of(app.scene.items.begin(), app.scene.items.end(),
                                                [&](const auto& item) {
                                                    return item.text && item.text == detail &&
                                                           textWidth(item.text, item.size) <=
                                                               item.w;
                                                }),
                                "Missing extraction progress for " + string(lang));
                            if (app.state.language == "ru" || app.state.language == "ja")
                                shot("extract-" + app.state.language);
                        }
                        app.state.language = "ru";
                        app.theme();
                        app.interrupted = [] {};
                        app.nav(4);
                        shot("extract-return");
                        app.render(1020, 660);
                        require(!hasTarget("start-server") && !hasTarget("install-server") &&
                                    visible(app.t("Перезапуск с прежними настройками")),
                                "Wrong restart state during installation");
                        click("installation-progress");
                        require(app.page == 3, "Did not return to the active installation");
                        app.interrupted = {};
                        click("Отменить распаковку");
                        require(!step.advance(1), "Did not stop extraction");
                    }
                    app.installing = false;
                    app.job.cancel = false;
                    app.job.total  = uint64_t(15) << 30;
                    app.job.bytes  = uint64_t(9) << 30;
                    app.status     = {.artifact = app.catalog.item("dexter-1-int8")};
                    app.render(1280, 864);
                    result.set_value({});
                    click("Отменить загрузку");
                    require(app.job.cancel, "Download not cancelled");
                    app.render(1020, 660);
                    require(std::find(app.scene.strings.begin(), app.scene.strings.end(),
                                      app.t("Отмена операции…")) != app.scene.strings.end(),
                            "Missing cancellation feedback");
                    app.tick();
                }
                {
                    const auto draft   = app.state.draft;
                    auto release       = launcherRelease(dir, "linux-x64");
                    app.desktopRelease = release;
                    shot("launcher-offer");
                    click("Загрузить обновление");
                    require(app.launcher.busy(), "Manual update did not start");
                    awaitUpdate(app.launcher);
                    require(!app.launcher.failure && app.launcher.queued() == updateVersion &&
                                app.state.draft == draft && !app.state.autoLauncher,
                            "Draft or policy changed");
                    app.notice.clear();
                    shot("launcher-ready");
                    click("Отменить обновление");
                    require(app.launcher.queued().empty(), "Launcher remained queued");
                    app.render(1280, 864);
                    click("auto-launcher");
                    require(State(dir).autoLauncher && !app.launcher.busy(),
                            "Lost cancellation or policy");
                    Metadata received;
                    received.desktop = release;
                    app.useMetadata(std::move(received));
                    require(!app.launcher.busy(), "Automatic retry after cancellation");
                    app.render(1280, 864);
                    click("auto-launcher");
                    app.desktopRelease = nullptr;
                    app.notice.clear();
                }
                auto previous = app.catalog.catalogDigest;
                const auto checkTime = std::time(nullptr) - 300;
                Metadata current;
                current.catalog        = app.catalog;
                current.server         = pkg;
                current.desktop        = Json(nullptr);
                current.catalogChecked = checkTime;
                current.serverChecked  = checkTime - 300;
                current.desktopChecked = checkTime - 600;
                app.useMetadata(std::move(current));
                app.notice.clear();
                const auto at        = regionalTimestamp(checkTime);
                const auto serverAt  = regionalTimestamp(checkTime - 300);
                const auto desktopAt = regionalTimestamp(checkTime - 600);
                require(!at.empty() && at != serverAt && serverAt != desktopAt &&
                            regionalTimestamp(0).empty(),
                        "Missing local clock or unknown check time");
                auto inView = [&](const string& text) {
                    for (auto& item : app.scene.items) {
                        if (item.text && item.text == text) {
                            require(textWidth(item.text, item.size, item.bold) <= item.w,
                                    "Clipped update information: " + text);
                            return true;
                        }
                    }
                    return false;
                };
                for (auto lang : {"ru", "en", "de", "fr", "es", "pt", "zh", "ja"}) {
                    app.state.language = lang;
                    app.theme();
                    app.render(1020, 660);
                    auto label = app.t("Проверено") + " · ";
                    require(inView(label + at) && inView(label + serverAt) &&
                                inView(label + desktopAt) && inView(app.t("Выпусков пока нет")),
                            "Missing independent check times");
                    if (app.state.language == "ru") shot("checked-ru");
                }
                app.state.language = "ru";
                app.theme();
                Metadata blocked;
                blocked.errors = {{"catalog", {TransferError::Dns, "private lookup detail"}},
                                  {"server", {503, "private service detail"}}};
                app.useMetadata(std::move(blocked));
                require(previous == app.catalog.catalogDigest && app.release &&
                            app.release->bytes == assetSize,
                        "Offline check lost the last catalog or release");
                string russian = app.checkDetails();
                for (string lang : {"ru", "en", "de", "fr", "es", "pt", "zh", "ja"}) {
                    app.state.language = lang;
                    app.theme();
                    app.render(1020, 660);
                    auto message = app.checkDetails();
                    require(message.find("DNS") != string::npos &&
                                message.find("HTTP 503") != string::npos &&
                                message.find("private") == string::npos &&
                                (lang == "ru" || message != russian),
                            "Untranslated check failure");
                    require(hasTarget(app.t("Повторить проверку")), "Missing retry action");
                    app.render(1280, 864);
                    auto label = app.t("Из кэша") + " · ";
                    require(inView(label + at) && inView(label + serverAt) &&
                                inView(app.t("Проверено") + " · " + desktopAt),
                            "Partial failure lost the check times of other channels");
                    if (lang == "ru" || lang == "zh") shot("offline-" + lang);
                }
                Metadata outage;
                outage.errors = {{"", {TransferError::Connection, "temporary outage"}}};
                app.useMetadata(std::move(outage));
                app.render(1280, 864);
                require(inView(app.t("Из кэша") + " · " + desktopAt) &&
                            !inView(app.t("Выпусков пока нет")) && !inView(app.t("Нет обновлений")),
                        "Stale launcher information presented as current");
                app.nav(2);
                app.catalogTab = 3;
                app.render(1280, 864);
                require(
                    !inView(app.t("Нет обновлений")) &&
                        inView(app.t("Каталог моделей") + " · " + app.t("Из кэша") + " · " + at),
                    "Offline catalog gave an unqualified update result");
                app.catalogTab = 0;
                app.nav(3);
                app.useMetadata({});
                require(app.checkDetails().empty(), "Stale failure after refresh");
                app.state.language = "ru";
                app.theme();
                auto localRow = app.catalog.item("qwen38-27b");
                fs::remove(root / app.catalog.file(localRow));
                localRow[5]    = 3;
                localRow[6]    = digestText("abc");
                bool installed = false;
                auto source    = dir / "test-local-file";
                atomic_write(source, "xyz");
                app.retrieve({Json::array({localRow}), [&] { installed = true; }, {}},
                             utf8(source));
                auto drain = [&] {
                    auto deadline = SDL_GetTicks() + 5000;
                    while (app.task.valid() && SDL_GetTicks() < deadline) {
                        app.tick();
                        SDL_Delay(5);
                    }
                    require(!app.task.valid(), "Local verification timeout");
                };
                drain();
                require(app.retry && !installed && !fs::exists(root / app.catalog.file(localRow)),
                        "Accepted damaged local file");
                require(app.retry->error && app.retry->error->code == TransferError::Checksum,
                        "Lost local checksum error");
                shot("source");
                auto failed       = *app.retry;
                app.retry->source = App::Retry::Original;
                app.retry->error.emplace(403, "private download detail");
                for (string lang : {"ru", "en", "de", "fr", "es", "pt", "zh", "ja"}) {
                    app.state.language = lang;
                    app.theme();
                    app.render(1020, 660);
                    require(hasTarget(app.t("Скачать с Hugging Face")) &&
                                hasTarget(app.t("Выбрать файл")) &&
                                hasTarget(app.t("Отменить загрузку")) &&
                                std::any_of(app.scene.strings.begin(), app.scene.strings.end(),
                                            [&](const string& line) {
                                                return line.find("HTTP 403 · " +
                                                                 app.t("Доступ запрещён")) !=
                                                       string::npos;
                                            }),
                            "Missing localized download recovery");
                    if (lang == "ru" || lang == "ja") shot("blocked-" + lang);
                }
                app.retry          = std::move(failed);
                app.state.language = "ru";
                app.theme();
                atomic_write(source, "abc");
                app.chosen(6, utf8(source));
                drain();
                require(!app.retry && installed && fs::exists(source) &&
                            fs::exists(root / app.catalog.file(localRow)),
                        "Valid local file not installed");
                // The checkpoint must survive a failed drafter and a cancelled retry.
                auto checkpoint      = app.catalog.item("qwen38-27b-iq3_s");
                auto drafter         = app.catalog.item("qwen38-27b-dspine");
                const auto mainFile  = root / app.catalog.file(checkpoint);
                const auto draftFile = root / app.catalog.file(drafter);
                fs::remove(mainFile);
                fs::remove(draftFile);
                checkpoint[5] = drafter[5] = 3;
                checkpoint[6]              = digestText("abc");
                drafter[6]                 = digestText("def");
                auto mainCache             = root / (".ninfer-" + digestText("abc") + ".part");
                auto draftCache            = root / (".ninfer-" + digestText("def") + ".part");
                auto pair                  = Json::array({checkpoint, drafter});
                auto begin = [&] { app.retrieve({pair, [&] { installed = true; }, {}}); };
                installed  = false;
                atomic_write(mainCache, "abc");
                atomic_write(draftCache, "xyz");
                begin();
                drain();
                require(app.retry && app.retry->index == 1 && !installed && fs::exists(mainCache) &&
                            !fs::exists(draftCache) && !fs::exists(mainFile),
                        "Failed bundle lost checkpoint");
                // The cache can change while the source prompt is open.
                atomic_write(mainCache, "xyz");
                atomic_write(draftCache, "def");
                app.restartTransfer("");
                drain();
                require(app.retry && app.retry->index == 0 && !installed &&
                            !fs::exists(mainCache) && !fs::exists(draftFile),
                        "Reused damaged checkpoint");
                auto unrelated = app.retry->stage / "unrelated";
                atomic_write(unrelated, "private");
                updateFailure(UpdateError::Extra, unrelated, [&] { app.cancelRetry(); });
                require(readFile(unrelated) == "private", "Source dialog removed a foreign file");
                fs::rename(unrelated, dir / "unrelated");
                app.cancelRetry();
                atomic_write(mainCache, "abc");
                begin();
                app.task.wait();
                app.job.cancel = true;
                drain();
                require(!installed && !fs::exists(mainFile) && !fs::exists(draftFile) &&
                            fs::exists(mainCache) && fs::exists(draftCache) &&
                            !fs::exists(app.job.staging),
                        "Cancelled bundle was activated or lost");
                file_io(1, root / app.catalog.file(localRow), digestText("abc"));
                file_io(1, source, digestText("abc"));
                // A failed copy can leave a short file under the second name of one digest.
                auto duplicate       = pair;
                duplicate[1][6]      = duplicate[0][6];
                const auto stageCopy = root / ".ninfer-stage-copy";
                auto partialCopy     = stageCopy / path(drafter[4]);
                fs::create_directory(stageCopy);
                atomic_write(partialCopy, "a");
                app.retrieve({duplicate, [&] { installed = true; }, stageCopy, 1});
                drain();
                require(app.retry && !installed && !fs::exists(partialCopy) &&
                            !fs::exists(draftFile),
                        "Installed truncated staged copy");
                app.restartTransfer("");
                app.task.wait();
                file_io(1, partialCopy, digestText("abc"));
                app.job.cancel = true;
                drain();
                atomic_write(draftCache, "xyz");
                begin();
                drain();
                require(app.retry && app.retry->index == 1 && fs::exists(mainCache),
                        "No retry on exit");
            }
        }
        if (archive.empty()) {
            App reopened(window, dir);
            reopened.state.daily = false;
            if (reopened.verifying) {
                reopened.verifying->result.wait();
                reopened.pollVersion();
            }
            const auto root      = dir / "models";
            auto checkpoint      = reopened.catalog.item("qwen38-27b-iq3_s");
            auto drafter         = reopened.catalog.item("qwen38-27b-dspine");
            checkpoint[5] = drafter[5] = 3;
            checkpoint[6]              = digestText("abc");
            drafter[6]                 = digestText("def");
            const auto saved           = root / (".ninfer-" + digestText("abc") + ".part");
            file_io(1, saved, digestText("abc"));
            atomic_write(root / (".ninfer-" + digestText("def") + ".part"), "def");
            bool installed = false;
            reopened.retrieve({Json::array({checkpoint, drafter}), [&] { installed = true; }, {}});
            reopened.task.wait();
            reopened.tick();
            require(installed && !reopened.retry && reopened.job.total == 6 &&
                        reopened.job.bytes == 6 && !fs::exists(saved),
                    "Did not resume after reopening");
            file_io(1, root / reopened.catalog.file(checkpoint), digestText("abc"));
            file_io(1, root / reopened.catalog.file(drafter), digestText("def"));
            auto folder = dir / ".ninfer-stage-exit";
            atomic_write(folder / "package", "approved");
            reopened.offer({folder, "test", "", [] {}}, {"package"});
            atomic_write(folder / "kept", "private");
        }
        if (archive.empty()) {
            require(readFile(dir / ".ninfer-stage-exit" / "kept") == "private",
                    "Closing the launcher removed an unrelated file");
            fs::path extra;
            {
                App closing(window, dir);
                if (closing.verifying) {
                    closing.verifying->result.wait();
                    closing.pollVersion();
                }
                auto item = closing.catalog.item("qwen38-27b");
                item[5]   = 3;
                item[6]   = digestText("abc");
                atomic_write(dir / "models" / (".ninfer-" + digestText("abc") + ".part"), "abc");
                closing.retrieve({Json::array({item}), [] {}, {}});
                closing.task.wait();
                require(!closing.job.staging.empty(), "Missing active staging folder");
                extra = closing.job.staging / "personal";
                atomic_write(extra, "private");
                // Close after the worker finishes, before the next UI tick.
            }
            require(readFile(extra) == "private", "Closing during a download erased an extra file");
        }
        SDL_DestroyWindow(window);
    }
}
} // namespace

int main(int argc, char** argv) {
    // Exercise the updater on a whole release without executing the downloaded program.
    if (argc == 5 && string(argv[1]) == "--check-update") {
        try {
            auto build    = DesktopBuild::local();
            build.version = "0.1.0";
            build.target  = argv[3];
            LauncherUpdates updates(path(argv[2]), build);
            auto release = Json::parse(readFile(path(argv[4])));
            updates.start(release);
            const auto deadline = SDL_GetTicks() + 60000;
            while (!updates.poll()) {
                require(updates.busy() && SDL_GetTicks() < deadline, "Update timed out");
                SDL_Delay(10);
            }
            require(!updates.failure && !updates.queued().empty(), "Update did not stage");
            std::cout << build.target << " " << updates.queued() << "\n";
            return 0;
        } catch (const std::exception& e) {
            std::cerr << e.what() << "\n";
            return 1;
        }
    }
    if (argc == 4 && string(argv[1]) == "--interrupt-update") {
        interruptUpdate(path(argv[2]), argv[3]);
        return 2;
    }
    if (argc == 2 && string(argv[1]) == "--formats") {
        auto formats = regionalFormats();
        std::cout << preferred_language() << " " << formats.numbers << " "
                  << formats.number(12345678) << formats.decimal << "90 " << formats.dates << " "
                  << formats.example << " " << formats.percent(85) << " " << formats.elapsed(97564)
                  << "\n";
        return 0;
    }
    if (argc == 3 && string(argv[1]) == "--model-limits") {
        try {
            exerciseModelLimits(path(argv[2]));
            return 0;
        } catch (const std::exception& e) {
            std::cerr << e.what() << "\n";
            return 1;
        }
    }
    if (argc == 3 && string(argv[1]) == "--metadata") {
        try {
            auto root = path(argv[2]);
            for (auto mode : {"cold", "warm", "force", "offline"}) {
                auto set = string(mode) == "offline"
                               ? readMetadata(root)
                               : readMetadata(root, metadataRequest, string(mode) == "force");
                for (auto& issue : set.errors)
                    std::cerr << issue.channel << " " << issue.error.what() << "\n";
                require(set.catalog && set.server && set.desktop && set.errors.empty(),
                        "Metadata unavailable");
                std::cout << mode << " " << (set.unchanged ? "304" : "loaded") << " "
                          << set.catalog->models.size() << " files, " << set.catalog->newest.size()
                          << " models, " << set.catalog->catalogDigest << " "
                          << set.server->at("tag_name") << " " << set.server->at("assets").size()
                          << " assets, desktop "
                          << (set.desktop->is_null() ? "none"
                                                     : set.desktop->at("tag_name").get<string>())
                          << "\n";
            }
            return 0;
        } catch (const std::exception& e) {
            std::cerr << e.what() << "\n";
            return 1;
        }
    }
    if (argc == 4 && (string(argv[1]) == "unpack" || string(argv[1]) == "cancel-unpack")) {
        const bool cancel = string(argv[1]) == "cancel-unpack";
        try {
            auto root = path(argv[3]);
            fs::create_directories(root);
            auto stage = root / ".ninfer-stage-unpack";
            require(fs::create_directory(stage), "Staging folder already exists");
            auto archive = stage / path(argv[2]).filename();
            fs::copy_file(path(argv[2]), archive);
            StagedFiles files;
            files.remember(stage, {utf8(archive.filename())});
            uint64_t written = 0;
            bool stopped     = false;
            try {
                files.extractPackage(archive, [&](size_t n) {
                    written += n;
                    stopped = cancel && written >= 1024 * 1024;
                    return !stopped;
                });
            } catch (const TransferError& e) {
                if (stopped && e.code == TransferError::Archive) {
                    // This fixture contains one large file. The progress callback must
                    // stop the write inside that file and still track its final size.
                    auto bytes = fs::file_size(stage / "server" / "ninfer-serve");
                    files.discard(stage);
                    require(bytes == written && bytes < 4 * 1024 * 1024,
                            "Extraction continued after cancellation");
                    return 0;
                }
                files.discard(stage);
                throw;
            } catch (...) {
                files.discard(stage);
                throw;
            }
            require(!cancel, "Did not cancel extraction");
            for (const auto& entry : fs::directory_iterator(stage)) {
                auto target = root / entry.path().filename();
                require(!fs::exists(target), "Test target exists");
                fs::rename(entry.path(), target);
            }
            fs::remove(stage);
            return 0;
        } catch (const TransferError& e) {
            std::cerr << e.what() << "\n";
            return int(e.code);
        } catch (const std::exception& e) {
            std::cerr << e.what() << "\n";
            return 1;
        }
    }
    string shots;
    fs::path archive;
    if ((argc == 3 || argc == 4) && string(argv[1]) == "--window") {
        shots = argv[2];
        if (argc == 4) archive = fs::absolute(path(argv[3]));
    } else if (argc > 1)
        return fixture(Strings(argv + 1, argv + argc));
#ifdef _WIN32
    // The failed-start tests intentionally run invalid images. Return errors
    // to the caller without waiting for a desktop dialog on unattended hosts.
    SetErrorMode(GetErrorMode() | SEM_FAILCRITICALERRORS);
#endif
    if (!SDL_Init(0)) return 2;
    auto dir =
        fs::temp_directory_path() / path("NInfer проверка " + std::to_string(SDL_GetTicksNS()) +
                                         " " + std::to_string(SDL_GetPerformanceCounter()));
    try {
        require(fs::create_directory(dir), "Cannot create test folder");
        checkPalette();
        exercise(dir, fs::absolute(argv[0]), shots, archive);
        fs::remove_all(dir);
        SDL_Quit();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        std::error_code ec;
        fs::remove_all(dir, ec);
        if (ec) std::cerr << "Test folder cleanup failed: " << ec.message() << "\n";
        SDL_Quit();
        return 1;
    }
}
