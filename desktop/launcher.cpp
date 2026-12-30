#include "launcher.h"
#include "update.h"
#include <fstream>
#include <memory>
#include <regex>

namespace desktop {
namespace {
extern "C" bool desktop_signature(const char*, const char*, const char*);

string readFile(const fs::path& file) {
    std::ifstream input(file, std::ios::binary);
    input.exceptions(std::ios::failbit | std::ios::badbit);
    string bytes(fs::file_size(file), '\0');
    input.read(bytes.data(), bytes.size());
    return bytes;
}

bool validSelection(const Json& data) {
    if (!data.is_object() || (data.contains("skip") && !data.at("skip").is_string())) return false;
    for (auto key : {"next", "current"}) {
        if (!data.contains(key)) continue;
        const auto& receipt = data.at(key);
        for (auto field : {"version", "sha256", "name", "executable", "signature"})
            if (!receipt.contains(field) || !receipt.at(field).is_string()) return false;
        if (!receipt.contains("size") || !receipt.at("size").is_number_unsigned()) return false;
    }
    if (!data.contains("trial")) return true;
    const auto& backup = data.at("trial");
    return data.contains("next") &&
           (backup.is_null() ||
            (backup.is_string() &&
             Json::parse(backup.get_ref<const string&>(), nullptr, false).is_object()));
}

Json readSelection(const fs::path& folder, bool* repair = nullptr) {
    const auto selected = folder / "selection.json";
    const auto backup   = folder / "recovery.json";
    if (!fs::exists(selected) && !fs::exists(backup)) return Json::object();
    for (const auto& file : {selected, backup}) {
        if (!fs::exists(file)) continue;
        auto data = Json::parse(readFile(file), nullptr, false);
        if (!validSelection(data)) continue;
        if (file == backup) {
            if (!data.contains("trial") && !data.contains("current")) continue;
            if (repair) *repair = true;
        }
        return data;
    }
    // Never let an unreadable selection prevent the installed binary from opening.
    return {{"restored", true}};
}

bool digest(const string& hex) {
    return hex.size() == 64 && hex.find_first_not_of("0123456789abcdef") == string::npos;
}

bool newer(const string& current, const string& next) {
    static const std::regex stamp(R"(\d{4}-\d\d-\d\d\.[1-9]\d{0,7})");
    return std::regex_match(next, stamp) &&
           (releaseTag(current).empty() || newerRelease(current, next));
}

bool packageName(const string& name, const string& target) {
    const auto ext = target == "windows-x64" ? ".zip" : ".tar.gz";
    auto end       = name.find("-" + target);
    if (end == string::npos) return false;
    end += 1 + target.size();
    return name.starts_with("NInfer-all-") && name.ends_with(ext) &&
           (name.substr(end) == ext || name[end] == '-') &&
           name.find_first_not_of(
               "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.+-") ==
               string::npos;
}

struct Package {
    Json archive, proof;
};

Package package(const Json& release, const string& target) {
    Package result;
    if (!release.contains("assets")) return {};
    for (auto& asset : release.at("assets")) {
        const string name = asset.at("name");
        if (!packageName(name, target)) continue;
        if (!result.archive.is_null()) return {};
        result.archive = asset;
    }
    if (!result.archive.is_null()) {
        auto proof = result.archive.at("name").get<string>() + ".sig";
        for (auto& asset : release.at("assets"))
            if (asset.at("name") == proof && asset.at("size") == 194) result.proof = asset;
    }
    return result;
}

void signature(const DesktopBuild& build, const Json& receipt) {
    const string version = receipt.at("version"), name = receipt.at("name"),
                 archive = receipt.at("sha256"), binary = receipt.at("executable"),
                 sig = receipt.at("signature");
    string message   = "NInfer-all desktop v1\ndesktop-" + version + "\n" + build.target + "\n" +
                       name + "\n" + std::to_string(receipt.at("size").get<uint64_t>()) + "\n" +
                       archive + "\n" + binary + "\n";
    if (!build.enabled() || !newer(build.version, version) || !packageName(name, build.target) ||
        !digest(archive) || !digest(binary) || sig.size() != 128 ||
        !desktop_signature(build.key.c_str(), message.c_str(), sig.c_str()))
        throw TransferError(TransferError::Signature, "Invalid desktop signature");
}

fs::path program(const string& target) {
    return target == "windows-x64" ? "ninfer-desktop.exe" : "ninfer-desktop";
}

Json prepare(const DesktopBuild& build, const string& version, const Package& files, Job& job) {
    const auto& archive = files.archive;
    const auto size     = archive.at("size").get<uint64_t>();
    const auto stage    = job.staging;
    job.total           = size + 194;
    if (size > 512 * 1024 * 1024)
        throw TransferError(TransferError::Space, "Desktop package too large");
    uint64_t available = fs::space(stage).available;
    reserveArchive(available, stage.parent_path(), files.proof.at("digest").get<string>().substr(7),
                   194);
    reserveArchive(available, stage.parent_path(), archive.at("digest").get<string>().substr(7),
                   size);
    auto fetch = [&](const Json& asset, const fs::path& dest) {
        download(asset.at("browser_download_url"), dest, asset.at("digest").get<string>().substr(7),
                 asset.at("size"), job);
    };
    fetch(files.proof, stage / "signature");
    const auto proof = readFile(stage / "signature");
    if (proof.size() != 194 || proof[64] != '\n' || proof.back() != '\n')
        throw TransferError(TransferError::Signature, "Malformed desktop signature");
    Json receipt = {{"name", archive.at("name")},
                    {"version", version},
                    {"size", size},
                    {"sha256", archive.at("digest").get<string>().substr(7)},
                    {"executable", proof.substr(0, 64)},
                    {"signature", proof.substr(65, 128)}};
    signature(build, receipt);
    const auto file = stage / path(archive.at("name"));
    fetch(archive, file);
    const auto output = stage / "app";
    file_io(7, file, utf8(output));
    file_io(1, output / program(build.target), receipt.at("executable"));
    return receipt;
}
} // namespace

DesktopBuild DesktopBuild::local() {
    string target;
#if defined(_WIN64) && (defined(_M_X64) || defined(__x86_64__))
    target = "windows-x64";
#elif defined(__linux__) && defined(__x86_64__)
    target = "linux-x64";
#elif defined(__linux__) && defined(__aarch64__)
    target = "linux-arm64";
#endif
#ifdef DESKTOP_UPDATE_KEY
    return {DESKTOP_VERSION, target, DESKTOP_UPDATE_KEY};
#else
    return {DESKTOP_VERSION, target, {}};
#endif
}

LauncherUpdates::LauncherUpdates(const fs::path& root, DesktopBuild installed)
    : home(root), folder(root / "launcher" / path(installed.target)), build(std::move(installed)) {
    if (build.enabled()) selection = readSelection(folder);
}

LauncherUpdates::~LauncherUpdates() {
    if (busy()) {
        job.cancel = true;
        transfer.wait();
        std::error_code ec;
        fs::remove_all(job.staging, ec);
    }
}

void LauncherUpdates::save(Json next) {
    const auto bytes  = next.dump();
    const auto backup = folder / "recovery.json";
    // A trial needs the settings snapshot. Once accepted, keep only the
    // confirmed selection. A staged download alone must never start on recovery.
    if (next.contains("trial")) {
        atomic_write(backup, bytes, true);
    } else if (next.contains("current")) {
        auto confirmed = next;
        confirmed.erase("next");
        atomic_write(backup, confirmed.dump(), true);
    }
    atomic_write(folder / "selection.json", bytes, true);
    selection = std::move(next);
    if (!selection.contains("trial") && !selection.contains("current")) {
        std::error_code ec;
        fs::remove(backup, ec);
    }
}

string LauncherUpdates::queued() const {
    if (!selection.contains("next") || selection.contains("trial")) return {};
    return selection.at("next").at("version");
}

string LauncherUpdates::offer(const Json& release) const {
    if (!release.is_object()) return {};
    auto tag = release.value("tag_name", "");
    if (!tag.starts_with("desktop-")) return {};
    auto version = tag.substr(8);
    return newer(build.version, version) ? version : "";
}

bool LauncherUpdates::supported(const Json& release) const {
    return build.enabled() && release.is_object() && !offer(release).empty() &&
           !package(release, build.target).proof.is_null();
}

uint64_t LauncherUpdates::size(const Json& release) const {
    return package(release, build.target).archive.at("size");
}

bool LauncherUpdates::automatic(const Json& release) const {
    return !busy() && queued().empty() && supported(release) &&
           selection.value("skip", "") != offer(release);
}

void LauncherUpdates::start(const Json& release) {
    require(!busy() && queued().empty() && supported(release), "No matching desktop package");
    failure.reset();
    job.archives.clear();
    job.bytes = job.total = 0;
    job.cancel            = false;
    job.staging           = folder / "incoming";
    fs::remove_all(job.staging);
    fs::create_directories(job.staging);
    downloading = offer(release);
    transfer    = std::async(std::launch::async, prepare, build, downloading,
                             package(release, build.target), std::ref(job));
}

bool LauncherUpdates::poll() {
    if (!busy() || transfer.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready)
        return false;
    try {
        auto receipt = transfer.get();
        if (!job.cancel) {
            auto slot = folder / path("slot-" + receipt.at("sha256").get<string>());
            // An interrupted install can leave the same archive on disk.
            // Replace it only after verifying the fresh package.
            auto next    = selection;
            next["next"] = receipt;
            next.erase("skip");
            const auto prior   = job.staging / "superseded";
            const bool replace = fs::exists(slot);
            if (replace) {
                require(!selection.contains("current") ||
                            selection.at("current").at("sha256") != receipt.at("sha256"),
                        "Desktop package is already active");
                fs::rename(slot, prior);
            }
            std::error_code ec;
            try {
                fs::rename(job.staging / "app", slot);
                save(std::move(next));
                job.acceptArchives();
            } catch (...) {
                fs::remove_all(slot, ec);
                if (replace) fs::rename(prior, slot, ec);
                throw;
            }
        }
    } catch (const std::exception& e) {
        if (!job.cancel) failure = TransferError::capture(e, TransferError::Launcher);
    }
    std::error_code ec;
    fs::remove_all(job.staging, ec);
    return true;
}

void LauncherUpdates::cancel() {
    if (busy() || !queued().empty()) {
        auto next = selection;
        if (busy()) job.cancel = true;
        next["skip"] = busy() ? downloading : queued();
        next.erase("next");
        save(std::move(next));
        clean();
    }
}

fs::path LauncherUpdates::verify(const Json& receipt) const {
    signature(build, receipt);
    const auto slot = folder / path("slot-" + receipt.at("sha256").get<string>());
    const auto exe  = slot / program(build.target);
    require(!fs::is_symlink(slot) && !fs::is_symlink(exe) && fs::is_regular_file(exe),
            "Missing desktop executable");
    file_io(1, exe, receipt.at("executable"));
    return exe;
}

void LauncherUpdates::clean() const {
    // Without a usable record, no installed copy is known to be obsolete.
    if (!selection.contains("current") && !selection.contains("next") &&
        !selection.contains("skip"))
        return;
    std::error_code ec;
    for (auto& item : fs::directory_iterator(folder, ec)) {
        auto name = utf8(item.path().filename());
        if (!name.starts_with("slot-") || !digest(name.substr(5))) continue;
        if ((selection.contains("current") &&
             selection.at("current").at("sha256") == name.substr(5)) ||
            (selection.contains("next") && selection.at("next").at("sha256") == name.substr(5)))
            continue;
        fs::remove_all(item.path(), ec);
    }
}

void LauncherUpdates::reject() {
    auto next = selection;
    if (next.contains("trial")) {
        auto settings = home / "settings.json";
        if (next.at("trial").is_null())
            fs::remove(settings);
        else
            atomic_write(settings, next.at("trial").get<string>(), true);
        next.erase("trial");
    }
    next["skip"] = next.at("next").at("version");
    next.erase("next");
    next["restored"] = true;
    save(std::move(next));
    clean();
}

// The installed binary is also the bootstrap. No package-manager files or
// running executables are replaced. Only the trial may change the selection,
// after it owns the data lock and has presented its first frame.
bool LauncherUpdates::dispatch(const Strings& args, bool& restored) {
    if (!build.enabled()) return false;
    auto lease = std::make_unique<DataLock>(home);
    bool repair = false;
    selection   = readSelection(folder, &repair);
    if (selection.contains("trial"))
        reject();
    else if (repair)
        save(selection);
    auto settings = home / "settings.json";
    auto launch   = [&](const fs::path& exe, const string& version) {
        Strings cmd{utf8(exe), "--desktop-child", version};
        cmd.insert(cmd.end(), args.begin(), args.end());
        std::vector<const char*> ptrs;
        for (auto& arg : cmd) ptrs.push_back(arg.c_str());
        ptrs.push_back(nullptr);
        lease.reset();
        return std::unique_ptr<SDL_Process, decltype(&SDL_DestroyProcess)>(
            SDL_CreateProcess(ptrs.data(), false), SDL_DestroyProcess);
    };

    if (selection.contains("current") &&
        !newer(build.version, selection.at("current").at("version"))) {
        auto next = selection;
        next.erase("current");
        save(std::move(next));
    }
    if (selection.contains("next")) {
        auto from = selection.contains("current")
                        ? selection.at("current").at("version").get<string>()
                        : build.version;
        if (!newer(from, queued())) {
            auto next = selection;
            next.erase("next");
            save(std::move(next));
        } else {
            auto backup = fs::exists(settings) ? Json(readFile(settings)) : Json(nullptr);
            // Recover an interrupted server or model transaction with the same
            // launcher that started it, before making a settings snapshot.
            if (backup.is_null() || !Json::parse(backup.get<string>()).contains("replacement")) {
                auto trial     = selection;
                trial["trial"] = backup;
                save(std::move(trial));
                auto& receipt = selection.at("next");
                try {
                    auto child = launch(verify(receipt), receipt.at("version"));
                    if (child) {
                        int code            = 0;
                        const auto deadline = SDL_GetTicks() + 60000;
                        while (!SDL_WaitProcess(child.get(), false, &code)) {
                            if (!readSelection(folder).contains("trial")) return true;
                            if (SDL_GetTicks() >= deadline) {
                                require(SDL_KillProcess(child.get(), true), SDL_GetError());
                                require(SDL_WaitProcess(child.get(), true, &code), SDL_GetError());
                                break;
                            }
                            SDL_Delay(50);
                        }
                    }
                } catch (const std::exception& e) { SDL_Log("Desktop update: %s", e.what()); }
                if (!lease) lease = std::make_unique<DataLock>(home);
                selection = readSelection(folder);
                if (!selection.contains("trial")) return true;
                reject();
            }
        }
    }
    clean();
    if (selection.contains("current")) {
        auto& current = selection.at("current");
        try {
            auto child = launch(verify(current), current.at("version"));
            if (child) return true;
        } catch (const std::exception& e) { SDL_Log("Desktop start: %s", e.what()); }
        if (!lease) lease = std::make_unique<DataLock>(home);
        auto next    = selection;
        next["skip"] = current.at("version");
        next.erase("current");
        save(std::move(next));
        restored = true;
    }
    if (selection.contains("restored")) {
        restored  = true;
        auto next = selection;
        next.erase("restored");
        save(std::move(next));
    }
    return false;
}

bool LauncherUpdates::opened(const string& requested) {
    require(build.enabled() && requested == build.version, "Unexpected desktop version");
    auto next = selection;
    if (next.contains("trial")) {
        require(next.at("next").at("version") == requested, "Unexpected desktop trial");
        next["current"] = next.at("next");
        next.erase("next");
        next.erase("trial");
    } else {
        require(next.at("current").at("version") == requested, "Unexpected desktop selection");
    }
    const bool restored = next.erase("restored") > 0;
    if (next != selection) save(std::move(next));
    clean();
    return restored;
}
} // namespace desktop
