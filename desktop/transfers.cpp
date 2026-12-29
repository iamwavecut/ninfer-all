#include "window.h"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <iomanip>
#include <regex>
#include <utility>

namespace desktop {
namespace {
constexpr auto releases = "https://api.github.com/repos/iamwavecut/ninfer-all/releases/latest";
#if defined(_WIN32)
constexpr auto platform = "windows-x64";
constexpr auto suffix   = ".7z";
#else
constexpr auto platform = "linux-x64";
constexpr auto suffix   = ".tar.zst";
#endif

fs::path scratch(const fs::path& dir) {
    fs::create_directories(dir);
    auto dest = dir / (".ninfer-stage-" + std::to_string(SDL_GetTicksNS()));
    require(fs::create_directory(dest), "Cannot create staging directory");
    return dest;
}

fs::path fetch(const Json& release, const fs::path& stage, Job& job) {
    std::map<string, string> urls;
    std::map<string, uint64_t> sizes;
    string prefix = string("ninfer-") + platform + "-cuda12.9-13.4-";
    string manifest;
    for (auto& asset : release.at("assets")) {
        string name = asset.at("name");
        string url  = asset.at("browser_download_url");
        require(url.starts_with("https://github.com/iamwavecut/ninfer-all/releases/download/"),
                "Unexpected release origin");
        urls[name]  = url;
        sizes[name] = asset.at("size");
        if (name.starts_with("SHA256SUMS-" + prefix) && name.ends_with(".txt")) manifest = name;
    }
    require(!manifest.empty(), "No compatible server package");
    string base = manifest.substr(11, manifest.size() - 15);
    require(base.starts_with(prefix) &&
                std::regex_match(base.substr(prefix.size()), std::regex("[a-f0-9]{12}")),
            "Invalid release name");
    std::istringstream hashes(request(urls.at(manifest)));
    std::vector<std::pair<string, string>> parts;
    string hash, file;
    while (hashes >> hash >> file) {
        std::ostringstream expected;
        expected << base << suffix << "." << std::setw(3) << std::setfill('0') << parts.size() + 1;
        require(file == expected.str() && hash.size() == 64, "Missing or invalid archive volume");
        job.total += sizes.at(file);
        parts.emplace_back(file, hash);
    }
    require(!parts.empty() && fs::space(stage).available / 3 > job.total,
            "Check free space and release volumes");
    auto archive = stage / (base + suffix);
    std::ofstream output(archive, std::ios::binary);
    output.exceptions(std::ios::badbit | std::ios::failbit);
    for (auto& [name, digest] : parts) {
        if (job.cancel) throw std::runtime_error("Cancelled");
        auto part = stage / name;
        download(urls.at(name), part, digest, sizes.at(name), job);
        require(fs::file_size(part) == sizes.at(name), "Wrong volume size");
        output << std::ifstream(part, std::ios::binary).rdbuf();
        fs::remove(part);
    }
    output.close();
    return archive;
}

fs::path unpack(const fs::path& archive) {
    auto stage = archive.parent_path();
    auto name  = utf8(archive.filename());
    require(name.ends_with(suffix), "Unexpected archive type");
    file_io(2, archive, utf8(stage));
    fs::remove(archive);
    auto root = stage / path(name.substr(0, name.size() - string(suffix).size()));
    require(fs::exists(executable(root)) && fs::is_directory(root / "help") &&
                fs::is_directory(root / "backends"),
            "Incomplete runtime");
    return root;
}
} // namespace

string App::amount(uint64_t bytes) const {
    const bool large = bytes >= 1073741824;
    auto tenths      = uint64_t(std::round(bytes * 10. / (large ? 1073741824. : 1048576.)));
    return number(tenths / 10) + decimal + std::to_string(tenths % 10) + (large ? " GiB" : " MiB");
}

void App::check() {
    if (checking.valid() || modelCheck.valid()) return;
    modelCheck = std::async(std::launch::async, [] {
        auto text = request("https://raw.githubusercontent.com/iamwavecut/ninfer-all/master/"
                            "scripts/model-catalog.txt");
        return Json::array({parse_catalog(text), text});
    });
    nextCheck  = SDL_GetTicks() + 86400000;
    checking   = std::async(std::launch::async, [] { return Json::parse(request(releases)); });
}

void App::run(string title, std::function<fs::path()> work, Action done) {
    require(!calibrator.active(), "GPU profiling in progress");
    require(!pending, "Waiting for server readiness");
    require(!prepared, t("Сначала примените или удалите готовое обновление."));
    require(!task.valid(), "Another transfer is in progress");
    job.staging.clear();
    job.cancel = false;
    job.bytes  = 0;
    job.total  = 0;
    status     = std::move(title);
    complete   = std::move(done);
    task       = std::async(std::launch::async, std::move(work));
}

void App::tick() {
    using namespace std::chrono_literals;
    auto now = SDL_GetTicks();
    if (now > nextTheme) {
        auto a    = appearance(window);
        nextTheme = now + 3000;
        if (a != system) {
            system = a;
            theme();
        }
    }
    if (!notice.empty() && now > noticeEnd) {
        notice.clear();
        dirty = true;
    }
    if (calibrator.poll() && page == 4) dirty = true;
    if (server.poll()) {
        if (pending && !server.active())
            rollback();
        else if (pending && server.sample.healthy) {
            const auto& sample = server.sample;
            bool router =
                server.network.contains("models-dir") || server.network.contains("models-preset");
            bool ready = router ? sample.healthy
                                : sample.running >= 0 && !sample.model.empty() &&
                                      (expectedModel.empty() || expectedModel == sample.model);
            if (ready && !sample.version.empty() &&
                version.find(" " + sample.version) != string::npos)
                accept();
        } else if (!server.active()) {
            toast(t("Сервер остановлен"));
            nav(4);
        }
        dirty = true;
    }
    if (pending && now >= deadline) {
        deadline = now + 60000;
        server.stop();
        rollback();
    }
    if (state.daily && now >= nextCheck) check();
    if (modelCheck.valid() && modelCheck.wait_for(0ms) == std::future_status::ready) {
        try {
            auto data = modelCheck.get();
            atomic_write(state.root / "catalog.txt", data[1].get<string>());
            catalog.setModels(std::move(data[0]));
            if (!baseModel.empty() &&
                std::none_of(catalog.models.begin(), catalog.models.end(),
                             [this](auto& model) { return model[0] == baseModel; }))
                nav(2);
            if (!state.digests.empty() &&
                std::any_of(catalog.models.begin(), catalog.models.end(),
                            [this](auto& row) { return row[1] == "model" && different(row); }))
                toast(t("Файл отличается от каталога"));
        } catch (const std::exception& e) {
            if (page == 2 || page == 3) toast(e.what());
        }
        dirty = true;
    }
    if (checking.valid() && checking.wait_for(0ms) == std::future_status::ready) {
        try {
            release  = checking.get();
            auto tag = release.value("tag_name", "");
            if (newerRelease(version, tag)) toast(t("Обновления") + " · " + tag);
        } catch (const std::exception& e) {
            if (page == 3) toast(e.what());
        }
        dirty = true;
    }
    if (task.valid()) {
        if (task.wait_for(0ms) == std::future_status::ready) {
            auto done    = std::move(complete);
            auto recover = std::exchange(interrupted, {});
            installing   = false;
            dirty        = true;
            status.clear();
            string error;
            try {
                result = task.get();
                if (!job.cancel) {
                    done();
                    recover = {};
                } else if (!job.staging.empty()) {
                    fs::remove_all(job.staging);
                }
            } catch (const std::exception& e) {
                if (!job.cancel) error = e.what();
            }
            if (recover) {
                try {
                    recover();
                } catch (const std::exception& e) {
                    if (!error.empty()) error += "\n";
                    error += e.what();
                }
            }
            if (!error.empty()) showError(error);
        } else if ((page == 2 || page == 3 || page == 8) && now >= nextProgress) {
            dirty        = true;
            nextProgress = now + 200;
        }
    }
}

void App::connect(const fs::path& dir) {
    require(!calibrator.active(), "GPU profiling in progress");
    require(!pending, "Waiting for server readiness");
    require(!prepared, t("Сначала примените или удалите готовое обновление."));
    require(!task.valid(), "Transfer in progress");
    auto next       = check_server(dir);
    auto restore    = server.launch;
    string original = server.name;
    bool running    = server.active();
    if (running && !confirm(t("Сменить папку сервера?"),
                            utf8(dir) + "\n" + next + "\n" + original + "\n" +
                                t("Активные запросы прервутся."),
                            t("Остановить, сменить папку и запустить")))
        return;
    auto originalDir = state.server;
    State changed    = state;
    changed.server   = dir;
    if (running) {
        expectedModel = server.sample.model;
        server.stop();
    }
    try {
        if (running) server.start(dir, catalog, restore, original);
        changed.save();
        state   = std::move(changed);
        version = next;
        if (running)
            monitor(std::make_shared<Replacement>(fs::path{}), originalDir, restore, original);
    } catch (...) {
        if (running) {
            server.stop();
            server.start(state.server, catalog, restore, original);
        }
        throw;
    }
}

void App::install(const fs::path& dir, bool moving) {
    require(dir.is_absolute() && dir != dir.root_path(), "Choose an absolute folder path");
    auto target = fs::weakly_canonical(dir);
    auto old    = state.server;
    bool update = !old.empty() && target == fs::weakly_canonical(old);
#if !(defined(_WIN64) || (defined(__linux__) && defined(__x86_64__)))
    require(moving, "Server packages are for Windows x64 and Linux x64");
#endif
    if (!moving)
        require(release.contains("tag_name") && release.at("tag_name").is_string(),
                "Check for a release first");
    if (moving) {
        require(!fs::is_symlink(old) && old.has_filename() && old != old.root_path(),
                "Choose a standalone package folder");
        auto src = fs::canonical(old);
        require(!update && (target.lexically_relative(src).generic_string().starts_with("../") ||
                            target.root_name() != src.root_name()),
                "Choose a separate folder");
    }
    require(update || !fs::exists(target) || (fs::is_directory(target) && fs::is_empty(target)),
            "Choose an empty folder");
    if (moving) {
        require(!prepared && !pending && !task.valid() && !calibrator.active(),
                "Update in progress");
        // The source is copied only after the user approves the move.
        auto stage = scratch(target.parent_path());
        prepareRuntime(stage / "server", target, true, version);
        return;
    }
    auto tag = release;
    run(
        t("Скачать сервер"),
        [this, target, tag] {
            auto stage  = scratch(target.parent_path());
            job.staging = stage;
            try {
                return fetch(tag, stage, job);
            } catch (...) {
                fs::remove_all(stage);
                throw;
            }
        },
        [this, target, tag] { prepareRuntime(result, target, false, tag.at("tag_name")); });
}

string App::interruption() const {
    string message = server.name + "   " + endpoint(server.network);
    if (!server.sample.model.empty()) message += "\n" + server.sample.model;
    if (server.sample.running >= 0 && server.sample.capacity > 0)
        message += "\n" + t("Занято мест") + "   " + number(server.sample.running) + " / " +
                   number(server.sample.capacity);
    return message + "\n" + t("Активные запросы прервутся.");
}

void App::checkInstance(uint64_t expected) {
    server.poll();
    require(expected == server.instance(), t("Состояние сервера изменилось. Повторите действие."));
}

void App::offer(PreparedUpdate update) {
    require(!prepared && !pending && !task.valid() && !calibrator.active(), "Update in progress");
    require(utf8(update.stage.filename()).starts_with(".ninfer-stage-") &&
                !fs::is_symlink(update.stage) && fs::is_directory(update.stage),
            "Invalid staging directory");
    prepared = std::move(update);
    applyPrepared();
}

void App::applyPrepared() {
    require(prepared && !pending && !task.valid() && !calibrator.active(), "Update in progress");
    auto apply = prepared->apply;
    dirty      = true;
    apply();
    if (prepared) nav(3);
}

void App::discardPrepared() {
    if (!prepared) return;
    fs::remove_all(prepared->stage);
    prepared.reset();
    dirty = true;
}

void App::prepareRuntime(const fs::path& archive, const fs::path& target, bool moving, string tag) {
    auto old   = state.server;
    auto title = t(moving        ? "Перенести сервер"
                   : old.empty() ? "Установить сервер"
                                 : "Обновить сервер");
    offer({archive.parent_path(), title, tag + "   " + utf8(target),
           [this, archive, target, moving, tag, old, title] {
               require(old == state.server, "Server folder changed");
               const auto instance = server.instance();
               string message      = version + " → " + tag + "\n" + utf8(target);
               if (moving) message = utf8(old) + "\n→ " + utf8(target) + "\n" + version;
               if (instance) message += "\n" + interruption();
               if ((instance || !old.empty()) &&
                   !confirm(title, message,
                            instance ? t(moving ? "Остановить, перенести и запустить"
                                                : "Остановить, обновить и запустить сервер")
                                     : title))
                   return;
               checkInstance(instance);
               const auto resume = server.launch;
               const auto name   = instance ? server.name : string{};
               const bool update = !old.empty() && fs::weakly_canonical(old) == target;
               auto stage        = archive.parent_path();
               Action restore;
               if (instance) {
                   expectedModel = server.sample.model;
                   restore       = [this, old, resume, name] {
                       if (!server.active()) server.start(old, catalog, resume, name);
                   };
                   server.stop();
               }
               prepared.reset();
               try {
                   run(
                       t(moving ? "Перенести сервер" : "Установка сервера"),
                       [this, old, archive, stage, moving, update] {
                           job.staging = stage;
                           try {
                               if (update || moving) verify_package(old);
                               if (job.cancel) throw std::runtime_error("Cancelled");
                               fs::path root;
                               if (moving) {
                                   root = archive;
                                   fs::copy(old, root, fs::copy_options::recursive);
                               } else {
                                   root = unpack(archive);
                               }
                               verify_package(root);
                               return root;
                           } catch (...) {
                               fs::remove_all(stage);
                               throw;
                           }
                       },
                       [this, target, old, moving, resume, name] {
                           require(!server.active() && old == state.server, "Server state changed");
                           activate(result, target, resume, name);
                           if (moving) {
                               moveSource = old;
                               if (name.empty()) finishMove();
                           }
                       });
                   installing  = true;
                   interrupted = std::move(restore);
               } catch (...) {
                   if (restore) restore();
                   throw;
               }
           }});
}

void App::monitor(std::shared_ptr<Replacement> files, fs::path old, Profile snapshot, string name) {
    deadline       = SDL_GetTicks() + 600000;
    pending        = std::move(files);
    previous       = std::move(old);
    restartProfile = std::move(snapshot);
    restartName    = std::move(name);
}

void App::finishMove() {
    if (moveSource.empty()) return;
    auto old = moveSource;
    moveSource.clear();
    auto dest = state.server;
    run(
        t("Перенести сервер"),
        [this, old, dest] {
            auto manifest = [](const fs::path& dir) {
                std::ifstream input(dir / "SHA256SUMS.txt");
                require(input.good(), "Missing package manifest");
                return string(std::istreambuf_iterator<char>(input), {});
            };
            // A changed package stays in place. Do not remove unrelated source files.
            require(!fs::is_symlink(old) && !fs::equivalent(old, dest) &&
                        manifest(old) == manifest(dest),
                    "Source changed. Kept original package.");
            verify_package(old);
            if (!job.cancel) {
                auto stage = scratch(old.parent_path());
                fs::rename(old, stage / "previous");
                fs::remove_all(stage);
            }
            return dest;
        },
        [this] { toast(t("Папка сервера") + " · " + utf8(state.server)); });
}

void App::accept() {
    auto files     = std::move(pending);
    restartProfile = {};
    if (files) files->finish();
    finishMove();
    if (afterReady) {
        auto action = std::move(afterReady);
        afterReady  = {};
        action();
    }
}

void App::rollback(bool restart) {
    afterReady = {};
    moveSource.clear();
    auto files = std::move(pending);
    files->undo();
    state.server = previous;
    state.save();
    version = check_server(previous);
    if (restart) server.start(previous, catalog, restartProfile, restartName);
    restartProfile = {};
    files->finish();
    toast(t("Восстановлена предыдущая версия"));
}

void App::activate(const fs::path& from, const fs::path& to, const Profile& resume,
                   const string& name) {
    auto original      = state.server;
    auto files         = std::make_shared<Replacement>(from.parent_path());
    const bool running = !name.empty();
    try {
        auto next = check_server(from);
        if (fs::exists(to) && !fs::is_empty(to))
            require(!original.empty() && fs::equivalent(original, to), "Destination changed");
        files->place(from, to);
        require(check_server(to) == next, "Server version changed");
        if (running) server.start(to, catalog, resume, name);
        State updated  = state;
        updated.server = to;
        updated.save();
        state   = std::move(updated);
        version = std::move(next);
    } catch (...) {
        if (running) server.stop();
        files->undo();
        files->finish();
        throw;
    }
    if (running)
        monitor(files, original, resume, name);
    else
        files->finish();
    toast(t("Папка сервера") + " · " + utf8(to));
}

void App::manage() {
    if (prepared) {
        heading("Готово к установке");
        line(
            prepared->title, prepared->detail, t("Применить обновление"),
            [this] { applyPrepared(); }, true);
        line(t("Обновление отложено"), t("При выходе подготовленные файлы будут удалены."),
             t("Отменить обновление"), [this] { discardPrepared(); });
    }
    if (prepared) return;
    heading("NInfer-all Runtime");
    if (task.valid())
        line(status,
             installing ? t("Проверка файлов") : amount(job.bytes) + " / " + amount(job.total),
             t(installing ? "Отмена" : "Отменить загрузку"), [this] { job.cancel = true; });
    if (task.valid()) return;
    const auto width  = right - left;
    const auto tag    = release.is_object() ? release.value("tag_name", "") : "";
    const auto label  = t(version.empty() ? "Установить сервер" : "Обновить сервер");
    const auto action = tag.empty() ? t("Проверить обновления") : label;
    if (visible(84)) {
        const auto bw = std::clamp(textWidth(action, 13, true) + 60, 184.f, width * .45f);
        scene.box(left, y, width, 84, p.panel, 9);
        scene.box(left + 18, y + 20, 44, 44, p.tint, 10);
        scene.icon(left + 29, y + 31, CUI_ICON_SERVER, p.link, 22);
        scene.text(left + 78, y + 19, width - bw - 116,
                   version.empty() ? t("Сервер не настроен") : version, p.text, 16, true);
        scene.text(left + 78, y + 47, width - bw - 116,
                   string(platform) + "   ·   CUDA 12.9 / 13.4" +
                       (tag.empty() ? "" : "   ·   " + tag),
                   p.muted, 13);
        if (checking.valid()) {
            scene.endText(right - bw - 18, right - 18, y + 33, t("Проверка версий") + "…", p.link);
        } else {
            glyphButton(
                right - bw - 18, y + 25, bw, tag.empty() ? CUI_ICON_REFRESH_CW : CUI_ICON_DOWNLOAD,
                action,
                [this, label, tag] {
                    if (tag.empty()) {
                        check();
                        return;
                    }
                    prompt(label, utf8(state.server.empty() ? state.root / "server" : state.server),
                           label, [this] { install(path(input), false); });
                },
                true);
        }
    }
    y += 96;
    auto location = [&](const char* glyph, string title, string detail, string action,
                        Action click) {
        if (visible(62)) {
            const bool over = hover(left, y, width, 62);
            scene.box(left, y, width, 61, over ? p.tint : p.panel, 6);
            scene.icon(left + 18, y + 22, glyph, p.link, 17);
            scene.text(left + 50, y + (detail.empty() ? 22 : 10), width - 312, title, p.text, 14,
                       true);
            scene.text(left + 50, y + 33, width - 312, detail, p.muted, 13);
            scene.endText(right - 248, right - 46, y + 22, action, p.link, 13, true);
            scene.icon(right - 32, y + 23, CUI_ICON_CHEVRON_RIGHT, p.link, 15);
            hit(left, y, width, 61, std::move(click));
        }
        y += 62;
    };
    location(CUI_ICON_FOLDER_OPEN, t("Папка сервера"), utf8(state.server),
             t("Подключить из папки…"), [this] { choose(1); });
    location(CUI_ICON_PACKAGE, t("Каталог моделей"), utf8(state.root / "models"),
             t("Открыть каталог"), [this] { nav(2); });
    location(CUI_ICON_CLOCK, t("Проверка версий"),
             t(state.daily ? "Раз в сутки" : "Только вручную"), t("Настройки"), [this] { nav(6); });
    if (!tag.empty() && visible(48))
        glyphButton(
            right - 228, y + 8, 228, CUI_ICON_REFRESH_CW, t("Проверить обновления"),
            [this] { check(); }, false, true);
    y += 48;
}

void App::acquire(const Json& item) {
    const auto folder = state.root / "models";
    auto bundle    = catalog.bundle(item, baseModel == item[0].get<string>() ? extras : Strings{});
    auto snapshot  = state.draft;
    auto profile   = state.active;
    auto selection = snapshot;
    selection.attach(catalog, bundle, folder);
    auto cleared = snapshot;
    cleared.replaceModel(selection.model);
    if (cleared.values != snapshot.values &&
        !confirm(t("Компоненты"), t("Сбросить компоненты модели?"), t("Выбрать модель")))
        return;
    Action apply = [this, snapshot, selection, profile, bundle] {
        for (auto& item : bundle) state.digests[item[4].get<string>()] = item[6];
        state.save();
        if (state.active != profile || state.draft != snapshot) {
            toast(t("Правки в профиле"));
            return;
        }
        state.draft = selection;
        nav(0);
    };
    auto needed = std::make_shared<Json>(Json::array());
    run(
        "SHA-256 · " + item[9].get<string>(),
        [this, bundle, folder, needed] {
            for (auto& entry : bundle) {
                auto dest = folder / path(entry[4]);
                if (job.cancel) break;
                if (fs::exists(dest) && fs::file_size(dest) == entry[5].get<uint64_t>()) {
                    try {
                        file_io(1, dest, entry[6]);
                        continue;
                    } catch (const std::exception& e) {
                        if (string(e.what()) != "SHA-256 mismatch") throw;
                    }
                }
                needed->push_back(entry);
            }
            return folder;
        },
        [this, apply, needed] {
            if (needed->empty()) {
                apply();
                return;
            }
            transfer(*needed, apply);
        });
}

void App::transfer(Json bundle, Action apply) {
    auto folder    = state.root / "models";
    uint64_t bytes = 0;
    string message;
    bool changed = false;
    for (auto& entry : bundle) {
        message += entry[4].get<string>() + "\n";
        bytes += entry[5].get<uint64_t>();
        changed |= fs::exists(folder / path(entry[4]));
    }
    auto title = t(changed ? "Обновить модель" : "Скачать модель");
    if (changed) message = t("Файл отличается от каталога") + "\n" + message;
    if (!confirm(title, message + amount(bytes) + "\n" + utf8(folder), title)) return;
    run(
        title,
        [this, folder, bundle, bytes] {
            auto stage  = scratch(folder);
            job.staging = stage;
            try {
                require(fs::space(folder).available >= bytes, "Insufficient disk space");
                job.total = bytes;
                for (auto& entry : bundle) {
                    if (job.cancel) throw std::runtime_error("Cancelled");
                    string file = entry[4];
                    auto url    = "https://huggingface.co/" + entry[2].get<string>() + "/resolve/" +
                                  entry[3].get<string>() + "/" + file;
                    download(url, stage / path(file), entry[6], entry[5].get<uint64_t>(), job);
                    require(fs::file_size(stage / path(file)) == entry[5].get<uint64_t>(),
                            "Wrong checkpoint size");
                }
                return stage;
            } catch (...) {
                fs::remove_all(stage);
                throw;
            }
        },
        [this, bundle, apply] { prepareModels(result, bundle, apply); });
}

void App::prepareModels(const fs::path& stage, const Json& bundle, Action apply) {
    auto folder = state.root / "models";
    offer(
        {stage, t("Обновить модель"), bundle.front()[4].get<string>(),
         [this, stage, folder, bundle, apply] {
             auto files          = std::make_shared<Replacement>(stage);
             const auto instance = server.instance();
             auto resume         = server.launch;
             auto name           = server.name;
             bool restart        = false;
             string changes;
             for (auto& entry : bundle) {
                 auto dest = folder / path(entry[4]);
                 if (!fs::exists(dest)) continue;
                 require(fs::is_regular_file(dest) && !fs::is_symlink(dest),
                         "Unexpected model path");
                 auto previous = get(state.digests, entry[4].get<string>());
                 changes += utf8(dest) + "\n" + (previous.empty() ? "?" : previous.substr(0, 12)) +
                            " → " + entry[6].get<string>().substr(0, 12) + "\n";
                 restart |= server.active() && in_use(resume, dest);
             }
             if (restart) changes += interruption();
             if (!changes.empty() && !confirm(t("Обновить модель"), changes,
                                              t(restart ? "Остановить, обновить и запустить сервер"
                                                        : "Обновить модель")))
                 return;
             checkInstance(instance);
             if (restart) {
                 expectedModel = server.sample.model;
                 server.stop();
             }
             prepared.reset();
             try {
                 for (auto& entry : bundle) {
                     auto file = path(entry[4]);
                     files->place(stage / file, folder / file);
                 }
                 if (restart) server.start(state.server, catalog, resume, name);
             } catch (...) {
                 files->undo();
                 if (restart) server.start(state.server, catalog, resume, name);
                 files->finish();
                 throw;
             }
             if (restart) {
                 monitor(files, state.server, resume, name);
                 afterReady = apply;
             } else {
                 files->finish();
                 apply();
             }
         }});
}

void App::changeModel(string model) {
    auto next = state.draft;
    next.replaceModel(model);
    if (next.values != state.draft.values &&
        !confirm(t("Компоненты"), t("Сбросить компоненты модели?"), t("Выбрать модель")))
        return;
    state.draft = std::move(next);
    baseModel.clear();
    extras.clear();
}

void App::configure(const Json& item) {
    nav(8);
    baseModel = item[0];
    auto dir  = state.root / "models";
    if (state.draft.model != utf8(dir / path(item[4]))) return;
    for (auto& part : catalog.related(item)) {
        auto file  = utf8(dir / path(part[4]));
        auto loras = split(get(state.draft.values, "lora"), '\n');
        if (file == get(state.draft.values, "draft-model") ||
            file == get(state.draft.values, "loop-adapter") ||
            std::find(loras.begin(), loras.end(), file) != loras.end())
            extras.push_back(part[0]);
    }
}

void App::components() {
    auto& pfile = state.draft;
    if (task.valid())
        line(status,
             installing ? t("Проверка файлов") : amount(job.bytes) + " / " + amount(job.total),
             t(installing ? "Отмена" : "Отменить загрузку"), [this] { job.cancel = true; });
    if (baseModel.empty() && !pfile.model.empty()) {
        for (auto& m : catalog.models)
            if (m[1] == "model" && utf8(state.root / "models" / path(m[4])) == pfile.model) {
                configure(m);
                break;
            }
    }
    if (!baseModel.empty()) {
        auto model     = catalog.item(baseModel);
        auto all       = catalog.bundle(model, extras);
        uint64_t bytes = 0;
        for (auto& file : all) bytes += file[5].get<uint64_t>();
        line(
            model[9], std::to_string(all.size()) + "   ·   " + amount(bytes), t("Выбрать комплект"),
            [this, model] { acquire(model); }, true);
        heading("Компоненты");
        for (auto& entry : all)
            if (entry[1] == "table")
                line(t("Таблица n-грамм") + "   ·   " + amount(entry[5]), entry[4],
                     t("По модели") + "   ·   --ngram-table", {});
        auto optional = catalog.related(model);
        for (auto& part : optional) {
            string key = part[0];
            bool on    = std::find(extras.begin(), extras.end(), key) != extras.end();
            auto flag  = part[1] == "adapter"   ? "--loop-adapter"
                         : part[1] == "drafter" ? "--draft-model"
                                                : "--lora";
            if (visible(72)) {
                scene.box(left, y, right - left, 71, on ? p.tint : p.panel, 6);
                scene.icon(left + 16, y + 25, CUI_ICON_PACKAGE, on ? p.link : p.muted, 21);
                scene.text(left + 53, y + 12, right - left - 158, part[9], p.text, 14, true);
                scene.text(left + 53, y + 37, right - left - 158,
                           string(flag) + "   ·   " + amount(part[5]) +
                               (key == "qwen4-35b-a3b-dmtp" ? "   ·   MTP" : ""),
                           p.muted, 13);
                auto change = [this, key, part, on] {
                    if (on)
                        std::erase(extras, key);
                    else {
                        if (part[1] != "lora")
                            std::erase_if(extras, [this, part](const auto& k) {
                                return catalog.item(k)[1] == part[1];
                            });
                        extras.push_back(key);
                    }
                };
                toggle(right - 70, y + 23, on, change);
                hit(left, y, right - left - 90, 71, change);
            }
            y += 73;
        }
        if (pfile.model != utf8(state.root / "models" / path(model[4]))) return;
    } else {
        line(pfile.model.empty() ? t("Файл модели") : utf8(path(pfile.model).filename()),
             pfile.model, t("Открыть каталог"), [this] { nav(2); });
    }
    heading("Локальные файлы");
    static const Strings types = {
        "loop-adapter",          "lora",        "lora-scaled", "control-vector",
        "control-vector-scaled", "draft-model", "ngram-table", "graft"};
    for (int i = 0; i < int(types.size()); i++) {
        auto key = types[i], v = get(pfile.values, key);
        line("--" + key, v.empty() ? catalog.options.at(key).kind : v, t("Выбрать файл"),
             [this, i] { choose(i + 10); });
        if (y - 65 < bottom && y > scene.top)
            hit(left, y - 65, right - left - 257, 63, [this, key] { editor(key); });
    }
    for (string key :
         {"control-vector-layer-range", "spec", "draft-tokens", "loop-passes", "default-graft"})
        line("--" + key, get(pfile.values, key, catalog.options.at(key).base), t("Своё значение…"),
             [this, key] { editor(key); });
}

bool App::different(const Json& item) const {
    auto changed = [&](const Json& row) {
        auto name = row[4].get<string>();
        return state.digests.contains(name) && state.digests.at(name) != row[6].get<string>() &&
               fs::is_regular_file(state.root / "models" / path(name));
    };
    if (changed(item)) return true;
    if (state.digests.empty() || !state.digests.contains(item[4].get<string>())) return false;
    for (auto& other : catalog.models)
        if (other[0] == item[7] && changed(other)) return true;
    for (auto& other : catalog.related(item))
        if (changed(other)) return true;
    return false;
}

void App::catalogView() {
    if (task.valid())
        line(status,
             installing ? t("Проверка файлов") : amount(job.bytes) + " / " + amount(job.total),
             t(installing ? "Отмена" : "Отменить загрузку"), [this] { job.cancel = true; });
    if (visible(39)) {
        scene.box(left, y, right - left - 212, 36, p.well, 7);
        scene.icon(left + 12, y + 9, CUI_ICON_SEARCH, p.muted, 16);
        scene.text(left + 37, y + 9, right - left - 260,
                   query.empty() ? t("Название, файл или репозиторий") : query, p.muted, 14);
        hit(left, y, right - left - 212, 36, [this] {
            prompt(t("Каталог моделей"), query, "OK", [this] {
                query  = input;
                scroll = destination = 0;
            });
        });
        glyphButton(right - 200, y, 200, CUI_ICON_ROTATE_CCW, t("Проверить обновления"),
                    [this] { check(); });
    }
    y += 54;
    std::vector<const Json*> rows;
    auto dir = state.root / "models";
    for (auto& item : catalog.models) {
        if (item[1] != "model") continue;
        if (!query.empty()) {
            string desc   = item[9].get<string>() + " " + item[2].get<string>() + " " +
                            item[4].get<string>(),
                   needle = query;
            for (auto* s : {&desc, &needle})
                for (auto& c : *s)
                    if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
            if (desc.find(needle) == string::npos) continue;
        }
        if (catalogTab == 1 && !fs::exists(dir / path(item[4]))) continue;
        if (catalogTab == 2 && catalog.related(item).empty()) continue;
        if (catalogTab == 3 && !different(item)) continue;
        rows.push_back(&item);
    }
    if (visible(40)) {
        scene.box(left, y, 606, 37, dark() ? 0x292f38 : 0xe1e7ee, 8);
        int i = 0;
        for (auto title : {"Модели", "На диске", "С адаптерами", "Обновления"}) {
            segment(
                left + 4 + i * 150, y + 4, 148, t(title),
                [this, i] {
                    catalogTab = i;
                    scroll = destination = 0;
                },
                catalogTab == i);
            ++i;
        }
        scene.text(right - 116, y + 10, 116, t("Найдено") + " · " + std::to_string(rows.size()),
                   p.muted, 13);
    }
    y += 54;
    for (auto* ptr : rows) {
        if (visible(80)) {
            const auto& item = *ptr;
            bool installed   = fs::exists(dir / path(item[4]));
            auto links       = catalog.related(item);
            scene.box(left, y, right - left, 79, p.panel, 2);
            scene.icon(left + 21, y + 30, CUI_ICON_PACKAGE, p.link, 20);
            scene.text(left + 61, y + 17, right - left - 390, item[9], p.text, 14, true);
            string label = item[2].get<string>();
            label = label.substr(0, label.find('/')) + "  ·  " + item[6].get<string>().substr(0, 8);
            if (!links.empty())
                label += "  ·  " + t("Компоненты") + " " + std::to_string(links.size());
            bool update = different(item);
            scene.text(left + 61, y + 42, right - left - 390,
                       update ? t("Обновления") + " · " + label : label,
                       update ? p.warning : p.muted, 13);
            scene.text(right - 292, y + 31, 95, amount(item[5]), p.text, 13, true);
            glyphButton(
                right - 185, y + 22, 167,
                installed       ? CUI_ICON_CHECK
                : links.empty() ? CUI_ICON_DOWNLOAD
                                : CUI_ICON_SLIDERS_HORIZONTAL,
                t(links.empty() ? (installed ? "Выбрать модель" : "Скачать модель") : "Компоненты"),
                [this, item, linked = !links.empty()] {
                    if (linked)
                        configure(item);
                    else
                        acquire(item);
                });
            hit(left, y, right - left - 199, 79, [this, item] { configure(item); });
        }
        y += 80;
    }
}
} // namespace desktop
