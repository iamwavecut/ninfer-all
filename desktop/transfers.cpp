#include "window.h"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <iomanip>
#include <regex>
#include <utility>
#include <thread>

namespace desktop {
namespace {
string platformName(const string& target) {
    if (target == "windows-x64") return "Windows x64";
    if (target == "linux-x64") return "Linux x64";
    return {};
}

fs::path scratch(const fs::path& dir) {
    fs::create_directories(dir);
    auto dest = dir / (".ninfer-stage-" + std::to_string(SDL_GetTicksNS()));
    if (!fs::create_directory(dest))
        throw TransferError(TransferError::Write, "Cannot create staging directory");
    return dest;
}

} // namespace

ServerPackage ServerPackage::select(const Json& release, const string& target) {
    if (platformName(target).empty())
        throw TransferError(TransferError::NoPackage, "Unsupported platform");
    const auto suffix = target == "windows-x64" ? ".7z" : ".tar.zst";
    // Desktop and the server publish independently. Read the minor versions from the offer.
    const auto prefix = "ninfer-" + target + "-cuda";
    static const std::regex dual(R"((12\.[0-9]+)-(13\.[0-9]+)-[a-f0-9]{12})");
    ServerPackage result;
    result.tag      = release.at("tag_name");
    result.platform = platformName(target);
    std::map<string, Part> assets;
    Args hashes;
    for (const auto& asset : release.at("assets")) {
        string name = asset.at("name");
        if (!name.starts_with(prefix)) continue;
        std::smatch match;
        if (!std::regex_search(name.cbegin() + prefix.size(), name.cend(), match, dual,
                               std::regex_constants::match_continuous))
            continue;
        const auto filename = prefix + match.str() + suffix;
        if (!result.filename.empty() && result.filename != filename)
            throw TransferError(TransferError::Metadata, "Invalid release name");
        result.filename = filename;
        result.cuda     = "CUDA " + match.str(1) + " / " + match.str(2);
        auto digest     = asset.at("digest").get<string>().substr(7);
        auto size       = asset.at("size").get<uint64_t>();
        if (size > UINT64_MAX - result.bytes)
            throw TransferError(TransferError::Space, "Archive too large");
        result.bytes += size;
        hashes[name] = digest;
        assets[name] = {asset.at("browser_download_url"), digest, size};
    }
    if (result.filename.empty())
        throw TransferError(TransferError::NoPackage, "No compatible server package");
    for (auto& [name, digest] : archiveParts(result.filename, hashes))
        result.parts.push_back(std::move(assets.at(name)));
    return result;
}

static uint64_t availableSpace(const fs::path& folder) {
    // Staging is a sibling of the server folder. The user can type a path
    // whose parents do not yet exist. Inspect its disk without creating it.
    auto parent = folder;
    while (!fs::exists(parent)) {
        auto up = parent.parent_path();
        if (up == parent) throw TransferError(TransferError::LocalFile, "No parent directory");
        parent = up;
    }
    if (!fs::is_directory(parent))
        throw TransferError(TransferError::LocalFile, "Invalid directory");
    return fs::space(parent).available;
}

ServerPackage::Space ServerPackage::space(const fs::path& folder) const {
    Space result;
    result.available = availableSpace(folder);
    uint64_t budget  = UINT64_MAX;
    for (const auto& part : parts)
        result.download += reserveArchive(budget, folder, part.digest, part.bytes);
    result.required = UINT64_MAX - budget;
    return result;
}

fs::path ServerPackage::fetch(const fs::path& stage, Job& job) const {
    const auto folder = stage.parent_path();
    const auto disk   = space(folder);
    if (disk.required > disk.available)
        throw TransferError(TransferError::Space, "Insufficient disk space");
    job.total    = bytes;
    auto archive = stage / filename;
    if (parts.size() == 1) {
        const auto& part = parts.front();
        download(part.url, archive, part.digest, part.bytes, job);
        if (fs::file_size(archive) != part.bytes)
            throw TransferError(TransferError::Size, "Wrong archive size");
        return archive;
    }
    // A failed later volume must not invalidate an earlier one. Keep the
    // individual files until the assembled archive has closed successfully.
    std::vector<Job::Part> inputs;
    for (const auto& part : parts)
        inputs.emplace_back(downloadCached(part.url, folder, part.digest, part.bytes, job),
                            part.bytes);
    if (fs::exists(fs::symlink_status(archive))) throw UpdateError(UpdateError::Extra, archive);
    job.assemble(inputs, archive);
    for (auto& part : inputs) job.archives.push_back(std::move(part.first));
    return archive;
}

namespace {
fs::path unpack(const fs::path& archive, StagedFiles& files, Job& job) {
    auto stage = archive.parent_path();
    auto name  = utf8(archive.filename());
    const string suffix = name.ends_with(".7z") ? ".7z" : ".tar.zst";
    if (!name.ends_with(suffix))
        throw TransferError(TransferError::Archive, "Unexpected archive type");
    // A streaming tar archive has no total uncompressed size in its header.
    Job::Step step(job, Job::Progress::Extract, 0);
    files.extractPackage(archive, [&](size_t count) { return step.advance(count); });
    auto root = stage / path(name.substr(0, name.size() - string(suffix).size()));
    if (!fs::is_regular_file(executable(root)) || !fs::is_directory(root / "help") ||
        !fs::is_directory(root / "backends"))
        throw TransferError(TransferError::PackageContents, "Incomplete runtime");
    return root;
}
} // namespace

string App::amount(uint64_t bytes) const {
    if (bytes < 1024) return number(bytes) + " " + t("Б");
    const auto scale = bytes >= 1073741824 ? 1073741824 : bytes >= 1048576 ? 1048576 : 1024;
    auto tenths      = uint64_t(std::round(bytes * 10. / scale));
    return number(tenths / 10) + formats.decimal + std::to_string(tenths % 10) + " " +
           t(scale == 1024      ? "КиБ"
             : scale == 1048576 ? "МиБ"
                                : "ГиБ");
}

string App::listenMessage(ListenError::Code code) const {
    switch (code) {
    case ListenError::Busy:
        return t("Порт уже занят. Выберите другой номер или освободите порт и повторите запуск.");
    case ListenError::Denied:
        return t("Система запретила использовать этот порт. Выберите другой номер.");
    case ListenError::Unavailable:
        return t("Адрес недоступен на этом компьютере. Для локального запуска укажите 127.0.0.1.");
    case ListenError::InvalidHost:
        return t("Укажите IP-адрес или имя компьютера без протокола и порта.");
    case ListenError::SamePort:
        return t("Для API и метрик нужны разные порты. Укажите 0 в поле порта метрик, чтобы "
                 "отключить отдельный порт.");
    case ListenError::Bind:
        return t("Не удалось открыть порт. Проверьте адрес сервера и номер порта.");
    }
    return {};
}

void App::checkRecovery() const {
    require(!verifying, t("Проверка версии сервера…"));
    // The memory plan holds the same runtime, model files and GPU as a server.
    require(!planner.active(), t("Идёт расчёт памяти"));
    // A failed rollback leaves the journal for the next launch. Keep profile
    // editing available, but never start a process from an unverified set.
    if (!pending && Replacement::unfinished(state)) throw UpdateError(UpdateError::Pending, {});
}

string App::failureText(const std::exception& error) const {
    auto input = [&](const auto& issue) {
        return t(issue.label) + (issue.subject.empty() ? "" : "   " + issue.subject);
    };
    if (auto* issue = dynamic_cast<const OptionError*>(&error)) {
        const auto& option = catalog.options.at(issue->key);
        const bool numeric = option.numeric() != Option::Numeric::Text;
        auto message =
            t(numeric ? "Проверьте число и допустимые пределы." : "Проверьте значение параметра.");
        const auto hint = issue->reason ? t(issue->reason) : optionHint(option);
        message += "\n" + option.titles.at(language) + "\n" + hint + "\n\n--" + option.name;
        if (numeric) {
            // List the modes separately so they do not get split from their file syntax.
            auto limits = option.numericLimits(
                issue->bounds, nullptr, [&](uint64_t n) { return number(n); },
                [](const string&) { return string{}; });
            if (!limits.empty()) message += " " + limits;
        }
        if (numeric || option.fixedChoices()) {
            string choices;
            for (const auto& value : option.modes()) {
                if (!serverHelp.listed(option.name, value)) continue;
                if (!choices.empty()) choices += " / ";
                choices += optionMode(option, value);
            }
            if (!choices.empty()) message += "\n" + choices;
        }
        return message;
    }
    if (auto* issue = dynamic_cast<const InputError*>(&error)) return input(*issue);
    if (auto* issue = dynamic_cast<const ParserError*>(&error)) return input(*issue);
    if (auto* issue = dynamic_cast<const ListenError*>(&error))
        return "--" + issue->key + (issue->port.empty() ? "" : " " + issue->port) + "\n" +
               listenMessage(issue->code);
    if (auto* conflict = dynamic_cast<const ModelConflict*>(&error))
        return "--" + conflict->issue.key + "\n" + issueText(conflict->issue);
    auto describe = [&](string message, const fs::path& file) {
        if (!pending && Replacement::unfinished(state))
            message += "\n" + t("Не удаляйте папку обновления и settings.json.");
        if (!file.empty()) message += "\n\n" + utf8(file);
        return message;
    };
    if (auto* issue = dynamic_cast<const UpdateError*>(&error)) {
        switch (issue->code) {
        case UpdateError::Changed:
            return describe(t("Файл изменился или перемещён. Верните исходный файл на место."),
                            issue->file);
        case UpdateError::Extra:
            return describe(t("Найден посторонний файл. Перенесите его в другую папку."),
                            issue->file);
        case UpdateError::Record:
            return t("Запись об обновлении повреждена. Сохраните резервные файлы и проверьте "
                     "раздел replacement.") +
                   "\n\n" + utf8(state.root / "settings.json");
        case UpdateError::Prepare:
            return describe(
                t("Не удалось подготовить файлы обновления. Проверьте папку и повторите загрузку."),
                issue->file);
        case UpdateError::Path:
            return describe(t("Используйте обычный файл и папку без символических ссылок."),
                            issue->file);
        case UpdateError::Pending:
            return describe(t("Обновление прервано"), {});
        }
    }
    if (auto* problem = dynamic_cast<const fs::filesystem_error*>(&error))
        return describe(problem->code() == std::errc::no_space_on_device
                            ? t("Недостаточно места на диске")
                            : t("Проверьте доступ к файлу и папке"),
                        problem->path1());
    const auto* cause = dynamic_cast<const TransferError*>(&error);
    if (!cause) return error.what();
    const auto code = cause->code;
    if (code >= 400 && code <= 599) {
        const auto reason = code == 401                  ? "Требуется авторизация"
                            : code == 403                ? "Доступ запрещён"
                            : code == 404 || code == 410 ? "Ресурс не найден"
                            : code == 429 ? "Слишком много запросов. Повторите позже."
                            : code >= 500 ? "Сервис недоступен. Повторите позже."
                                          : "Ошибка запроса";
        return "HTTP " + std::to_string(code) + " · " + t(reason);
    }
    switch (code) {
    case TransferError::Signature:
        return t("Подпись обновления недействительна. Файл отклонён.");
    case TransferError::Launcher:
        return t("Не удалось подготовить обновление лаунчера. Проверьте папку и место на диске.");
    case TransferError::Archive:
        return t(
            "Не удалось распаковать сервер. Проверьте архив, место на диске и права на запись.");
    case TransferError::PackageContents:
        return t("В загруженном пакете сервера отсутствуют или не совпадают файлы. Проверьте "
                 "обновления и скачайте пакет заново.");
    case TransferError::ServerFiles:
        return t("Файлы сервера не совпадают со списком в SHA256SUMS.txt. Установите сервер в "
                 "отдельную пустую папку.");
    case TransferError::StartServer:
        return t("Не удалось запустить ninfer-serve. Проверьте рабочую папку и права на запуск.");
    case TransferError::StartCalibrator:
        return t(
            "Не удалось запустить ninfer-calibrate. Проверьте наличие файла и права на запуск.");
    case TransferError::Stopping:
        return t("Процесс ещё завершается. Дождитесь остановки и повторите действие.");
    case TransferError::NoPackage:
        return t("В этом выпуске нет пакета сервера для вашей системы.");
    case TransferError::SourceChanged:
        return t("Исходная папка изменилась во время переноса. Лаунчер её не удалял.");
    case TransferError::MissingServer:
        return t("Выберите папку с файлом ninfer-serve.");
    case TransferError::ServerVersion:
        return t("Не удалось проверить версию сервера. Проверьте права на запуск ninfer-serve.");
    case TransferError::Listener:
        return t("Не удалось подтвердить, что сервер слушает выбранные порты. Проверьте журнал.");
    case TransferError::Dns:
        return t("Не удалось найти адрес через DNS. Проверьте сеть.");
    case TransferError::Timeout:
        return t("Время ожидания ответа истекло");
    case TransferError::Connection:
        return t("Нет соединения с сервером");
    case TransferError::Tls:
        return t("Не удалось установить защищённое соединение (TLS)");
    case TransferError::Redirect:
        return t("Ошибка перенаправления");
    case TransferError::Write:
        return t("Не удалось записать файл. Проверьте папку и место на диске.");
    case TransferError::Checksum:
        return t("Контрольная сумма SHA-256 не совпадает");
    case TransferError::Size:
        return t("Размер файла не совпадает");
    case TransferError::Space:
        return t("Недостаточно места на диске");
    case TransferError::LocalFile:
        return t("Проверьте доступ к файлу и папке");
    case TransferError::Metadata:
        return t("Не удалось проверить данные обновления");
    case TransferError::Cache:
        return t("Не удалось сохранить данные обновления на диске");
    case TransferError::Response:
        return t("Сервер вернул некорректный ответ");
    default:
        return t("Ошибка запроса");
    }
}

string App::checkDetails() const {
    string report;
    for (auto& issue : metadataIssues) {
        if (!report.empty()) report += "\n";
        if (!issue.channel.empty()) {
            report += t(issue.channel == "catalog"  ? "Каталог моделей"
                        : issue.channel == "server" ? "Сервер"
                                                    : "Лаунчер") +
                      " · ";
        }
        report += failureText(issue.error);
    }
    return report;
}

void App::transferNotice(string title, string detail, string action, Action click, bool primary) {
    const auto width   = right - left;
    const auto bw      = textWidth(action, 13, true) + 36;
    const auto room    = width - bw - 85;
    auto lines         = wrapText(detail, room, 13, false);
    const float height = 50 + 20 * lines.size();
    if (visible(height)) {
        scene.box(left, y, width, height, p.panel, 8);
        scene.icon(left + 17, y + 15, CUI_ICON_CIRCLE_ALERT, p.warning, 18);
        scene.text(left + 49, y + 15, room, fit(title, room, 14, true), p.text, 14, true);
        for (size_t i = 0; i < lines.size(); ++i)
            scene.text(left + 49, y + 38 + 20 * i, room, std::move(lines[i]), p.muted, 13);
        button(right - bw - 16, y + (height - 34) / 2, bw, action, std::move(click), primary);
    }
    y += height + 12;
}

void App::check(bool force) {
    if (checking.valid()) return;
    nextCheck   = SDL_GetTicks() + 86400000;
    manualCheck = force;
    checking =
        std::async(std::launch::async, [root = state.root, force, versions = force || state.daily] {
            return readMetadata(root, metadataRequest, force, versions);
        });
    dirty = true;
}

string App::checkLabel(const LastCheck& last, bool builtIn) const {
    if (last.source == LastCheck::Missing)
        return t(builtIn ? "Встроенный каталог" : "Ещё не проверяли");
    auto label = t(last.source == LastCheck::Online ? "Проверено" : "Из кэша");
    return last.date.empty() ? label : label + " · " + last.date;
}

void App::useMetadata(Metadata data, bool startup) {
    // A catalog-only check leaves the release history alone. A failed channel
    // keeps its previous result but no longer vouches for the current version.
    auto update = [&](LastCheck& last, const char* channel, bool received, std::time_t when) {
        if (received)
            last = {startup ? LastCheck::Cached : LastCheck::Online, when, regionalTimestamp(when)};
        else if (last.source == LastCheck::Online &&
                 std::any_of(data.errors.begin(), data.errors.end(), [&](const auto& issue) {
                     return issue.channel.empty() || issue.channel == channel;
                 }))
            last.source = LastCheck::Cached;
    };
    update(catalogCheck, "catalog", data.catalog.has_value(), data.catalogChecked);
    update(serverCheck, "server", data.server.has_value(), data.serverChecked);
    update(desktopCheck, "desktop", data.desktop.has_value(), data.desktopChecked);
    if (data.server && !platformName(launcher.build.target).empty()) {
        try {
            release = std::make_shared<ServerPackage>(
                ServerPackage::select(*data.server, launcher.build.target));
        } catch (const std::exception& e) {
            // The server manifest did arrive, but no asset is usable. A network
            // failure without a new manifest keeps the previous verified offer.
            release.reset();
            data.errors.push_back({"server", TransferError::capture(e, TransferError::Metadata)});
            data.server.reset();
        }
    }
    if (data.desktop) desktopRelease = std::move(*data.desktop);
    if (data.catalog) {
        catalog = std::move(*data.catalog);
        serverHelp.apply(catalog);
        displayDates.clear();
        searchTitles.clear();
        if (!baseModel.empty()) {
            if (!catalog.graph.contains(baseModel) || catalog.item(baseModel)[1] != "model")
                nav(2);
            else {
                auto& options = catalog.graph.at(baseModel).optional;
                std::erase_if(extras, [&](auto& k) {
                    return std::find(options.begin(), options.end(), k) == options.end();
                });
            }
        }
    }
    metadataIssues = std::move(data.errors);
    if (startup) return;
    if (!metadataIssues.empty() && manualCheck && page != 3)
        showError(t("Ошибка проверки") + "\n" + checkDetails());
    if (manualCheck && data.catalog && metadataIssues.empty())
        toast(t("Каталог проверен") + " · " + catalog.catalogDigest.substr(0, 12));
    auto tag = release ? release->tag : "";
    if (data.server && newerRelease(version, tag)) toast(t("Обновления") + " · " + tag);
    if (data.desktop && desktopRelease.is_object()) {
        auto next = launcher.offer(desktopRelease);
        if (state.autoLauncher && launcher.automatic(desktopRelease))
            launcher.start(desktopRelease);
        else if (!next.empty() && launcher.queued().empty() && !launcher.busy())
            toast(t("Лаунчер") + " · " + next);
    }
    if (data.catalog && !state.digests.empty() &&
        std::any_of(catalog.models.begin(), catalog.models.end(),
                    [this](auto& row) { return row[1] == "model" && different(row); }))
        toast(t("Файл отличается от каталога"));
}

void App::run(TaskTitle title, std::function<fs::path()> work, Action done) {
    checkRecovery();
    require(!afterStop, t("Дождитесь готовности сервера."));
    require(!calibrator.active(), t("Идёт калибровка GPU"));
    require(!pending, t("Дождитесь готовности сервера."));
    require(!prepared, t("Сначала примените или удалите готовое обновление."));
    require(!retry, t("Выберите источник в разделе «Обновления»"));
    require(!task.valid(), t("Дождитесь завершения передачи файлов."));
    workFiles = {};
    job.staging.clear();
    job.archives.clear();
    job.cancel = false;
    job.bytes  = 0;
    job.total  = 0;
    status     = std::move(title);
    complete   = std::move(done);
    task       = std::async(std::launch::async, std::move(work));
}

void App::pollPlan() {
    if (planner.poll()) {
        if (!planner.active()) {
            if (planner.exitStatus == 0) planSummary = MemoryPlanSummary::read(planner.log);
            if ((page != 4 || tab != Tab::Log) && !(estimate && page == 0)) toast(planStatus());
        }
        dirty = true;
    }
}

void App::pollServer(uint64_t now) {
    const bool starting  = server.launching();
    const bool cancelled = server.cancelling();
    bool changed;
    try {
        changed = server.poll();
    } catch (const TransferError& error) {
        dirty     = true;
        afterStop = {};
        if (error.code == TransferError::StartServer) {
            if (pending)
                rollback();
            else if (auto restore = std::exchange(restoreOnLaunchError, {}))
                restore();
        }
        throw;
    }
    if (changed) {
        dirty = true;
        // A manual restart can restore the old launch only until the OS
        // accepts the new one. An update waits for the matching health response.
        if (starting) {
            restoreOnLaunchError = {};
            if (pending) deadline = now + 600000;
        }
        if (afterStop && !server.active())
            std::exchange(afterStop, {})();
        else if (pending && !server.active())
            rollback(!cancelled);
        else if (pending) {
            if (server.sample.confirms(version, expectedModel, routerMode(server.network)))
                accept();
        } else if (!server.active() && !cancelled) {
            toast(t(server.status()));
            diagnosticsTab(Tab::Log);
        }
    }
    if (pending && !server.launching() && !server.cancelling() && now >= deadline) {
        deadline = now + 60000;
        server.stop();
        rollback();
    }
}

void App::tick() {
    using namespace std::chrono_literals;
    if (closingProcess) {
        try {
            pollVersion();
            server.poll();
            planner.poll();
            calibrator.poll();
            if (verifying || server.active() || planner.active() || calibrator.active()) return;
            if (pending) rollback(false);
            quit = true;
        } catch (...) {
            closingProcess = false;
            dirty          = true;
            throw;
        }
        return;
    }
    auto now = SDL_GetTicks();
    if (installPrompt || movePrompt() || !inspecting.empty()) inspectDestination();
    refreshAppearance(now > nextTheme);
    if (now > nextTheme) {
        nextTheme = now + 3000;
        refreshTray();
#ifdef _WIN32
        // SDL does not forward the Windows regional settings notification.
        refreshLocale();
#else
        if (page == 3 || (page == 2 && catalogTab == 3)) refreshCheckTimes();
#endif
    }
    if (!notice.empty() && now > noticeEnd) {
        notice.clear();
        dirty = true;
    }
    refreshDevices();
    refreshViews(now);
    pollPlan();
    if (calibrator.poll()) {
        if (page == 4) dirty = true;
        if (!calibrator.active() && calibrator.report.available()) {
            if (page == 4 && tab == Tab::GPU)
                scroll = destination = 0;
            else
                toast(t("Профилирование GPU") + "   ·   " + t("Отчёт готов к просмотру"));
        }
    }
    if (calibrator.report.poll()) {
        if (calibrator.report.accepted) reportLines.clear();
        if (page == 4 && tab == Tab::GPU) scroll = destination = 0;
        toast(t(calibrator.report.accepted ? "Отчёт принят" : "Получение отчёта не подтверждено"));
    }
    pollServer(now);
    pollVersion();
    if (launcher.poll()) {
        if (launcher.failure)
            toast(t("Лаунчер") + " · " + failureText(*launcher.failure));
        else if (!launcher.queued().empty())
            toast(t("Проверена подпись издателя") + " · " + launcher.queued());
        dirty = true;
    } else if (launcher.busy() && page == 3 && now >= nextProgress) {
        dirty        = true;
        nextProgress = now + 200;
    }
    if (state.daily && now >= nextCheck) check(false);
    if (!verifying && !task.valid() && !prepared && !pending && !retry && menuItems.empty() &&
        modal.empty() && checking.valid() && checking.wait_for(0ms) == std::future_status::ready) {
        try {
            useMetadata(checking.get());
        } catch (const std::exception& e) {
            Metadata failed;
            failed.errors = {{"", TransferError::capture(e, TransferError::Metadata)}};
            useMetadata(std::move(failed));
        }
        dirty = true;
    }
    if (task.valid()) {
        if (task.wait_for(0ms) == std::future_status::ready) {
            auto done    = std::move(complete);
            auto recover = std::exchange(interrupted, {});
            const bool changingServer = std::exchange(installing, false);
            dirty        = true;
            status                    = {};
            string error;
            try {
                result = task.get();
                if (!job.cancel) {
                    done();
                    recover = {};
                } else if (!job.staging.empty()) {
                    workFiles.discard(job.staging);
                }
            } catch (const std::exception& e) {
                if (!job.cancel) error = failureText(e);
            }
            if (recover) {
                try {
                    recover();
                } catch (const std::exception& e) {
                    if (!error.empty()) error += "\n";
                    error += failureText(e);
                }
            }
            if (!error.empty()) {
                if (changingServer)
                    prompt("NInfer-all · " + t("Сервер"), error, {t("Закрыть")});
                else
                    showError(error);
            }
        } else if ((page == 0 || page == 2 || page == 3 || page == 8) && now >= nextProgress) {
            dirty        = true;
            nextProgress = now + 200;
        }
    }
}

void App::connect(const fs::path& dir, VersionSource source) {
    checkRecovery();
    require(!server.launching() && !server.cancelling(), t("Дождитесь готовности сервера."));
    require(!calibrator.active(), t("Идёт калибровка GPU"));
    require(!pending, t("Дождитесь готовности сервера."));
    require(!prepared, t("Сначала примените или удалите готовое обновление."));
    require(!task.valid(), t("Дождитесь завершения передачи файлов."));
    VersionQuery query{dir, source, server.instance(), {}, {}};
    query.result = std::async(std::launch::async, [dir, cancel = query.cancel.get_token()] {
        return check_server(dir, cancel);
    });
    verifying    = std::move(query);
    dirty        = true;
}

void App::pollVersion() {
    if (!verifying) return;
    const bool manual = verifying->source == VersionSource::Manual;
    if (manual && (manualPath != 1 || field.text() != utf8(verifying->folder)))
        verifying->cancel.request_stop();
    // Applying a package can remove the option under edit or change its
    // available modes. Let the user finish with the current catalog first.
    if (!manual && !verifying->cancel.stop_requested() && (!modal.empty() || !menuItems.empty()))
        return;
    if (verifying->result.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
    // Release the guard before applying the selection. A cancelled check must
    // never replace a package, including when its reply is already in the queue.
    auto query = std::move(*verifying);
    verifying.reset();
    dirty = true;
    if (query.cancel.stop_requested()) return;
    if (query.source == VersionSource::Startup) {
        try {
            useVersion(query.result.get());
        } catch (const std::exception& e) { toast(failureText(e)); }
        return;
    }
    auto next = query.result.get();
    checkInstance(query.instance);
    adoptServer(query.folder, next);
    if (manual) dismissEntry();
}

void App::adoptServer(const fs::path& dir, const string& next) {
    auto restore    = server.launch;
    string original = server.name;
    bool running    = server.active();
    auto originalDir = state.server;
    auto files       = std::make_shared<Replacement>(state);
    if (!running) {
        State changed  = state;
        changed.server = dir;
        changed.save();
        state   = std::move(changed);
        useVersion(next);
        return;
    }
    // Resolve against the incoming package before interrupting a working
    // server. Keep the active catalog intact for cancellation and rollback.
    auto help      = ServerHelp::read(dir, catalog);
    auto candidate = catalog;
    help.apply(candidate);
    restore.resolve(candidate);
    if (!confirm(t("Сменить папку сервера?"),
                 utf8(dir) + "\n" + next + "\n" + original +
                     helpNote(help, server.effective.values),
                 t("Остановить, сменить папку и запустить"), true))
        return;
    checkRestart();
    expectedModel = server.sample.model;
    server.stop();
    bool planned = false;
    try {
        files->prepare({}, {});
        planned = true;
        server.start(dir, candidate, restore, original);
        state.server = dir;
        monitor(files, restore, original);
        useVersion(next);
    } catch (...) {
        server.stop();
        if (planned) {
            files->undo();
            retire();
        }
        server.start(originalDir, catalog, restore, original);
        throw;
    }
}

namespace {
fs::path installTarget(const fs::path& dir) {
    if (!dir.is_absolute() || utf8(dir).find_first_of("\r\n") != string::npos) return {};
    auto target = fs::weakly_canonical(dir);
    // A trailing separator must not move staging inside the installation.
    if (!target.has_filename()) target = target.parent_path();
    if (target == target.root_path()) return {};
    return target;
}

bool vacant(const fs::path& folder) {
    return !fs::exists(folder) || (fs::is_directory(folder) && fs::is_empty(folder));
}

string destinationIssue(const fs::path& installed, const fs::path& target, bool moving) {
    if (target.empty()) return "Укажите полный путь к папке. Корень диска использовать нельзя.";
    if (moving) {
        if (installed.empty() || fs::is_symlink(installed) || !installed.has_filename() ||
            installed == installed.root_path())
            return "Для переноса нужна отдельная папка сервера без символических ссылок.";
        // Compare existing ancestors by identity too. Case and drive aliases
        // can hide a target inside the source on Windows.
        for (auto p = target;; p = p.parent_path()) {
            if (fs::exists(p) && fs::equivalent(installed, p))
                return "Выберите отдельную папку вне папки сервера.";
            if (p == p.root_path()) break;
        }
    } else if (!installed.empty() && target == fs::weakly_canonical(installed)) {
        return {};
    }
    return vacant(target) ? "" : "Выберите пустую папку.";
}
} // namespace

void App::Destination::inspect() {
    try {
        auto target = installTarget(path(input));
        issue       = destinationIssue(installed, target, !package);
        if (!issue.empty()) return;
        if (package)
            disk = package->space(target.parent_path());
        else
            disk = ServerPackage::Space{0, packageBytes(installed),
                                        availableSpace(target.parent_path())};
        if (disk->required > disk->available) issue = "Недостаточно места на диске";
    } catch (const TransferError& e) {
        issue = e.code == TransferError::Space ? "Недостаточно места на диске"
                : e.code == TransferError::ServerFiles
                    ? "Файлы сервера не совпадают со списком в SHA256SUMS.txt. Установите сервер в "
                      "отдельную пустую папку."
                    : "Проверьте доступ к файлу и папке";
    } catch (const std::exception&) { issue = "Проверьте доступ к файлу и папке"; }
}

void App::reviewDestination(bool moving) {
    require(!verifying, t("Проверка версии сервера…"));
    auto title = moving            ? "Перенести сервер"
                 : version.empty() ? "Установить сервер"
                                   : "Обновить сервер";
    prompt(title, moving ? "" : utf8(state.server.empty() ? state.root / "server" : state.server),
           moving ? "Подготовить перенос" : title,
           [this, moving] { install(path(field.text()), moving); });
    if (!moving) installPrompt = release;
    destinationInfo = {};
    lastDestination = field.text();
    inputChanged    = 0;
    inspectDestination();
}

bool App::matchesDestination(const Destination& check) const {
    return (movePrompt() || (installPrompt && release == installPrompt)) &&
           check.package == installPrompt && check.input == field.text() &&
           check.installed == state.server;
}

bool App::destinationReady() const { return matchesDestination(destinationInfo); }

void App::inspectDestination() {
    using namespace std::chrono_literals;
    const auto now = SDL_GetTicks();
    bool pending   = false;
    for (auto it = inspecting.begin(); it != inspecting.end();) {
        const bool current = matchesDestination(it->request);
        if (it->result.wait_for(0ms) != std::future_status::ready) {
            pending |= current;
            ++it;
            continue;
        }
        if (current) {
            destinationInfo = it->result.get();
            refreshSpace    = now + 5000;
            dirty           = true;
        }
        it = inspecting.erase(it);
    }
    if (!movePrompt() && (!installPrompt || release != installPrompt)) return;
    if (lastDestination != field.text()) {
        lastDestination = field.text();
        inputChanged    = now;
    }
    if (pending || inspecting.size() >= 2 || (inputChanged && now < inputChanged + 150) ||
        (destinationReady() && now < refreshSpace))
        return;

    // Filesystem queries can block on a disconnected share. Leave room for
    // a corrected path. Each read-only worker owns its input, never the UI.
    Destination request{installPrompt, state.server, field.text()};
    std::packaged_task<Destination()> task([check = request]() mutable {
        check.inspect();
        return std::move(check);
    });
    auto result = task.get_future();
    std::thread(std::move(task)).detach();
    inspecting.push_back({std::move(request), std::move(result)});
}

void App::showDestination(float x, float top, float width) {
    const bool ready  = destinationReady();
    const auto* disk  = ready && destinationInfo.disk ? &*destinationInfo.disk : nullptr;
    const auto column = std::floor(width / (movePrompt() ? 2 : 3));
    auto value        = [&](int index, const char* name, uint64_t bytes, bool warning = false) {
        auto left = x + index * column;
        scene.text(left, top, column - 8, t(name), p.muted, 12);
        scene.text(left, top + 20, column - 8, disk ? amount(bytes) : "—",
                   warning ? p.warning : p.text, 16, true);
    };
    int first = movePrompt() ? 0 : 1;
    if (first) value(0, "К загрузке", disk ? disk->download : 0);
    value(first, "Нужно на диске", disk ? disk->required : 0);
    value(first + 1, "Свободно", disk ? disk->available : 0,
          disk && disk->required > disk->available);
    bool stale = installPrompt && installPrompt != release;
    auto message =
        stale                            ? t("Версия изменилась. Откройте установку ещё раз.")
        : !ready                         ? t("Проверка папки…")
        : !destinationInfo.issue.empty() ? t(destinationInfo.issue)
        : movePrompt() ? t("После проверки копии лаунчер запросит подтверждение переноса.")
        : disk && disk->download == 0 ? t("Архив уже скачан. Перед установкой проверим SHA-256.")
                                      : t("Расчёт учитывает скачанные части и временные файлы.");
    auto lines   = wrapText(message, width, 13, false, 2);
    for (size_t i = 0; i < lines.size(); ++i)
        scene.text(x, top + 51 + i * 18, width, lines[i],
                   stale || (ready && !destinationInfo.issue.empty()) ? p.warning : p.muted, 13);
}

void App::install(const fs::path& dir, bool moving) {
    checkRecovery();
    auto target = installTarget(dir);
    auto old    = state.server;
    if (auto issue = destinationIssue(old, target, moving); !issue.empty())
        throw std::runtime_error(t(issue));
    if (!moving) {
        require(!platformName(launcher.build.target).empty(),
                t("Пакеты сервера доступны для Windows x64 и Linux x64."));
        require(bool(release), t("Сначала проверьте наличие обновлений сервера."));
    }
    if (moving) {
        stageMove(old, target);
        nav(3);
        return;
    }
    auto package = release;
    run(
        {"Сервер", package->tag},
        [this, target, package] {
            auto stage  = scratch(target.parent_path());
            job.staging = stage;
            try {
                auto archive = package->fetch(stage, job);
                workFiles.remember(stage, {utf8(archive.filename())});
                return archive;
            } catch (...) {
                std::error_code ec;
                fs::remove(stage, ec);
                throw;
            }
        },
        [this, target, package] {
            workFiles.check(job.staging);
            job.acceptArchives();
            prepareRuntime(result, target, package->tag);
        });
}

string App::interruption() const {
    string message = server.name + "   " + endpoint(server.network);
    if (!server.sample.model.empty()) message += "\n" + server.sample.model;
    if (server.sample.running >= 0 && server.sample.capacity > 0)
        message += "\n" + t("Занято мест") + "   " + number(server.sample.running) + " / " +
                   number(server.sample.capacity);
    return message;
}

void App::checkInstance(uint64_t expected) {
    require(!server.launching() && !server.cancelling(), t("Дождитесь готовности сервера."));
    server.poll();
    require(expected == server.instance(), t("Состояние сервера изменилось. Повторите действие."));
}

void App::offer(PreparedUpdate update, const Strings& files) {
    update.snapshot.remember(update.stage, files);
    offer(std::move(update));
}

void App::offer(PreparedUpdate update) {
    require(!prepared && !pending && !task.valid() && !calibrator.active(),
            t("Дождитесь завершения обновления"));
    prepared = std::move(update);
    applyPrepared();
}

void App::applyPrepared() {
    require(prepared && !pending && !task.valid() && !calibrator.active(),
            t("Дождитесь завершения обновления"));
    prepared->snapshot.check(prepared->stage);
    auto apply = prepared->apply;
    dirty      = true;
    apply();
    if (prepared) nav(3);
}

void App::discardPrepared() {
    if (!prepared) return;
    prepared->snapshot.discard(prepared->stage);
    prepared.reset();
    dirty = true;
}

void App::stageMove(const fs::path& old, const fs::path& target) {
    auto source    = std::make_shared<MoveSource>();
    source->folder = old;
    run(
        {"Подготовить перенос", {}},
        [this, source, target, expected = version] {
            auto stage  = scratch(target.parent_path());
            job.staging = stage;
            auto copy   = stage / "server";
            try {
                source->files = workFiles.copyPackage(source->folder, copy, job);
                if (check_server(copy) != expected)
                    throw TransferError(TransferError::SourceChanged, "Server version changed");
                return copy;
            } catch (...) {
                try {
                    workFiles.discard(stage);
                } catch (const std::exception& e) { SDL_Log("%s", e.what()); }
                throw;
            }
        },
        [this, source, target] {
            offer({job.staging, "Перенести сервер", version + "   " + utf8(target),
                   [this, source, target, copy = result] {
                       const auto& old = source->folder;
                       require(old == state.server,
                               t("Состояние сервера изменилось. Повторите действие."));
                       const auto instance = server.instance();
                       auto message        = utf8(old) + "\n→ " + utf8(target) + "\n" + version;
                       if (instance) message += "\n" + interruption();
                       if (!confirm(t("Перенести сервер?"), message,
                                    t(instance ? "Остановить, перенести и запустить"
                                               : "Перенести сервер"),
                                    instance != 0))
                           return;
                       checkInstance(instance);
                       if (auto issue = destinationIssue(old, target, true); !issue.empty())
                           throw std::runtime_error(t(issue));
                       source->files.check(old);
                       prepared->snapshot.check(prepared->stage);
                       auto resume = server.launch;
                       auto name   = instance ? server.name : string{};
                       if (instance) {
                           checkRestart();
                           expectedModel = server.sample.model;
                           server.stop();
                       }
                       auto snapshot = std::move(prepared->snapshot);
                       prepared.reset();
                       try {
                           activate(copy, target, resume, name);
                       } catch (...) {
                           if (!Replacement::unfinished(state)) {
                               try {
                                   snapshot.discard(copy.parent_path());
                               } catch (const std::exception& e) { SDL_Log("%s", e.what()); }
                               if (instance && !server.active())
                                   server.start(old, catalog, resume, name);
                           }
                           throw;
                       }
                       moveSource = source;
                       if (!instance) finishMove();
                   },
                   std::move(workFiles)});
        });
}

void App::prepareRuntime(const fs::path& archive, const fs::path& target, string tag) {
    auto old           = state.server;
    const string title = old.empty() ? "Установить сервер" : "Обновить сервер";
    offer({archive.parent_path(), title, tag + "   " + utf8(target),
           [this, archive, target, tag, old, title] {
               require(old == state.server, t("Состояние сервера изменилось. Повторите действие."));
               const auto instance = server.instance();
               string message      = version + " → " + tag + "\n" + utf8(target);
               if (instance) message += "\n" + interruption();
               if ((instance || !old.empty()) &&
                   !confirm(t(title), message,
                            instance ? t("Остановить, обновить и запустить сервер") : t(title),
                            instance != 0))
                   return;
               checkInstance(instance);
               prepared->snapshot.check(prepared->stage);
               const auto resume = server.launch;
               const auto name   = instance ? server.name : string{};
               const bool update = !old.empty() && fs::weakly_canonical(old) == target;
               auto stage        = archive.parent_path();
               Action restore;
               if (instance) {
                   checkRestart();
                   expectedModel = server.sample.model;
                   restore       = [this, old, resume, name] {
                       if (!server.active() && !Replacement::unfinished(state))
                           server.start(old, catalog, resume, name);
                   };
                   server.stop();
               }
               auto snapshot = std::move(prepared->snapshot);
               prepared.reset();
               try {
                   run(
                       {"Установка сервера", tag},
                       [this, old, archive, stage, update, snapshot] {
                           job.staging = stage;
                           workFiles   = snapshot;
                           try {
                               if (update) verify_package(old, PackageSource::Installed, &job);
                               if (job.cancel) throw std::runtime_error("Cancelled");
                               auto root = unpack(archive, workFiles, job);
                               verify_package(root, PackageSource::Download, &job);
                               return root;
                           } catch (...) {
                               try {
                                   workFiles.discard(stage);
                               } catch (const std::exception& e) { SDL_Log("%s", e.what()); }
                               throw;
                           }
                       },
                       [this, target, old, resume, name] {
                           require(!server.active() && old == state.server,
                                   t("Состояние сервера изменилось. Повторите действие."));
                           workFiles.check(job.staging);
                           activate(result, target, resume, name);
                       });
                   notice.clear();
                   installing  = true;
                   interrupted = std::move(restore);
               } catch (...) {
                   if (restore) restore();
                   throw;
               }
           }},
          {utf8(archive.filename())});
}

void App::monitor(std::shared_ptr<Replacement> files, Profile snapshot, string name) {
    restartVersion = version;
    deadline       = SDL_GetTicks() + 600000;
    pending        = std::move(files);
    restartProfile = std::move(snapshot);
    restartName    = std::move(name);
}

void App::finishMove() {
    if (!moveSource) return;
    auto source = std::exchange(moveSource, {});
    auto dest = state.server;
    run(
        {"Перенести сервер", {}},
        [this, source, dest] {
            const auto& old = source->folder;
            auto manifest = [](const fs::path& dir) {
                std::ifstream input(dir / "SHA256SUMS.txt");
                if (!input.good())
                    throw TransferError(TransferError::SourceChanged, "Missing package manifest");
                return string(std::istreambuf_iterator<char>(input), {});
            };
            // A changed package stays in place. Do not remove unrelated source files.
            if (fs::is_symlink(old) || fs::equivalent(old, dest) || manifest(old) != manifest(dest))
                throw TransferError(TransferError::SourceChanged,
                                    "Source changed. Kept original package.");
            verify_package(old, PackageSource::Installed, &job);
            if (!job.cancel) {
                source->files.check(old);
                auto stage = scratch(old.parent_path());
                auto moved = stage / "previous";
                fs::rename(old, moved);
                // Rename preserves identity. Never adopt a file added between
                // the last source check and the rename as part of this move.
                source->files.check(moved);
                source->files.discard(moved);
                fs::remove(stage);
            }
            return dest;
        },
        [this] { toast(t("Папка сервера") + " · " + utf8(state.server)); });
}

// The settings change has committed. A locked or unexpected file can delay
// cleanup but cannot undo that decision or prevent a server restart.
void App::retire() {
    cleanupError = {};
    try {
        Replacement::cleanup(state);
    } catch (const std::exception&) { cleanupError = std::current_exception(); }
    dirty = true;
}

void App::accept() {
    try {
        pending->commit();
    } catch (...) {
        server.stop();
        rollback();
        throw;
    }
    retire();
    pending.reset();
    restartProfile = {};
    restartVersion.clear();
    finishMove();
    if (afterReady) {
        auto action = std::move(afterReady);
        afterReady  = {};
        action();
    }
}

void App::rollback(bool restart) {
    afterReady = {};
    moveSource.reset();
    auto files = std::exchange(pending, {});
    if (!files) {
        // Manual retry after the user resolved a file conflict.
        if (restart || server.active() || !Replacement::unfinished(state)) return;
        files = std::make_shared<Replacement>(state);
    }
    files->undo();
    retire();
    // The transaction restores the very files verified before the swap.
    // Do not launch another --version process while handling a failed start.
    auto previous = std::exchange(restartVersion, {});
    if (previous.empty() && !state.server.empty()) previous = check_server(state.server);
    useVersion(std::move(previous));
    if (restart) server.start(state.server, catalog, restartProfile, restartName);
    restartProfile = {};
    toast(t("Восстановлена предыдущая версия"));
}

void App::activate(const fs::path& from, const fs::path& to, const Profile& resume,
                   const string& name) {
    auto files         = std::make_shared<Replacement>(state);
    const bool running = !name.empty();
    auto next          = check_server(from);
    if (fs::exists(to) && !fs::is_empty(to))
        require(!state.server.empty() && fs::equivalent(state.server, to),
                t("Состояние сервера изменилось. Повторите действие."));
    files->prepare(from.parent_path(), {{from, to}});
    try {
        files->apply();
        require(check_server(to) == next, t("Версия сервера изменилась во время переноса."));
        state.server = to;
        if (running) {
            auto candidate = catalog;
            ServerHelp::read(to, catalog).apply(candidate);
            server.start(to, candidate, resume, name);
            monitor(files, resume, name);
        } else {
            files->commit();
            retire();
        }
    } catch (...) {
        if (running) server.stop();
        files->undo();
        retire();
        throw;
    }
    useVersion(std::move(next));
    toast(t("Папка сервера") + " · " + utf8(to));
}

namespace {
// Keep the check time in the title row when it fits. On narrow windows a
// translated status can take its own line without shortening the timestamp.
struct CheckTitle {
    string title, label;
    float width, size, column;
    float extra = !label.empty() && textWidth(title, size, true) + 22 + textWidth(label, 12) >
                                        std::min(width, column)
                      ? 20.f
                      : 0.f;

    void draw(App& app, float x, float y) const {
        app.scene.text(x, y, width, fit(title, width, size, true), app.p.text, size, true);
        if (extra)
            app.scene.text(x, y + 21, width, label, app.p.muted, 12);
        else if (!label.empty())
            app.scene.endText(x, x + std::min(width, column), y + size - 12, label, app.p.muted,
                              12);
    }
};

// Reserve the same trailing column even when a row has no button.
constexpr float checkActionWidth = 280;
} // namespace

void App::launcherPanel() {
    const auto& build      = launcher.build;
    const auto offer       = launcher.offer(desktopRelease);
    const auto ready       = launcher.queued();
    const auto width       = right - left;
    const bool downloading = launcher.busy();
    const bool supported   = launcher.supported(desktopRelease);
    auto title             = t("Лаунчер") + "   " + build.version;
    string detail, action;
    Action click;
    const auto frame = launcher.job.progress();
    if (downloading) {
        detail = progressText(frame, launcher.job.cancel);
        action = cancelText(frame);
        click  = [this] { launcher.cancel(); };
    } else if (!ready.empty()) {
        title += "   →   " + ready;
        detail = t("Установка при следующем запуске приложения");
        action = t("Отменить обновление");
        click  = [this] { launcher.cancel(); };
    } else if (!offer.empty()) {
        title += "   →   " + offer;
        if (supported) {
            detail = amount(launcher.size(desktopRelease)) + "   ·   " +
                     t("Установка при следующем запуске приложения");
            action = t("Загрузить обновление");
            click  = [this] { launcher.start(desktopRelease); };
        } else {
            detail = t(build.enabled() ? "Нет подписанного пакета для этой системы"
                                       : "Локальная сборка");
            action = "GitHub";
            click  = [this] { SDL_OpenURL(desktopRelease.at("html_url").get<string>().c_str()); };
        }
    } else if (!build.enabled())
        detail = t("Локальная сборка");
    else if (desktopCheck.source == LastCheck::Online && !checking.valid())
        detail = t(desktopRelease.is_object() ? "Нет обновлений" : "Выпусков пока нет");

    const auto bw =
        action.empty() ? 0.f : std::clamp(textWidth(action, 13, true) + 36, 120.f, width * .42f);
    const auto room = width - bw - (action.empty() ? 68 : 90);
    CheckTitle name{title, checkLabel(desktopCheck), room, 14, width - checkActionWidth - 50};
    const auto extra = name.extra;
    if (visible(68 + extra)) {
        scene.box(left, y, width, 67 + extra, p.panel, 7);
        scene.icon(left + 17, y + 23 + extra / 2,
                   ready.empty() ? CUI_ICON_MONITOR : CUI_ICON_CIRCLE_CHECK,
                   ready.empty() ? p.link : p.green, 19);
        name.draw(*this, left + 50, y + (detail.empty() ? 24 : 12));
        scene.text(left + 50, y + 37 + extra, room, fit(detail, room, 13), p.muted, 13);
        if (click) button(right - bw - 15, y + 16 + extra / 2, bw, action, std::move(click));
        if (downloading && frame.size) {
            scene.box(left + 5, y + 64 + extra, (width - 10) * frame.fraction(), 3, p.accent, 1);
        }
    }
    y += 68 + extra;
    if (launcher.failure && supported && !downloading) {
        const auto lines = wrapText(failureText(*launcher.failure), width - 52, 13, false);
        const float h    = 16 + lines.size() * 19;
        if (visible(h)) {
            scene.icon(left + 14, y + 9, CUI_ICON_CIRCLE_ALERT, p.warning, 15);
            for (size_t i = 0; i < lines.size(); ++i)
                scene.text(left + 38, y + 8 + 19 * i, width - 52, lines[i], p.text, 13);
        }
        y += h;
    }
    if (!build.enabled()) return;
    if (visible(48)) {
        auto change = [this] {
            auto next         = state;
            next.autoLauncher = !next.autoLauncher;
            next.save();
            state.autoLauncher = next.autoLauncher;
            if (state.autoLauncher && launcher.automatic(desktopRelease))
                launcher.start(desktopRelease);
        };
        scene.box(left, y, width, 47, p.panel, 7);
        scene.text(left + 50, y + 14, width - 125, t("Загружать обновления лаунчера автоматически"),
                   p.text, 14);
        hit(left, y, width - 67, 47, change, "auto-launcher");
        toggle(right - 58, y + 12, state.autoLauncher, change);
    }
    y += 48;
}

void App::manage() {
    if (cleanupError && !state.replacement.is_null() && !pending && !task.valid() &&
        !Replacement::unfinished(state)) {
        try {
            std::rethrow_exception(cleanupError);
        } catch (const std::exception& error) {
            transferNotice(t("Не удалось удалить временные файлы"), failureText(error),
                           t("Повторить очистку"), [this] { retire(); });
        }
    }
    if (retry) {
        alternatives();
        return;
    }
    if (prepared) {
        const bool moving = prepared->title == "Перенести сервер";
        heading(moving ? "Копия проверена" : "Готово к установке");
        line(
            t(prepared->title), prepared->detail,
            t(moving ? "Перенести сервер" : "Применить обновление"), [this] { applyPrepared(); },
            true);
        line(t(moving ? "Перенос отложен" : "Обновление отложено"),
             t("При выходе подготовленные файлы будут удалены."),
             t(moving ? "Отменить перенос" : "Отменить обновление"), [this] { discardPrepared(); });
        return;
    }
    if (!metadataIssues.empty() && !checking.valid() && !task.valid())
        transferNotice(t("Ошибка проверки"), checkDetails(), t("Повторить проверку"),
                       [this] { check(); });
    if (task.valid()) {
        progress(true);
        if (launcher.busy() || !launcher.queued().empty()) launcherPanel();
        return;
    }
    heading("Сервер");
    const auto width         = right - left;
    const auto tag           = release ? release->tag : "";
    const auto label         = version.empty() ? "Установить сервер" : "Обновить сервер";
    const bool offerDownload =
        !verifying && !tag.empty() &&
        (version.empty() || releaseTag(version).empty() || newerRelease(version, tag));
    const auto action        = t(!offerDownload ? "Проверить обновления" : label);
    const auto bw            = std::clamp(textWidth(action, 13, true) + 60, 184.f, width * .45f);
    CheckTitle name{verifying         ? t("Проверка версии сервера…")
                    : version.empty() ? t("Сервер не настроен")
                                      : version,
                    verifying ? "" : checkLabel(serverCheck), width - bw - 116, 16,
                    width - checkActionWidth - 78};
    const auto systemName = platformName(launcher.build.target);
    auto detail = systemName.empty() ? t("Пакеты сервера доступны для Windows x64 и Linux x64.")
                                     : systemName;
    if (release)
        detail += "   ·   " + release->cuda + "   ·   " + tag + "   ·   " + amount(release->bytes);
    auto lines = textWidth(detail, 13) <= name.width ? Strings{detail}
                                                     : wrapText(detail, name.width, 13, false);
    const auto extra = name.extra + 20.f * (lines.size() - 1);
    if (visible(84 + extra)) {
        scene.box(left, y, width, 84 + extra, p.panel, 9);
        scene.box(left + 18, y + 20 + extra / 2, 44, 44, p.tint, 10);
        scene.icon(left + 29, y + 31 + extra / 2, CUI_ICON_SERVER, p.link, 22);
        name.draw(*this, left + 78, y + 19);
        for (size_t i = 0; i < lines.size(); ++i)
            scene.text(left + 78, y + 47 + name.extra + 20 * i, name.width, std::move(lines[i]),
                       p.muted, 13);
        if (verifying) {
            scene.icon(right - 50, y + 32 + extra / 2, CUI_ICON_CLOCK, p.link, 20);
        } else if (checking.valid()) {
            scene.endText(right - bw - 18, right - 18, y + 33 + extra / 2,
                          t("Проверка версий") + "…", p.link);
        } else if (offerDownload || metadataIssues.empty()) {
            glyphButton(
                right - bw - 18, y + 25 + extra / 2, bw,
                !offerDownload ? CUI_ICON_REFRESH_CW : CUI_ICON_DOWNLOAD, action,
                [this, offerDownload] {
                    if (offerDownload)
                        reviewDestination(false);
                    else
                        check();
                },
                true);
            targets.back().id = offerDownload ? "review-package" : "check-server";
        }
    }
    y += 96 + extra;
    auto location = [&](const char* glyph, string title, string detail, string action, Action click,
                        string label = {}, bool folder = false) {
        const auto buttonWidth = textWidth(action, 13, true) + 20;
        CheckTitle row{title, label, width - buttonWidth - 100, 14, width - checkActionWidth - 50};
        const auto h = 62 + row.extra;
        if (visible(h)) {
            const bool over = click && hover(left, y, width, h);
            scene.box(left, y, width, h - 1, over ? p.tint : p.panel, 6);
            scene.icon(left + 18, y + h / 2 - 9, glyph, p.link, 17);
            row.draw(*this, left + 50, y + (detail.empty() ? 22 : 10));
            scene.text(left + 50, y + h - 29, row.width,
                       folder ? fitPath(detail, row.width - 4, 13) : fit(detail, row.width, 13),
                       p.muted, 13);
            scene.endText(right - 46 - buttonWidth, right - 46, y + h / 2 - 9, action, p.link, 13,
                          true);
            if (click) {
                scene.icon(right - 32, y + h / 2 - 8, CUI_ICON_CHEVRON_RIGHT, p.link, 15);
                hit(left, y, width, h - 1, std::move(click));
            }
        }
        y += h;
    };
    if (verifying)
        location(CUI_ICON_FOLDER_OPEN, t("Папка сервера"), utf8(verifying->folder), {}, {}, {},
                 true);
    else
        location(
            CUI_ICON_FOLDER_OPEN, t("Папка сервера"), utf8(state.server), t("Подключить из папки…"),
            [this] { choose(1); }, {}, true);
    heading("Проверка версий");
    launcherPanel();
    auto stamp = t("Модели") + " · " + number(catalog.newest.size()) + "   ·   SHA-256 " +
                 catalog.catalogDigest.substr(0, 12);
    location(
        CUI_ICON_PACKAGE, t("Каталог моделей"), stamp,
        t(checking.valid() ? "Проверка версий" : "Обновить каталог"), [this] { check(); },
        checkLabel(catalogCheck, true));
    location(CUI_ICON_CLOCK, t("Проверка обновлений сервера и лаунчера"),
             t(state.daily ? "Раз в сутки" : "Только вручную"), t("Настройки"), [this] { nav(6); });
    if (metadataIssues.empty() && offerDownload && !checking.valid() && visible(48))
        glyphButton(
            right - 228, y + 8, 228, CUI_ICON_REFRESH_CW, t("Проверить обновления"),
            [this] { check(); }, false, true);
    y += 48;
}

void App::acquire(const Json& bundle, bool select) {
    const auto folder = state.root / "models";
    auto snapshot     = state.draft;
    auto selection    = snapshot;
    if (select) {
        selection.attach(catalog, bundle, folder);
        auto cleared = snapshot;
        cleared.replaceModel(selection.model);
        if (cleared.values != snapshot.values &&
            !confirm(t("Компоненты"), t("Сбросить компоненты модели?"), t("Выбрать модель")))
            return;
    }
    ensureFiles(bundle, select ? std::optional(selection) : std::nullopt, true);
}

void App::ensureFiles(const Json& bundle, std::optional<Profile> selection, bool returnToSetup) {
    auto folder  = state.root / "models";
    Action apply = [this, snapshot = state.draft, selection, profile = state.active, bundle,
                    returnToSetup] {
        for (auto& row : bundle) state.digests[utf8(catalog.file(row))] = row[6];
        state.save();
        if (!selection) {
            toast(t("Файлы готовы") + " · " + fileTitle(bundle.front()));
            return;
        }
        if (state.active != profile || state.draft != snapshot) {
            toast(t("Правки в профиле"));
            return;
        }
        state.draft = *selection;
        if (returnToSetup) nav(0);
    };
    auto needed = std::make_shared<Json>(Json::array());
    std::vector<fs::path> paths;
    for (auto& row : bundle) paths.push_back(folder / catalog.file(row));
    run(
        {.artifact = bundle.front()},
        [this, bundle, folder, needed, paths] {
            for (size_t i = 0; i < bundle.size(); i++) {
                auto& entry      = bundle[i];
                const auto& dest = paths[i];
                if (job.cancel) break;
                if (fs::is_symlink(dest) || fs::is_symlink(dest.parent_path()) ||
                    fs::is_symlink(dest.parent_path().parent_path()) || fs::is_symlink(folder))
                    throw UpdateError(UpdateError::Path, dest);
                if (fs::is_regular_file(dest) && fs::file_size(dest) == entry[5].get<uint64_t>()) {
                    try {
                        job.verify(dest, entry[6]);
                        continue;
                    } catch (const TransferError& e) {
                        if (e.code != TransferError::Checksum) throw;
                    }
                }
                needed->push_back(entry);
            }
            return folder;
        },
        [this, apply, needed] {
            if (needed->empty())
                apply();
            else
                transfer(*needed, apply);
        });
}

void App::transfer(Json bundle, Action apply) {
    auto folder    = state.root / "models";
    uint64_t bytes = 0;
    auto message   = fileTitle(bundle.front()) + "\n";
    bool changed = false;
    for (auto& entry : bundle) {
        message += utf8(catalog.file(entry)) + "\n";
        bytes += entry[5].get<uint64_t>();
        changed |= fs::exists(folder / catalog.file(entry));
    }
    const bool model = bundle.front()[1] == "model";
    auto title       = t(model ? (changed ? "Обновить модель" : "Скачать модель")
                               : (changed ? "Обновить файлы" : "Скачать файлы"));
    if (changed) message = t("Файл отличается от каталога") + "\n" + message;
    if (!confirm(title, message + amount(bytes) + "\n" + utf8(folder), title)) return;
    retrieve({bundle, std::move(apply), {}});
}

void App::cancelRetry() {
    if (!retry) return;
    retry->snapshot.discard(retry->stage);
    retry.reset();
    dirty = true;
}

void App::alternatives() {
    auto& entry = retry->bundle.at(retry->index);
    string repo = entry.at(2), filename = entry.at(4);
    auto source            = retry->source == Retry::Local    ? t("Локальный файл")
                             : retry->source == Retry::Mirror ? "hf-mirror.com"
                                                              : "Hugging Face";
    const auto code        = retry->error->code;
    const bool preferLocal = retry->source == Retry::Original &&
                             (code == TransferError::Dns || code == 401 || code == 403 ||
                              code == 404 || code == 410 || code == 429);
    transferNotice(
        filename, source + " · " + failureText(*retry->error), t("Скачать с Hugging Face"),
        [this] { restartTransfer({}); }, !preferLocal);
    heading("Другие источники");
    line(
        t("Локальный файл"), "SHA-256 · " + entry[6].get<string>().substr(0, 16), t("Выбрать файл"),
        [this] { choose(6); }, preferLocal);
    line("hf-mirror.com", repo, t("Скачать с зеркала"),
         [this] { restartTransfer("https://hf-mirror.com/"); });
    line("Pirate Face", t("Найдите файл в браузере и выберите его на диске."),
         t("Искать в браузере"), [repo] {
             SDL_OpenURL(("https://pirateface.co/s/" + repo.substr(repo.find('/') + 1)).c_str());
         });
    y += 12;
    auto cancel = t("Отменить загрузку");
    auto bw     = textWidth(cancel, 13, true) + 32;
    auto hint   = wrapText(
        t("Чтобы продолжить, выберите ту же загрузку. Скачанные данные сохранятся после выхода."),
        right - left - bw - 40, 12, false);
    auto height = std::max(34.f, float(hint.size()) * 18);
    if (visible(height)) {
        auto top = y + (height - hint.size() * 18) / 2;
        for (auto& line : hint) {
            scene.text(left + 16, top, right - left - bw - 40, line, p.muted, 12);
            top += 18;
        }
        button(
            right - bw, y + (height - 34) / 2, bw, cancel, [this] { cancelRetry(); }, false, true);
    }
    y += height;
}

void App::restartTransfer(const string& source) {
    require(retry && !task.valid() && !pending && !prepared && !calibrator.active(),
            t("Дождитесь завершения передачи файлов."));
    retry->snapshot.check(retry->stage);
    auto batch = *retry;
    retry.reset();
    try {
        retrieve(batch, source);
    } catch (...) {
        retry = std::move(batch);
        throw;
    }
}

static Strings bundleFiles(const Json& bundle) {
    Strings names;
    for (const auto& entry : bundle) names.push_back(entry.at(4));
    return names;
}

void App::retrieve(Retry batch, string source) {
    auto folder = state.root / "models";
    auto work   = std::make_shared<Retry>(std::move(batch));
    work->error.reset();
    run(
        {.artifact = work->bundle.front()},
        [this, folder, work, source] {
            if (work->stage.empty()) work->stage = scratch(folder);
            auto stage  = work->stage;
            job.staging = stage;
            Strings copied;
            try {
                for (const auto& entry : work->bundle) job.total += entry.at(5).get<uint64_t>();
                const auto first = work->index;
                // Keep copies from the previous attempt even if a cached member
                // fails verification before we reach them on this pass.
                for (const auto& entry : work->bundle)
                    if (work->snapshot.contains(entry.at(4))) copied.push_back(entry.at(4));
                // Check both the cache and any staged copies again after a source prompt.
                work->cached.clear();
                for (work->index = 0; work->index < work->bundle.size(); ++work->index) {
                    if (job.cancel) break;
                    auto& entry = work->bundle[work->index];
                    auto dest   = stage / path(entry.at(4));
                    auto size   = entry[5].get<uint64_t>();
                    if (fs::is_regular_file(dest)) {
                        work->source = Retry::Local;
                        try {
                            if (fs::file_size(dest) != size)
                                throw TransferError(TransferError::Size, "Incomplete staged file");
                            job.verify(dest, entry[6]);
                        } catch (...) {
                            fs::remove(dest);
                            throw;
                        }
                        copied.push_back(entry.at(4));
                        job.bytes += size;
                        continue;
                    }
                    auto chosen = first == work->index ? source : string{};
                    work->source = chosen.empty()                       ? Retry::Original
                                   : chosen == "https://hf-mirror.com/" ? Retry::Mirror
                                                                        : Retry::Local;
                    if (work->source == Retry::Local) {
                        auto from = path(chosen);
                        if (!fs::is_regular_file(from))
                            throw TransferError(TransferError::LocalFile, "Cannot open file");
                        if (fs::file_size(from) != size)
                            throw TransferError(TransferError::Size, "Wrong checkpoint size");
                        job.copy(from, dest, size);
                        try {
                            job.verify(dest, entry[6]);
                        } catch (...) {
                            fs::remove(dest);
                            throw;
                        }
                        copied.push_back(entry.at(4));
                        job.bytes += size;
                    } else {
                        auto url = (chosen.empty() ? "https://huggingface.co/" : chosen) +
                                   entry[2].get<string>() + "/resolve/" + entry[3].get<string>() +
                                   "/" + entry[4].get<string>();
                        auto saved = downloadCached(work->index < first ? string{} : url, folder,
                                                    entry[6], size, job);
                        // Different filenames can have the same digest. Stage any
                        // extra copies before moving the last reference.
                        if (std::any_of(work->cached.begin(), work->cached.end(),
                                        [&](const auto& m) { return m.first == saved; })) {
                            job.copy(saved, dest, size);
                            copied.push_back(entry.at(4));
                        } else
                            work->cached.emplace_back(saved, dest);
                    }
                }
            } catch (const std::exception& e) {
                work->error = TransferError::capture(e, TransferError::LocalFile);
            }
            workFiles.remember(stage, copied, true);
            return stage;
        },
        [this, work] {
            if (work->error) {
                work->snapshot = workFiles;
                retry = std::move(*work);
                nav(3);
                return;
            }
            workFiles.check(result);
            // The UI thread reaches this only after every member passed
            // verification and no cancellation is pending.
            try {
                for (const auto& [saved, dest] : work->cached) fs::rename(saved, dest);
            } catch (...) {
                for (const auto& [saved, dest] : work->cached) {
                    std::error_code ec;
                    if (!fs::exists(saved, ec) && !ec) fs::rename(dest, saved, ec);
                }
                workFiles.discard(result);
                throw;
            }
            prepareModels(result, work->bundle, work->apply);
        });
}

void App::prepareModels(const fs::path& stage, const Json& bundle, Action apply) {
    estimate.reset();
    auto folder = state.root / "models";
    const string action = bundle.front()[1] == "model" ? "Обновить модель" : "Обновить файлы";
    offer(
        {stage, action, bundle.front()[4].get<string>(),
         [this, stage, folder, bundle, apply, action] {
             auto files          = std::make_shared<Replacement>(state);
             const auto instance = server.instance();
             auto resume         = server.launch;
             auto name           = server.name;
             bool restart        = false;
             string changes;
             for (auto& entry : bundle) {
                 auto dest = folder / catalog.file(entry);
                 if (!fs::exists(dest)) continue;
                 if (!fs::is_regular_file(dest) || fs::is_symlink(dest))
                     throw UpdateError(UpdateError::Path, dest);
                 auto previous = get(state.digests, utf8(catalog.file(entry)));
                 changes += utf8(dest) + "\n" + (previous.empty() ? "?" : previous.substr(0, 12)) +
                            " → " + entry[6].get<string>().substr(0, 12) + "\n";
                 restart |= server.active() && in_use(server.effective, dest);
             }
             if (restart) changes += interruption();
             if (!changes.empty() &&
                 !confirm(t(action), fileTitle(bundle.front()) + "\n" + changes,
                          t(restart ? "Остановить, обновить и запустить сервер" : action), restart))
                 return;
             checkInstance(instance);
             prepared->snapshot.check(stage);
             std::vector<Replacement::Move> moves;
             for (auto& entry : bundle) {
                 auto relative = catalog.file(entry);
                 auto dest     = folder / relative;
                 if (fs::is_symlink(folder) || fs::is_symlink(dest.parent_path()) ||
                     fs::is_symlink(dest.parent_path().parent_path()))
                     throw UpdateError(UpdateError::Path, dest);
                 fs::create_directories(dest.parent_path());
                 moves.emplace_back(stage / path(entry[4]), dest);
                 files->verified.emplace(utf8(relative), entry[6]);
             }
             if (restart) {
                 checkRestart();
                 expectedModel = server.sample.model;
                 server.stop();
             }
             bool planned = false;
             try {
                 files->prepare(stage, moves);
                 planned = true;
                 prepared.reset();
                 files->apply();
                 if (restart) {
                     server.start(state.server, catalog, resume, name);
                     monitor(files, resume, name);
                 } else {
                     files->commit();
                     retire();
                 }
             } catch (...) {
                 if (restart) server.stop();
                 if (planned) {
                     files->undo();
                     retire();
                 }
                 if (restart) server.start(state.server, catalog, resume, name);
                 throw;
             }
             if (restart)
                 afterReady = apply;
             else
                 apply();
         }},
        bundleFiles(bundle));
}

void App::changeModel(string model) {
    auto key = catalog.identify(state.root / "models", model);
    if (!key.empty()) {
        auto row = catalog.item(key);
        require(row[1] == "model", t("Выберите основную модель"));
        acquire(catalog.bundle(row, selectedExtras(row)), true);
        return;
    }
    auto next = state.draft;
    next.replaceModel(model);
    if (next.values != state.draft.values &&
        !confirm(t("Компоненты"), t("Сбросить компоненты модели?"), t("Выбрать модель")))
        return;
    state.draft = std::move(next);
    baseModel.clear();
    extras.clear();
}

} // namespace desktop
