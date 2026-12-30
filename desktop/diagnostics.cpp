#include "window.h"
#include <algorithm>
#include <chrono>
#include <cmath>

namespace desktop {
namespace {
bool wildcard(const string& bind) {
    return bind.starts_with("0.0.0.0:") || bind.starts_with("[::]:");
}

string joinLines(const Strings& lines) {
    string out;
    for (auto& line : lines) {
        if (!out.empty()) out += '\n';
        out += line;
    }
    return out;
}
} // namespace

void App::copyText(const string& text) {
    require(!text.empty() && SDL_SetClipboardText(text.c_str()),
            t("Не удалось скопировать. Проверьте доступ к буферу обмена."));
    toast(t("Скопировано"));
}

void App::diagnosticsTab(Tab which) {
    if (page != 4) nav(4);
    prepareReport = false;
    reportLines.clear();
    tab        = which;
    scroll = destination = 0;
    focus                = -1;
    nextInterfaces = nextLog = 0;
    dirty                    = true;
}

const Args& App::network() { return server.active() ? server.network : draftSettings(); }

const Args& App::draftSettings() { return draftLaunch().values; }

const Profile& App::draftLaunch() {
    auto now    = SDL_GetTicks();
    if (nextPreview && (now < nextPreview || !state.draft.values.contains("config")) &&
        state.draft == previewSource)
        return preview.effective;
    auto source = state.draft.saved();
    for (auto key : {"admin-token", "api-key"})
        if (!get(state.draft.values, key).empty()) source.values[key] = "set";
    if (!nextPreview || previewSource != source ||
        (now >= nextPreview && source.values.contains("config"))) {
        nextPreview   = now + 3000;
        previewSource = source;
        try {
            previewFailed = false;
            preview       = {};
            if (source.values.contains("config"))
                preview = state.draft.resolve(catalog, true);
            else
                preview.effective = source;
            preview.effective = preview.effective.absolute(catalog);
        } catch (const std::exception&) {
            previewFailed                    = true;
            preview                          = {};
            preview.effective                = std::move(source);
            preview.effective.values["host"] = "";
        }
    }
    return preview.effective;
}

const ModelInfo& App::modelInfo() { return server.models.current(draftLaunch()); }

void App::useVersion(string value) {
    estimate.reset();
    version    = std::move(value);
    serverHelp = version.empty() ? ServerHelp{} : ServerHelp::read(state.server, catalog);
    serverHelp.apply(catalog);
    nextPreview = 0;
    if (!referenceKey.empty()) {
        if (catalog.options.contains(referenceKey))
            layoutReference();
        else
            openSheet(Sheet::None);
    }
    if (!editKey.empty() && (!catalog.options.contains(editKey) || !serverHelp.listed(editKey))) {
        modal.clear();
        editKey.clear();
        field.reset();
        SDL_StopTextInput(window);
    } else if (!editKey.empty()) {
        // Keep the text being edited. Rebuild the shortcuts for the active package.
        choices = editorChoices(catalog.options.at(editKey));
    }
    if (!menuItems.empty()) chooseMenu(-1);
}

std::vector<ModelIssue> App::launchIssues() {
    const auto& profile = draftLaunch();
    auto issues         = modelInfo().issues(profile);
    for (const auto& key : serverHelp.unlisted(profile.values)) {
        const auto* reason = serverHelp.listed(key) ? "Режима нет в справке сервера"
                             : !serverHelp.changedSyntax(key).empty()
                                 ? "Изменился формат параметра"
                                 : "Проверьте поддержку параметра в этой версии сервера.";
        issues.push_back({key, reason, 0, true, true});
    }
    return issues;
}

string App::helpNote(const ServerHelp& help, const Args& values) const {
    // Include option names only. A setting can contain a key, a path or a token.
    auto keys = help.unlisted(values);
    if (keys.empty()) return {};
    string result =
        "\n\n" +
        t("Эти настройки отличаются от справки сервера. Запуск может завершиться ошибкой.") + "\n";
    for (size_t i = 0; i < keys.size() && i < 3; ++i) result += (i ? "   --" : "--") + keys[i];
    if (keys.size() > 3) result += "   +" + number(keys.size() - 3);
    return result;
}

void App::checkRestart() const {
    require(!server.launching() && !server.cancelling(), t("Дождитесь готовности сервера."));
    if (server.launch.values.contains("config"))
        require(server.launch.resolve(catalog).effective.absolute(catalog) == server.effective,
                t("Файлы настроек изменились. Проверьте параметры и перезапустите сервер."));
}

App::Estimate::Stamp App::Estimate::stamp(const fs::path& file) {
    std::error_code ec;
    auto size = fs::file_size(file, ec);
    if (ec) return {};
    return {size, fs::last_write_time(file, ec)};
}

void App::refreshViews(uint64_t now) {
    using namespace std::chrono_literals;
    if (now >= nextPreview && state.draft.values.contains("config")) {
        draftSettings();
        dirty = true;
    }
    if (nextPreview && server.models.poll(preview.effective, now)) dirty = true;
    // A replacement can keep the path and the entire draft unchanged. Check
    // file metadata off the UI thread, including while the process runs.
    if (changedInputs.valid() && changedInputs.wait_for(0ms) == std::future_status::ready) {
        auto stale = changedInputs.get();
        if (estimate && !stale.empty() && stale == estimate->files) {
            estimate.reset();
            dirty = true;
        }
    }
    if (estimate && !changedInputs.valid() && now >= nextInputCheck) {
        nextInputCheck = now + 3000;
        changedInputs  = std::async(std::launch::async, [files = estimate->files] {
            for (const auto& [file, original] : files)
                if (Estimate::stamp(file) != original) return files;
            return Estimate::Files{};
        });
    }
    if (page != 4) return;
    if ((tab == Tab::Routes || tab == Tab::Clients) && now >= nextInterfaces) dirty = true;
    if (tab != Tab::Log) return;
    auto file = get(network(), "request-log-jsonl");
    if (file != logPath) {
        logPath = file;
        events.clear();
        nextLog = 0;
        dirty   = true;
    }
    if (readEvents.valid() && readEvents.wait_for(0ms) == std::future_status::ready) {
        auto recent = readEvents.get();
        if (readingPath == logPath && recent != events) {
            events = std::move(recent);
            dirty  = true;
        }
    }
    if (!file.empty() && !readEvents.valid() && now >= nextLog) {
        nextLog     = now + 1000;
        readingPath = file;
        readEvents  = std::async(std::launch::async, requestEvents, path(file));
    }
}

void App::selectInterface(float anchor) {
    Strings labels, hosts;
    int current = -1;
    for (const auto& addr : interfaces) {
        if (addr.host == interfaceHost) current = int(labels.size());
        labels.push_back(fit(addr.name, 115, 14) + "   ·   " + addr.host);
        hosts.push_back(addr.host);
    }
    menu(
        right - 535, anchor, 535, std::move(labels),
        [this, hosts = std::move(hosts)](int i) { interfaceHost = hosts.at(i); }, {}, current);
}

void App::diagnostic() {
    const bool api      = tab == Tab::Clients || tab == Tab::Routes;
    auto& a             = network();
    float span          = right - left;
    y                   = top;
    const Strings names = {t("Клиенты"), t("Все маршруты"), t("Журнал"), t("Монитор"),
                           t("Профилирование GPU")};
    float widths[]      = {100, 152, 108, 116, 67};
    float total         = 6;
    for (size_t i = 0; i < names.size(); i++) {
        widths[i] = std::max(widths[i], textWidth(names[i], 13, true) + 22);
        total += widths[i];
    }
    bool wrap = api && span - total < 258;
    scene.box(left, y, total, 38, p.well, 8);
    float x = left + 4;
    for (int i = 0; i < int(names.size()); i++) {
        segment(
            x, y + 4, widths[i] - 2, names[i], [this, i] { diagnosticsTab(Tab(i)); },
            int(tab) == i);
        targets.back().id = "diag-" + std::to_string(i);
        x += widths[i];
    }
    if (api) {
        if (wrap) y += 44;
        auto bind = listener(a);
        auto now  = SDL_GetTicks();
        if (bindKey != bind || listenerInstance != server.instance()) {
            interfaceHost.clear();
            bindKey          = bind;
            listenerInstance = server.instance();
            nextInterfaces   = 0;
            statsPort        = false;
        }
        if (now >= nextInterfaces) {
            nextInterfaces = now + 3000;
            interfaces.clear();
            if (wildcard(bind)) {
                bool ipv6  = bind.starts_with("[");
                interfaces = addresses(ipv6);
                interfaces.insert(interfaces.begin(),
                                  {t("Этот компьютер"), ipv6 ? "::1" : "127.0.0.1"});
            }
        }
        auto selected = std::find_if(interfaces.begin(), interfaces.end(),
                                     [&](auto& v) { return v.host == interfaceHost; });
        if (selected == interfaces.end()) selected = interfaces.begin();
        interfaceHost = interfaces.empty() ? "" : selected->host;
        auto text     = interfaces.empty() ? get(a, "host", "127.0.0.1")
                                           : selected->name + "   ·   " + selected->host;
        float width   = wrap ? std::min(350.f, span * .48f) : std::min(418.f, span - total - 14);
        if (!bind.empty()) {
            float px = right - width;
            if (interfaces.size() > 1) {
                scene.box(px, y + 2, width, 34, hover(px, y + 2, width, 34) ? p.tint : p.raised, 7);
                scene.icon(right - 24, y + 12, CUI_ICON_CHEVRON_DOWN, p.muted, 14);
                hit(
                    px, y + 2, width, 34, [this, anchor = y + 43] { selectInterface(anchor); },
                    "interfaces");
            }
            scene.icon(px + 11, y + 11, CUI_ICON_GLOBE, p.link, 16);
            scene.text(px + 37, y + 10, width - 68, fit(text, width - 70, 13, true), p.text, 13,
                       true);
        }
        if (!wrap) y += 43;
        const bool listening =
            server.active() && !server.cancelling() &&
            server.sample.phase != Sample::Phase::Starting &&
            !(server.sample.error && server.sample.error->code == TransferError::Listener);
        string source = server.active()
                            ? t("Текущий запуск") + "   ·   " + profileTitle(server.name)
                            : t("Предпросмотр");
        string info =
            bind.empty()
                ? t("Неверный адрес")
                : source + (listening ? "      " + t("Слушает") + "   " : "   ·   ") + bind;
        if (!get(a, "api-key").empty()) info += "     ·     " + t("Нужен ключ API");
        float room = wrap ? span - width - 32 : span - 23;
        scene.box(left + 3, y + 15, 8, 8,
                  bind.empty() ? p.warning
                  : listening  ? p.green
                               : p.muted,
                  4);
        scene.text(left + 20, y + 10, room, fit(info, room - 3, 13),
                   bind.empty() ? p.warning : p.muted, 13);
        y += 43;
        if (bind.empty()) return;
        addressList(a);
        return;
    }
    top = y + 50;
    scene.clip(top, bottom);
    y = top - scroll;
    if (tab == Tab::Log) sessionLog(a);
    if (tab == Tab::Monitor) monitorView();
    if (tab == Tab::GPU) {
        if (calibrator.report.available()) return reviewCalibration();
        calibration();
        if (!calibrator.log.empty()) {
            heading("Журнал");
            for (auto& line : split(calibrator.log, '\n')) {
                if (visible(21)) scene.text(left + 5, y, span - 10, line, p.text, 13);
                y += 21;
            }
        }
    }
}

string App::tokenRate(double value) const {
    if (value < 0) return "—";
    return number(uint64_t(std::round(value))) + " " + t("ток/с");
}

void App::addressList(const Args& a) {
    auto options = a;
    if (!interfaceHost.empty()) options["host"] = interfaceHost;
    const bool clients = tab == Tab::Clients;
    const auto api     = endpoint(options);
    if (endpoint(options, true) == api) statsPort = false;
    const bool stats = !clients && statsPort;
    const float span = right - left;
    const auto host  = endpoint(options, stats);
    if (host.empty()) return;
    if (!clients) {
        const auto searchWidth = span - 504;
        scene.box(left, y, searchWidth, 35, p.well, 7);
        scene.icon(left + 11, y + 9, CUI_ICON_SEARCH, p.muted, 16);
        const char* placeholder = "Метод, путь или название API";
        scene.text(left + 37, y + 9, searchWidth - 70,
                   fit(query.empty() ? t(placeholder) : query, searchWidth - 72, 13),
                   query.empty() ? p.muted : p.text, 13);
        hit(
            left, y, searchWidth - (query.empty() ? 0 : 32), 35,
            [this, placeholder] { search(placeholder); }, "route-search");
        if (!query.empty()) {
            scene.icon(left + searchWidth - 23, y + 11, CUI_ICON_X, p.muted, 14);
            hit(
                left + searchWidth - 32, y, 32, 35,
                [this] {
                    query.clear();
                    scroll = destination = 0;
                },
                "route-clear");
        }
        Strings groups = {""}, labels = {t("Все группы")};
        for (auto& route : catalog.routes) {
            if (std::find(groups.begin(), groups.end(), route.group) != groups.end()) continue;
            groups.push_back(route.group);
            labels.push_back(t(route.group));
        }
        glyphButton(right - 494, y, 146, CUI_ICON_CHEVRON_DOWN,
                    routeGroup.empty() ? labels[0] : t(routeGroup),
                    [this, groups, labels, anchor = y + 40] {
                        menu(right - 494, anchor, 205, labels, [this, groups](int i) {
                            routeGroup = groups.at(i);
                            scroll = destination = 0;
                        });
                    });
        targets.back().id = "route-group";
        auto port         = [&](bool extra) {
            auto address = listener(a, extra);
            return (extra ? t("Статистика") : "API") + "   ·   " +
                   address.substr(address.rfind(':') + 1);
        };
        if (endpoint(options, true) != api) {
            glyphButton(right - 338, y, 185, CUI_ICON_CHEVRON_DOWN, port(stats),
                        [this, anchor = y + 40, labels = Strings{port(false), port(true)}] {
                            menu(right - 338, anchor, 207, labels, [this](int i) {
                                statsPort = i == 1;
                                routeGroup.clear();
                                query.clear();
                                scroll = destination = 0;
                            });
                        });
            targets.back().id = "route-port";
        } else
            scene.text(right - 303, y + 10, 145, port(false), p.muted, 13, true);
        if (!stats) {
            scene.box(right - 133, y + 8, 19, 19, doublePrefix ? p.accent : p.well, 4);
            if (doublePrefix) scene.icon(right - 131, y + 10, CUI_ICON_CHECK, p.onAccent, 15);
            scene.text(right - 105, y + 10, 102, "/v1/v1/…", p.text, 13, true);
            hit(right - 144, y, 144, 35, [this] { doublePrefix = !doublePrefix; }, "double-prefix");
        }
        y += 45;
    }
    top = y;
    scene.clip(top, bottom);
    y        = top - scroll;
    auto row = [&](string method, string name, string path, string reason, bool unconfirmed,
                   string key) {
        if (visible(55)) {
            const bool valid = reason.empty(), needsId = path.find('{') != string::npos;
            auto url  = valid ? host + path : path;
            bool over = valid && hover(left, y, span, 53);
            scene.box(left, y, span, 53, over ? p.tint : p.panel, 6);
            if (method.empty())
                scene.icon(left + 16, y + 18, CUI_ICON_CODE, p.link, 17);
            else
                scene.text(left + 14, y + 19, 64, method,
                           method == "GET"    ? p.green
                           : method == "POST" ? p.link
                                              : p.warning,
                           12, true);
            float start = method.empty() ? 44 : 79;
            float col   = std::min(295.f, span * .295f);
            if (method.empty()) col = std::max(col, start + textWidth(name, 14, true) + 10);
            auto issue  = unconfirmed && valid;
            scene.text(left + start, y + (issue ? 8 : 17), col - start - 5,
                       fit(name, col - start - 7, 14, true), valid ? p.text : p.muted, 14, true);
            if (issue)
                scene.text(left + start, y + 29, col - start - 4, t("Не подтверждено"), p.warning,
                           12);
            auto caption = valid ? t(needsId          ? "Указать ID"
                                     : method.empty() ? "Копировать базовый URL"
                                                      : "Копировать URL")
                                 : reason;
            auto buttonWidth =
                std::min(span * .32f, textWidth(caption, 13, true) + (valid ? 48 : 25));
            auto avail = span - col - buttonWidth - 6;
            if (textWidth(url, 13) <= avail)
                scene.text(left + col, y + 18, avail, url, valid ? p.text : p.muted, 13);
            else {
                size_t stop = url.size();
                while (stop > 1 && textWidth(url.substr(0, stop), 13) > avail - 3) --stop;
                scene.text(left + col, y + 8, avail, url.substr(0, stop), p.text, 13);
                scene.text(left + col, y + 28, avail, fit(url.substr(stop), avail - 3, 13), p.text,
                           13);
            }
            scene.endText(right - buttonWidth, right - (valid ? 41 : 15), y + 18, caption,
                          valid ? p.link : p.muted, 13, true);
            if (valid) {
                scene.icon(right - 31, y + 18, needsId ? CUI_ICON_PENCIL : CUI_ICON_COPY, p.link,
                           15);
                hit(
                    left, y, span, 53,
                    [this, url, needsId] {
                        if (!needsId) {
                            copyText(url);
                            return;
                        }
                        auto title = url.find("{slot}") != string::npos       ? "ID слота"
                                     : url.find("{response}") != string::npos ? "ID ответа"
                                                                              : "ID модели";
                        prompt(title, "", "Копировать URL", [this, url] {
                            auto text = routeUrl(url, field.text());
                            require(!text.empty(), t("Введите корректный ID"));
                            copyText(text);
                        });
                        previewPattern = url;
                    },
                    key);
            }
        }
        y += 56;
    };
    if (clients) {
        heading("Базовый URL клиента");
        row("", "OpenAI   ·   " + t("Чат и ответы"), "/v1", "", false, "openai-base");
        row("", "Anthropic   ·   " + t("Сообщения"), "", "", false, "anthropic-base");
        y += 9;
        if (visible(40))
            glyphButton(
                right - 207, y + 2, 207, CUI_ICON_ARROW_RIGHT, t("Все маршруты"),
                [this] { diagnosticsTab(Tab::Routes); }, false, true);
        heading("Полный URL запроса");
    }
    const auto& sample = server.sample;
    auto build         = server.active() ? sample.version : version;
    const auto tag     = releaseTag(build);
    // This snapshot has all bundled routes except those with a later minimum release.
    bool contract                 = !tag.empty() && !newerRelease(tag, "2026-12-16.5");
    static const Strings examples = {"/v1/chat/completions", "/v1/responses", "/v1/messages",
                                     "/v1/systemone",        "/v1/decisions", "/v1/decide"};
    for (auto& route : catalog.routes) {
        if (clients && (route.method != "POST" || std::find(examples.begin(), examples.end(),
                                                            route.pattern) == examples.end()))
            continue;
        if (stats && route.condition != "stats") continue;
        auto name = t(route.title);
        if (!clients) {
            if (!routeGroup.empty() && route.group != routeGroup) continue;
            if (!query.empty()) {
                auto search =
                    route.method + " " + route.pattern + " " + name + " " + t(route.group);
                if (language != languageIndex("en"))
                    search += " " + translate(catalog, languageIndex("en"), route.title) + " " +
                              translate(catalog, languageIndex("en"), route.group);
                if (!SDL_strcasestr(search.c_str(), query.c_str())) continue;
            }
        }
        auto reason = routeBlock(a, route.condition);
        bool listed = server.active() && route.advertised(sample.advertised);
        if (!listed && reason.empty() && !route.since.empty() && newerRelease(build, route.since))
            reason = "≥ " + route.since;
        bool uncertain = (!listed && !contract) || route.condition == "webui" ||
                         route.condition == "model-suspend";
        row(route.method, name, routePath(route.pattern, !stats && !clients && doublePrefix),
            t(reason), uncertain, route.method + " " + route.pattern);
    }
    if (!clients && y == top - scroll) heading("Ничего не найдено");
}

string App::planStatus() const {
    return t(planner.cancelling()  ? "Отмена операции…"
             : planner.launching() ? "Запуск процесса…"
             : planner.active()    ? "Идёт расчёт памяти"
             : !planner.exitStatus ? "Расчёт остановлен"
             : *planner.exitStatus ? "Не удалось рассчитать память"
                                   : "Расчёт завершён");
}

string App::planSize(string value) const {
    static const Args units = {{"B", "Б"},     {"KiB", "КиБ"}, {"MiB", "МиБ"}, {"GiB", "ГиБ"},
                               {"TiB", "ТиБ"}, {"PiB", "ПиБ"}, {"EiB", "ЭиБ"}};
    if (value.empty()) return string("—");
    const auto space = value.find(' ');
    auto magnitude   = value.substr(0, space);
    if (auto pos = magnitude.find('.'); pos != string::npos)
        magnitude.replace(pos, 1, formats.decimal);
    return magnitude + " " + t(units.at(value.substr(space + 1)));
}

void App::memoryReport() {
    const auto span    = right - left;
    const bool running = planner.active();
    const bool failed  = planner.exitStatus.value_or(0) != 0;
    const auto color   = running              ? p.link
                         : failed             ? p.warning
                         : planner.exitStatus ? p.green
                                              : p.muted;
    const auto icon    = running              ? CUI_ICON_CLOCK
                         : failed             ? CUI_ICON_TRIANGLE_ALERT
                         : planner.exitStatus ? CUI_ICON_CIRCLE_CHECK
                                              : CUI_ICON_X;
    if (visible(70)) {
        const auto copy  = t("Копировать отчёт");
        const auto width = textWidth(copy, 13, true) + 52;
        const auto room  = span - width - 95;
        scene.box(left, y, span, 70, p.panel, 9);
        scene.icon(left + 16, y + 24, icon, color, 21);
        auto status = planStatus();
        if (failed)
            status += "   ·   " + t("Код выхода") + " " + std::to_string(*planner.exitStatus);
        scene.text(left + 51, y + 14, room, fit(status, room, 15, true), color, 15, true);
        auto detail = profileTitle(planner.name) + "   ·   " + planModel;
        if (const auto stamp = regionalTimestamp(planStarted); !stamp.empty())
            detail = stamp + "   ·   " + detail;
        scene.text(left + 51, y + 38, room, fit(detail, room, 13), p.muted, 13);
        if (!planner.log.empty()) {
            glyphButton(right - width - 14, y + 18, width, CUI_ICON_COPY, copy,
                        [this] { copyText(planner.log); });
            targets.back().id = "copy-plan";
        }
    }
    y += 78;
    auto cell = [&](float offset, float width, const string& title, string value) {
        scene.text(left + offset, y + 12, width, title, p.muted, 12);
        scene.text(left + offset, y + 32, width, std::move(value), p.text, 15, true);
    };
    const auto& summary = planSummary;
    if (!summary.vram.empty()) {
        if (visible(64)) {
            const auto part = (span - 32) / 3;
            scene.box(left, y, span, 64, p.panel, 8);
            cell(16, part, t("Буферы в VRAM"), "≈ " + planSize(summary.vram));
            cell(16 + part, part, t("KV-кэш"), planSize(summary.kv));
            cell(16 + 2 * part, part, t("Токены в KV-кэше"),
                 summary.tokens ? number(summary.tokens) : "—");
        }
        y += 70;
    }
    if (summary.tokens || !summary.pinned.empty()) {
        if (visible(64)) {
            const auto part = (span - 32) / 3;
            scene.box(left, y, span, 64, p.panel, 8);
            if (summary.vram.empty())
                cell(16, part, t("Токены в KV-кэше"),
                     summary.tokens ? number(summary.tokens) : "—");
            else
                cell(16, part, "GPU",
                     summary.devices.empty() ? "—" : number(summary.devices.size()));
            cell(16 + part, part, t("Свободно"), planSize(summary.available));
            cell(16 + 2 * part, part, t("Веса в ОЗУ"), planSize(summary.pinned));
        }
        y += 70;
    }
    for (const auto& device : summary.devices) {
        if (visible(64)) {
            const float part = (span - 122) / 4;
            scene.box(left, y, span, 64, p.panel, 8);
            scene.text(left + 16, y + 23, 82, "GPU " + device.number, p.link, 14, true);
            cell(106, part, t("Веса"), planSize(device.weights));
            cell(106 + part, part, t("Состояние"), planSize(device.state));
            cell(106 + 2 * part, part, t("Рабочая память"), planSize(device.workspace));
            cell(106 + 3 * part, part, t("Кэш экспертов"), planSize(device.cache));
        }
        y += 70;
    }
    if (!running && quietPlan && planner.exitStatus) {
        const auto tip =
            t("Чтобы увидеть объёмы памяти, задайте --log-level info и повторите расчёт.");
        for (auto& line : wrapText(tip, span - 16, 13, false)) {
            if (visible(24)) scene.text(left + 4, y + 3, span - 12, line, p.muted, 13);
            y += 24;
        }
    }
    if (!planner.log.empty()) {
        if (visible(36)) {
            const auto label = t(failed ? "Подробности ошибки" : "Вывод сервера");
            glyphButton(
                left - 4, y, textWidth(label, 13, true) + 52,
                showPlanLog ? CUI_ICON_CHEVRON_DOWN : CUI_ICON_CHEVRON_RIGHT, label,
                [this] { showPlanLog = !showPlanLog; }, false, true);
            targets.back().id = "plan-details";
        }
        y += 42;
        if (showPlanLog) {
            // Keep the report readable in a narrow window and copy the original lines.
            auto lines         = split(planner.log, '\n');
            const size_t first = running && lines.size() > 8 ? lines.size() - 8 : 0;
            for (size_t i = first; i < lines.size(); ++i) {
                lines[i] = MemoryPlanSummary::plainLine(std::move(lines[i]));
                for (auto& row : wrapText(lines[i], span - 32, 13, false)) {
                    if (visible(21))
                        scene.text(left + 16, y, span - 32, std::move(row), p.text, 13);
                    y += 21;
                }
            }
        }
    }
    y += 18;
}

void App::sessionLog(const Args& a) {
    if (!server.active() && !planner.name.empty()) memoryReport();
    auto span    = right - left;
    auto section = [&](string title, string value, int limit) {
        if (visible(38) && !value.empty())
            glyphButton(
                right - 164, y, 164, CUI_ICON_COPY, t("Копировать"),
                [this, value] { copyText(value); }, false, true);
        heading(title);
        if (value.empty()) value = "—";
        auto lines   = split(value, '\n');
        size_t first = lines.size() > size_t(limit) ? lines.size() - limit : 0;
        float height = (lines.size() - first) * 22 + 22;
        if (visible(height)) scene.box(left, y, span, height, p.well, 7);
        y += 11;
        for (auto i = first; i < lines.size(); i++) {
            if (visible(22)) scene.text(left + 15, y, span - 30, lines[i], p.text, 13);
            y += 22;
        }
        y += 24;
    };
    if (visible(39))
        glyphButton(
            right - 224, y, 224, CUI_ICON_SLIDERS_HORIZONTAL, t("Настроить журнал"),
            [this] { editor("request-log-jsonl"); }, false, true);
    heading("Журнал запросов");
    auto file = get(a, "request-log-jsonl");
    if (visible(30))
        scene.text(left + 3, y, span - 6, file.empty() ? t("Файл JSONL не задан") : file, p.muted,
                   13);
    y += 32;
    if (!file.empty() && file == logPath) {
        auto localized = events;
        for (auto& line : localized) {
            auto end = line.find("   ·");
            line     = t(line.substr(0, end)) + (end == string::npos ? "" : line.substr(end));
        }
        section("Последние события", joinLines(localized), 8);
    }
    section("Журнал сервера", server.log, 16);
    Strings flags = {"ninfer-serve"};
    try {
        for (auto& arg : (server.active() ? server.effective : state.draft).argv(catalog, true)) {
            if (arg.starts_with("--"))
                flags.push_back(arg);
            else
                flags.back() += " " + arg;
        }
    } catch (const std::exception&) { flags = {t("Проверьте параметры запуска")}; }
    section(t(server.active() ? "Параметры запущенного сервера" : "Команда запуска"),
            joinLines(flags), int(flags.size()));
}

void App::monitorView() {
    const auto& s      = server.sample;
    const auto span    = right - left;
    const bool running = server.active();
    const bool waiting = s.phase == Sample::Phase::Starting || s.phase == Sample::Phase::Loading;
    const bool failed  = running ? !waiting && !s.healthy() : server.exitStatus.value_or(0) != 0;
    auto detail        = running ? profileTitle(server.name) : version;
    if (running) {
        auto model = s.model.empty() ? utf8(path(server.effective.model).filename()) : s.model;
        if (!model.empty()) detail += "   ·   " + model;
        if (!s.version.empty()) detail += "   ·   " + s.version;
    } else if (failed)
        detail += "   ·   " + t("Код выхода") + " " + std::to_string(*server.exitStatus);
    if (visible(66)) {
        const auto color = failed ? p.warning : s.healthy() ? p.green : p.link;
        const auto glyph = failed        ? CUI_ICON_TRIANGLE_ALERT
                           : s.healthy() ? CUI_ICON_ACTIVITY
                           : running     ? CUI_ICON_CLOCK
                                         : CUI_ICON_SERVER;
        scene.box(left, y, span, 66, p.panel, 9);
        scene.box(left + 14, y + 14, 38, 38, p.well, 10);
        scene.icon(left + 23, y + 23, glyph, color, 20);
        scene.text(left + 66, y + 11, span - 240, t(server.status()), color, 15, true);
        scene.text(left + 66, y + 35, span - 240, fit(detail, span - 240, 13), p.muted, 13);
        glyphButton(right - 156, y + 15, 140, CUI_ICON_TERMINAL, t("Журнал"),
                    [this] { diagnosticsTab(Tab::Log); });
    }
    y += 78;
    if (running && !s.healthy()) {
        auto step = [&](const string& label, const string& value, bool done, bool error) {
            if (visible(48)) {
                scene.box(left, y, span, 47, p.panel, 5);
                scene.icon(left + 18, y + 15,
                           done    ? CUI_ICON_CIRCLE_CHECK
                           : error ? CUI_ICON_CIRCLE_ALERT
                                   : CUI_ICON_CIRCLE,
                           done    ? p.green
                           : error ? p.warning
                                   : p.muted,
                           17);
                scene.text(left + 48, y + 15, span * .38f, t(label), p.text, 14, true);
                scene.endText(left + span * .48f, right - 18, y + 15,
                              fit(value, span * .52f - 20, 13), error ? p.warning : p.muted, 13);
            }
            y += 48;
        };
        bool bound   = s.phase != Sample::Phase::Starting &&
                       !(s.error && s.error->code == TransferError::Listener);
        auto address = listener(server.network);
        auto stats   = listener(server.network, true);
        if (address != stats) address += "   ·   " + stats;
        auto pid = server.pid();
        step("Процесс сервера",
             pid                   ? "PID " + std::to_string(pid)
             : server.cancelling() ? "—"
                                   : t("Запуск процесса…"),
             pid != 0, false);
        step("Адрес сервера", address, bound, failed && !bound);
        bool noLoad = s.phase == Sample::Phase::NoLoad;
        step("Готовность",
             noLoad  ? t("Готово")
             : bound ? t(server.status())
                     : "—",
             noLoad, failed && bound && !noLoad);
        y += 8;
    }
    if (running &&
        (s.phase == Sample::Phase::Loading || (s.error && s.phase != Sample::Phase::Starting))) {
        bool loading = s.phase == Sample::Phase::Loading;
        auto message =
            loading ? t("Модель загружается. Показатели появятся после запуска.")
            : s.error->code == 503 && s.phase == Sample::Phase::Unavailable && !s.version.empty()
                ? "HTTP 503 · " + t("Модель недоступна. Проверьте журнал.")
                : failureText(*s.error);
        for (auto& text : wrapText(message, span - 12, 13, false)) {
            if (visible(22))
                scene.text(left + 4, y + 3, span - 8, text, loading ? p.muted : p.warning, 13);
            y += 22;
        }
        y += 6;
    }
    if (!running || !s.healthy()) {
        auto lines = split(server.log, '\n');
        while (!lines.empty() && lines.back().empty()) lines.pop_back();
        if (lines.empty()) return;
        heading("Журнал сервера");
        auto count = std::min<size_t>(lines.size(), 6);
        if (visible(22 * count + 22)) scene.box(left, y, span, 22 * count + 22, p.well, 7);
        y += 11;
        for (auto i = lines.size() - count; i < lines.size(); ++i) {
            if (visible(22)) scene.text(left + 15, y, span - 30, lines[i], p.text, 13);
            y += 22;
        }
        y += 11;
        return;
    }
    if (s.phase == Sample::Phase::IdleRouter) {
        if (visible(32))
            scene.text(left + 4, y + 6, span - 8,
                       t("Роутер готов. Сейчас нет загруженных моделей."), p.muted, 14);
        y += 32;
        return;
    }
    auto pair = [&](const char* glyph, const string& title, string name, const string& reading,
                    double used, double limit, string other, const string& value, double count,
                    double max) {
        if (visible(111)) {
            scene.box(left, y, span, 111, p.panel, 9);
            scene.icon(left + 18, y + 15, glyph, p.link, 18);
            scene.text(left + 46, y + 14, span - 66, title, p.text, 15, true);
            float width = (span - 70) / 2;
            auto gauge  = [&](float x, const string& label, const string& text, double n,
                              double total, Ink color) {
                auto room = width - textWidth(text, 14, true) - 12;
                scene.text(x, y + 51, room, fit(label, room, 13), p.muted, 13);
                scene.endText(x, x + width, y + 49, text, p.text, 14, true);
                scene.box(x, y + 80, width, 8, p.well, 4);
                if (n > 0 && total > 0)
                    scene.box(x, y + 80, width * std::min(1., n / total), 8, color, 4);
            };
            gauge(left + 18, name, reading, used, limit, p.accent);
            gauge(right - width - 18, other, value, count, max, p.green);
        }
        y += 123;
    };
    if (s.running >= 0) {
        if (visible(129)) {
            const auto& history = server.rates;
            double peak = history.empty() ? -1 : *std::max_element(history.begin(), history.end());
            const auto speed = tokenRate(s.rate);
            const auto size  = std::min(24.f, std::floor(24.f * 208 / textWidth(speed, 24, true)));
            scene.box(left, y, span, 129, p.panel, 9);
            scene.icon(left + 18, y + 16, CUI_ICON_CHART_LINE, p.link, 18);
            scene.text(left + 46, y + 14, 192, t("Генерация"), p.text, 15, true);
            scene.text(left + 18, y + 47, 212, speed, p.text, size, true);
            scene.text(left + 18, y + 92, 212, t("Пик") + "   " + tokenRate(peak), p.muted, 13);
            const auto x = left + 239, width = right - x - 18;
            scene.text(x, y + 16, width, t("Последние 30 замеров"), p.muted, 13);
            const float stride = width / Server::historyLimit;
            for (size_t i = 0; i < Server::historyLimit; i++) {
                auto at = x + stride * i;
                scene.box(at, y + 106, stride - 3, 3, p.well, 1);
                size_t index = i + history.size();
                if (index < Server::historyLimit) continue;
                auto reading = history[index - Server::historyLimit];
                float height = peak > 0 ? std::max(3., 64 * reading / peak) : 3;
                bool over    = hover(at, y + 40, stride, 70);
                scene.box(at, y + 109 - height, stride - 3, height, over ? p.green : p.accent, 3);
                if (over)
                    scene.endText(x + width * .6f, right - 18, y + 16, tokenRate(reading), p.text,
                                  13, true);
            }
        }
        y += 141;
        pair(CUI_ICON_LAYERS, t("Запросы"), t("Занято мест"),
             number(s.running) + " / " + number(s.capacity), s.running, s.capacity, t("Очередь"),
             number(s.waiting) + " / " + number(s.queue), s.waiting, s.queue);
    }
    for (auto& [id, gpu] : s.gpus) {
        auto title = "GPU " + id;
        for (auto& device : hardware.devices)
            if (device.number() == id) title = device.label();
        pair(CUI_ICON_CPU, title, t("Нагрузка"),
             gpu.utilization < 0 ? "—" : formats.percent(uint64_t(gpu.utilization)),
             gpu.utilization, 100, "VRAM",
             gpu.used < 0 || gpu.total <= 0
                 ? "—"
                 : amount(uint64_t(gpu.used)) + " / " + amount(uint64_t(gpu.total)),
             gpu.used, gpu.total);
    }
    if (s.gpus.empty() && s.running >= 0) {
        if (visible(28))
            scene.text(left + 4, y + 4, span - 8, t("Данные GPU недоступны"), p.muted, 13);
        y += 28;
    }
}
} // namespace desktop
