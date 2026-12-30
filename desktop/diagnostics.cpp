#include "window.h"
#include <algorithm>
#include <chrono>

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
    require(!text.empty() && SDL_SetClipboardText(text.c_str()), SDL_GetError());
    toast(t("Скопировано"));
}

void App::diagnosticsTab(Tab which) {
    if (page != 4) nav(4);
    sendReport = false;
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

void App::checkRestart() const {
    if (server.launch.values.contains("config"))
        require(server.launch.resolve(catalog).effective.absolute(catalog) == server.effective,
                t("Файлы настроек изменились. Проверьте параметры и перезапустите сервер."));
}

void App::refreshViews(uint64_t now) {
    using namespace std::chrono_literals;
    if (now >= nextPreview && state.draft.values.contains("config")) {
        draftSettings();
        dirty = true;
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

void App::selectInterface(float anchor, size_t offset) {
    size_t count  = std::max(3, int((h - 56) / 36) - 1);
    auto snapshot = interfaces;
    auto limit    = std::min(snapshot.size(), offset + count);
    Strings labels;
    for (auto i = offset; i < limit; ++i) {
        auto& addr = snapshot.at(i);
        labels.push_back(fit(addr.name, 115, 14) + "   ·   " + addr.host);
    }
    if (snapshot.size() > count) labels.push_back(t("Ещё интерфейсы…"));
    menu(right - 535, anchor, 535, labels, [this, snapshot, offset, limit, anchor](int i) {
        auto n = offset + size_t(i);
        if (n == limit) {
            selectInterface(anchor, limit < interfaces.size() ? limit : 0);
            return;
        }
        interfaceHost = snapshot.at(n).host;
    });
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
        string source = server.active()
                            ? t("Текущий запуск") + "   ·   " + profileTitle(server.name)
                            : t("Предпросмотр");
        string info =
            bind.empty()
                ? t("Неверный адрес")
                : source + (server.active() ? "      " + t("Слушает") + "   " : "   ·   ") + bind;
        if (!get(a, "api-key").empty()) info += "     ·     " + t("Нужен ключ API");
        float room = wrap ? span - width - 32 : span - 23;
        scene.box(left + 3, y + 15, 8, 8,
                  bind.empty()      ? p.warning
                  : server.active() ? p.green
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
        auto placeholder = t("Метод, путь или название API");
        scene.text(left + 37, y + 9, searchWidth - 70,
                   fit(query.empty() ? placeholder : query, searchWidth - 72, 13),
                   query.empty() ? p.muted : p.text, 13);
        hit(
            left, y, searchWidth - (query.empty() ? 0 : 32), 35,
            [this, placeholder] {
                prompt(placeholder, query, t("Найти"), [this] {
                    query  = input;
                    scroll = destination = 0;
                });
            },
            "route-search");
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
            float col   = std::min(295.f, span * .295f);
            float start = method.empty() ? 44 : 79;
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
                        prompt(t(title), "", t("Копировать URL"), [this, url] {
                            auto text = routeUrl(url, input);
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
        row("", "OpenAI   ·   Chat & Responses", "/v1", "", false, "openai-base");
        row("", "Anthropic   ·   Messages", "", "", false, "anthropic-base");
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
            if (!query.empty() && !SDL_strcasestr((route.method + " " + route.pattern + " " + name +
                                                   " " + t(route.group))
                                                      .c_str(),
                                                  query.c_str()))
                continue;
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

void App::sessionLog(const Args& a) {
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
    auto& s     = server.sample;
    auto span   = right - left;
    auto status = t(!server.active() ? "Сервер остановлен"
                    : s.healthy      ? "Сервер запущен"
                                     : "Сервер запускается");
    line(status, server.active() ? profileTitle(server.name) + "   ·   " + s.version : version,
         t("Журнал"), [this] { diagnosticsTab(Tab::Log); });
    if (!server.active()) return;
    if (s.error) {
        if (visible(33))
            scene.text(left + 4, y + 6, span - 8, failureText(*s.error), p.warning, 13);
        y += 33;
    }
    auto bar = [&](string label, double count, double max, string reading, Ink color) {
        if (visible(56)) {
            scene.text(left, y + 4, span * .52f, label, p.text, 14, true);
            scene.endText(left + span * .52f, right, y + 4, reading, p.text, 14, true);
            scene.box(left, y + 31, span, 7, p.well, 3);
            if (count > 0 && max > 0)
                scene.box(left, y + 31, span * std::min(1., count / max), 7, color, 3);
        }
        y += 56;
    };
    if (s.running >= 0) {
        heading(t("Генерация") + "   ·   " + number(uint64_t(std::max(0., s.rate) + .5)) +
                " tok/s");
        bar(t("Занято мест"), s.running, s.capacity, number(s.running) + " / " + number(s.capacity),
            p.accent);
        bar(t("Очередь"), s.waiting, s.queue, number(s.waiting) + " / " + number(s.queue), p.link);
    }
    for (auto& [id, gpu] : s.gpus) {
        heading("GPU " + id);
        bar(t("Нагрузка"), gpu.utilization, 100,
            gpu.utilization < 0 ? "—" : number(uint64_t(gpu.utilization)) + " %", p.accent);
        bar("VRAM", gpu.used, gpu.total,
            gpu.used < 0 || gpu.total <= 0
                ? "—"
                : amount(uint64_t(gpu.used)) + " / " + amount(uint64_t(gpu.total)),
            p.green);
    }
}
} // namespace desktop
