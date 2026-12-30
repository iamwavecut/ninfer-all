#include "window.h"
#include <algorithm>
#include <chrono>

namespace desktop {
namespace {
struct Mode {
    const char *key, *name, *detail;
};

constexpr Mode modes[] = {
    {"auto", "Автоматически",
     "Проверяет GPU при запуске и уточняет настройки между запросами. Новый запрос может немного "
     "подождать."},
    {"startup", "Только при запуске",
     "Проверяет GPU перед первым запросом. Фоновые замеры и их сохранённые результаты отключены."},
    {"off", "Без измерений",
     "Сервер использует встроенные настройки вычислений. Сохранённые профили GPU не применяются."},
    {"calibrate", "Полная калибровка",
     "Перед каждым запуском сервер заново сравнивает все варианты вычислений. Запуск займёт больше "
     "времени."}};

// Put the device and version first. Keep each route's width bands together.
// The copy action and upload use the unmodified compact bytes from the utility.
Strings inspectReport(const string& data) {
    auto json = Json::parse(data);
    Strings lines{"{"};
    auto append = [&](const string& line) {
        // Leave room for the line number at the minimum window width.
        if (line.size() <= 42 || textWidth(line, 13) <= 620)
            lines.push_back(line);
        else
            for (auto& part : wrapText(line, 620, 13, false)) lines.push_back(std::move(part));
    };
    for (auto& [key, value] : json.items()) {
        if (!value.is_object()) append("  " + Json(key).dump() + ": " + value.dump() + ",");
    }
    for (string field : {"rates", "confirmations", "dependencies", "revisions", "routes"}) {
        lines.push_back("  " + Json(field).dump() + ": {");
        const auto& group = json.at(field);
        for (auto it = group.begin(); it != group.end(); ++it) {
            append("    " + Json(it.key()).dump() + ": " + it->dump() +
                   (std::next(it) == group.end() ? "" : ","));
        }
        lines.push_back(field == "routes" ? "  }" : "  },");
    }
    lines.push_back("}");
    return lines;
}

const Device* findDevice(const Inventory& list, const string& id) {
    for (auto& d : list.devices)
        if (d.number() == id) return &d;
    return nullptr;
}
} // namespace

string App::modeTitle(const string& key) const {
    for (auto& mode : modes)
        if (mode.key == key) return t(mode.name);
    return key;
}

void App::layoutModes() {
    for (const auto& mode : modes)
        if (serverHelp.listed("device-profile", mode.key))
            referenceModes.push_back(
                {mode.key, t(mode.name), wrapText(t(mode.detail), 460, 14, false)});
    for (const auto& key : catalog.options.at("device-profile").addedChoices)
        referenceModes.push_back(
            {key, key, wrapText(t("Параметр из справки установленного сервера"), 460, 14, false)});
}

void App::refreshDevices() {
    using namespace std::chrono_literals;
    if (deviceProbe.valid() && deviceProbe.wait_for(0ms) == std::future_status::ready) {
        hardware = deviceProbe.get();
        gpuCacheKey.clear();
        dirty = true;
    }
}

const Inventory& App::devices() {
    auto& args   = draftSettings();
    auto backend = get(args, "cuda-backend", "auto");
    auto key     = utf8(state.server) + "\n" + version + "\n" + backend;
    if (gpuCacheKey != key) {
        gpuCacheKey = key;
        compatible  = compatibleDevices(hardware, state.server, backend);
    }
    return compatible;
}

void App::deviceMenu(bool measurement, float anchor, size_t offset) {
    auto& list = devices();
    if (list.devices.empty() || previewFailed) {
        diagnosticsTab(Tab::GPU);
        return;
    }
    size_t count = std::max(3, int((h - 62) / 36) - 1);
    auto end     = std::min(list.devices.size(), offset + count);
    Strings labels, ids;
    for (size_t i = offset; i < end; ++i) {
        labels.push_back(list.devices[i].label());
        ids.push_back(list.devices[i].number());
    }
    if (list.devices.size() > count) labels.push_back(t("Ещё видеокарты…"));
    menu(measurement ? left : right - 530, anchor, 478, labels,
         [this, measurement, anchor, end, ids](int index) {
             if (size_t(index) == ids.size()) {
                 deviceMenu(measurement, anchor, end < devices().devices.size() ? end : 0);
                 return;
             }
             auto id = ids.at(index);
             require(findDevice(devices(), id), t("Видеокарта недоступна"));
             if (measurement) {
                 measureId  = id;
                 prepareReport = false;
             } else {
                 auto& args = state.draft.values;
                 if (args.contains("devices") || args.contains("copies")) {
                     if (!confirm(t("Видеокарта"), t("Заменить список видеокарт одной картой?"),
                                  t("Заменить")))
                         return;
                     args.erase("devices");
                     args.erase("copies");
                 }
                 args["device"] = id;
             }
         });
}

void App::deviceGroup(string key, float anchor, string selection, size_t offset) {
    auto& list = devices();
    if (list.devices.empty() || previewFailed) {
        diagnosticsTab(Tab::GPU);
        return;
    }
    const bool copies = key == "copies";
    unsigned common   = ~0u;
    Strings used;
    size_t groups = 1, width = 0;
    for (auto& group : split(selection, ';')) {
        width = 0;
        for (auto& id : split(group, ',')) {
            auto d = findDevice(list, id);
            require(d, t("Видеокарта недоступна"));
            common &= d->backends;
            used.push_back(id);
            ++width;
        }
    }
    groups += std::count(selection.begin(), selection.end(), ';');
    bool pendingCopy = selection.ends_with(';');
    if (pendingCopy) width = 0;
    Strings labels, actions;
    auto add = [&](string label, string token) {
        labels.push_back(label);
        actions.push_back(token);
    };
    Strings choices;
    for (auto& d : list.devices)
        if ((common & d.backends) &&
            (!copies || std::find(used.begin(), used.end(), d.number()) == used.end()))
            choices.push_back(d.number());
    if (width < 8) {
        size_t count = std::max(3, int((h - 62) / 36) - 4);
        for (size_t i = offset; i < std::min(offset + count, choices.size()); ++i) {
            auto& id = choices[i];
            add(findDevice(list, id)->label(), selection + (width ? "," : "") + id);
        }
        if (choices.size() > count) add(t("Ещё видеокарты…"), "more");
    }
    if (!selection.empty()) {
        if (copies && width && groups < 8 && !choices.empty())
            add(t("Новая копия модели"), selection + ";");
        add(t("Убрать последнюю") + "   ·   " + fit(selection, 260, 14), "undo");
        if (!copies || (groups > 1 && !pendingCopy))
            add(t("Применить список") + "   ·   " + fit(selection, 265, 14), "apply");
    }
    menu(right - 530, anchor, 478, labels,
         [this, key, anchor, selection, actions, offset, count = choices.size()](int i) {
             auto action = actions.at(i);
             if (action == "apply") {
                 auto& args = state.draft.values;
                 for (string other : {"device", "devices", "copies"})
                     if (other != key && args.contains(other)) {
                         if (!confirm(t("Видеокарта"),
                                      "--" + other + " → --" + key + " " + selection,
                                      t("Заменить")))
                             return;
                         break;
                     }
                 for (auto other : {"device", "devices", "copies"}) args.erase(other);
                 args[key] = selection;
             } else if (action == "more") {
                 auto next = offset + std::max(3, int((h - 62) / 36) - 4);
                 deviceGroup(key, anchor, selection, next < count ? next : 0);
             } else if (action == "undo") {
                 auto pos = selection.find_last_of(",;");
                 deviceGroup(key, anchor, pos == string::npos ? "" : selection.substr(0, pos));
             } else
                 deviceGroup(key, anchor, action);
         });
}

void App::gpuSetting(const string& key, float mid) {
    auto& args   = draftSettings();
    bool profile = key == "device-profile";
    string label;
    bool group = key == "devices" || key == "copies";
    if (previewFailed)
        label = t("Проверьте файл настроек");
    else if (group)
        label = args.contains(key) ? "GPU   ·   " + args.at(key) : t("Выбрать видеокарты");
    else if (profile)
        label = modeTitle(get(args, key, "auto"));
    else if (args.contains("devices") || args.contains("copies"))
        label = t("Несколько видеокарт") + "   ·   " + get(args, "devices", get(args, "copies"));
    else {
        auto id    = get(args, "device", "0");
        auto& list = devices();
        auto gpu   = findDevice(list, id);
        label      = gpu                  ? gpu->label()
                     : list.issue.empty() ? "GPU " + id + "   ·   " + t("Видеокарта недоступна")
                                          : t(list.issue);
    }
    float width = std::min(356.f, (right - left) * .45f);
    float x     = right - width - 52;
    if (!profile && devices().devices.empty()) {
        if (expert || page == 1)
            scene.text(x, mid - 20, width, fit(t(devices().issue), width - 2, 12), p.muted, 12);
        float pos = mid + (expert || page == 1 ? 3 : -8);
        scene.endText(x, right - 74, pos, t("Диагностика") + " GPU", p.link, 13, true);
        scene.icon(right - 67, pos + 2, CUI_ICON_ARROW_RIGHT, p.link, 14);
        hit(x, mid - 20, width, 40, [this] { diagnosticsTab(Tab::GPU); }, key);
        return;
    }
    scene.box(x, mid - 18, width, 36, hover(x, mid - 18, width, 36) ? p.tint : p.raised, 7);
    scene.text(x + 12, mid - 9, width - 42, fit(label, width - 44, 13, true), p.text, 13, true);
    scene.icon(x + width - 24, mid - 7, profile ? CUI_ICON_ARROW_RIGHT : CUI_ICON_CHEVRON_DOWN,
               p.link, 14);
    hit(
        x, mid - 18, width, 36,
        [this, profile, mid, group, key] {
            if (group)
                deviceGroup(key, mid + 23);
            else if (profile)
                diagnosticsTab(Tab::GPU);
            else
                deviceMenu(false, mid + 23);
        },
        key);
}

void App::reviewCalibration() {
    auto& report    = calibrator.report;
    const auto span = right - left;
    if (!reportLines.empty()) {
        glyphButton(
            left, top, 175, CUI_ICON_ARROW_LEFT, t("К отчёту"),
            [this] {
                reportLines.clear();
                focus  = -1;
                scroll = destination = 0;
            },
            false, true);
        targets.back().id = "report-back";
        scene.text(left + 196, top + 9, span - 407,
                   "ninfer.calibration-report   ·   v" +
                       std::to_string(ninfer::calibrate::report_version),
                   p.muted, 13, true);
        glyphButton(
            right - 205, top, 205, CUI_ICON_COPY, t("Копировать") + " JSON",
            [this] { copyText(calibrator.report.json()); }, false, true);
        targets.back().id = "report-copy";
        top += 46;
        scene.clip(top, bottom);
        scene.box(left, top, span, bottom - top, p.panel, 8);
        y         = top + 12 - scroll;
        int first = std::max(0, int((scene.top - y) / 20));
        int end   = std::min(int(reportLines.size()), int((bottom - y) / 20) + 1);
        for (int i = first; i < end; ++i) {
            float pos = y + i * 20;
            scene.endText(left + 3, left + 63, pos, number(i + 1), p.muted, 12);
            scene.text(left + 85, pos, span - 99, reportLines[i], p.text, 13);
        }
        y += reportLines.size() * 20 + 12;
        return;
    }
    const auto address = CalibrationReport::destination();
    const auto disclosure =
        t("Разработчик сможет использовать результаты для встроенных профилей GPU.");
    const auto privacy = t("В отчёте нет UUID, путей и запросов. Сервис использует IP-адрес для "
                           "ограничения частоты отправки.");
    auto paragraph     = [&](const string& text, Ink ink) {
        for (auto& line : wrapText(text, span - 8, 14, false)) {
            if (visible(21)) scene.text(left + 2, y, span - 4, line, ink, 14);
            y += 21;
        }
    };
    if (visible(38)) {
        scene.icon(left + 2, y + 9, CUI_ICON_CIRCLE_CHECK, p.green, 17);
        scene.text(left + 27, y + 9, span - 30, t("Профиль сохранён на компьютере"), p.green, 14,
                   true);
    }
    y += 40;
    if (visible(106)) {
        scene.box(left, y, span, 106, p.panel, 8);
        scene.icon(left + 16, y + 14, CUI_ICON_FILE_TEXT, p.link, 18);
        scene.text(left + 42, y + 14, span - 58, fit(calibrationLabel, span - 60, 15, true), p.text,
                   15, true);
        float x = left + 17, col = (span - 34) / 3;
        auto metric = [&](const string& key, const string& value) {
            scene.text(x, y + 45, col - 6, key, p.muted, 13);
            scene.text(x, y + 66, col - 6, value, p.text, 17, true);
            x += col;
        };
        metric("VRAM", amount(report.memory << 20));
        metric(t("Измерено настроек"), number(report.routes));
        metric(t("Размер отчёта"), amount(report.json().size()));
    }
    y += 118;
    heading("Отчёт разработчику");
    scene.icon(left + 2, y + 2, CUI_ICON_LOCK, p.link, 15);
    scene.text(left + 25, y, span - 25, address, p.text, 14, true);
    y += 29;
    paragraph(disclosure, p.text);
    paragraph(t("В отчёт входят характеристики GPU, версии CUDA и NInfer-all, замеры и выбранные "
                "алгоритмы."),
              p.text);
    y += 5;
    paragraph(privacy, p.muted);
    y += 14;
    if (report.failure) {
        paragraph(t("Получение отчёта не подтверждено"), p.warning);
        paragraph(failureText(*report.failure), p.warning);
        y += 9;
    }
    if (visible(34)) {
        auto label              = t("Показать JSON");
        const auto inspectWidth = textWidth(label, 13, true) + 52;
        glyphButton(
            left, y, inspectWidth, CUI_ICON_CODE, label,
            [this] {
                reportLines = inspectReport(calibrator.report.json());
                scroll = destination = 0;
                focus                = -1;
            },
            false, true);
        targets.back().id = "report-json";
        if (report.busy()) {
            scene.endText(left + inspectWidth, right, y + 9, t("Отправка отчёта…"), p.link, 14);
        } else {
            auto send  = t(report.failure ? "Повторить отправку" : "Отправить отчёт");
            auto local = t(report.failure ? "Завершить без повтора" : "Оставить на компьютере");
            float sendWidth  = textWidth(send, 13, true) + 52;
            float localWidth = textWidth(local, 13, true) + 30;
            button(right - sendWidth - 10 - localWidth, y, localWidth, local, [this] {
                calibrator.report.discard();
                reportLines.clear();
                scroll = destination = 0;
                toast(t("Профиль сохранён на компьютере"));
            });
            targets.back().id = "report-discard";
            glyphButton(
                right - sendWidth, y, sendWidth, CUI_ICON_SEND, send,
                [this, address, disclosure, privacy, send] {
                    if (confirm(t("Отчёт разработчику"),
                                calibrationLabel + "\n" + address + "\n\n" + disclosure + "\n" +
                                    privacy,
                                send))
                        calibrator.report.send();
                },
                true);
            targets.back().id = "report-submit";
        }
    }
    y += 48;
}

void App::calibration() {
    auto& args    = draftSettings();
    auto mode     = get(args, "device-profile", "auto");
    auto& values  = state.draft.values;
    bool pinned   = values.contains("device-profile");
    float span    = right - left;
    string source = t(pinned                            ? "Задано вручную"
                      : args.contains("device-profile") ? "Из файла настроек"
                                                        : "По умолчанию");
    if (previewFailed)
        source = t("Проверьте файл настроек");
    else if (server.active())
        source = t("Сейчас") + "   ·   " + modeTitle(get(server.network, "device-profile", "auto"));
    if (visible(42)) {
        float gap = pinned ? 162 : 0;
        scene.endText(left + 268, right - gap, y + 10, source, p.muted, 13);
        if (pinned && visible(34)) {
            glyphButton(
                right - 150, y, 150, CUI_ICON_ROTATE_CCW, t("Сбросить"),
                [this] { state.draft.values.erase("device-profile"); }, false, true);
            targets.back().id = "mode-reset";
        }
    }
    heading("При запуске сервера");
    auto drawMode = [&](const Mode& item) {
        if (!serverHelp.listed("device-profile", item.key)) return;
        bool selected = !previewFailed && mode == item.key;
        auto detail   = t(item.detail);
        float room    = span - 70;
        Strings lines;
        while (textWidth(detail, 13) > room) {
            size_t cut = 0, space = 0;
            while (cut < detail.size()) {
                auto next = cut + 1;
                while (next < detail.size() && (detail[next] & 0xc0) == 0x80) ++next;
                if (textWidth(detail.substr(0, next), 13) > room) break;
                if (detail[cut] == ' ') space = cut;
                cut = next;
            }
            if (!cut) break;
            if (space > cut / 2) cut = space;
            lines.push_back(detail.substr(0, cut));
            detail.erase(0, cut + (detail[cut] == ' '));
        }
        lines.push_back(detail);
        float height = 43 + 19 * lines.size();
        if (visible(height)) {
            bool over = hover(left, y, span, height);
            scene.box(left, y, span, height, selected ? p.tint : over ? p.raised : p.panel, 7);
            float cy = y + height / 2;
            scene.box(left + 17, cy - 9, 18, 18, selected ? p.accent : p.muted, 9);
            scene.box(left + (selected ? 22 : 19), cy - (selected ? 4 : 7), selected ? 8 : 14,
                      selected ? 8 : 14,
                      selected ? p.onAccent
                      : over   ? p.raised
                               : p.panel,
                      7);
            scene.text(left + 49, y + 9, room, item.name ? t(item.name) : string(item.key),
                       selected ? p.link : p.text, 14, true);
            float ly = y + 32;
            for (auto& text : lines) {
                scene.text(left + 49, ly, room + 2, text, p.muted, 13);
                ly += 19;
            }
            hit(
                left, y, span, height,
                [this, key = string(item.key)] { state.draft.values["device-profile"] = key; },
                "mode-" + string(item.key));
        }
        y += height + 3;
    };
    for (const auto& item : modes) drawMode(item);
    for (const auto& key : catalog.options.at("device-profile").addedChoices)
        drawMode({key.c_str(), nullptr, "Параметр из справки установленного сервера"});
    y += 7;
    heading("Разовая калибровка");
    scene.text(left + 2, y, span - 4,
               t("Проверяет одну видеокарту и сохраняет результаты. Режим запуска не изменится."),
               p.muted, 13);
    y += 28;
    auto& list = devices();
    auto id    = measureId.empty() ? get(args, "device", "0") : measureId;
    auto gpu   = findDevice(list, id);
    if (!gpu && !list.devices.empty() && measureId.empty()) gpu = &list.devices.front();
    bool running = calibrator.active();
    bool blocked = server.active() || planner.active() || pending || task.valid() || prepared;
    std::error_code ec;
    bool setup = state.server.empty() || !fs::is_regular_file(calibrationTool(state.server), ec);
    bool badConfig = previewFailed;
    string reason  = running               ? t("В работе")
                     : !list.issue.empty() ? t(list.issue)
                     : badConfig           ? t("Проверьте файл настроек")
                     : setup               ? t("Утилита калибровки не установлена")
                     : planner.active()    ? t("Идёт расчёт памяти")
                     : blocked             ? t(server.active() ? "Сначала остановите сервер"
                                                               : "Дождитесь завершения обновления")
                     : !gpu                ? t("Видеокарта недоступна")
                                           : t("Для измерения освободите GPU");
    if (!gpu || blocked || badConfig || setup || !serverHelp.reportPreview) prepareReport = false;
    bool ready = !running && !blocked && gpu && !setup && !badConfig;
    if (!list.devices.empty() || running) {
        float width = std::clamp(span * .46f, 322.f, 440.f);
        scene.box(left, y, width, 37, p.panel, 7);
        auto label = running ? calibrationLabel : gpu ? gpu->label() : t("Видеокарта недоступна");
        scene.text(left + 14, y + 10, width - 50, fit(label, width - 51, 14, true), p.text, 14,
                   true);
        if (!running) {
            scene.icon(left + width - 27, y + 12, CUI_ICON_CHEVRON_DOWN, p.link, 14);
            hit(
                left, y, width, 37, [this, anchor = y + 42] { deviceMenu(true, anchor); },
                "measure-device");
        }
        if (running)
            button(right - 190, y + 1, 190, t("Остановить"), [this] {
                if (confirm("ninfer-calibrate", t("Остановить профилирование?"), t("Остановить")))
                    calibrator.stop();
            });
        else if (ready && visible(34)) {
            button(
                right - 208, y + 1, 208, t("Начать калибровку"),
                [this, id = gpu->number(), label = gpu->label()] {
                    checkRecovery();
                    require(!server.active() && !pending && !task.valid() && !prepared,
                            t("Сначала остановите сервер"));
                    auto& settings = draftSettings();
                    require(!previewFailed && findDevice(devices(), id),
                            t("Видеокарта недоступна"));
                    bool preview  = prepareReport && serverHelp.reportPreview;
                    prepareReport = false;
                    auto output = get(settings, "device-profile-path");
                    string info = label + "\n" + t("Для измерения освободите GPU") + "\n" +
                                  (output.empty() ? t("Кэш пользователя") : output);
                    if (preview) info += "\n" + t("Отчёт можно будет проверить до отправки.");
                    if (confirm(t("Разовая калибровка"), info, t("Начать калибровку"))) {
                        calibrator.calibrate(state.server, id, preview, output,
                                             get(settings, "cuda-backend", "auto"));
                        calibrationLabel = label;
                    }
                },
                true);
            targets.back().id = "measure-start";
        }
        y += 44;
    }
    scene.text(left + 2, y + 5, span - 5, reason, ready || running ? p.muted : p.warning, 13, true);
    y += 28;
    if (ready && !serverHelp.reportPreview) {
        for (auto& line :
             wrapText(t("Для предпросмотра отчёта нужен сервер с поддержкой --print-report."),
                      span - 8, 13, false)) {
            if (visible(20)) scene.text(left + 2, y + 4, span - 6, line, p.muted, 13);
            y += 20;
        }
    } else if (ready) {
        scene.box(left + 2, y + 4, 18, 18, prepareReport ? p.accent : p.muted, 4);
        if (prepareReport)
            scene.icon(left + 4, y + 6, CUI_ICON_CHECK, p.onAccent, 14);
        else
            scene.box(left + 4, y + 6, 14, 14, p.back, 3);
        scene.text(left + 30, y + 4, span - 34, t("Подготовить отчёт для просмотра без отправки"),
                   p.text, 13);
        hit(left, y, span, 26, [this] { prepareReport = !prepareReport; }, "measure-preview");
        y += 29;
    }
    if (calibrator.calibrating && !running) {
        auto code    = calibrator.exitStatus;
        auto message = t(!code                        ? "Калибровка остановлена"
                         : calibrator.report.accepted ? "Отчёт принят"
                         : *code == 0                 ? "Профиль сохранён"
                         : *code == 3 ? "Профиль сохранён, но подготовить отчёт не удалось"
                                      : "Не удалось выполнить калибровку");
        scene.text(left + 2, y + 4, span - 4,
                   fit(calibrationLabel + "   ·   " + message, span - 6, 13, true),
                   code && *code == 0 ? p.green : p.warning, 13, true);
        y += 27;
    }
    auto destination = get(args, "device-profile-path", t("Кэш пользователя"));
    scene.text(left + 2, y + 4, span - 4,
               fit(t("Файл профиля GPU") + "   ·   " + destination, span - 6, 13), p.muted, 13);
    y += 29;
}
} // namespace desktop
