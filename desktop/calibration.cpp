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
                 sendReport = false;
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
    for (auto& item : modes) {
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
            scene.text(left + 49, y + 9, room, t(item.name), selected ? p.link : p.text, 14, true);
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
    }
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
    bool blocked = server.active() || pending || task.valid() || prepared;
    std::error_code ec;
    bool setup = state.server.empty() || !fs::is_regular_file(calibrationTool(state.server), ec);
    bool badConfig = previewFailed;
    string reason  = running               ? t("В работе")
                     : !list.issue.empty() ? t(list.issue)
                     : badConfig           ? t("Проверьте файл настроек")
                     : setup               ? t("Утилита калибровки не установлена")
                     : blocked             ? t(server.active() ? "Сначала остановите сервер"
                                                               : "Дождитесь завершения обновления")
                     : !gpu                ? t("Видеокарта недоступна")
                                           : t("Для измерения освободите GPU");
    if (!gpu || blocked || badConfig || setup) sendReport = false;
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
                    require(!server.active() && !pending && !task.valid() && !prepared,
                            t("Сначала остановите сервер"));
                    auto& settings = draftSettings();
                    require(!previewFailed && findDevice(devices(), id),
                            t("Видеокарта недоступна"));
                    bool send   = sendReport;
                    sendReport  = false;
                    auto output = get(settings, "device-profile-path");
                    string info = label + "\n" + t("Для измерения освободите GPU") + "\n" +
                                  (output.empty() ? t("Кэш пользователя") : output);
                    if (send)
                        info += "\nhttps://ninfer-all.selit.ski/v1/ninfer/profiles\n" +
                                t("Отчёт содержит модель GPU, версии CUDA и результаты измерений. "
                                  "Согласие действует один раз.");
                    if (confirm(t("Разовая калибровка"), info,
                                t(send ? "Измерить и отправить отчёт" : "Только локально"))) {
                        calibrator.calibrate(state.server, id, send, output,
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
    if (ready) {
        scene.box(left + 2, y + 4, 18, 18, sendReport ? p.accent : p.muted, 4);
        if (sendReport)
            scene.icon(left + 4, y + 6, CUI_ICON_CHECK, p.onAccent, 14);
        else
            scene.box(left + 4, y + 6, 14, 14, p.back, 3);
        scene.text(left + 30, y + 4, span - 34, t("Отправить отчёт разработчику после измерения"),
                   p.text, 13);
        hit(left, y, span, 26, [this] { sendReport = !sendReport; }, "measure-send");
        y += 29;
    }
    if (calibrator.calibrating && !running) {
        auto code    = calibrator.calibrationExit;
        auto message = t(!code        ? "Калибровка остановлена"
                         : *code == 0 ? "Профиль сохранён"
                         : *code == 3 ? "Профиль сохранён, но отправить отчёт не удалось"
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
