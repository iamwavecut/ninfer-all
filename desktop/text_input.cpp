#include "text_input.h"
#include "window.h"
#include <algorithm>
#include <cmath>
#include <climits>
#include <memory>

namespace desktop {
namespace {
extern "C" size_t desktop_text_stops(const char*, bool, size_t*);

std::vector<size_t> boundaries(const string& value, bool words = false) {
    std::vector<size_t> result(value.size() + 1);
    auto n = desktop_text_stops(value.c_str(), words, result.data());
    require(n && result[n - 1] == value.size(), "Invalid UTF-8");
    result.resize(n);
    return result;
}

size_t character(const string& text, int offset) {
    if (offset < 0) return text.size();
    size_t pos = 0;
    while (pos < text.size() && offset-- > 0) {
        ++pos;
        while (pos < text.size() && (text[pos] & 0xc0) == 0x80) ++pos;
    }
    return pos;
}
} // namespace

// Reserve most of the available space for the filename or final folder.
// Never split a grapheme, even when a single path component is too wide.
string fitPath(const string& path, float width, float size, bool bold) {
    auto fits = [&](const string& text) { return textWidth(text, size, bold) <= width; };
    if (path.empty() || fits(path)) return path;
    if (!fits("…")) return {};
    const auto stops = boundaries(path);
    const auto count = stops.size() - 1;
    auto join        = [&](size_t head, size_t tail) {
        return path.substr(0, stops[head]) + "…" + path.substr(stops[tail]);
    };
    size_t keep = 0, upper = count;
    while (keep + 1 < upper) {
        const auto n = (keep + upper) / 2;
        if (fits(join(n / 3, count - (n - n / 3))))
            keep = n;
        else
            upper = n;
    }
    const auto head = keep / 3, tail = count - (keep - head);
    // Prefer a complete directory on either side of the ellipsis.
    auto separator = [&](size_t i) { return path[stops[i]] == '/' || path[stops[i]] == '\\'; };
    auto left = head, right = tail;
    while (left && !separator(left - 1)) --left;
    if (left * 2 < head) left = head;
    // Snapping the prefix to a directory can free enough space for
    // the whole parent of the last component.
    auto parent = tail;
    while (parent > left && parent < count && !separator(parent)) --parent;
    while (right < count && !separator(right)) ++right;
    const bool last = right + 1 >= count;
    if (parent > left && parent < count) {
        auto expanded = join(left, parent);
        if (fits(expanded)) return expanded;
        // A wide filename has priority over the middle directories.
        if (last) {
            size_t prefix = 0, end = left;
            while (prefix + 1 < end) {
                const auto n = (prefix + end) / 2;
                if (fits(join(n, parent)))
                    prefix = n;
                else
                    end = n;
            }
            if (prefix) {
                auto i = prefix;
                while (i && !separator(i - 1)) --i;
                return join(i > 1 ? i : prefix, parent);
            }
        }
    }
    if (last) right = tail;
    auto result = join(left, right);
    return fits(result) ? result : join(head, tail);
}

void TextField::reset(string value, bool select, bool hidden) {
    stops = boundaries(value);
    state = {std::move(value), select ? 0 : count(), count()};
    undo.clear();
    redo.clear();
    composition.clear();
    password = hidden;
    tracking = false;
    first    = 0;
    positions.clear();
}

void TextField::focus(SDL_Window* window, bool active) const {
    // XIM can show the unmasked keystrokes in its external candidate window
    // even when SDL's hidden-password property is set.
    const bool input = active && !password;
    if (input == SDL_TextInputActive(window)) return;
    if (input)
        SDL_StartTextInput(window);
    else
        SDL_StopTextInput(window);
}

void TextField::cancelComposition(SDL_Window* window) {
    if (!composing()) return;
    composition.clear();
    positions.clear();
    SDL_ClearComposition(window);
}

void TextField::compose(const SDL_TextEditingEvent& edit) {
    tracking = false;
    positions.clear();
    composition = edit.text ? edit.text : "";
    if (composition.empty()) return;
    auto cuts     = boundaries(composition);
    auto position = [&](int n) {
        return size_t(std::lower_bound(cuts.begin(), cuts.end(), character(composition, n)) -
                      cuts.begin());
    };
    composingAt  = position(edit.start);
    composingEnd = edit.start >= 0 && edit.length > 0 && edit.length <= INT_MAX - edit.start
                       ? position(edit.start + edit.length)
                       : composingAt;
}

size_t TextField::index(size_t byte) const {
    return std::lower_bound(stops.begin(), stops.end(), byte) - stops.begin();
}

void TextField::move(size_t position, bool extend) {
    state.caret = std::min(position, count());
    if (!extend) state.anchor = state.caret;
}

size_t TextField::word(bool forward) const {
    if (password) return forward ? count() : 0;
    const auto parts = boundaries(text(), true);
    auto space       = [&](size_t byte) {
        return byte < text().size() && SDL_isspace(static_cast<unsigned char>(text()[byte]));
    };
    auto it = std::lower_bound(parts.begin(), parts.end(), stops[state.caret]);
    if (forward) {
        if (*it == stops[state.caret] && *it < text().size()) ++it;
        while (space(*it)) ++it;
    } else {
        if (it != parts.begin()) --it;
        while (it != parts.begin() && space(*it)) --it;
    }
    return index(*it);
}

void TextField::replace(const string& value) {
    replaceRange(std::min(state.anchor, state.caret), std::max(state.anchor, state.caret), value);
}

void TextField::replaceRange(size_t a, size_t b, const string& value) {
    composition.clear();
    tracking = false;
    if (a == b && value.empty()) return;
    auto next = text();
    next.replace(stops[a], stops[b] - stops[a], value);
    auto cuts       = boundaries(next);
    const auto byte = stops[a] + value.size();
    // Bound the history of large argument lists. Never copy session keys to it.
    if (!password && text().size() <= 65536 && next.size() <= 65536) {
        if (undo.size() >= 32) undo.erase(undo.begin());
        undo.push_back(std::move(state));
    } else {
        undo.clear();
    }
    redo.clear();
    state.value = std::move(next);
    stops       = std::move(cuts);
    move(index(byte), false);
    positions.clear();
}

void TextField::restore(bool backwards) {
    auto& from = backwards ? undo : redo;
    if (from.empty()) return;
    auto& into = backwards ? redo : undo;
    into.push_back(std::move(state));
    state = std::move(from.back());
    from.pop_back();
    stops = boundaries(text());
    positions.clear();
}

void TextField::selectBytes(size_t begin, size_t end) {
    tracking = false;
    move(index(begin), false);
    move(index(end), true);
}

void TextField::selectAll() {
    tracking     = false;
    state.anchor = 0;
    state.caret  = count();
}

bool TextField::key(const SDL_KeyboardEvent& e, bool readOnly) {
    const auto key     = e.key;
    const bool shift   = e.mod & SDL_KMOD_SHIFT;
    const bool command = (e.mod & (SDL_KMOD_CTRL | SDL_KMOD_GUI)) && !(e.mod & SDL_KMOD_ALT);
    if (readOnly && key != SDLK_HOME && key != SDLK_END && key != SDLK_LEFT && key != SDLK_RIGHT &&
        !(command && (key == SDLK_A || key == SDLK_C || key == SDLK_INSERT)))
        return false;
    bool byWord = e.mod & SDL_KMOD_CTRL;
#ifdef __APPLE__
    byWord = byWord || (e.mod & SDL_KMOD_ALT);
#endif
    const bool selected = state.anchor != state.caret;
    if (key == SDLK_HOME || key == SDLK_END) {
        move(key == SDLK_HOME ? 0 : count(), shift);
    } else if (key == SDLK_LEFT || key == SDLK_RIGHT || (key == SDLK_DELETE && !shift) ||
               key == SDLK_BACKSPACE) {
        const bool right = key == SDLK_RIGHT || key == SDLK_DELETE;
        const bool erase = key == SDLK_BACKSPACE || key == SDLK_DELETE;
        if (erase && selected) {
            replace("");
        } else if (selected && !shift) {
            move(right ? std::max(state.anchor, state.caret) : std::min(state.anchor, state.caret),
                 false);
        } else {
            auto next = right         ? std::min(state.caret + 1, count())
                        : state.caret ? state.caret - 1
                                      : 0;
            if (byWord) next = word(right);
#ifdef __APPLE__
            if (e.mod & SDL_KMOD_GUI) next = right ? count() : 0;
#endif
            if (erase)
                replaceRange(std::min(state.caret, next), std::max(state.caret, next), "");
            else
                move(next, shift);
        }
    } else if (command && key == SDLK_A) {
        selectAll();
    } else if ((command && (key == SDLK_C || key == SDLK_X || key == SDLK_INSERT)) ||
               (shift && key == SDLK_DELETE)) {
        if (selected && !password) {
            auto [a, b] = std::minmax(state.anchor, state.caret);
            if (SDL_SetClipboardText(text().substr(stops[a], stops[b] - stops[a]).c_str()) &&
                (key == SDLK_X || key == SDLK_DELETE))
                replace("");
        }
    } else if ((command && key == SDLK_V) || (shift && key == SDLK_INSERT)) {
        std::unique_ptr<char, decltype(&SDL_free)> value(SDL_GetClipboardText(), SDL_free);
        if (value && *value) replace(value.get());
    } else if (command && (key == SDLK_Z || key == SDLK_Y)) {
        restore(key == SDLK_Z && !shift);
    } else if (password && !command && !(e.mod & (SDL_KMOD_GUI | SDL_KMOD_LALT))) {
        // Direct layout keys only. Paste accepts text that needs an input method.
        auto symbol = SDL_GetKeyFromScancode(e.scancode, e.mod, false);
        if (key >= SDLK_KP_DIVIDE && key <= SDLK_KP_PERIOD && key != SDLK_KP_ENTER)
            symbol = "/*-+ 1234567890."[key - SDLK_KP_DIVIDE];
        if (symbol < 32 || (symbol >= 127 && symbol < 160) || symbol > 0x10ffff ||
            (symbol >= 0xd800 && symbol <= 0xdfff))
            return false;
        char utf8[5]{};
        SDL_UCS4ToUTF8(symbol, utf8);
        replace(utf8);
    } else {
        return false;
    }
    return true;
}

size_t TextField::locate(float x) const {
    if (positions.empty()) return state.caret;
    auto at = std::lower_bound(positions.begin(), positions.end(), x);
    if (at == positions.end() || (at != positions.begin() && *at - x > x - at[-1])) --at;
    return std::min(count(), first + size_t(at - positions.begin()));
}

void TextField::press(float x, int clicks, bool extend) {
    move(locate(x), extend);
    tracking = clicks < 2;
    if (tracking) return;
    if (clicks > 2 || password || !count()) {
        selectAll();
        return;
    }
    auto parts = boundaries(text(), true);
    auto end =
        std::upper_bound(parts.begin(), parts.end(), stops[std::min(state.caret, count() - 1)]);
    state.anchor = index(end[-1]);
    state.caret  = index(*end);
}

void TextField::drag(float x) {
    if (!tracking || positions.empty()) return;
    if (x < positions.front() && first)
        move(first - 1, true);
    else if (x > positions.back())
        move(first + positions.size(), true);
    else
        move(locate(x), true);
}

void TextField::layout(const string& shown, const std::vector<size_t>& offsets, size_t caret,
                       const Display* display, bool japanese, float x, float width, float size,
                       bool label) {
    auto measure = [&](size_t a, size_t b) {
        if (a == b) return 0.f;
        auto s = shown.substr(offsets[a], offsets[b] - offsets[a]);
        return display ? display->advance(s, size, japanese, label) : textWidth(s, size, label);
    };
    // Only measure a window around the caret, even for long pasted paths.
    // The start and end are always grapheme boundaries.
    const auto n       = offsets.size() - 1;
    const auto room    = label ? width : width - 4;
    const size_t limit = std::max(1.f, width);
    const bool cpu     = display && display->usesCpuFont(japanese);
    // A redraw or selection change can reuse the shaped prefix widths.
    if (positions.empty() || x != measuredX || width != measuredWidth || size != measuredSize ||
        japanese != measuredJapanese || cpu != measuredCPU || caret < first ||
        caret - first >= positions.size()) {
        measuredX           = x;
        measuredWidth       = width;
        measuredSize        = size;
        measuredJapanese    = japanese;
        measuredCPU         = cpu;
        first               = std::clamp(first, caret > limit ? caret - limit : 0, caret);
        const bool overflow = measure(first, caret) > room;
        if (overflow || (first && n - first <= limit && measure(first, n) <= room)) {
            const auto target = overflow ? caret : n;
            auto low          = target > limit ? target - limit : 0;
            auto high         = caret;
            while (low < high) {
                auto mid = low + (high - low) / 2;
                if (measure(mid, target) <= room)
                    high = mid;
                else
                    low = mid + 1;
            }
            first = low;
        }
        positions.assign(1, x);
        for (auto i = first + 1; i <= n && i - first <= limit; ++i) {
            auto advance = measure(first, i);
            if (advance > room) break;
            positions.push_back(std::max(positions.back(), x + advance));
        }
        if (label) {
            const float shift = x + width - positions.back();
            for (float& edge : positions) edge += shift;
        }
    }
}

// Keep a single shaped run so the selected digits do not change position.
float TextField::drawLabel(Scene& scene, const Palette& p, const Display* display, float x, float y,
                           float width, bool active) {
    constexpr float size = 14;
    layout(text(), stops, state.caret, display, scene.japanese, x, width, size, true);
    const auto last = first + positions.size() - 1;
    if (active) {
        const float anchor = positions[std::clamp(state.anchor, first, last) - first];
        const float caret  = positions[std::clamp(state.caret, first, last) - first];
        if (anchor == caret)
            scene.box(caret, y - 1, 1.5f, size + 5, p.link, 1);
        else
            scene.box(std::min(anchor, caret), y - 2, std::abs(caret - anchor), size + 7,
                      p.selection, 2);
    }
    if (first) scene.icon(x - 11, y + 4, CUI_ICON_CHEVRON_LEFT, p.muted, 10);
    if (last < count()) scene.icon(x + width, y + 4, CUI_ICON_CHEVRON_RIGHT, p.muted, 10);
    scene.endText(x, x + width, y, text().substr(stops[first], stops[last] - stops[first]), p.text,
                  size, true);
    return positions.front();
}

void TextField::draw(Scene& scene, const Palette& p, SDL_Window* window, const Display* display,
                     float x, float y, float width, float size, bool focused, const string& hint) {
    focus(window, focused);
    // Preedit temporarily replaces the selection on screen. Only a text
    // input event commits it to the value that filters and validators see.
    const size_t start = std::min(state.caret, state.anchor);
    const size_t end   = std::max(state.caret, state.anchor);
    // Keep the active edge of the preedit range in view. XIM positions
    // the candidate panel from the caret updates during composition.
    const size_t caret = composing() ? start + composingEnd : state.caret;
    string shown;
    std::vector<size_t> offsets{0};
    auto append = [&](const string& value, const auto& cuts, size_t a, size_t b) {
        for (auto i = a; i < b; ++i) {
            if (password)
                shown += "•";
            else if (value[cuts[i]] == '\n' || value[cuts[i]] == '\r')
                shown += ";";
            else
                shown.append(value, cuts[i], cuts[i + 1] - cuts[i]);
            offsets.push_back(shown.size());
        }
    };
    append(text(), stops, 0, start);
    if (composing()) {
        auto parts = boundaries(composition);
        append(composition, parts, 0, parts.size() - 1);
    } else
        append(text(), stops, start, end);
    const size_t spanEnd = offsets.size() - 1;
    append(text(), stops, end, count());
    auto slice = [&](size_t a, size_t b) {
        return shown.substr(offsets[a], offsets[b] - offsets[a]);
    };
    layout(shown, offsets, caret, display, scene.japanese, x, width, size, false);
    const auto n      = offsets.size() - 1;
    const size_t last = first + positions.size() - 1;
    auto edge         = [&](size_t i) { return positions[std::clamp(i, first, last) - first]; };
    auto run          = [&](size_t a, size_t b, Ink color) {
        if (a < b) scene.text(edge(a), y, x + width - edge(a), slice(a, b), color, size);
    };
    auto a = std::clamp(composing() ? start + composingAt : start, first, last);
    auto b = std::clamp(composing() ? caret : end, first, last);
    if (first) scene.icon(x - 11, y + 4, CUI_ICON_CHEVRON_LEFT, p.muted, 10);
    if (last < n) scene.icon(x + width - 1, y + 4, CUI_ICON_CHEVRON_RIGHT, p.muted, 10);
    if (!n && !hint.empty())
        scene.text(x + 3, y, width - 3, fit(hint, width - 3, size), p.muted, size);
    if (focused && a < b) {
        scene.box(edge(a) - 1, y - 4, edge(b) - edge(a) + 2, size + 11, p.accent, 3);
        run(first, a, p.text);
        run(a, b, p.onAccent);
        run(b, last, p.text);
    } else
        run(first, last, p.text);
    if (!focused) return;
    if (composing() && edge(spanEnd) > edge(start))
        scene.box(edge(start), y + size + 3, edge(spanEnd) - edge(start), 2, p.link, 1);
    if (a == b) scene.box(edge(caret), y - 1, 1.5f, size + 5, p.link, 1);
    if (password) return;
    // SDL expects window coordinates, while the scene uses logical pixels.
    const float scale = windowScale(window) / SDL_GetWindowPixelDensity(window);
    SDL_Rect rect{int(std::round(x * scale)), int(std::round((y - 5) * scale)),
                  int(std::round(width * scale)), int(std::round((size + 14) * scale))};
    SDL_Rect old{};
    int previous = 0;
    int offset   = int(std::round((edge(caret) - x) * scale));
    if (!SDL_GetTextInputArea(window, &old, &previous) || !SDL_RectsEqual(&old, &rect) ||
        offset != previous)
        SDL_SetTextInputArea(window, &rect, offset);
}
} // namespace desktop
