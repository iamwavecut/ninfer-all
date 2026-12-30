#pragma once
#include <SDL3/SDL.h>
#include <string>
#include <vector>

namespace desktop {
class Display;
struct Palette;
struct Scene;

std::string fitPath(const std::string& path, float width, float size, bool bold = false);

// A single logical line. All selection and scroll offsets count extended
// grapheme clusters. The server and clipboard keep the original UTF-8 bytes.
class TextField {
    struct State {
        std::string value;
        size_t anchor = 0, caret = 0;
    } state;

    std::vector<State> undo, redo;
    std::vector<size_t> stops{0};
    std::string composition;
    size_t composingAt = 0, composingEnd = 0;
    bool password = false, tracking = false;
    size_t first = 0;
    std::vector<float> positions;
    float measuredX = 0, measuredWidth = 0, measuredSize = 0;
    bool measuredJapanese = false, measuredCPU = false;

    size_t count() const { return stops.size() - 1; }

    size_t index(size_t byte) const;
    size_t word(bool forward) const;
    void move(size_t position, bool extend);
    void restore(bool backwards);
    void replaceRange(size_t start, size_t end, const std::string& value);
    size_t locate(float x) const;
    void layout(const std::string& shown, const std::vector<size_t>& offsets, size_t caret,
                const Display* display, bool japanese, float x, float width, float size,
                bool label);
public:
    const std::string& text() const { return state.value; }

    bool composing() const { return !composition.empty(); }

    bool dragging() const { return tracking; }

    void reset(std::string value = {}, bool select = false, bool hidden = false);
    void focus(SDL_Window* window, bool active) const;
    void cancelComposition(SDL_Window* window);
    void compose(const SDL_TextEditingEvent& edit);
    void replace(const std::string& value);
    bool key(const SDL_KeyboardEvent& event, bool readOnly = false);
    void selectAll();
    void selectBytes(size_t begin, size_t end);
    float drawLabel(Scene& scene, const Palette& palette, const Display* display, float x, float y,
                    float width, bool active);
    void press(float x, int clicks, bool extend);
    void drag(float x);

    void release() { tracking = false; }

    void draw(Scene& scene, const Palette& palette, SDL_Window* window, const Display* display,
              float x, float y, float width, float size, bool focused,
              const std::string& hint = {});
};
} // namespace desktop
