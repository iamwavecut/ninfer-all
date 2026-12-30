#include "system.h"
#include "model.h"
#include <charconv>
#include <algorithm>
#include <cstdlib>
#include <ctime>
#include <climits>
#include <cctype>
#ifdef _WIN32
#    include <windows.h>
#elif defined(__APPLE__)
extern "C" void cocoa_numbers(char*, char*, char*, int*, int*);
extern "C" void cocoa_date(int, int, int, char*);
#else
#    include <langinfo.h>
#    include <locale.h>
#endif

namespace desktop {
using std::string;

namespace {
string tag(string value) {
    value.resize(std::min(value.size(), value.find_first_of(".@")));
    std::replace(value.begin(), value.end(), '_', '-');
    return value;
}

#ifdef _WIN32
string utf8(const wchar_t* wide) {
    char text[512]{};
    return WideCharToMultiByte(CP_UTF8, 0, wide, -1, text, sizeof(text), nullptr, nullptr) ? text
                                                                                           : "";
}

string setting(LCTYPE field) {
    wchar_t text[128]{};
    if (!GetLocaleInfoEx(LOCALE_NAME_USER_DEFAULT, field, text, 128)) return {};
    return utf8(text);
}
#elif defined(__linux__)
string environment(const char* key) {
    auto* value = std::getenv(key);
    return value ? value : "";
}

string category(const char* key) {
    auto value = environment("LC_ALL");
    if (value.empty()) value = environment(key);
    if (value.empty()) value = environment("LANG");
    return value.empty() ? "C" : value;
}

// Never change the process locale. Profile serialization and CLI parsing use
// protocol syntax even while the GUI uses the user's regional preferences.
struct Locale {
    locale_t value;

    Locale(int mask, const char* name) : value(newlocale(mask, name, nullptr)) {}

    Locale(const Locale&)            = delete;
    Locale& operator=(const Locale&) = delete;

    ~Locale() {
        if (value) freelocale(value);
    }
};
#endif
} // namespace

string selectLanguage(const std::vector<string>& candidates) {
    for (auto value : candidates) {
        auto language = tag(value);
        std::transform(language.begin(), language.end(), language.begin(),
                       [](unsigned char ch) { return char(std::tolower(ch)); });
        const auto base  = language.substr(0, language.find('-'));
        const auto parts = "-" + language + "-";
        if (base == "zh" &&
            (parts.find("-hant-") != string::npos ||
             (parts.find("-hans-") == string::npos &&
              (parts.find("-hk-") != string::npos || parts.find("-mo-") != string::npos ||
               parts.find("-tw-") != string::npos))))
            continue;
        if (base == "en" || base == "ru" || base == "de" || base == "fr" || base == "es" ||
            base == "pt" || base == "zh" || base == "ja")
            return base;
    }
    return "en";
}

string preferred_language() {
    std::vector<string> candidates;
#ifdef __linux__
    auto messages = category("LC_MESSAGES");
    if (messages != "C" && messages != "POSIX") {
        auto order = environment("LANGUAGE");
        for (size_t i = 0; i < order.size();) {
            const auto next = order.find(':', i);
            candidates.push_back(order.substr(i, next - i));
            if (next == string::npos) break;
            i = next + 1;
        }
    }
    candidates.push_back(messages);
#elif defined(_WIN32)
    // Keep script subtags, e.g. zh-Hant-CN, when reading the user's ordered list.
    ULONG count = 0, size = 0;
    GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &count, nullptr, &size);
    std::vector<wchar_t> list(size);
    if (size && GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &count, list.data(), &size))
        for (auto* p = list.data(); *p; p += wcslen(p) + 1) candidates.push_back(utf8(p));
#else
    int count = 0;
    auto list = SDL_GetPreferredLocales(&count);
    for (int i = 0; i < count; ++i) {
        string code = list[i]->language;
        if (list[i]->country) code += "-" + string(list[i]->country);
        candidates.push_back(code);
    }
    SDL_free(list);
#endif
    return selectLanguage(candidates);
}

RegionalFormats regionalFormats() {
    RegionalFormats f;
#ifdef _WIN32
    f.numbers = f.dates = setting(LOCALE_SNAME);
    f.decimal           = setting(LOCALE_SDECIMAL);
    f.separator         = setting(LOCALE_STHOUSAND);
    auto grouping       = setting(LOCALE_SGROUPING);
    for (char c : grouping)
        if (c >= '1' && c <= '9') f.groups.push_back(c - '0');
    // A terminal zero means repeat the preceding group. Without it, stop.
    if (!grouping.ends_with('0')) f.groups.push_back(0);
#elif defined(__APPLE__)
    char name[128]{}, decimal[128]{}, separator[128]{};
    int first = 0, next = 0;
    cocoa_numbers(name, decimal, separator, &first, &next);
    f.numbers = f.dates = tag(name);
    f.decimal           = decimal;
    f.separator         = separator;
    if (first > 0) f.groups.push_back(first);
    if (next > 0) f.groups.push_back(next);
#else
    Locale numeric(LC_NUMERIC_MASK, category("LC_NUMERIC").c_str());
    if (numeric.value) {
        f.numbers   = tag(nl_langinfo_l(_NL_LOCALE_NAME(LC_NUMERIC), numeric.value));
        f.decimal   = nl_langinfo_l(RADIXCHAR, numeric.value);
        f.separator = nl_langinfo_l(THOUSEP, numeric.value);
        auto groups = nl_langinfo_l(GROUPING, numeric.value);
        for (; *groups; ++groups) {
            if (static_cast<unsigned char>(*groups) == CHAR_MAX) {
                f.groups.push_back(0);
                break;
            }
            f.groups.push_back(static_cast<unsigned char>(*groups));
        }
    }
    Locale calendar(LC_TIME_MASK, category("LC_TIME").c_str());
    if (calendar.value) f.dates = tag(nl_langinfo_l(_NL_LOCALE_NAME(LC_TIME), calendar.value));
#endif
    if (f.decimal.empty()) f.decimal = ".";
    if (f.numbers.empty()) f.numbers = "C";
    if (f.dates.empty()) f.dates = "C";
    f.example = regionalDate("2026-12-31");
    return f;
}

string RegionalFormats::number(uint64_t value) const {
    auto text = std::to_string(value);
    if (groups.empty() || separator.empty()) return text;
    auto pos = text.size();
    size_t i = 0;
    while (groups[i] && pos > groups[i]) {
        pos -= groups[i];
        text.insert(pos, separator);
        if (i + 1 < groups.size()) ++i;
    }
    return text;
}

string RegionalFormats::display(const Option& option, string value, bool editing) const {
    if (option.numeric() == Option::Numeric::Integer && !option.identifier() && !editing) {
        uint64_t n;
        auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), n);
        if (ec == std::errc{} && end == value.data() + value.size()) return number(n);
    }
    // Preserve precision, signed zero, trailing digits and exponent notation.
    if (option.numeric() == Option::Numeric::Real && !decimal.empty() &&
        value.find_first_not_of("0123456789+-.eE") == string::npos) {
        if (auto pos = value.find('.'); pos != string::npos) value.replace(pos, 1, decimal);
    }
    return value;
}

string RegionalFormats::argument(const Option& option, const string& value) const {
    const auto type = option.numeric();
    if (type == Option::Numeric::Text || option.identifier()) return value;
    const bool real = type == Option::Numeric::Real;
    auto point      = real && !decimal.empty() ? value.find(decimal) : string::npos;
    // An unaccompanied dot in a real number always has its CLI meaning.
    if (real && point == string::npos && value.find('.') != string::npos) return value;
    auto whole = value.substr(0, point);
    if (!separator.empty() && separator != decimal && whole.size() <= 128) {
        const bool spaces = separator == " " || separator == " " || separator == " ";
        string normalized, digits;
        for (size_t i = 0; i < whole.size();) {
            size_t skip = whole.compare(i, separator.size(), separator) == 0 ? separator.size() : 0;
            if (spaces) {
                if (whole[i] == ' ') skip = 1;
                if (whole.compare(i, 2, " ") == 0) skip = 2;
                if (whole.compare(i, 3, " ") == 0) skip = 3;
            }
            if (skip) {
                normalized += separator;
                i += skip;
            } else {
                normalized += whole[i];
                digits += whole[i++];
            }
        }
        // Accept a paste only if the locale would group this exact number this way.
        if (digits != whole) {
            bool negative = real && digits.starts_with('-') && whole.starts_with('-');
            auto start    = digits.data() + (negative ? 1 : 0);
            uint64_t n;
            auto [end, ec] = std::from_chars(start, digits.data() + digits.size(), n);
            if (ec == std::errc{} && end == digits.data() + digits.size() &&
                normalized == (negative ? "-" : "") + number(n))
                whole = digits;
        }
    }
    if (point == string::npos) return whole;
    return whole + "." + value.substr(point + decimal.size());
}

string regionalDate(const string& iso) {
    // Catalog dates are validated civil dates, not instants in a time zone.
    if (iso.size() != 10) return iso;
    int year = std::stoi(iso.substr(0, 4)), month = std::stoi(iso.substr(5, 2)),
        day = std::stoi(iso.substr(8, 2));
#ifdef _WIN32
    SYSTEMTIME date{};
    date.wYear  = WORD(year);
    date.wMonth = WORD(month);
    date.wDay   = WORD(day);
    wchar_t text[128]{};
    if (GetDateFormatEx(LOCALE_NAME_USER_DEFAULT, DATE_SHORTDATE, &date, nullptr, text, 128,
                        nullptr))
        return utf8(text);
#elif defined(__APPLE__)
    char text[128]{};
    cocoa_date(year, month, day, text);
    if (text[0]) return text;
#else
    Locale calendar(LC_TIME_MASK, category("LC_TIME").c_str());
    if (calendar.value) {
        std::tm date{};
        date.tm_year = year - 1900;
        date.tm_mon  = month - 1;
        date.tm_mday = day;
        char text[128]{};
        if (strftime_l(text, sizeof(text), "%x", &date, calendar.value)) return text;
    }
#endif
    return iso;
}
} // namespace desktop
