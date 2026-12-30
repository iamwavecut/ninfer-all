#include "system.h"
#include "model.h"
#include <charconv>
#include <chrono>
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
extern "C" void cocoa_timestamp(double, char*);
extern "C" void cocoa_readings(char*, char*, char*);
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
    // Use one local clock sample to find the separators. Elapsed hours can
    // exceed 23, and must never wrap at midnight or gain an AM/PM marker.
    string clock;
#ifdef _WIN32
    f.numbers = f.dates = setting(LOCALE_SNAME);
    f.decimal           = setting(LOCALE_SDECIMAL);
    f.separator         = setting(LOCALE_STHOUSAND);
    auto symbol         = setting(LOCALE_SPERCENT);
    if (!symbol.empty()) {
        auto pattern = setting(LOCALE_IPOSITIVEPERCENT);
        if (pattern == "2" || pattern == "3") {
            f.percentPrefix = symbol + (pattern == "3" ? " " : "");
            f.percentSuffix.clear();
        } else
            f.percentSuffix = (pattern == "0" ? " " : "") + symbol;
    }
    SYSTEMTIME sample{};
    sample.wHour   = 9;
    sample.wMinute = 34;
    sample.wSecond = 56;
    wchar_t time[128]{};
    if (GetTimeFormatEx(LOCALE_NAME_USER_DEFAULT, TIME_NOTIMEMARKER, &sample, nullptr, time, 128))
        clock = utf8(time);
    auto grouping       = setting(LOCALE_SGROUPING);
    for (char c : grouping)
        if (c >= '1' && c <= '9') f.groups.push_back(c - '0');
    // A terminal zero means repeat the preceding group. Without it, stop.
    if (!grouping.ends_with('0')) f.groups.push_back(0);
#elif defined(__APPLE__)
    char name[128]{}, decimal[128]{}, separator[128]{};
    int first = 0, next = 0;
    cocoa_numbers(name, decimal, separator, &first, &next);
    char before[128]{}, after[128]{}, time[128]{};
    cocoa_readings(before, after, time);
    if (*before || *after) {
        f.percentPrefix = before;
        f.percentSuffix = after;
    }
    clock     = time;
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
    // POSIX LC_NUMERIC has no percent pattern. Use the CLDR conventions
    // for the supported languages, with the numeric locale's region.
    const auto language = f.numbers.substr(0, f.numbers.find('-'));
    if (language == "tr" || language == "eu") {
        f.percentPrefix = language == "tr" ? "%" : "% ";
        f.percentSuffix.clear();
    } else if (language == "ru" ||
               (language == "de" && f.numbers != "de-CH" && f.numbers != "de-LI") ||
               (language == "fr" && f.numbers != "fr-CH") || f.numbers == "es" ||
               f.numbers == "es-ES" || f.numbers == "es-GQ" || f.numbers == "es-PH" ||
               language == "da" || language == "fi" || language == "sv" || language == "no" ||
               language == "nb" || language == "nn" || language == "be" || language == "cs" ||
               language == "sk" || language == "sl" || language == "ro") {
        f.percentSuffix = " %";
    }
    Locale calendar(LC_TIME_MASK, category("LC_TIME").c_str());
    if (calendar.value) {
        f.dates = tag(nl_langinfo_l(_NL_LOCALE_NAME(LC_TIME), calendar.value));
        std::tm sample{};
        sample.tm_hour = 9;
        sample.tm_min  = 34;
        sample.tm_sec  = 56;
        char time[128]{};
        if (strftime_l(time, sizeof(time), "%X", &sample, calendar.value)) clock = time;
    }
#endif
    const auto hours = clock.find('9'), minutes = clock.find("34"), seconds = clock.find("56");
    if (hours < minutes && minutes < seconds && seconds != string::npos) {
        f.afterHours   = clock.substr(hours + 1, minutes - hours - 1);
        f.afterMinutes = clock.substr(minutes + 2, seconds - minutes - 2);
        if (clock.ends_with("秒")) f.afterSeconds = "秒";
    }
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

string RegionalFormats::percent(uint64_t value) const {
    return percentPrefix + number(value) + percentSuffix;
}

string RegionalFormats::elapsed(uint64_t seconds) const {
    auto field = [](uint64_t value) { return (value < 10 ? "0" : "") + std::to_string(value); };
    return field(seconds / 3600) + afterHours + field(seconds / 60 % 60) + afterMinutes +
           field(seconds % 60) + afterSeconds;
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
    // Commas separate entries even in a decimal-comma locale. Accept spaces
    // around separators, but never join two digits or trim a path or text.
    if (option.kind == "A,B,..." || option.name == "copies" ||
        option.name == "post-thinking-sampler") {
        string result;
        for (size_t start = 0;;) {
            const auto last  = value.find_first_of(",;\n", start);
            auto piece       = value.substr(start, last - start);
            const auto first = piece.find_first_not_of(" \t");
            if (first != string::npos)
                result += piece.substr(first, piece.find_last_not_of(" \t") - first + 1);
            if (last == string::npos) return result;
            result += value[last];
            start = last + 1;
        }
    }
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

string regionalTimestamp(std::time_t when) {
    if (when <= 0) return {};
    char text[256]{};
#ifdef __APPLE__
    cocoa_timestamp(double(when), text);
#else
    std::tm local{};
#    ifdef _WIN32
    if (localtime_s(&local, &when)) return {};
    SYSTEMTIME value{};
    value.wYear   = WORD(local.tm_year + 1900);
    value.wMonth  = WORD(local.tm_mon + 1);
    value.wDay    = WORD(local.tm_mday);
    value.wHour   = WORD(local.tm_hour);
    value.wMinute = WORD(local.tm_min);
    value.wSecond = WORD(local.tm_sec);
    wchar_t date[128]{}, clock[128]{};
    if (GetDateFormatEx(LOCALE_NAME_USER_DEFAULT, DATE_SHORTDATE, &value, nullptr, date, 128,
                        nullptr) &&
        GetTimeFormatEx(LOCALE_NAME_USER_DEFAULT, TIME_NOSECONDS, &value, nullptr, clock, 128))
        return utf8(date) + " " + utf8(clock);
#    else
    if (!localtime_r(&when, &local)) return {};
    Locale calendar(LC_TIME_MASK, category("LC_TIME").c_str());
    if (calendar.value && strftime_l(text, sizeof(text), "%x %X", &local, calendar.value))
        return text;
#    endif
    if (!std::strftime(text, sizeof(text), "%Y-%m-%d %H:%M", &local)) return {};
#endif
    return text;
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
        // Some short date formats include the weekday or day of year.
        // Derive both from the civil day, even if it did not exist in local time.
        const auto y                      = std::chrono::year{year};
        const std::chrono::sys_days civil = y / month / day;
        std::tm date{};
        date.tm_year = year - 1900;
        date.tm_mon  = month - 1;
        date.tm_mday = day;
        date.tm_wday = std::chrono::weekday{civil}.c_encoding();
        date.tm_yday = int((civil - std::chrono::sys_days{y / 1 / 1}).count());
        char text[128]{};
        if (strftime_l(text, sizeof(text), "%x", &date, calendar.value)) return text;
    }
#endif
    return iso;
}
} // namespace desktop
