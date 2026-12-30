#pragma once
#include "system.h"
#include "text_input.h"
#include "process.h"
#include "devices.h"
#include "update.h"
#include "metadata.h"
#include "launcher.h"
#include <functional>
#include <chrono>

namespace desktop {
using Action = std::function<void()>;
inline constexpr int layoutWidth = 1020, layoutHeight = 660;
float layoutScale(int widthPixels, int heightPixels, float systemScale);
float windowScale(SDL_Window*);

bool workAreaEvent(const SDL_Event&, SDL_WindowID);

class WindowFit {
    SDL_DisplayID display = 0;
    SDL_Point preferred{}, fitted{};
    SDL_Rect work{};
    float previousUnits = 0;

public:
    SDL_Point size(SDL_DisplayID screen, SDL_Point current, SDL_Point area, float units,
                   bool wayland, bool initial = false);
    void update(SDL_Window*, bool initial = false);
};

string fit(string text, float width, float size, bool bold = false);
Strings wrapText(const string& body, float width, float size, bool bold, size_t limit = SIZE_MAX);

struct Target {
    float x, y, w, h;
    Action click;
    string id;
    TextField* selectable = nullptr;
    string modeGroup{};
    bool tabStop = true, option = false;
};

struct Palette {
    Ink back, side, panel, well, raised, text, muted, edge, accent, onAccent, tint, link, green,
        warning;
    Ink edited, selection, button, buttonText, offTrack, offThumb;
    void apply(bool dark, const Appearance& system, bool neutral = false);
};

int languageIndex(const string& code);
string translate(const Catalog& catalog, int language, const string& key);
void showStartupError(SDL_Window* window, StartupError::Code code, const fs::path& home,
                      string language, string theme);

struct App {
    SDL_Window* window;
    Catalog catalog;
    DataLock directoryLock;
    State state;
    LauncherUpdates launcher;
    Server server{directoryLock.input()}, calibrator{directoryLock.input()},
        planner{directoryLock.input()};
    string planModel;
    std::time_t planStarted = 0;
    MemoryPlanSummary planSummary;

    struct Estimate {
        Profile source, effective;
        fs::path runtime;
        string version;
        using Stamp = std::pair<uintmax_t, fs::file_time_type>;
        using Files = std::map<fs::path, Stamp>;
        Files files;
        static Stamp stamp(const fs::path& file);
    };

    std::optional<Estimate> estimate;
    std::future<Estimate::Files> changedInputs;
    uint64_t nextInputCheck = 0;
    bool memoryEstimate(bool noExtras);
    string planSize(string value) const;
    bool quietPlan = false, showPlanLog = false;
    void pollPlan();
    void calibration();
    void reviewCalibration();
    Strings reportLines;
    Inventory hardware{0,{},"Поиск видеокарт…"},compatible;
    std::future<Inventory> deviceProbe;
    string gpuCacheKey, measureId, calibrationLabel;
    bool previewFailed=false;
    void refreshDevices();
    const Inventory& devices();
    string modeTitle(const string&) const;

    struct ReferenceMode {
        string key, title;
        Strings lines;

        float height() const { return 16 + 20 * std::max<size_t>(2, lines.size()); }
    };

    std::vector<ReferenceMode> referenceModes;
    void layoutModes();
    void deviceMenu(bool measurement, float anchor);
    void deviceGroup(string key, float anchor, string selection = {});
    void gpuSetting(const string& key,float mid);
    const Args& draftSettings();
    const ModelInfo& modelInfo();
    std::vector<ModelIssue> modelIssues;
    string issueText(const ModelIssue&) const;
    AppearanceSource appearance;
    Appearance system;
    bool refreshAppearance(bool force = false);
    Palette p;
    SDL_Tray* tray = nullptr;
    string trayOwner;
    uint64_t nextTrayRetry = 0;
    void refreshTray(bool rebuild = false);
    void hideToTray();
    Scene scene;
    std::vector<Target> targets;
    float w = 0, h = 0, scroll = 0, max_scroll = 0, mx = -1, my = -1, side = 212, left = 242,
          right = 0, top = 0, bottom = 0, y = 0;
    int page = 0, focus = -1, language = 0;
    float destination = 0, thumbOffset = 0, thumbHeight = 0, thumbTop = 0;
    bool dragging = false, animating = false;
    uint64_t frameTime = 0, transition = 0;
    float toggleX = 0, toggleY = 0;
    uint64_t toggleTime = 0;
    bool inBody = false, prepareReport = false;
    void scrollTo(float value);
    enum class MenuAnchor { Left, Right };
    MenuAnchor menuAnchor = MenuAnchor::Right;
    void menu(float x, float y, float width, Strings labels, std::function<void(int)> callback,
              Strings tokens = {}, int selected = -1, MenuAnchor anchor = MenuAnchor::Right);
    std::function<void(int)> selectItem;
    Strings menuItems, menuTokens;
    int menuSelected = -1, menuFocus = -1, menuRows = 0;
    float menuScroll = 0, menuDestination = 0, menuLimit = 0;
    void chooseMenu(int index);
    bool menuSelectionVisible() const;
    void revealMenu(int index);
    void menuKey(const SDL_KeyboardEvent& key);
    string menuSource;
    float menuX = 0, menuY = 0, menuGap = 0, menuWidth = 0;
    void popup();
    void segment(float x, float y, float width, string label, Action callback, bool selected);
    void raised(float x, float y, float width, float height, Ink color, float radius = 7);
    void glyphButton(float x, float y, float width, const char* glyph, string label,
                     Action callback, bool primary = false, bool flat = false);


    enum class Sheet { None, Settings, License, Profiles, Reference, Reset, Import };

    struct ImportReview {
        fs::path file;
        string profile;
        Profile snapshot, incoming;
        Strings inputDigests;
        Profile::Entries entries;
        std::optional<Configuration> before, after;
        ProfileChanges changes;
        bool fileView = false, changed = false;

        size_t rows() const {
            return entries.size() + !incoming.model.empty() + !incoming.directory.empty();
        }
    };

    std::optional<ImportReview> importReview;
    void reviewImport(fs::path file, Profile incoming);
    void applyImport();
    Strings importNotes() const;
    void importHeader(float pos);

    struct ResetReview {
        string profile, section;
        Profile snapshot;
        Strings keys, hidden;
    };

    ResetReview resetReview;
    void reviewReset(string section = {}, Strings keys = {}, Strings hidden = {});
    Strings resetNotes() const;
    void resetList();
    void applyReset();
    void resetUndo(size_t count);
    string referenceKey;
    Strings referenceHint, referenceLines;
    bool referenceOriginal = false;

    struct ReferenceFacts {
        Strings defaults, sources;

        float height() const {
            return 20 * defaults.size() + (sources.empty() ? 0 : 14 + 20 * sources.size());
        }
    };

    ReferenceFacts referenceFacts();
    void layoutReference();
    void openReference(const string& key);
    Sheet sheet      = Sheet::None;
    float pageScroll = 0, thumbX = 0;
    int pressed = -1;
    TextField launcherVersion, serverVersion;
    TextField* selectedVersion = nullptr;
    float versionPressX        = 0;
    bool selectOnRelease       = false;
    void clearVersion();
    void dragVersion(float x);
    void openSheet(Sheet next);
    void panel();
    float trackTop = 0, trackBottom = 0;
    void scrollbar(float edge);
    void scrollbar(float edge, float first, float last, float position, float limit);
    void dragScroll();
    void logo(float x, float y, float height);
    bool hover(float x, float pos, float width, float height) const;
    int hoverTarget() const;
    void scrollFrame();
    int catalogTab           = 0;
    std::map<string, string> displayDates, searchTitles;
    Strings collapsed;
    string libraryQuery;
    float libraryOffset = 0;
    bool fromLibrary    = false;
    void backToLibrary();
    Strings selectedExtras(const Json& model);
    void progress(bool showHint = false);
    string cancelText(Job::Progress state) const;
    void organize(const Args& sources);
    string modelTitle(const Json& item) const;
    string fileTitle(const Json& item) const;
    void modelDetails(const Json& model);
    bool stored(const Json& entry) const;
    uint64_t missingBytes(const Json& files) const;
    string baseModel;
    Strings extras;
    void configure(const Json& item);
    void changeModel(string model);

    RegionalFormats formats, editFormats;
    void refreshLocale();
    TextField field;
    string locale, query, group, editKey, version, notice, modal;
    string rejectedValue;
    std::optional<ListenError::Code> editWarning;
    string inputDetail, inputFamily;
    std::function<string()> inputHint, inputError;
    uint64_t noticeEnd = 0;
    bool expert = false, quit = false, dirty = true;
    bool closingProcess = false;
    int filterDiff = 0;
    string amount(uint64_t bytes) const;
    string tokenRate(double value) const;
    void search(const string& title);

    string number(uint64_t value) const { return formats.number(value); }
    Action submit;
    string submitText;
    Strings choices;
    uint32_t fileEvent;
    int manualPath = -1;
    explicit App(SDL_Window* win, fs::path folder, const string& languageOverride = {},
                 DesktopBuild build = DesktopBuild::local());
    ~App();
    const string& interfaceLanguage() const { return state.language == "system" ? locale : state.language; }
    string t(const string&) const;
    string profileTitle(const string& key) const {return key=="Default"?t("Базовый"):key;}
    void theme();
    void render(float width, float height, const Display* display = nullptr);
    void event(const SDL_Event&);
    void tick();
    void close(bool exit);
    void show();
    int prompt(const string& title, const string& body, const Strings& buttons,
               bool interrupts = false);
    void showError(const string&);
    void showError(const OptionError&);
    void toast(string text);
    bool confirm(const string& title, const string& question, const string& yes,
                 bool interrupts = false);
    void choose(int kind);
    void chosen(int kind, const string& value);
    void dismissEntry();
    void button(float x, float y, float width, string label, Action action, bool primary = false,
                bool flat = false, float height = 34);
    void hit(float x, float y, float width, float height, Action action, string id = {},
             TextField* selectable = nullptr, std::optional<Ink> focusInk = {});
    void toggle(float x, float y, bool on, Action action, string option = {});
    // Keep translation keys while the field is open. User text and number syntax stay as entered.
    void prompt(string title, string text, string label, Action apply, Strings items = {},
                bool password = false);
    void editor(const string& key, bool customNumber = false);
    Strings editorChoices(const Option&);
    string optionBase(const Option&, const Args&);
    string optionHint(const Option&) const;
    string optionText(const Option&, const string&, const RegionalFormats&) const;
    string optionMode(const Option&, const string& value) const;
    string optionLimits(const Option&, const RegionalFormats&, const Strings& buttons = {},
                        bool syntax = false);
    void dialog(const Display* display);
    void samplerFields(float x, float y, float width);
    void nav(int next);
    void setup(const Display* display);
    void launchModel();
    void modelMenu(float anchor);
    void choosePart(const Json& part, bool enable);
    void ensureFiles(const Json& files, std::optional<Profile> selection, bool returnToSetup);
    void settings(float trim);
    enum class Tab { Clients, Routes, Log, Monitor, GPU };
    Tab tab = Tab::Clients;
    bool statsPort = false, doublePrefix = false;
    string interfaceHost, previewPattern, routeGroup, bindKey, logPath;
    std::vector<LocalAddress> interfaces;
    uint64_t nextInterfaces=0, nextPreview=0, nextLog=0, listenerInstance=0;
    Profile previewSource;
    Configuration preview;
    const Profile& draftLaunch();
    ServerHelp serverHelp;
    void useVersion(string);
    std::vector<ModelIssue> launchIssues();
    string helpNote(const ServerHelp&, const Args&) const;
    void checkRestart() const;
    void layers();
    void editLayer(size_t index, float anchor);
    Strings events;
    std::future<Strings> readEvents;
    string readingPath;
    void diagnostic();
    void diagnosticsTab(Tab);
    void addressList(const Args& a);
    void selectInterface(float anchor);
    void sessionLog(const Args& a);
    void monitorView();
    void copyText(const string&);
    const Args& network();
    void refreshViews(uint64_t now);

    struct ProfileChoice {
        string key, title, model;
    };

    std::vector<ProfileChoice> matches;
    float profileX    = 0;
    int profileCursor = -1;
    void filterProfiles();
    bool profileKey(SDL_Keycode key);
    void profiles(const Display* display);
    void createProfile(bool copy);
    void selectProfile(const string& name, bool create = false);
    enum class DraftChoice { Cancel, Save, Discard };
    DraftChoice draftChoice();
    void about(const Display* display);
    void options(const Display* display);
    void changesPage(const ProfileChanges&);
    void compareProfile(const ProfileChanges&, const ImportReview* review = nullptr);
    void row(const Option& option, bool first = false, bool last = false);
    void heading(const string& label);
    void line(string label, string detail, string action, Action click, bool primary = false);
    void dock();
    void start(LaunchMode mode = LaunchMode::Serve);
    void requestStart(LaunchMode mode = LaunchMode::Serve);
    Action afterStop, restoreOnLaunchError;
    void pollServer(uint64_t now);
    void commandButton(float x, float y);
    void memoryDock(float base);
    string planStatus() const;
    void memoryReport();
    string listenMessage(ListenError::Code code) const;
    void manage();
    void launcherPanel();
    void catalogView();
    void components();
    string coefficient(const Binding&) const;
    void componentRow(const Binding&, size_t count);
    void componentMenu(Binding, size_t count, float anchor);
    void componentEditor(Binding, bool adding);
    void addComponent(int kind, const string& file);
    string componentTitle(const string&) const;
    enum class VersionSource { Startup, Picker, Manual };

    struct VersionQuery {
        fs::path folder;
        VersionSource source;
        uint64_t instance;
        std::stop_source cancel;
        std::future<string> result;
    };

    std::optional<VersionQuery> verifying;
    void connect(const fs::path& dir, VersionSource source = VersionSource::Picker);
    void pollVersion();
    void adoptServer(const fs::path&, const string& version);
    void newTray(bool host);

    bool visible(float height) const { return y < bottom && y + height > scene.top; }

    bool dark() const {
        return system.colors || state.theme == "system" ? system.dark : state.theme == "dark";
    }

    std::future<fs::path> task;
    Job job;
    // The worker records its outputs. The UI only reads them after wait/get.
    StagedFiles workFiles;
    Action complete, interrupted;

    struct PreparedUpdate {
        fs::path stage;
        string title, detail;
        Action apply;
        StagedFiles snapshot;
    };

    std::optional<PreparedUpdate> prepared;
    void offer(PreparedUpdate update, const Strings& files);
    void offer(PreparedUpdate update);
    void applyPrepared();
    void discardPrepared();
    string interruption() const;
    void checkInstance(uint64_t expected);
    bool installing = false;

    struct TaskTitle {
        string key{}, name{};
        Json artifact{};
    };

    TaskTitle status;
    string progressText(Job::Progress state, bool cancelling) const;
    fs::path result;
    void run(TaskTitle title, std::function<fs::path()> work, Action done);

    struct Destination {
        std::shared_ptr<const ServerPackage> package;
        fs::path installed;
        string input;
        std::optional<ServerPackage::Space> disk;
        string issue;
        void inspect();
    };

    struct DiskQuery {
        Destination request;
        std::future<Destination> result;
    };

    std::shared_ptr<const ServerPackage> installPrompt;
    std::vector<DiskQuery> inspecting;
    Destination destinationInfo;
    string lastDestination;
    uint64_t refreshSpace = 0, inputChanged = 0;

    bool movePrompt() const { return modal == "Перенести сервер"; }

    void reviewDestination(bool moving);
    bool matchesDestination(const Destination&) const;
    bool destinationReady() const;
    void inspectDestination();
    void showDestination(float x, float y, float width);
    void install(const fs::path& dir, bool moving);
    void stageMove(const fs::path& old, const fs::path& target);
    void prepareRuntime(const fs::path& archive, const fs::path& target, string tag);
    void activate(const fs::path& from, const fs::path& to, const Profile& resume,
                  const string& name);
    void acquire(const Json& files, bool select);
    void transfer(Json bundle, Action apply);
    void prepareModels(const fs::path& stage, const Json& bundle, Action apply);
    struct Retry {
        Json bundle;
        Action apply;
        fs::path stage;
        size_t index = 0;
        std::optional<TransferError> error;

        enum Source { Original, Mirror, Local } source = Original;

        std::vector<Replacement::Move> cached;
        StagedFiles snapshot;
    };
    std::optional<Retry> retry;
    void retrieve(Retry batch, string source = {});
    void alternatives();
    void restartTransfer(const string& source);
    void cancelRetry();
    std::shared_ptr<Replacement> pending;
    Profile restartProfile;
    string restartName, restartVersion;
    void monitor(std::shared_ptr<Replacement> files, Profile snapshot, string name);
    std::exception_ptr cleanupError;
    void retire();
    void rollback(bool restart = true);

    struct MoveSource {
        fs::path folder;
        StagedFiles files;
    };

    std::shared_ptr<const MoveSource> moveSource;
    void finishMove();
    void accept();
    Action afterReady;
    bool different(const Json& item) const;
    uint64_t nextProgress = 0, deadline = 0;
    string expectedModel;
    void check(bool force = true);
    void useMetadata(Metadata data, bool startup = false);
    std::shared_ptr<const ServerPackage> release;
    Json desktopRelease;

    struct LastCheck {
        enum Source { Missing, Cached, Online } source = Missing;

        std::time_t when = 0;
        string date;
    };

    LastCheck catalogCheck, serverCheck, desktopCheck;
    string checkLabel(const LastCheck& last, bool builtIn = false) const;
    void refreshCheckTimes();
    std::vector<MetadataIssue> metadataIssues;
    void checkRecovery() const;
    string failureText(const std::exception& error) const;
    string checkDetails() const;
    void transferNotice(string title, string detail, string action, Action click,
                        bool primary = false);
    bool manualCheck=false;
    uint64_t nextCheck = 0;
    std::future<Metadata> checking;
    uint64_t nextTheme = 0;
};
} // namespace desktop
