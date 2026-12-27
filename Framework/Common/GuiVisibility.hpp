#pragma once

#include <cctype>
#include <cstdlib>

namespace My {

// Process-wide switch for the ImGui overlay (docked panels, menu bar and
// dialogs). When false, GuiSubPass presents the scene render target as a
// clean full-window image without ImGui chrome; the ImGui context and backend
// stay alive so the overlay can be shown again on a later frame or run.
inline bool& GuiOverlayVisibleFlag() {
    static bool visible = true;
    return visible;
}

inline void SetGuiOverlayVisible(bool visible) {
    GuiOverlayVisibleFlag() = visible;
}

inline bool IsGuiOverlayVisible() { return GuiOverlayVisibleFlag(); }

// Launch-time visibility request parsed by the owning application.
struct GuiVisibilityRequest {
    bool hide{false};     // --hide-imgui
    bool show{false};     // --show-imgui
    bool preview{false};  // Preview/test launch (Viewer --city-building)
};

inline bool GuiVisibilityEnvironmentFlag(const char* name) {
    const char* value = std::getenv(name);
    if (!value || !*value) return false;
    const auto equalsIgnoreCase = [](const char* text, const char* word) {
        while (*text && *word) {
            if (std::tolower(static_cast<unsigned char>(*text)) != *word) {
                return false;
            }
            ++text;
            ++word;
        }
        return *text == '\0' && *word == '\0';
    };
    return !equalsIgnoreCase(value, "0") && !equalsIgnoreCase(value, "false") &&
           !equalsIgnoreCase(value, "off") && !equalsIgnoreCase(value, "no");
}

inline bool ResolveGuiOverlayVisible(const GuiVisibilityRequest& request) {
    // Explicit CLI flags outrank environment overrides, which outrank the
    // launch configuration default. Preview/test launches hide the overlay by
    // default; ordinary interactive launches keep it visible.
    if (request.show) return true;
    if (request.hide) return false;
    if (GuiVisibilityEnvironmentFlag("GEFS_SHOW_IMGUI")) return true;
    if (GuiVisibilityEnvironmentFlag("GEFS_HIDE_IMGUI")) return false;
    return !request.preview;
}

}  // namespace My
