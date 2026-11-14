#pragma once

#include "ic/reference.h"

namespace gui {

// The language the built-in reference is shown in. Labels of controls stay English
// everywhere; this switches the explanations only, and the assistant's prepared
// questions follow it.
ic::Language HelpLanguage();
void SetHelpLanguage(ic::Language language);

// A caption in the help language.
inline const char* L(const char* english, const char* ukrainian) {
    return HelpLanguage() == ic::Language::kUkrainian ? ukrainian : english;
}

// Two small radio buttons, UA and EN.
void DrawLanguageSwitch();

// A "(?)" on the same line as the control just drawn. Hovering it explains the
// parameter with that id from the reference: what it is and which way to move it.
void HelpMarker(const char* parameter_id);

// The same marker for a text that is not a parameter.
void HelpMarker(const char* title, const ic::Text& first, const ic::Text& second);

}  // namespace gui
