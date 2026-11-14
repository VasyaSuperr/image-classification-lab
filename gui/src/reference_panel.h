#pragma once

#include "training_panel.h"

namespace gui {

// The built-in reference, opened on whatever is selected in the training panel: what
// the classifier and the representation are, how they work, what each parameter does.
// Every other algorithm is one click away below, so the panel also reads as a manual.
class ReferencePanel {
public:
    explicit ReferencePanel(const TrainingPanel& training_panel);

    void Draw();

private:
    const TrainingPanel& training_;
};

}  // namespace gui
