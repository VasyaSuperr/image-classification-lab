add_executable(gui
    src/active_model.cpp
    src/advisor_panel.cpp
    src/app_shell.cpp
    src/assistant.cpp
    src/assistant_panel.cpp
    src/analysis_panel.cpp
    src/dataset_panel.cpp
    src/explain_bayes.cpp
    src/explain_decision.cpp
    src/explain_histogram.cpp
    src/explain_fingerprint.cpp
    src/explain_hog.cpp
    src/explain_knn.cpp
    src/explain_linear.cpp
    src/explain_network.cpp
    src/explain_panel.cpp
    src/explain_pca.cpp
    src/explain_simple_features.cpp
    src/explain_shift.cpp
    src/explain_simple_intro.cpp
    src/explain_simple_models.cpp
    src/explain_tree.cpp
    src/network_comparison.cpp
    src/help.cpp
    src/icons.cpp
    src/log.cpp
    src/image_panel.cpp
    src/models_panel.cpp
    src/main.cpp
    src/reference_panel.cpp
    src/texture.cpp
    src/training_panel.cpp
    src/tuner_panel.cpp
    src/verify_panel.cpp
)

if(WIN32)
    target_sources(gui PRIVATE src/file_dialog_win32.cpp)
    target_link_libraries(gui PRIVATE comdlg32 winhttp)
endif()

target_link_libraries(gui PRIVATE core imgui_lib)

set_target_properties(gui PROPERTIES OUTPUT_NAME classification-app)

if(MSVC)
    target_compile_options(gui PRIVATE /W4)
endif()
