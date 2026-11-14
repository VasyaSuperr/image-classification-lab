add_executable(tests
    test_advisor.cpp
    test_answer_check.cpp
    test_cache_augment.cpp
    test_classifier.cpp
    test_cnn.cpp
    test_crop.cpp
    test_dataset.cpp
    test_dataset_formats.cpp
    test_explain.cpp
    test_image_io.cpp
    test_json.cpp
    test_model_io.cpp
    test_features.cpp
    test_gpu.cpp
    test_gradients.cpp
    test_pipeline.cpp
    test_preprocess.cpp
    test_reference.cpp
    test_sweep.cpp
    test_tree_svm.cpp
    test_tuner.cpp
    test_visualise.cpp
)

target_link_libraries(tests PRIVATE core Catch2::Catch2WithMain)
target_include_directories(tests SYSTEM PRIVATE ${stb_SOURCE_DIR})

if(MSVC)
    target_compile_options(tests PRIVATE /W4)
endif()

include(Catch)
catch_discover_tests(tests)
