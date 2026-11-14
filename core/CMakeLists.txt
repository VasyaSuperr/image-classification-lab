add_library(core STATIC
    src/advisor.cpp
    src/answer_check.cpp
    src/cnn.cpp
    src/crop.cpp
    src/dataset.cpp
    src/dataset_cache.cpp
    src/dataset_formats.cpp
    src/augment.cpp
    src/classifier.cpp
    src/experiment.cpp
    src/explain.cpp
    src/feature_export.cpp
    src/features.cpp
    src/gpu.cpp
    src/image_io.cpp
    src/json.cpp
    src/metrics.cpp
    src/model_io.cpp
    src/mlp.cpp
    src/naive_bayes.cpp
    src/parallel.cpp
    src/pca.cpp
    src/preprocess.cpp
    src/reference.cpp
    src/serialisation.cpp
    src/softmax.cpp
    src/split.cpp
    src/svm.cpp
    src/sweep.cpp
    src/stb_image_impl.cpp
    src/tree.cpp
    src/tuner.cpp
    src/visualise.cpp
)

target_include_directories(core PUBLIC include)
target_include_directories(core SYSTEM PUBLIC ${stb_SOURCE_DIR})

if(IC_WITH_CUDA)
    target_sources(core PRIVATE src/gpu_cuda.cu)
    target_compile_definitions(core PRIVATE IC_WITH_CUDA)
    # C4211 fires inside the stub file nvcc generates for each architecture, not in
    # anything written here, and there is no way to annotate code that does not exist.
    target_compile_options(core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/wd4211>)
endif()

if(MSVC)
    # Guarded by the language: nvcc is handed the flag verbatim and does not know it.
    target_compile_options(core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
    set_source_files_properties(src/stb_image_impl.cpp PROPERTIES COMPILE_OPTIONS /W0)
endif()
