add_executable(benchmark main.cpp)

target_link_libraries(benchmark PRIVATE core)

if(MSVC)
    target_compile_options(benchmark PRIVATE /W4)
endif()
