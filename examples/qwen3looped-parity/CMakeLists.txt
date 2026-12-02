set(TARGET llama-qwen3looped-parity)
add_executable(${TARGET} qwen3looped-parity.cpp)
target_link_libraries(${TARGET} PRIVATE llama ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
