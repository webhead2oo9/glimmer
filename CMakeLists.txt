cmake_minimum_required(VERSION 3.25)
project(glimmer LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "86;89")
endif()

find_package(CUDAToolkit REQUIRED)

add_library(glimmercore STATIC
    src/ggml_types.cpp
    src/gguf.cpp
    src/host_io.cpp
    src/npy.cpp
    src/dumper.cpp
    src/config.cpp
    src/tokenizer.cpp
    src/chat.cpp
    src/server.cpp
    src/embed_gpu.cu
    src/weights.cu
    src/matvec.cu
    src/layers.cu
    src/sample.cu
    src/dflash.cu
    src/vision_io.cpp
    src/vision.cu
    src/engine.cu
)

target_include_directories(glimmercore PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(glimmercore PUBLIC CUDA::cudart CUDA::cublas ws2_32 winhttp windowscodecs ole32)

if(MSVC)
    target_compile_options(glimmercore PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/O2 /W3 /EHsc /utf-8 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr -Xcompiler=/O2 -Xcompiler=/utf-8 -Xcompiler=/EHsc -Xcompiler=/DNOMINMAX>
    )
endif()

add_executable(glimmer src/main.cpp)
target_link_libraries(glimmer PRIVATE glimmercore)
if(MSVC)
    target_compile_options(glimmer PRIVATE /O2 /W3 /EHsc /utf-8 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS)
endif()

add_executable(tokcheck tools/tokcheck.cpp)
target_link_libraries(tokcheck PRIVATE glimmercore)

add_executable(chatcheck tools/chatcheck.cpp)
target_link_libraries(chatcheck PRIVATE glimmercore)
