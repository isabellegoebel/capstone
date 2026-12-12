cmake_minimum_required(VERSION 3.16)
project(NH_DLL)

# Disable OpenMP completely so the DLL does not load libiomp5md.dll
set(CMAKE_DISABLE_FIND_PACKAGE_OpenMP ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Path to LibTorch
set(Torch_DIR "C:/libtorch/share/cmake/Torch")

find_package(Torch REQUIRED)

add_library(nh_lstm SHARED
    src/model_wrapper.cpp
)

target_link_libraries(nh_lstm "${TORCH_LIBRARIES}")

# Ensure LibTorch does NOT link OpenMP
target_compile_definitions(nh_lstm PRIVATE
    TORCH_API_INCLUDE_EXTENSION_H
    AT_PARALLEL_OPENMP=0
    AT_PARALLEL_NATIVE=0
)
