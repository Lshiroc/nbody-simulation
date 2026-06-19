cmake_minimum_required(VERSION 3.22.1)

set(CMAKE_C_COMPILER gcc-12)
set(CMAKE_CXX_COMPILER g++-12)
set(CMAKE_CUDA_HOST_COMPILER g++-12)
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

set(CMAKE_CUDA_ARCHITECTURES 86)

project(final_project LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)

find_package(CUDAToolkit REQUIRED)
if (CUDAToolkit_FOUND)
	message(STATUS "CUDA Toolkit found: ${CUDAToolkit_VERSION}")
else()
	message(FATAL_ERROR "CUDA Toolkit not found")
endif()

find_package(OpenCV REQUIRED)
if (OpenCV_FOUND)
	message(STATUS "OpenCV found: ${OpenCV_VERSION}")
else()
	message(FATAL_ERROR "OpenCV not found")
endif()

if(CMAKE_CUDA_COMPILER)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xnvlink -w")
endif()

add_executable(final_project
	src/main.cu
	src/nbody_cpu.cpp
	src/nbody_gpu_naive.cu
	src/nbody_gpu_tiled.cu
	src/nbody_bh_gpu.cu
	src/nbody_common.cpp
	src/quad.cpp
	src/nbody_bh_cpu.cpp
)
target_include_directories(final_project PRIVATE include)
target_link_libraries(final_project PUBLIC CUDA::cudart)
target_link_libraries(final_project PUBLIC ${OpenCV_LIBS})
