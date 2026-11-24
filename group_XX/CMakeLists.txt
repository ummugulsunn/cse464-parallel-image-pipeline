# =============================================================
# CSE464 Parallel Programming - Term Project
# 3-Stage Image Processing Pipeline: Serial / OpenMP / MPI
#
# Pipeline : Grayscale + Normalization -> Sobel (3x3 kernel
#            convolution) -> Thresholding
#
# Build (Windows, MSYS2 MinGW64; packages as in the course guide):
#   pacman -S --needed base-devel mingw-w64-x86_64-toolchain \
#             mingw-w64-x86_64-opencv mingw-w64-x86_64-cmake mingw-w64-x86_64-msmpi
#   (plus the Microsoft MPI runtime, msmpisetup.exe, for mpiexec)
#   cmake -S . -B build -G "MinGW Makefiles"
#   cmake --build build
#
# Run:
#   build/serial_pipeline  <image>
#   build/openmp_pipeline  <image> <threads> <static|dynamic>
#   mpiexec -n <N> build/mpi_pipeline <image>
# =============================================================
cmake_minimum_required(VERSION 3.16)
project(ImagePipeline CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Timing results are only meaningful with optimizations on
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# macOS only: Apple Clang needs a hint to find Homebrew's libomp.
# This block is ignored on Windows / MinGW.
if(APPLE AND NOT OpenMP_ROOT)
    execute_process(COMMAND brew --prefix libomp
                    OUTPUT_VARIABLE OpenMP_ROOT
                    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()

# --- Libraries ---
find_package(OpenCV REQUIRED)   # only used for image load / save (cv::Mat)
find_package(OpenMP REQUIRED)
find_package(MPI REQUIRED)

message(STATUS "OpenCV version: ${OpenCV_VERSION}")
include_directories(${OpenCV_INCLUDE_DIRS})

# --- 1) Serial version: no parallel library ---
add_executable(serial_pipeline serial/main.cpp)
target_link_libraries(serial_pipeline PRIVATE ${OpenCV_LIBS})

# --- 2) OpenMP version: shared memory, threads ---
add_executable(openmp_pipeline openmp/main.cpp)
target_link_libraries(openmp_pipeline PRIVATE ${OpenCV_LIBS} OpenMP::OpenMP_CXX)

# --- 3) MPI version: distributed memory, processes ---
add_executable(mpi_pipeline mpi/main.cpp)
target_link_libraries(mpi_pipeline PRIVATE ${OpenCV_LIBS} MPI::MPI_CXX)
