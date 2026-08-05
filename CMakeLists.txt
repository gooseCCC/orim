cmake_minimum_required(VERSION 3.16)
project(orim_rils LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

add_library(orim
  src/config.cpp
  src/algorithm_registry.cpp
  src/baseline_registry.cpp
  src/graph.cpp
  src/graph_io.cpp
  src/sampling.cpp
  src/objective_estimator.cpp
  src/evaluation.cpp
  src/pol_estimator.cpp
  src/search.cpp
  src/certification.cpp
  src/precompute_bounds.cpp
  src/seed_init.cpp
  src/runner.cpp
  rchol/c++/sparse.cpp
  rchol/c++/util/util.cpp
  rchol/c++/rchol/rchol.cpp
  rchol/c++/rchol_lap/spcol.cpp
  rchol/c++/rchol_lap/rchol_lap.cpp)

target_include_directories(orim
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/rchol/c++"
    "${CMAKE_CURRENT_SOURCE_DIR}/rchol/c++/rchol"
    "${CMAKE_CURRENT_SOURCE_DIR}/rchol/c++/rchol_lap"
    "${CMAKE_CURRENT_SOURCE_DIR}/rchol/c++/util")

add_executable(convert_graph_bin apps/convert_graph_bin.cpp)
target_link_libraries(convert_graph_bin PRIVATE orim)

add_executable(generate_opinion apps/generate_opinion.cpp)
target_link_libraries(generate_opinion PRIVATE orim)

add_executable(run_orim apps/run_orim.cpp)
set_target_properties(run_orim PROPERTIES OUTPUT_NAME orim)
target_link_libraries(run_orim PRIVATE orim)
target_link_libraries(run_orim PRIVATE Threads::Threads)

# Production builds do not need the test executable. Enable it explicitly with
# -DBUILD_TESTING=ON when running development checks.
option(BUILD_TESTING "Build the ORIM test suite" OFF)
include(CTest)
if(BUILD_TESTING)
  add_executable(orim_tests tests/rils_linear_tests.cpp)
  target_link_libraries(orim_tests PRIVATE orim)
  add_test(NAME orim_tests COMMAND orim_tests)
endif()
