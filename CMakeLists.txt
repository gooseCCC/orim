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
  src/tu_neumann.cpp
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

option(ORIM_ENABLE_TU_NEUMANN_DENSE "Enable Tu-Neumann dense inversion when LAPACKE/BLAS are available" ON)
if(ORIM_ENABLE_TU_NEUMANN_DENSE)
  find_path(ORIM_LAPACKE_INCLUDE_DIR NAMES lapacke.h)
  find_path(ORIM_CBLAS_INCLUDE_DIR NAMES cblas.h cblas-netlib.h PATH_SUFFIXES x86_64-linux-gnu)
  find_library(ORIM_LAPACKE_LIBRARY NAMES lapacke)
  find_package(BLAS QUIET)
  if(ORIM_LAPACKE_INCLUDE_DIR AND ORIM_CBLAS_INCLUDE_DIR AND ORIM_LAPACKE_LIBRARY AND BLAS_FOUND)
    target_compile_definitions(orim PRIVATE ORIM_HAS_LAPACKE=1)
    target_include_directories(orim PRIVATE "${ORIM_LAPACKE_INCLUDE_DIR}" "${ORIM_CBLAS_INCLUDE_DIR}")
    target_link_libraries(orim PRIVATE "${ORIM_LAPACKE_LIBRARY}" ${BLAS_LIBRARIES})
    message(STATUS "Tu-Neumann dense inversion enabled (LAPACKE/BLAS)")
  else()
    message(WARNING "LAPACKE/BLAS not found: tu_neumann_greedy weight_backend=dense_direct with lam>0 is unavailable. Select --baseline_arg weight_backend=pcg or install LAPACKE/BLAS. Existing algorithms remain available.")
  endif()
endif()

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
  add_executable(tu_neumann_tests tests/tu_neumann_tests.cpp)
  target_link_libraries(tu_neumann_tests PRIVATE orim)
  add_test(NAME tu_neumann_tests COMMAND tu_neumann_tests)
  add_executable(rils_search_nocert_tests tests/rils_search_nocert_tests.cpp)
  target_link_libraries(rils_search_nocert_tests PRIVATE orim)
  add_test(NAME rils_search_nocert_tests COMMAND rils_search_nocert_tests)
endif()
