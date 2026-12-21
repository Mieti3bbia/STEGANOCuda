cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
    message(FATAL_ERROR "Use a separate build directory, e.g. cmake -S . -B build/cpu")
endif()

project(SteganoCUDA LANGUAGES CXX)
find_package(Threads REQUIRED)

option(STEGANO_ENABLE_CUDA "Enable CUDA support" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(STEGANO_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(NOT CMAKE_CUDA_COMPILER)
        message(FATAL_ERROR
            "STEGANO_ENABLE_CUDA=ON requires a working CUDA compiler and compatible host compiler. "
            "Check nvcc and CUDACXX, or configure a CPU build with -DSTEGANO_ENABLE_CUDA=OFF.")
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)
    message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
endif()

add_library(stegano_domain STATIC src/domain/image.cpp src/domain/fixture.cpp src/domain/matrix.cpp)
target_include_directories(stegano_domain PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")

add_library(stegano_execution STATIC src/execution/config.cpp src/execution/cpu_schedule.cpp
                                    src/execution/batch.cpp src/execution/launch.cpp
                                    src/execution/optimization.cpp src/execution/performance.cpp
                                    src/execution/tile_schedule.cpp)
target_include_directories(stegano_execution PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(stegano_execution PRIVATE Threads::Threads)

add_library(stegano_io STATIC
    src/io/pgm_codec.cpp
    src/io/fixture_files.cpp
    src/io/report_writer.cpp
    src/io/execution_report.cpp
    src/io/batch_report.cpp
    src/io/write_new.cpp)
target_link_libraries(stegano_io PUBLIC stegano_domain stegano_execution)

add_library(stegano_analysis STATIC
    src/application/analysis_service.cpp
    src/application/batch_benchmark.cpp
    src/application/batch_executor.cpp
    src/application/fixture_service.cpp
    src/compute/backend_factory.cpp
    src/compute/cpu/cpu_serial_backend.cpp
    src/compute/cpu/cpu_threaded_backend.cpp
    src/compute/cpu/fixture.cpp
    src/statistics/result_comparator.cpp
    src/statistics/statistics_interpreter.cpp
    src/statistics/fidelity.cpp)
target_link_libraries(stegano_analysis PUBLIC stegano_domain stegano_execution PRIVATE stegano_io Threads::Threads)
if(STEGANO_ENABLE_CUDA)
    target_sources(stegano_analysis PRIVATE src/compute/cuda/cuda_backend.cu)
    target_compile_definitions(stegano_analysis PUBLIC STEGANO_CUDA=1)
    target_link_libraries(stegano_analysis PRIVATE CUDA::cudart)
    set_target_properties(stegano_analysis PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()

add_executable(steganocuda src/cli/main.cpp src/cli/options.cpp
    src/cli/benchmark.cpp src/cli/benchmark_point.cpp)
target_link_libraries(steganocuda PRIVATE stegano_io stegano_analysis)

# Only the sweep driver requires Python. Keep the existing CPU/CUDA commands
# and their tests available on machines with just the native toolchain.
find_package(Python3 3.9 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    # A Windows path supplied with -DPython3_EXECUTABLE can contain backslashes.
    # Use forward slashes before embedding the path in a C++ string literal.
    cmake_path(CONVERT "${Python3_EXECUTABLE}" TO_CMAKE_PATH_LIST stegano_python)
    target_compile_definitions(steganocuda PRIVATE
        STEGANO_PYTHON="${stegano_python}"
        STEGANO_BENCHMARK_ENTRY="${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/run.py")
    file(GENERATE OUTPUT "$<TARGET_FILE_DIR:steganocuda>/stegano-build.txt"
        CONTENT "configuration=$<CONFIG>
compiler=${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}
cxx_flags=${CMAKE_CXX_FLAGS} $<$<CONFIG:Release>:${CMAKE_CXX_FLAGS_RELEASE}>$<$<CONFIG:Debug>:${CMAKE_CXX_FLAGS_DEBUG}>
cuda=${STEGANO_ENABLE_CUDA}
cuda_compiler=${CMAKE_CUDA_COMPILER_ID} ${CMAKE_CUDA_COMPILER_VERSION}
cuda_flags=${CMAKE_CUDA_FLAGS} $<$<CONFIG:Release>:${CMAKE_CUDA_FLAGS_RELEASE}>$<$<CONFIG:Debug>:${CMAKE_CUDA_FLAGS_DEBUG}>
architectures=${CMAKE_CUDA_ARCHITECTURES}
")
endif()

include(CTest)
if(NOT BUILD_TESTING)
    return()
endif()

set(fixtures "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")

function(add_unit name source)
    add_executable(test_${source} tests/unit/${source}.cpp)
    target_link_libraries(test_${source} PRIVATE ${ARGN})
    add_test(NAME ${name} COMMAND test_${source})
    set_tests_properties(${name} PROPERTIES LABELS "cpu")
endfunction()

function(add_cli_test name script)
    add_test(NAME cli.${name} COMMAND ${CMAKE_COMMAND}
        "-DCLI=$<TARGET_FILE:steganocuda>"
        "-DFIXTURE=${fixtures}/tiny.pgm"
        "-DFIXTURES=${fixtures}"
        "-DWITH_CUDA=${STEGANO_ENABLE_CUDA}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/${script}.cmake")
    set_tests_properties(cli.${name} PROPERTIES LABELS "cpu")
endfunction()

add_executable(stegano_build_smoke tests/integration/build_smoke.cpp)
add_test(NAME build.cpu COMMAND stegano_build_smoke)
set_tests_properties(build.cpu PROPERTIES LABELS "cpu")

add_unit(domain.image image stegano_domain)
add_unit(io.pgm pgm_codec stegano_io)
add_cli_test(pgm cli)

foreach(unit IN ITEMS histogram pair_score rs)
    add_unit(analysis.${unit} ${unit} stegano_analysis)
endforeach()
add_cli_test(analyze analyze)

foreach(unit IN ITEMS fixture fidelity)
    add_unit(experiment.${unit} ${unit} stegano_analysis)
endforeach()
add_executable(test_fixture_files tests/integration/fixture_generation.cpp)
target_include_directories(test_fixture_files PRIVATE tests/unit)
target_link_libraries(test_fixture_files PRIVATE stegano_io stegano_analysis)
add_test(NAME io.fixture COMMAND test_fixture_files)
set_tests_properties(io.fixture PROPERTIES LABELS "cpu")
add_cli_test(fixture fixture_cli)

add_unit(execution.launch launch stegano_execution)
add_unit(execution.matrix matrix stegano_analysis)
add_unit(execution.optimization optimization stegano_execution)
add_unit(execution.performance performance stegano_analysis stegano_io)
add_cli_test(execution execution_cli)
add_unit(execution.batch batch stegano_analysis)
add_cli_test(batch batch_cli)
add_unit(execution.cpu_threaded cpu_threaded stegano_analysis)
add_unit(execution.tile_schedule tile_schedule stegano_analysis)
if(Python3_Interpreter_FOUND)
    add_test(NAME cli.benchmark COMMAND "${Python3_EXECUTABLE}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/benchmark.py" "$<TARGET_FILE:steganocuda>")
    set_tests_properties(cli.benchmark PROPERTIES LABELS "cpu")
    add_test(NAME cli.cpu_threaded COMMAND "${Python3_EXECUTABLE}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/cpu_threaded.py" "$<TARGET_FILE:steganocuda>")
    set_tests_properties(cli.cpu_threaded PROPERTIES LABELS "cpu")
    add_test(NAME cli.comparison COMMAND "${Python3_EXECUTABLE}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/benchmark_comparison.py" "$<TARGET_FILE:steganocuda>")
    set_tests_properties(cli.comparison PROPERTIES LABELS "cpu")
    add_test(NAME cli.scheduling COMMAND "${Python3_EXECUTABLE}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/benchmark_scheduling.py" "$<TARGET_FILE:steganocuda>")
    set_tests_properties(cli.scheduling PROPERTIES LABELS "cpu")
    add_test(NAME cli.integration COMMAND "${Python3_EXECUTABLE}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/replay.py" "$<TARGET_FILE:steganocuda>")
    set_tests_properties(cli.integration PROPERTIES LABELS "cpu")
endif()

if(STEGANO_ENABLE_CUDA)
    add_executable(stegano_cuda_smoke tests/integration/cuda_smoke.cu)
    add_test(NAME build.cuda COMMAND stegano_cuda_smoke)

    function(add_cuda_test name source)
        add_executable(test_${source} tests/integration/${source}.cpp)
        target_include_directories(test_${source} PRIVATE tests/unit)
        target_link_libraries(test_${source} PRIVATE stegano_analysis stegano_io CUDA::cudart)
        add_test(NAME cuda.${name} COMMAND test_${source} "${fixtures}")
    endfunction()

    add_cuda_test(agreement backend_agreement)
    add_cuda_test(optimized optimized)
    add_cuda_test(tile_schedule tile_cuda)
    add_cuda_test(batch batch_cuda)
    add_test(NAME cuda.multi_gpu COMMAND test_batch_cuda "${fixtures}" multi)
    set_tests_properties(build.cuda cuda.agreement cuda.optimized cuda.tile_schedule cuda.batch cuda.multi_gpu PROPERTIES
        LABELS "cuda" SKIP_RETURN_CODE 77)
endif()
