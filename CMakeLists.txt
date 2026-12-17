cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
    message(FATAL_ERROR "Use a separate build directory, e.g. cmake -S . -B build/cpu")
endif()

project(SteganoCUDA LANGUAGES CXX)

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

add_library(stegano_execution STATIC src/execution/config.cpp src/execution/launch.cpp
                                    src/execution/optimization.cpp)
target_include_directories(stegano_execution PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")

add_library(stegano_io STATIC
    src/io/pgm_codec.cpp
    src/io/fixture_files.cpp
    src/io/report_writer.cpp
    src/io/write_new.cpp)
target_link_libraries(stegano_io PUBLIC stegano_domain stegano_execution)

add_library(stegano_analysis STATIC
    src/application/analysis_service.cpp
    src/application/fixture_service.cpp
    src/compute/backend_factory.cpp
    src/compute/cpu/cpu_serial_backend.cpp
    src/compute/cpu/fixture.cpp
    src/statistics/result_comparator.cpp
    src/statistics/statistics_interpreter.cpp
    src/statistics/fidelity.cpp)
target_link_libraries(stegano_analysis PUBLIC stegano_domain stegano_execution)
if(STEGANO_ENABLE_CUDA)
    target_sources(stegano_analysis PRIVATE src/compute/cuda/cuda_backend.cu)
    target_compile_definitions(stegano_analysis PUBLIC STEGANO_CUDA=1)
    target_link_libraries(stegano_analysis PRIVATE CUDA::cudart)
    set_target_properties(stegano_analysis PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()

add_executable(steganocuda src/cli/main.cpp)
target_link_libraries(steganocuda PRIVATE stegano_io stegano_analysis)

include(CTest)
if(BUILD_TESTING)
    add_executable(stegano_build_smoke tests/integration/build_smoke.cpp)
    add_test(NAME build.cpu COMMAND stegano_build_smoke)

    add_executable(test_image tests/unit/image.cpp)
    target_link_libraries(test_image PRIVATE stegano_domain)
    add_test(NAME domain.image COMMAND test_image)

    add_executable(test_pgm_codec tests/unit/pgm_codec.cpp)
    target_link_libraries(test_pgm_codec PRIVATE stegano_io)
    add_test(NAME io.pgm COMMAND test_pgm_codec)

    add_test(NAME cli.pgm COMMAND ${CMAKE_COMMAND}
        "-DCLI=$<TARGET_FILE:steganocuda>"
        "-DFIXTURE=${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/tiny.pgm"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/cli.cmake")
    set_tests_properties(build.cpu domain.image io.pgm cli.pgm PROPERTIES LABELS "cpu")

    foreach(unit IN ITEMS histogram pair_score rs)
        add_executable(test_${unit} tests/unit/${unit}.cpp)
        target_link_libraries(test_${unit} PRIVATE stegano_analysis)
        add_test(NAME analysis.${unit} COMMAND test_${unit})
        set_tests_properties(analysis.${unit} PROPERTIES LABELS "cpu")
    endforeach()

    add_test(NAME cli.analyze COMMAND ${CMAKE_COMMAND}
        "-DCLI=$<TARGET_FILE:steganocuda>"
        "-DFIXTURES=${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/analyze.cmake")
    set_tests_properties(cli.analyze PROPERTIES LABELS "cpu")

    foreach(unit IN ITEMS fixture fidelity)
        add_executable(test_${unit} tests/unit/${unit}.cpp)
        target_link_libraries(test_${unit} PRIVATE stegano_analysis)
        add_test(NAME experiment.${unit} COMMAND test_${unit})
        set_tests_properties(experiment.${unit} PROPERTIES LABELS "cpu")
    endforeach()

    add_executable(test_fixture_files tests/integration/fixture_generation.cpp)
    target_include_directories(test_fixture_files PRIVATE tests/unit)
    target_link_libraries(test_fixture_files PRIVATE stegano_io stegano_analysis)
    add_test(NAME io.fixture COMMAND test_fixture_files)
    add_test(NAME cli.fixture COMMAND ${CMAKE_COMMAND}
        "-DCLI=$<TARGET_FILE:steganocuda>"
        "-DFIXTURES=${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/fixture_cli.cmake")
    set_tests_properties(io.fixture cli.fixture PROPERTIES LABELS "cpu")

    foreach(unit IN ITEMS launch matrix optimization)
        add_executable(test_${unit} tests/unit/${unit}.cpp)
        target_link_libraries(test_${unit} PRIVATE stegano_analysis)
        add_test(NAME execution.${unit} COMMAND test_${unit})
        set_tests_properties(execution.${unit} PROPERTIES LABELS "cpu")
    endforeach()
    add_test(NAME cli.execution COMMAND ${CMAKE_COMMAND}
        "-DCLI=$<TARGET_FILE:steganocuda>"
        "-DFIXTURES=${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures"
        "-DWITH_CUDA=${STEGANO_ENABLE_CUDA}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/execution_cli.cmake")
    set_tests_properties(cli.execution PROPERTIES LABELS "cpu")

    if(STEGANO_ENABLE_CUDA)
        add_executable(stegano_cuda_smoke tests/integration/cuda_smoke.cu)
        add_test(NAME build.cuda COMMAND stegano_cuda_smoke)
        set_tests_properties(build.cuda PROPERTIES LABELS "cuda" SKIP_RETURN_CODE 77)

        add_executable(test_backend_agreement tests/integration/backend_agreement.cpp)
        target_include_directories(test_backend_agreement PRIVATE tests/unit)
        target_link_libraries(test_backend_agreement PRIVATE stegano_analysis stegano_io CUDA::cudart)
        add_test(NAME cuda.agreement COMMAND test_backend_agreement
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
        set_tests_properties(cuda.agreement PROPERTIES LABELS "cuda" SKIP_RETURN_CODE 77)

        add_executable(test_optimized tests/integration/optimized.cpp)
        target_include_directories(test_optimized PRIVATE tests/unit)
        target_link_libraries(test_optimized PRIVATE stegano_analysis stegano_io CUDA::cudart)
        add_test(NAME cuda.optimized COMMAND test_optimized
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
        set_tests_properties(cuda.optimized PROPERTIES LABELS "cuda" SKIP_RETURN_CODE 77)
    endif()
endif()
