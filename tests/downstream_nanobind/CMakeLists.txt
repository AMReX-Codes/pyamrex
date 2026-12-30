cmake_minimum_required(VERSION 3.26)
project(pyAMReXDownstreamNanobind LANGUAGES C CXX)

find_package(Python 3.12 COMPONENTS Interpreter Development.Module Development.SABIModule REQUIRED)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE nanobind_ROOT
    COMMAND_ERROR_IS_FATAL ANY
)
find_package(nanobind CONFIG REQUIRED)
find_package(pyAMReX CONFIG REQUIRED COMPONENTS 3D)

# use the same Python ABI as pyAMReX, otherwise types are not shared
set(NB_ARGS NB_STATIC NOMINSIZE NOSTRIP)
if(pyAMReX_PYTHON_ABI STREQUAL STABLE)
    list(APPEND NB_ARGS STABLE_ABI)
endif()
nanobind_add_module(pyamrex_downstream ${NB_ARGS} module.cpp)
target_compile_features(pyamrex_downstream PRIVATE cxx_std_20)
target_link_libraries(pyamrex_downstream PRIVATE AMReX::amrex_3d)

enable_testing()
add_test(
    NAME downstream.nanobind-domain
    COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_domain.py
)
set_property(
    TEST downstream.nanobind-domain
    APPEND PROPERTY ENVIRONMENT
        "PYTHONPATH=$<TARGET_FILE_DIR:pyamrex_downstream>:$ENV{PYTHONPATH}"
)
