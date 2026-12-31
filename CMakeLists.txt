# Parse pyAMReX version information
file(READ "${CMAKE_CURRENT_LIST_DIR}/dependencies.json" dependencies_data)
string(JSON pyamrex_version GET "${dependencies_data}" version_pyamrex)

# Preamble ####################################################################
#
cmake_minimum_required(VERSION 3.26.0)
project(pyAMReX VERSION ${pyamrex_version})

include(${pyAMReX_SOURCE_DIR}/cmake/pyAMReXFunctions.cmake)

# In-source tree builds are messy and can screw up the build system.
# Avoid building at least in the same dir as the root dir:
if(CMAKE_BINARY_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    message(FATAL_ERROR "Building in-source is not supported! "
            "Create a build directory and remove "
            "${CMAKE_SOURCE_DIR}/CMakeCache.txt ${CMAKE_SOURCE_DIR}/CMakeFiles/")
endif()


# CMake policies ##############################################################
#
# Setting a cmake_policy to OLD is deprecated by definition and will raise a
# verbose warning
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(CMAKE_WARN_DEPRECATED OFF CACHE BOOL "" FORCE)
endif()

# device link step not yet fully implemented in AMReX logic
# https://cmake.org/cmake/help/latest/policy/CMP0105.html
if(POLICY CMP0105)
    cmake_policy(SET CMP0105 OLD)
endif()


# C++ Standard in Superbuilds #################################################
#
# This is the easiest way to push up a C++20 requirement for AMReX, PICSAR and
# openPMD-api until they increase their requirement.
set_cxx20_superbuild()


# CCache Support ##############################################################
#
# this is an optional tool that stores compiled object files; allows fast
# re-builds even with "make clean" in between. Mainly used to store AMReX
# objects
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(pyAMReX_CCACHE_DEFAULT ON)
else()
    set(pyAMReX_CCACHE_DEFAULT OFF)  # we are a subproject in a superbuild
endif()
option(pyAMReX_CCACHE "Enable ccache for faster rebuilds" ${pyAMReX_CCACHE_DEFAULT})
if(pyAMReX_CCACHE)
    set_ccache()
endif()


# Output (build) Directories ##################################################
#
# temporary build directories
pyamrex_set_default_build_dirs()

# default installation directories (w/o Python)
pyamrex_set_default_install_dirs()


# Options and Variants ########################################################
#
set(pyAMReX_CODES_VALUES SoA tests FHDeX ImpactX WarpX)
set(pyAMReX_CODES "SoA;tests;FHDeX;ImpactX;WarpX" CACHE STRING "Fine-tune the pre-compiled particle containers for downstream codes <SoA;tests;FHDeX;ImpactX;WarpX>")
list(REMOVE_DUPLICATES pyAMReX_CODES)
foreach(PC IN LISTS pyAMReX_CODES)
    if(NOT PC IN_LIST pyAMReX_CODES_VALUES)
        message(FATAL_ERROR "pyAMReX_CODES=${PC} is not allowed."
                " Must be one of ${pyAMReX_CODES_VALUES}")
    endif()
endforeach()

set(_pyAMReX_IPO_DEFAULT ON)
if(DEFINED CMAKE_INTERPROCEDURAL_OPTIMIZATION)
    set(_pyAMReX_IPO_DEFAULT ${CMAKE_INTERPROCEDURAL_OPTIMIZATION})
endif()
option(pyAMReX_IPO
    "Compile with interprocedural optimization (IPO) / link-time optimization (LTO)"
    ${_pyAMReX_IPO_DEFAULT}
)
# Python ABI of the bindings. Modules that share types (pyAMReX, WarpX, ImpactX) must
# use the same choice.
set(pyAMReX_PYTHON_ABI_VALUES STABLE VERSION)
set(pyAMReX_PYTHON_ABI STABLE CACHE STRING
    "Python ABI: STABLE (one build for Python 3.12 and newer) or VERSION (only for the Python version of the build)")
set_property(CACHE pyAMReX_PYTHON_ABI PROPERTY STRINGS ${pyAMReX_PYTHON_ABI_VALUES})
if(NOT pyAMReX_PYTHON_ABI IN_LIST pyAMReX_PYTHON_ABI_VALUES)
    message(FATAL_ERROR "pyAMReX_PYTHON_ABI=${pyAMReX_PYTHON_ABI} is not allowed."
            " Must be one of ${pyAMReX_PYTHON_ABI_VALUES}")
endif()

option(pyAMReX_INSTALL
    "Enable install targets for pyAMReX"
    ON
)

# change the default build type to Release (or RelWithDebInfo) instead of Debug
set_default_build_type("Release")

# Testing logic with possibility to overwrite on a project basis in superbuilds
set_testing_option(pyAMReX_BUILD_TESTING)  # default: ON (BUILD_TESTING)


# Dependencies ################################################################
#

# AMReX
#   builds AMReX from source (default) or finds an existing install
include(${pyAMReX_SOURCE_DIR}/cmake/dependencies/AMReX.cmake)
include(AMReXBuildInfo)  # <AMReX_buildInfo.H>

# for some targets need to be triggered once, so any dim dependency will do
list(LENGTH AMReX_SPACEDIM list_len)
math(EXPR list_last "${list_len} - 1")
list(GET AMReX_SPACEDIM ${list_last} AMReX_SPACEDIM_LAST)

# Python
find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
set(_pyAMReX_NB_ARGS NB_STATIC)
if(pyAMReX_PYTHON_ABI STREQUAL STABLE)
    if(EMSCRIPTEN OR Python_SOABI MATCHES "[0-9]td?-")
        message(STATUS "pyAMReX_PYTHON_ABI=STABLE is not available for WebAssembly and free-threaded Python: using VERSION")
        set(pyAMReX_PYTHON_ABI VERSION)
    else()
        # note: repeat the version, because CMake otherwise rejects the
        #       Python_FIND_VERSION_EXACT that setup.py sets
        find_package(Python 3.12 COMPONENTS Interpreter Development.Module Development.SABIModule REQUIRED)
        list(APPEND _pyAMReX_NB_ARGS STABLE_ABI)
    endif()
endif()

# default installation directories: Python
pyamrex_set_default_install_dirs_python()

# nanobind
#   builds nanobind from git (default), from local source or
#   finds an existing install
include(${pyAMReX_SOURCE_DIR}/cmake/dependencies/nanobind.cmake)


# Targets #####################################################################
#
foreach(D IN LISTS AMReX_SPACEDIM)
    # collect all objects for compilation
    #   NOMINSIZE: we instantiate AMReX kernels in our bindings, thus keep the
    #              optimization level of the build type instead of using -Os
    nanobind_add_module(pyAMReX_${D}d
        ${_pyAMReX_NB_ARGS} NB_SUPPRESS_WARNINGS NOMINSIZE
        src/pyAMReX.cpp
    )
    add_library(pyAMReX::pyAMReX_${D}d ALIAS pyAMReX_${D}d)

    # own headers
    target_include_directories(pyAMReX_${D}d PUBLIC
        $<BUILD_INTERFACE:${pyAMReX_SOURCE_DIR}/src>
    )

    # if we include <AMReX_buildInfo.H> we will need to call:
    generate_buildinfo(pyAMReX_${D}d "${pyAMReX_SOURCE_DIR}")
    target_link_libraries(pyAMReX_${D}d PRIVATE buildInfo::pyAMReX_${D}d)
endforeach()

# CI passes strict warning flags through CXXFLAGS, which also reaches compiled
# third-party dependencies. Keep nanobind diagnostics visible without treating
# warnings in its runtime implementation as pyAMReX build failures.
foreach(NB_LIB IN ITEMS nanobind-static nanobind-static-abi3)
    if(TARGET ${NB_LIB} AND NOT MSVC)
        target_compile_options(${NB_LIB} PRIVATE -Wno-error)
        # nanobind 3.1.0 misses this include with libc++, remove with the next release:
        # https://github.com/wjakob/nanobind/issues/1438
        target_compile_options(${NB_LIB} PRIVATE "SHELL:-include cstdio")
    endif()
endforeach()

# add sources
add_subdirectory(src)

# set source language, properties, etc.
foreach(D IN LISTS AMReX_SPACEDIM)
    # link dependencies
    target_link_libraries(pyAMReX_${D}d PUBLIC AMReX::amrex_${D}d)
    if(pyAMReX_IPO)
        if(DEFINED CMAKE_INTERPROCEDURAL_OPTIMIZATION)
            pyamrex_enable_IPO(pyAMReX_${D}d)
        else()
            pyamrex_enable_IPO_default(pyAMReX_${D}d)
        endif()
    endif()

    # set Python module properties
    set_target_properties(pyAMReX_${D}d PROPERTIES
        # hide symbols for combining multiple nanobind modules downstream & for
        # reduced binary size
        CXX_VISIBILITY_PRESET "hidden"
        CUDA_VISIBILITY_PRESET "hidden"
        # historical private module basename, wrapped by the public pure-Python
        # fluffy front-end modules, so we can extend it with pure Python
        ARCHIVE_OUTPUT_NAME amrex_${D}d_pybind
        LIBRARY_OUTPUT_NAME amrex_${D}d_pybind
        # build output directories - mainly set to run tests from CMake & IDEs
        ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_PYTHON_OUTPUT_DIRECTORY}/amrex/space${D}d
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_PYTHON_OUTPUT_DIRECTORY}/amrex/space${D}d
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_PYTHON_OUTPUT_DIRECTORY}/amrex/space${D}d
        PDB_OUTPUT_DIRECTORY ${CMAKE_PYTHON_OUTPUT_DIRECTORY}/amrex/space${D}d
        COMPILE_PDB_OUTPUT_DIRECTORY ${CMAKE_PYTHON_OUTPUT_DIRECTORY}/amrex/space${D}d
    )
    get_property(isMultiConfig GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    if(isMultiConfig)
        foreach(CFG IN LISTS CMAKE_CONFIGURATION_TYPES)
            string(TOUPPER "${CFG}" CFG_UPPER)
            set_target_properties(pyAMReX_${D}d PROPERTIES
                # build output directories - mainly set to run tests from CMake & IDEs
                # note: same as above, but for Multi-Config generators
                ARCHIVE_OUTPUT_DIRECTORY_${CFG_UPPER} ${CMAKE_PYTHON_OUTPUT_DIRECTORY}/amrex/space${D}d
                LIBRARY_OUTPUT_DIRECTORY_${CFG_UPPER} ${CMAKE_PYTHON_OUTPUT_DIRECTORY}/amrex/space${D}d
                RUNTIME_OUTPUT_DIRECTORY_${CFG_UPPER} ${CMAKE_PYTHON_OUTPUT_DIRECTORY}/amrex/space${D}d
                PDB_OUTPUT_DIRECTORY_${CFG_UPPER} ${CMAKE_PYTHON_OUTPUT_DIRECTORY}/amrex/space${D}d
                COMPILE_PDB_OUTPUT_DIRECTORY_${CFG_UPPER} ${CMAKE_PYTHON_OUTPUT_DIRECTORY}/amrex/space${D}d
            )
        endforeach()
    endif()
    if(EMSCRIPTEN)
        set_target_properties(pyAMReX_${D}d PROPERTIES PREFIX "")
    endif()
    pyamrex_remove_other_abi_module(pyAMReX_${D}d amrex_${D}d_pybind)

    # C++ properties: at least a C++20 capable compiler is needed
    # AMReX helper function: propagate CUDA specific target & source properties
    if(AMReX_GPU_BACKEND STREQUAL CUDA)
        setup_target_for_cuda_compilation(pyAMReX_${D}d)
        target_compile_features(pyAMReX_${D}d PUBLIC cuda_std_20)
        set_target_properties(pyAMReX_${D}d PROPERTIES
            CUDA_EXTENSIONS OFF
            CUDA_STANDARD_REQUIRED ON
        )
    else()
        target_compile_features(pyAMReX_${D}d PUBLIC cxx_std_20)
        set_target_properties(pyAMReX_${D}d PROPERTIES
            CXX_EXTENSIONS OFF
            CXX_STANDARD_REQUIRED ON
        )
    endif()
endforeach()


# Defines #####################################################################
#
# Please primarily use AMReX_Config.H

# temporary: this is primarily to save compile-time
#   mainly used in src/Particle for compile-time PC variants of downstream
#   codes, see https://github.com/AMReX-Codes/pyamrex/issues/460 for future
#   evolution
foreach(D IN LISTS AMReX_SPACEDIM)
    foreach(PC IN LISTS pyAMReX_CODES)
        target_compile_definitions(pyAMReX_${D}d PRIVATE PYAMREX_CODES_${PC}=1)
    endforeach()
endforeach()


# Generate Configuration and .pc Files ########################################
#
# these files are used if pyAMReX is installed and picked up by a downstream
# project
include(CMakePackageConfigHelpers)
configure_package_config_file(
    ${pyAMReX_SOURCE_DIR}/pyAMReXConfig.cmake.in
    ${pyAMReX_BINARY_DIR}/pyAMReXConfig.cmake
    INSTALL_DESTINATION ${pyAMReX_INSTALL_CMAKEDIR}
    #PATH_VARS MODULE_PATH
    # We have our own check_required_components
    NO_CHECK_REQUIRED_COMPONENTS_MACRO
)

write_basic_package_version_file("pyAMReXConfigVersion.cmake"
    VERSION ${pyAMReX_VERSION}
    COMPATIBILITY SameMinorVersion
)


# Installs ####################################################################
#

# headers, libraries and executables
foreach(D IN LISTS AMReX_SPACEDIM)
    set(pyAMReX_INSTALL_TARGET_NAMES ${pyAMReX_INSTALL_TARGET_NAMES} pyAMReX_${D}d)
endforeach()

if(pyAMReX_INSTALL)
    install(TARGETS ${pyAMReX_INSTALL_TARGET_NAMES}
        EXPORT pyAMReXTargets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )

    # CMake package file for find_package(pyAMReX) in depending projects
    install(EXPORT pyAMReXTargets
        FILE pyAMReXTargets.cmake
        NAMESPACE pyAMReX::
        DESTINATION ${pyAMReX_INSTALL_CMAKEDIR}
    )
    install(
        FILES
            ${pyAMReX_BINARY_DIR}/pyAMReXConfig.cmake
            ${pyAMReX_BINARY_DIR}/pyAMReXConfigVersion.cmake
        DESTINATION ${pyAMReX_INSTALL_CMAKEDIR}
    )
endif()


# pip helpers for the amrex package ###########################################
#
set(PY_PIP_OPTIONS "-v" CACHE STRING
    "Additional parameters to pass to `pip` as ; separated list")
set(PY_PIP_INSTALL_OPTIONS "" CACHE STRING
    "Additional parameters to pass to `pip install` as ; separated list")
option(PY_PIP_BUILD_ISOLATION
    "Build the Python wheel in an isolated build environment"
    OFF
)
if(PY_PIP_BUILD_ISOLATION)
    set(_pyAMReX_PIP_BUILD_ISOLATION_OPTION "")
else()
    set(_pyAMReX_PIP_BUILD_ISOLATION_OPTION "--no-build-isolation")
endif()

# add a prefix to custom targets so we do not collide if used as a subproject
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(_pyAMReX_CUSTOM_TARGET_PREFIX_DEFAULT "")
else()
    set(_pyAMReX_CUSTOM_TARGET_PREFIX_DEFAULT "pyamrex_")
endif()
set(pyAMReX_CUSTOM_TARGET_PREFIX "${_pyAMReX_CUSTOM_TARGET_PREFIX_DEFAULT}"
    CACHE STRING "Prefix for custom targets")

# build the wheel by re-using the shared library we build
add_custom_target(${pyAMReX_CUSTOM_TARGET_PREFIX}pip_wheel
    ${CMAKE_COMMAND} -E rm -f -r amrex-whl
    COMMAND
        ${CMAKE_COMMAND} -E env PYAMREX_LIBDIR=${CMAKE_PYTHON_OUTPUT_DIRECTORY}/amrex/ PYAMREX_PYTHON_ABI=${pyAMReX_PYTHON_ABI}
            ${Python_EXECUTABLE} -m pip ${PY_PIP_OPTIONS} wheel
            ${_pyAMReX_PIP_BUILD_ISOLATION_OPTION} --no-deps
            --wheel-dir=amrex-whl "${pyAMReX_SOURCE_DIR}"
    COMMAND_EXPAND_LISTS VERBATIM
    WORKING_DIRECTORY
        ${pyAMReX_BINARY_DIR}
    DEPENDS
        ${pyAMReX_INSTALL_TARGET_NAMES}
        pyAMReX_python_sources
)

# this will also upgrade/downgrade dependencies, e.g., when the version of numpy changes
add_custom_target(${pyAMReX_CUSTOM_TARGET_PREFIX}pip_install_requirements
    ${Python_EXECUTABLE} -m pip ${PY_PIP_OPTIONS} install ${PY_PIP_INSTALL_OPTIONS} -r "${pyAMReX_SOURCE_DIR}/requirements.txt"
    COMMAND_EXPAND_LISTS VERBATIM
    WORKING_DIRECTORY
        ${pyAMReX_BINARY_DIR}
)

# We force-install because in development, it is likely that the version of
# the package does not change, but the code did change. We need --no-deps,
# because otherwise pip would also force reinstall all dependencies.
add_custom_target(${pyAMReX_CUSTOM_TARGET_PREFIX}pip_install
    ${CMAKE_COMMAND} -E env AMREX_MPI=${AMReX_MPI}
        ${Python_EXECUTABLE} -m pip ${PY_PIP_OPTIONS} install --force-reinstall --no-index --no-deps ${PY_PIP_INSTALL_OPTIONS} --find-links=amrex-whl amrex
    COMMAND_EXPAND_LISTS VERBATIM
    WORKING_DIRECTORY
        ${pyAMReX_BINARY_DIR}
    DEPENDS
        ${pyAMReX_INSTALL_TARGET_NAMES}
        ${pyAMReX_CUSTOM_TARGET_PREFIX}pip_wheel
        ${pyAMReX_CUSTOM_TARGET_PREFIX}pip_install_requirements
)

# this is for package managers only
add_custom_target(${pyAMReX_CUSTOM_TARGET_PREFIX}pip_install_nodeps
    ${CMAKE_COMMAND} -E env AMREX_MPI=${AMReX_MPI}
        ${Python_EXECUTABLE} -m pip ${PY_PIP_OPTIONS} install --force-reinstall --no-index --no-deps ${PY_PIP_INSTALL_OPTIONS} --find-links=amrex-whl amrex
    COMMAND_EXPAND_LISTS VERBATIM
    WORKING_DIRECTORY
        ${pyAMReX_BINARY_DIR}
    DEPENDS
        ${pyAMReX_INSTALL_TARGET_NAMES}
        ${pyAMReX_CUSTOM_TARGET_PREFIX}pip_wheel
)

# populate the build-tree Python package for ctest and direct build-tree imports
add_custom_target(pyAMReX_python_sources ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory
        $<TARGET_FILE_DIR:pyAMReX_${AMReX_SPACEDIM_LAST}d>/..
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${pyAMReX_SOURCE_DIR}/src/amrex
        $<TARGET_FILE_DIR:pyAMReX_${AMReX_SPACEDIM_LAST}d>/..
    VERBATIM
)
add_dependencies(pyAMReX_python_sources pyAMReX_${AMReX_SPACEDIM_LAST}d)


# Tests #######################################################################
#
if(pyAMReX_BUILD_TESTING)
    add_test(NAME pytest.AMReX
        COMMAND ${Python_EXECUTABLE} -m pytest -s -vvvv
            ${pyAMReX_SOURCE_DIR}/tests
        WORKING_DIRECTORY
            ${CMAKE_PYTHON_OUTPUT_DIRECTORY}
    )

    # limit threads
    set_property(TEST pytest.AMReX APPEND PROPERTY ENVIRONMENT "OMP_NUM_THREADS=3")

    # set PYTHONPATH and PATH (for .dll files)
    pyamrex_test_set_pythonpath(pytest.AMReX)
endif()


# Warnings ####################################################################
#
foreach(D IN LISTS AMReX_SPACEDIM)
    pyamrex_set_compile_warnings(pyAMReX_${D}d)
endforeach()


# Status Summary for Build Options ############################################
#
pyAMReX_print_summary()
