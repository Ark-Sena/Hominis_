cmake_minimum_required(VERSION 3.25)
project(HominisNavigation LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(hominis_core src/world.cpp src/frozen_navigation.cpp)
target_include_directories(hominis_core PUBLIC src)

option(HOMINIS_BUILD_PYTHON "Compiler le module Python pour l'entrainement" OFF)
if(HOMINIS_BUILD_PYTHON)
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
        OUTPUT_VARIABLE pybind11_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY
    )
    file(TO_CMAKE_PATH "${pybind11_DIR}" pybind11_DIR)
    set(PYBIND11_FINDPYTHON ON)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(hominis_navigation src/bindings.cpp)
    target_link_libraries(hominis_navigation PRIVATE hominis_core)
    set_target_properties(hominis_navigation PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/python"
        LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}/python"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/python"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}/python"
    )
    if(MSVC)
        target_compile_options(hominis_navigation PRIVATE /W4 /utf-8)
    endif()
endif()

include(cmake/ViewerDependencies.cmake)

# WIN32 ouvre une application graphique sans console supplementaire.
add_executable(Hominis WIN32 src/main.cpp)
target_link_libraries(Hominis PRIVATE hominis_core hominis_imgui)

# Le viewer trouve ses poids a cote de l'executable, meme lance par double-clic.
add_custom_command(TARGET Hominis POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_SOURCE_DIR}/models"
        "$<TARGET_FILE_DIR:Hominis>/models"
)

if(MSVC)
    target_compile_options(hominis_core PRIVATE /W4 /utf-8)
    target_compile_options(Hominis PRIVATE /W4 /utf-8)
endif()
