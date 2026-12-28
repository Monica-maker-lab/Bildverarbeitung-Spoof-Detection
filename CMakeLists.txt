cmake_minimum_required(VERSION 3.26)
project(pr03_taeuschungserkennung LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Installationspfad der DepthAI-Bibliothek auf dem Praktikumsrechner.
list(PREPEND CMAKE_PREFIX_PATH "/opt/classroom/depthai")

find_package(depthai CONFIG REQUIRED)
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc highgui dnn)

add_executable(pr03 main.cpp)

target_include_directories(pr03 PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(pr03 PRIVATE depthai::core ${OpenCV_LIBS})

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(pr03 PRIVATE -Wall -Wextra -Wpedantic)
endif()
