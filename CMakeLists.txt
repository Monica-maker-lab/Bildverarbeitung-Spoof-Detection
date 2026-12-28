cmake_minimum_required(VERSION 3.26)
project(spoof_detection_taeuschungserkennung LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Installationspfad der lokal installierten DepthAI-Bibliothek.
list(PREPEND CMAKE_PREFIX_PATH "$ENV{HOME}/depthai")

find_package(depthai CONFIG REQUIRED)
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc highgui dnn)

add_executable(spoof_detection main.cpp)

target_include_directories(spoof_detection PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(spoof_detection PRIVATE depthai::core ${OpenCV_LIBS})

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(spoof_detection PRIVATE -Wall -Wextra -Wpedantic)
endif()


