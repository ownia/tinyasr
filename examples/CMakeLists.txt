cmake_minimum_required(VERSION 3.16)
project(tinyasr_example LANGUAGES CXX)

set(TINYASR_LIBRARY "${CMAKE_CURRENT_SOURCE_DIR}/../target/release/libtinyasr.a"
    CACHE FILEPATH "Path to the tinyasr static library built with the c-api feature")
if(NOT EXISTS "${TINYASR_LIBRARY}")
    message(FATAL_ERROR "Static library not found: ${TINYASR_LIBRARY}\n"
        "Run `cargo build --release --features c-api` from the repository root or set TINYASR_LIBRARY.")
endif()

find_package(Threads REQUIRED)
add_library(tinyasr STATIC IMPORTED)
set_target_properties(tinyasr PROPERTIES
    IMPORTED_LOCATION "${TINYASR_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/../include")

add_executable(tinyasr-example asr.cpp)
target_compile_features(tinyasr-example PRIVATE cxx_std_17)
target_link_libraries(tinyasr-example PRIVATE tinyasr Threads::Threads ${CMAKE_DL_LIBS} m)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(tinyasr-example PRIVATE rt util)
endif()
