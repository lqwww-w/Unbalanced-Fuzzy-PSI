cmake_minimum_required(VERSION 3.20)

project(bfv_fuzzy_psi LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(SEAL REQUIRED)
find_package(Boost REQUIRED)
find_package(boost_throw_exception CONFIG QUIET)
find_package(Threads REQUIRED)

add_library(fpsi_core
    src/config.cpp
    src/csv.cpp
    src/dataset.cpp
    src/boost_throw_exception.cpp
    src/plain_poly.cpp
    src/protocol.cpp
)

target_include_directories(fpsi_core PUBLIC include)
target_link_libraries(fpsi_core PUBLIC SEAL::seal Boost::headers Threads::Threads)
if(TARGET Boost::throw_exception)
    target_link_libraries(fpsi_core PUBLIC Boost::throw_exception)
endif()
if(MSVC)
    target_compile_options(fpsi_core PUBLIC /EHsc)
endif()

add_executable(fpsi_bench src/main.cpp)
target_link_libraries(fpsi_bench PRIVATE fpsi_core)


