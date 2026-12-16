cmake_minimum_required(VERSION 3.16)
project(freerknpu_consumer LANGUAGES CXX)

find_package(freerknpu 0.2.1 EXACT CONFIG REQUIRED)

add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE freerknpu::freerknpu)
