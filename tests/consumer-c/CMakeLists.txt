cmake_minimum_required(VERSION 3.16)
project(freerknpu_consumer_c LANGUAGES C)

find_package(freerknpu 0.2.1 EXACT CONFIG REQUIRED)

add_executable(consumer-c main.c)
target_link_libraries(consumer-c PRIVATE freerknpu::freerknpu)
