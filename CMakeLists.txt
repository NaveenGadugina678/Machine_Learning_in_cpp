cmake_minimum_required(VERSION 3.15)

project(MachineLearning)

set(CMAKE_CXX_STANDARD 17) 
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(include)

add_executable( bin/k_nearest 
                examples/KNearest.cpp)
                
add_executable( bin/log_reg 
                examples/tesst_log_reg.cpp)
