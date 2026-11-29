cmake_minimum_required(VERSION 3.15)

project(MachineLearning)

set(CMAKE_CXX_STANDARD 17) 
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(include)

add_executable( k_nearest 
                examples/KNearest.cpp)
                
add_executable( log_reg 
                examples/test_log_reg.cpp)

# Set executable output directory
set_target_properties(k_nearest PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

set_target_properties(log_reg PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
