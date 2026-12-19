cmake_minimum_required(VERSION 3.16)
project(go2_dds CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# unitree_sdk2 is installed locally in third_party/install (see README.md)
get_filename_component(PROJECT_ROOT "${PROJECT_SOURCE_DIR}/../.." ABSOLUTE)
set(SDK_DIR "${PROJECT_ROOT}/third_party/install" CACHE PATH "unitree_sdk2 install prefix")

# Unitree's SDK ships its own CycloneDDS (0.10.2). ROS 2 brings another one (0.10.5) and puts it on
# LD_LIBRARY_PATH; loading that one here crashes ("free(): invalid pointer"). DT_RPATH (old dtags) is
# searched before LD_LIBRARY_PATH, so these binaries always get the SDK's libraries, in any terminal.
add_link_options(-Wl,--disable-new-dtags)

add_library(go2_dds SHARED go2_dds.cpp)
target_include_directories(go2_dds PRIVATE ${SDK_DIR}/include ${SDK_DIR}/include/ddscxx)
target_link_directories(go2_dds PRIVATE ${SDK_DIR}/lib)
target_link_libraries(go2_dds PRIVATE unitree_sdk2 ddsc ddscxx rt pthread)
set_target_properties(go2_dds PROPERTIES BUILD_RPATH "${SDK_DIR}/lib")

add_executable(dds_tool dds_tool.cpp)
target_include_directories(dds_tool PRIVATE ${SDK_DIR}/include ${SDK_DIR}/include/ddscxx)
target_link_directories(dds_tool PRIVATE ${SDK_DIR}/lib)
target_link_libraries(dds_tool PRIVATE unitree_sdk2 ddsc ddscxx rt pthread)
set_target_properties(dds_tool PROPERTIES BUILD_RPATH "${SDK_DIR}/lib")
