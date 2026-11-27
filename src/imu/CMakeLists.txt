cmake_minimum_required(VERSION 4.2)
project(imu)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(eigen3_cmake_module REQUIRED)
find_package(Eigen3 REQUIRED)

add_library(imu STATIC
  src/kitti_oxts.cpp
  src/imu_ekf.cpp
)

target_include_directories(imu PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_link_libraries(imu PUBLIC Eigen3::Eigen)

install(DIRECTORY include/ DESTINATION include)
install(TARGETS imu EXPORT export_imu
  ARCHIVE DESTINATION lib
)

ament_export_targets(export_imu HAS_LIBRARY_TARGET)
ament_export_dependencies(eigen3_cmake_module Eigen3)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_imu test/test_imu.cpp)
  target_link_libraries(test_imu imu)
  target_compile_definitions(test_imu PRIVATE
    KITTI_OXTS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../2011_09_26/2011_09_26_drive_0001_extract/oxts"
  )
endif()

ament_package()
