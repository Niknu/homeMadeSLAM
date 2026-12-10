cmake_minimum_required(VERSION 4.2)
project(imu)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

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
  src/kitti_raw.cpp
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

# ROS node; the imu library above stays ROS-free.
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(yaml-cpp REQUIRED)

add_executable(imu_ekf_node src/imu_ekf_node.cpp)
target_link_libraries(imu_ekf_node PRIVATE
  imu
  rclcpp::rclcpp
  ${geometry_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  ${std_msgs_TARGETS}
  tf2_eigen::tf2_eigen
  tf2_ros::tf2_ros
  yaml-cpp::yaml-cpp
)
install(TARGETS imu_ekf_node DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_imu test/test_imu.cpp)
  target_link_libraries(test_imu imu)
  target_compile_definitions(test_imu PRIVATE
    KITTI_OXTS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../2011_09_26/2011_09_26_drive_0001_extract/oxts"
    KITTI_CALIB_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../2011_09_26"
  )
endif()

ament_package()
