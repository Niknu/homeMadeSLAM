cmake_minimum_required(VERSION 4.2)
project(kitti_player)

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
find_package(imu REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED)
find_package(yaml-cpp REQUIRED)

add_executable(kitti_raw_player src/kitti_raw_player.cpp)
target_link_libraries(kitti_raw_player PRIVATE
  imu::imu
  rclcpp::rclcpp
  ${nav_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  tf2_eigen::tf2_eigen
  tf2_ros::tf2_ros
  cv_bridge::cv_bridge
  ${OpenCV_LIBS}
)

add_executable(euroc_player src/euroc_player.cpp)
target_link_libraries(euroc_player PRIVATE
  imu::imu
  rclcpp::rclcpp
  ${nav_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  tf2_eigen::tf2_eigen
  tf2_ros::tf2_ros
  cv_bridge::cv_bridge
  ${OpenCV_LIBS}
  yaml-cpp::yaml-cpp
)

add_executable(vio_viewer src/vio_viewer.cpp)
target_link_libraries(vio_viewer PRIVATE
  imu::imu
  rclcpp::rclcpp
  ${geometry_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${std_msgs_TARGETS}
  tf2_eigen::tf2_eigen
)

install(TARGETS kitti_raw_player euroc_player vio_viewer DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})

ament_package()
