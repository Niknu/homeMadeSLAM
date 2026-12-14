cmake_minimum_required(VERSION 4.2)
project(frontend)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()


# find dependencies
set(ROS_PACKAGE_DEPENDENCIES
    ament_cmake
    rclcpp
    std_msgs
    sensor_msgs
    geometry_msgs
    nav_msgs
    tf2
    tf2_ros
    tf2_eigen
    cv_bridge
    image_transport
    image_geometry
    OpenCV
    yaml-cpp
)

foreach(dep IN LISTS ROS_PACKAGE_DEPENDENCIES)
  find_package(${dep} REQUIRED)
endforeach()

find_package(eigen3_cmake_module REQUIRED)
find_package(Eigen3 REQUIRED)

# uncomment the following section in order to fill in
# further dependencies manually.
# find_package(<dependency> REQUIRED)

add_library(frontend_core STATIC
  src/frontend.cpp
  src/local_ba.cpp
)

target_include_directories(frontend_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_link_libraries(frontend_core PUBLIC
  ${OpenCV_LIBS}
  Eigen3::Eigen
)

add_executable(poseFromVideoFeed_node
  src/frontend_node.cpp
)

target_link_libraries(poseFromVideoFeed_node PRIVATE
  frontend_core
  rclcpp::rclcpp
  std_msgs::std_msgs
  sensor_msgs::sensor_msgs
  ${geometry_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  tf2::tf2
  tf2_ros::tf2_ros
  cv_bridge::cv_bridge
  image_transport::image_transport
  image_geometry::image_geometry
)

# IMU sample and state types, also used by the dataset players.
add_library(imu_types INTERFACE)
target_include_directories(imu_types INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(imu_types INTERFACE Eigen3::Eigen)

install(DIRECTORY include/ DESTINATION include)
install(TARGETS imu_types EXPORT export_frontend)
ament_export_targets(export_frontend)
ament_export_dependencies(eigen3_cmake_module Eigen3)

# MSCKF on IMU and the tracks above; the library stays ROS- and OpenCV-free.
add_library(imu_ekf STATIC src/imu_ekf.cpp)
target_link_libraries(imu_ekf PUBLIC imu_types)

add_executable(imu_ekf_node src/imu_ekf_node.cpp)
target_link_libraries(imu_ekf_node PRIVATE
  imu_ekf
  rclcpp::rclcpp
  ${geometry_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  ${std_msgs_TARGETS}
  tf2_eigen::tf2_eigen
  tf2_ros::tf2_ros
  yaml-cpp::yaml-cpp
)

install(TARGETS
  poseFromVideoFeed_node
  imu_ekf_node
  DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY
  launch
  DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()

  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_imu_ekf test/test_imu_ekf.cpp)
  target_link_libraries(test_imu_ekf imu_ekf)
endif()

ament_package()
