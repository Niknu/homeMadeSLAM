#pragma once

#include "frontend/frontend.hpp"

#include <builtin_interfaces/msg/time.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <image_geometry/pinhole_camera_model.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/header.hpp>
#include <tf2_ros/transform_broadcaster.hpp>

#include <opencv2/core.hpp>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

class FrontendNode : public rclcpp::Node {
public:
  FrontendNode();

private:
  void onImage(const sensor_msgs::msg::Image::ConstSharedPtr &msg);
  void publishPose(const cv::Matx44d &T_wc,
                   const builtin_interfaces::msg::Time &stamp);
  void publishTracks(const std::vector<std::pair<uint64_t, cv::Point2f>> &tracks,
                     const std_msgs::msg::Header &header);
  void addToMap(const std::vector<cv::Point3f> &pointsWorld);
  void publishMap(const builtin_interfaces::msg::Time &stamp);

  FrontendClass front_;

  std::string worldFrame_;
  std::string cameraFrame_;
  bool alignWorldWithRos_{true};
  int64_t mapPointStride_{2};
  int64_t mapPublishEveryN_{5};
  std::size_t maxMapPoints_{300000};
  cv::Matx44d A_;

  image_geometry::PinholeCameraModel camera_; // from the first camera_info
  bool useGtScale_{false};
  std::map<int64_t, cv::Vec3d> gtPositions_;
  std::optional<int64_t> prevStampNs_;
  int64_t frameCount_{0};
  nav_msgs::msg::Path path_;
  std::deque<cv::Point3f> map_;

  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr imageSub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr cameraInfoSub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr gtSub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr posePub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pathPub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr mapPub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr tracksPub_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tfBroadcaster_;
};
