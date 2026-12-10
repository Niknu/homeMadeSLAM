#include "frontend/frontend_node.hpp"

#include <rclcpp/rclcpp.hpp>

#include <cv_bridge/cv_bridge.hpp> // converts between ROS 2 image messages and OpenCV images
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2/LinearMath/Matrix3x3.hpp>
#include <tf2/LinearMath/Quaternion.hpp>

#include <algorithm>
#include <exception>

FrontendNode::FrontendNode() : Node("slam_frontend") {
  const auto imageTopic = declare_parameter<std::string>(
      "image_topic", "/kitti/camera/left/image_raw");
  const auto cameraInfoTopic = declare_parameter<std::string>(
      "camera_info_topic", "/kitti/camera/left/camera_info");
  worldFrame_ = declare_parameter<std::string>("world_frame", "world");
  cameraFrame_ =
      declare_parameter<std::string>("camera_frame", "camera_optical_frame");
  front_.setTranslationScale(
      declare_parameter<double>("translation_scale", 1.0));
  front_.setStandstillThresholds(
      declare_parameter<double>("standstill_flow_px", 1.0),
      declare_parameter<double>("standstill_static_fraction", 0.3),
      declare_parameter<double>("keyframe_min_parallax_px", 5.0));
  front_.setTrackingThresholds(
      static_cast<int>(declare_parameter<int64_t>("min_pnp_inliers", 30)),
      declare_parameter<double>("pnp_reprojection_px", 2.0),
      declare_parameter<double>("min_parallax_deg", 1.0));
  alignWorldWithRos_ = declare_parameter<bool>("align_world_with_ros", true);
  const auto gtTopic = declare_parameter<std::string>(
      "ground_truth_topic", "/kitti/ground_truth/pose_world");
  useGtScale_ = declare_parameter<bool>("use_gt_scale", false);
  mapPointStride_ =
      std::max<int64_t>(1, declare_parameter<int64_t>("map_point_stride", 2));
  mapPublishEveryN_ = std::max<int64_t>(
      1, declare_parameter<int64_t>("map_publish_every_n_frames", 5));
  maxMapPoints_ = static_cast<std::size_t>(std::max<int64_t>(
      1, declare_parameter<int64_t>("max_map_points", 300000)));

  // Optical frame of the first camera (x right, y down, z forward) ->
  // ROS world (x forward, y left, z up).
  A_ = cv::Matx44d::eye();
  if (alignWorldWithRos_) {
    A_ = cv::Matx44d(0, 0, 1, 0,  //
                     -1, 0, 0, 0, //
                     0, -1, 0, 0, //
                     0, 0, 0, 1);
  }

  posePub_ = create_publisher<geometry_msgs::msg::PoseStamped>(
      "/vslam/frontend/pose", 10);
  pathPub_ = create_publisher<nav_msgs::msg::Path>("/vslam/frontend/path", 10);
  mapPub_ =
      create_publisher<sensor_msgs::msg::PointCloud2>("/vslam/frontend/map", 1);
  tracksPub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
      "/vslam/frontend/tracks", 10);
  tfBroadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

  cameraInfoSub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
      cameraInfoTopic, 10,
      [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr msg) {
        if (camera_.initialized())
          return;
        camera_.fromCameraInfo(msg);
        // Images are rectified to P, so P holds their intrinsics.
        const cv::Mat K(camera_.projectionMatrix().get_minor<3, 3>(0, 0));
        front_.setK(K);
        RCLCPP_INFO_STREAM(get_logger(), "Camera intrinsics from camera_info:\n"
                                             << K << "\nDistortion "
                                             << msg->distortion_model << " "
                                             << cv::Mat(msg->d).t());
      });

  // Ground truth positions, keyed by stamp, so each processed image can look
  // up the true step length (only used with use_gt_scale).
  gtSub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
      gtTopic, 50, [this](geometry_msgs::msg::PoseStamped::ConstSharedPtr m) {
        const auto &p = m->pose.position;
        gtPositions_[rclcpp::Time(m->header.stamp).nanoseconds()] =
            cv::Vec3d(p.x, p.y, p.z);
        while (gtPositions_.size() > 500)
          gtPositions_.erase(gtPositions_.begin());
      });

  // Depth 1: if SIFT is slower than the camera, drop old frames.
  imageSub_ = create_subscription<sensor_msgs::msg::Image>(
      imageTopic, rclcpp::QoS(1),
      [this](sensor_msgs::msg::Image::ConstSharedPtr msg) { onImage(msg); });

  RCLCPP_INFO(get_logger(), "Listening for images on %s", imageTopic.c_str());
}

void FrontendNode::onImage(const sensor_msgs::msg::Image::ConstSharedPtr &msg) {
  if (!camera_.initialized()) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                         "Image skipped: no camera_info yet");
    return;
  }
  cv::Mat img;
  try {
    // Copies the image as it is when there is no distortion.
    camera_.rectifyImage(cv_bridge::toCvShare(msg, "bgr8")->image, img);
  } catch (const std::exception &e) { // cv_bridge, or rectifying failed
    RCLCPP_WARN(get_logger(), "Image skipped: %s", e.what());
    return;
  }

  const int64_t stampNs = rclcpp::Time(msg->header.stamp).nanoseconds();
  if (useGtScale_ && prevStampNs_) {
    auto cur = gtPositions_.find(stampNs);
    auto prev = gtPositions_.find(*prevStampNs_);
    if (cur != gtPositions_.end() && prev != gtPositions_.end()) {
      front_.setNextStepLength(cv::norm(cur->second - prev->second));
    } else {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                           "use_gt_scale: no ground truth for this stamp");
    }
  }

  FrameResult result;
  try {
    result = front_.processFrame(img);
    // While standing still the keyframe is kept, so the GT step length must
    // still be measured from the keyframe's stamp.
    if (!result.standingStill)
      prevStampNs_ = stampNs;
  } catch (const std::exception &e) {
    RCLCPP_WARN(get_logger(), "Frame skipped: %s", e.what());
    return;
  }

  if (result.scaleReset)
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                         "Tracking lost, re-initialised scale from last "
                         "step length");
  if (!result.standingStill)
    RCLCPP_DEBUG(get_logger(), "step %.3f, tracked points %d, new points %zu",
                 result.stepLength, result.trackedPoints,
                 result.pointsWorld.size());

  const auto &stamp = msg->header.stamp;
  publishTracks(result.tracks, msg->header);
  publishPose(cv::Matx44d(result.T_wc), stamp);
  addToMap(result.pointsWorld);

  if (++frameCount_ % mapPublishEveryN_ == 0)
    publishMap(stamp);
}

void FrontendNode::publishPose(const cv::Matx44d &T_wc,
                               const builtin_interfaces::msg::Time &stamp) {
  const cv::Matx44d T = A_ * T_wc;

  tf2::Matrix3x3 rot(T(0, 0), T(0, 1), T(0, 2), //
                     T(1, 0), T(1, 1), T(1, 2), //
                     T(2, 0), T(2, 1), T(2, 2));
  tf2::Quaternion q;
  rot.getRotation(q);

  geometry_msgs::msg::PoseStamped pose;
  pose.header.stamp = stamp;
  pose.header.frame_id = worldFrame_;
  pose.pose.position.x = T(0, 3);
  pose.pose.position.y = T(1, 3);
  pose.pose.position.z = T(2, 3);
  pose.pose.orientation.x = q.x();
  pose.pose.orientation.y = q.y();
  pose.pose.orientation.z = q.z();
  pose.pose.orientation.w = q.w();
  posePub_->publish(pose);

  path_.header = pose.header;
  path_.poses.push_back(pose);
  pathPub_->publish(path_);

  geometry_msgs::msg::TransformStamped tf;
  tf.header = pose.header;
  tf.child_frame_id = cameraFrame_;
  tf.transform.translation.x = pose.pose.position.x;
  tf.transform.translation.y = pose.pose.position.y;
  tf.transform.translation.z = pose.pose.position.z;
  tf.transform.rotation = pose.pose.orientation;
  tfBroadcaster_->sendTransform(tf);
}

// Undistorted normalised coordinates, for the MSCKF.
void FrontendNode::publishTracks(
    const std::vector<std::pair<uint64_t, cv::Point2f>> &tracks,
    const std_msgs::msg::Header &header) {
  sensor_msgs::msg::PointCloud2 cloud;
  cloud.header = header;
  sensor_msgs::PointCloud2Modifier modifier(cloud);
  modifier.setPointCloud2Fields(3, "x", 1, sensor_msgs::msg::PointField::FLOAT32,
                                "y", 1, sensor_msgs::msg::PointField::FLOAT32,
                                "id", 1, sensor_msgs::msg::PointField::UINT32);
  modifier.resize(tracks.size());

  sensor_msgs::PointCloud2Iterator<float> x(cloud, "x"), y(cloud, "y");
  sensor_msgs::PointCloud2Iterator<uint32_t> id(cloud, "id");
  for (const auto &[trackId, px] : tracks) {
    const cv::Point3d ray = camera_.projectPixelTo3dRay(px);
    *x = static_cast<float>(ray.x / ray.z);
    *y = static_cast<float>(ray.y / ray.z);
    *id = static_cast<uint32_t>(trackId);
    ++x, ++y, ++id;
  }
  tracksPub_->publish(cloud);
}

void FrontendNode::addToMap(const std::vector<cv::Point3f> &pointsWorld) {
  for (std::size_t i = 0; i < pointsWorld.size();
       i += static_cast<std::size_t>(mapPointStride_)) {
    const auto &p = pointsWorld[i];
    const cv::Vec4d X = A_ * cv::Vec4d(p.x, p.y, p.z, 1.0);
    map_.emplace_back(X[0], X[1], X[2]);
  }
  while (map_.size() > maxMapPoints_)
    map_.pop_front();
}

void FrontendNode::publishMap(const builtin_interfaces::msg::Time &stamp) {
  sensor_msgs::msg::PointCloud2 cloud;
  cloud.header.stamp = stamp;
  cloud.header.frame_id = worldFrame_;

  sensor_msgs::PointCloud2Modifier modifier(cloud);
  modifier.setPointCloud2FieldsByString(1, "xyz");
  modifier.resize(map_.size());

  sensor_msgs::PointCloud2Iterator<float> x(cloud, "x"), y(cloud, "y"),
      z(cloud, "z");
  for (const auto &p : map_) {
    *x = p.x;
    *y = p.y;
    *z = p.z;
    ++x, ++y, ++z;
  }
  mapPub_->publish(cloud);
}

int main(int argc, char *argv[]) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<FrontendNode>());
  rclcpp::shutdown();
  return 0;
}
