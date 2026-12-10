#include "imu/kitti_raw.hpp"

#include <cv_bridge/cv_bridge.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <opencv2/imgcodecs.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_ros/static_transform_broadcaster.hpp>

#include <chrono>

namespace {

constexpr auto kTickPeriod = std::chrono::milliseconds(5);
constexpr int kQueueDepth = 10;
constexpr const char *kDisplayFrame = "odom"; // ENU, for visualisers
constexpr const char *kWorldFrame = "odom_ned";
// The ground truth has its own origin and yaw, so it is not in the EKF world.
constexpr const char *kGtFrame = "kitti_ned";
constexpr const char *kImuFrame = "imu_link";
constexpr const char *kCameraFrame = "cam0";

sensor_msgs::msg::CameraInfo cameraInfo(const std::filesystem::path &file) {
  const auto calib = readKittiCalib(file);
  const auto &size = calib.at("S_rect_00");
  const auto &P = calib.at("P_rect_00");
  sensor_msgs::msg::CameraInfo info;
  info.width = static_cast<uint32_t>(size.at(0));
  info.height = static_cast<uint32_t>(size.at(1));
  info.distortion_model = "plumb_bob";
  info.d.assign(5, 0.0); // rectified
  info.k = {P.at(0), P.at(1), P.at(2), P.at(4), P.at(5), P.at(6), P.at(8), P.at(9), P.at(10)};
  info.r = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::copy_n(P.begin(), info.p.size(), info.p.begin());
  return info;
}

} // namespace

// Plays a KITTI raw drive: rectified cam0 images, 100 Hz IMU (NED/FRD) and the
// GPS/INS ground truth, which is only for evaluation.
class KittiRawPlayer : public rclcpp::Node {
public:
  KittiRawPlayer() : Node("kitti_raw_player") {
    const std::filesystem::path oxtsDir = declare_parameter<std::string>(
        "oxts_dir", "/workspace/2011_09_26/2011_09_26_drive_0001_extract/oxts");
    imageDir_ = declare_parameter<std::string>(
        "image_dir", "/workspace/2011_09_26/2011_09_26_drive_0001_sync/image_00");
    const std::filesystem::path calibDir =
        declare_parameter<std::string>("calib_dir", "/workspace/2011_09_26");
    rate_ = declare_parameter("playback_rate", 1.0);
    const auto startDelay =
        rclcpp::Duration::from_seconds(declare_parameter("start_delay_s", 0.0));

    oxts_ = loadKittiOxts(oxtsDir);
    imageStamps_ = loadKittiTimestamps(imageDir_ / "timestamps.txt");
    cameraInfo_ = cameraInfo(calibDir / "calib_cam_to_cam.txt");
    cameraInfo_.header.frame_id = kCameraFrame;

    imuPub_ = create_publisher<sensor_msgs::msg::Imu>("/imu/data_raw",
                                                      rclcpp::SensorDataQoS());
    gtPub_ = create_publisher<nav_msgs::msg::Odometry>("/ground_truth/odom", kQueueDepth);
    imagePub_ =
        create_publisher<sensor_msgs::msg::Image>("/camera/left/image_raw", kQueueDepth);
    infoPub_ = create_publisher<sensor_msgs::msg::CameraInfo>(
        "/camera/left/camera_info", kQueueDepth);

    tfStatic_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(*this);
    auto camInImu = tf2::eigenToTransform(kittiCam0InImu(calibDir));
    camInImu.header.frame_id = kImuFrame;
    camInImu.child_frame_id = kCameraFrame;
    auto ned = tf2::eigenToTransform(Eigen::Isometry3d(kNedFromEnu));
    ned.header.frame_id = kDisplayFrame;
    ned.child_frame_id = kWorldFrame;
    tfStatic_->sendTransform({camInImu, ned});

    t0Data_ = std::min(oxts_.front().stampNs, imageStamps_.front());
    t0Ros_ = (now() + startDelay).nanoseconds();
    timer_ = create_wall_timer(kTickPeriod, [this] { tick(); });
    RCLCPP_INFO(get_logger(), "Playing %zu IMU samples and %zu images",
                oxts_.size(), imageStamps_.size());
  }

private:
  void tick() {
    const auto dataNow =
        t0Data_ + static_cast<int64_t>(static_cast<double>(now().nanoseconds() - t0Ros_) * rate_);
    while (iOxts_ < oxts_.size() && oxts_[iOxts_].stampNs <= dataNow)
      publishOxts(oxts_[iOxts_++]);
    while (iImage_ < imageStamps_.size() && imageStamps_[iImage_] <= dataNow)
      publishImage(iImage_++);
    if (iOxts_ == oxts_.size() && iImage_ == imageStamps_.size()) {
      RCLCPP_INFO(get_logger(), "Finished playback");
      timer_->cancel();
    }
  }

  // Dataset time shifted to start now, so dt stays the recorded dt.
  rclcpp::Time stamp(int64_t dataNs) const {
    return rclcpp::Time(t0Ros_ + (dataNs - t0Data_), RCL_ROS_TIME);
  }

  void publishOxts(const KittiOxtsRow &row) {
    const ImuSample s = kittiImu(row);
    sensor_msgs::msg::Imu imu;
    imu.header.stamp = stamp(row.stampNs);
    imu.header.frame_id = kImuFrame;
    imu.orientation_covariance[0] = -1; // no orientation
    tf2::toMsg(s.acc, imu.linear_acceleration);
    tf2::toMsg(s.gyro, imu.angular_velocity);
    imuPub_->publish(imu);

    const NavState x = kittiNavState(row, oxts_.front());
    nav_msgs::msg::Odometry gt;
    gt.header.stamp = imu.header.stamp;
    gt.header.frame_id = kGtFrame;
    gt.child_frame_id = kImuFrame;
    gt.pose.pose = tf2::toMsg(x.pose());
    const Eigen::Vector3d vBody = x.q_wb.inverse() * x.v; // child frame
    tf2::toMsg(vBody, gt.twist.twist.linear);
    gtPub_->publish(gt);
  }

  void publishImage(std::size_t i) {
    const auto file = kittiDataFile(imageDir_, i, ".png");
    const cv::Mat img = cv::imread(file.string(), cv::IMREAD_GRAYSCALE);
    if (img.empty()) {
      RCLCPP_WARN(get_logger(), "Cannot read %s", file.c_str());
      return;
    }
    std_msgs::msg::Header header;
    header.stamp = stamp(imageStamps_[i]);
    header.frame_id = kCameraFrame;
    imagePub_->publish(*cv_bridge::CvImage(header, "mono8", img).toImageMsg());
    cameraInfo_.header.stamp = header.stamp;
    infoPub_->publish(cameraInfo_);
  }

  std::filesystem::path imageDir_;
  double rate_;
  std::vector<KittiOxtsRow> oxts_;
  std::vector<int64_t> imageStamps_;
  sensor_msgs::msg::CameraInfo cameraInfo_;
  std::size_t iOxts_ = 0, iImage_ = 0;
  int64_t t0Data_ = 0, t0Ros_ = 0;

  rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr imuPub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr gtPub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr imagePub_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr infoPub_;
  std::unique_ptr<tf2_ros::StaticTransformBroadcaster> tfStatic_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char *argv[]) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<KittiRawPlayer>());
  rclcpp::shutdown();
  return 0;
}
