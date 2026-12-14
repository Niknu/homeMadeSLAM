#include "frontend/imu_sample.hpp"
#include "frontend/nav_state.hpp"

#include <cv_bridge/cv_bridge.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <opencv2/imgcodecs.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_ros/static_transform_broadcaster.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace {

constexpr auto kTickPeriod = std::chrono::milliseconds(5);
constexpr int kQueueDepth = 10;
constexpr const char *kDisplayFrame = "odom"; // ENU, for visualisers
constexpr const char *kWorldFrame = "odom_ned";
// The ground truth has its own origin and yaw, so it is not in the EKF world.
constexpr const char *kGtFrame = "euroc_ned";
constexpr const char *kImuFrame = "imu_link";
constexpr const char *kCameraFrame = "cam0";

// ENU <-> NED; its own inverse.
const Eigen::Matrix3d kNedFromEnu{{0, 1, 0}, {1, 0, 0}, {0, 0, -1}};

// The ground-truth world is z up; turned about x it is z down, as the EKF's.
const Eigen::Matrix3d kZDownFromZUp = Eigen::Vector3d(1, -1, -1).asDiagonal();

// One line of an EuRoC data.csv: the ns stamp, then the numeric columns.
struct CsvRow {
  int64_t stampNs;
  std::vector<double> v;
};

std::vector<CsvRow> readCsv(const std::filesystem::path &file) {
  std::ifstream in(file);
  if (!in)
    throw std::runtime_error("EuRoC: cannot read " + file.string());
  std::vector<CsvRow> rows;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    std::istringstream ss(line);
    CsvRow row{};
    ss >> row.stampNs;
    for (double x; ss.ignore(1, ',') && ss >> x;)
      row.v.push_back(x);
    rows.push_back(std::move(row));
  }
  return rows;
}

} // namespace

// Plays an EuRoC MAV sequence in ASL format: raw cam0 images with their
// distortion in camera_info, 200 Hz IMU and the ground truth, which is only
// for evaluation.
class EurocPlayer : public rclcpp::Node {
public:
  EurocPlayer() : Node("euroc_player") {
    const std::filesystem::path dir = declare_parameter<std::string>(
        "dataset_dir", "/workspace/machine_hall/MH_02_easy/mav0");
    rate_ = declare_parameter("playback_rate", 1.0);
    const auto startDelay =
        rclcpp::Duration::from_seconds(declare_parameter("start_delay_s", 0.0));

    imu_ = readCsv(dir / "imu0/data.csv");
    gt_ = readCsv(dir / "state_groundtruth_estimate0/data.csv");
    images_ = readCsv(dir / "cam0/data.csv");
    imageDir_ = dir / "cam0/data";

    // The IMU is the body frame (imu0 T_BS is identity).
    const YAML::Node cam = YAML::LoadFile(dir / "cam0/sensor.yaml");
    const auto in = cam["intrinsics"].as<std::vector<double>>(); // fu fv cu cv
    const auto size = cam["resolution"].as<std::vector<uint32_t>>();
    const cv::Matx33d K(in.at(0), 0, in.at(2), 0, in.at(1), in.at(3), 0, 0, 1);
    cameraInfo_.header.frame_id = kCameraFrame;
    cameraInfo_.width = size.at(0);
    cameraInfo_.height = size.at(1);
    // radial-tangential k1 k2 p1 p2 is plumb_bob without k3.
    cameraInfo_.distortion_model = "plumb_bob";
    cameraInfo_.d = cam["distortion_coefficients"].as<std::vector<double>>();
    cameraInfo_.d.resize(5, 0.0);
    std::copy(K.val, K.val + 9, cameraInfo_.k.begin());
    cameraInfo_.r = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    cameraInfo_.p = {K(0, 0), 0, K(0, 2), 0, 0, K(1, 1), K(1, 2), 0, 0, 0, 1, 0};

    imuPub_ = create_publisher<sensor_msgs::msg::Imu>("/imu/data_raw",
                                                      rclcpp::SensorDataQoS());
    gtPub_ = create_publisher<nav_msgs::msg::Odometry>("/ground_truth/odom", kQueueDepth);
    imagePub_ =
        create_publisher<sensor_msgs::msg::Image>("/camera/left/image_raw", kQueueDepth);
    infoPub_ = create_publisher<sensor_msgs::msg::CameraInfo>(
        "/camera/left/camera_info", kQueueDepth);

    const auto T_bc = cam["T_BS"]["data"].as<std::vector<double>>();
    tfStatic_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(*this);
    auto camInImu = tf2::eigenToTransform(Eigen::Isometry3d(
        Eigen::Map<const Eigen::Matrix<double, 4, 4, Eigen::RowMajor>>(T_bc.data())));
    camInImu.header.frame_id = kImuFrame;
    camInImu.child_frame_id = kCameraFrame;
    auto ned = tf2::eigenToTransform(Eigen::Isometry3d(kNedFromEnu));
    ned.header.frame_id = kDisplayFrame;
    ned.child_frame_id = kWorldFrame;
    tfStatic_->sendTransform({camInImu, ned});

    // Skips e.g. a hand-held start, as OpenVINS does on EuRoC.
    t0Data_ = std::min(imu_.front().stampNs, images_.front().stampNs) +
              static_cast<int64_t>(declare_parameter("skip_s", 0.0) *
                                   static_cast<double>(kNsPerSec));
    const auto firstFromStart = [this](const std::vector<CsvRow> &rows) {
      return static_cast<std::size_t>(
          std::ranges::lower_bound(rows, t0Data_, {}, &CsvRow::stampNs) - rows.begin());
    };
    iImu_ = firstFromStart(imu_);
    iGt_ = firstFromStart(gt_);
    iImage_ = firstFromStart(images_);
    t0Ros_ = (now() + startDelay).nanoseconds();
    timer_ = create_wall_timer(kTickPeriod, [this] { tick(); });
    RCLCPP_INFO(get_logger(), "Playing %zu IMU samples and %zu images",
                imu_.size(), images_.size());
  }

private:
  void tick() {
    const auto dataNow =
        t0Data_ + static_cast<int64_t>(static_cast<double>(now().nanoseconds() - t0Ros_) * rate_);
    while (iImu_ < imu_.size() && imu_[iImu_].stampNs <= dataNow)
      publishImu(imu_[iImu_++]);
    while (iGt_ < gt_.size() && gt_[iGt_].stampNs <= dataNow)
      publishGt(gt_[iGt_++]);
    while (iImage_ < images_.size() && images_[iImage_].stampNs <= dataNow)
      publishImage(images_[iImage_++].stampNs);
    if (iImu_ == imu_.size() && iGt_ == gt_.size() && iImage_ == images_.size()) {
      RCLCPP_INFO(get_logger(), "Finished playback");
      timer_->cancel();
    }
  }

  // Dataset time shifted to start now, so dt stays the recorded dt.
  rclcpp::Time stamp(int64_t dataNs) const {
    return rclcpp::Time(t0Ros_ + (dataNs - t0Data_), RCL_ROS_TIME);
  }

  // w_RS_S xyz, a_RS_S xyz
  void publishImu(const CsvRow &row) {
    sensor_msgs::msg::Imu imu;
    imu.header.stamp = stamp(row.stampNs);
    imu.header.frame_id = kImuFrame;
    imu.orientation_covariance[0] = -1; // no orientation
    tf2::toMsg(Eigen::Vector3d(row.v.at(3), row.v.at(4), row.v.at(5)), imu.linear_acceleration);
    tf2::toMsg(Eigen::Vector3d(row.v.at(0), row.v.at(1), row.v.at(2)), imu.angular_velocity);
    imuPub_->publish(imu);
  }

  // p_RS_R xyz, q_RS wxyz, v_RS_R xyz, biases
  void publishGt(const CsvRow &row) {
    const Eigen::Quaterniond q(row.v.at(3), row.v.at(4), row.v.at(5), row.v.at(6));
    NavState x;
    x.p = kZDownFromZUp * Eigen::Vector3d(row.v.at(0), row.v.at(1), row.v.at(2));
    x.v = kZDownFromZUp * Eigen::Vector3d(row.v.at(7), row.v.at(8), row.v.at(9));
    x.q_wb = Eigen::Quaterniond(kZDownFromZUp * q.normalized().toRotationMatrix());
    nav_msgs::msg::Odometry gt;
    gt.header.stamp = stamp(row.stampNs);
    gt.header.frame_id = kGtFrame;
    gt.child_frame_id = kImuFrame;
    gt.pose.pose = tf2::toMsg(x.pose());
    const Eigen::Vector3d vBody = x.q_wb.inverse() * x.v; // child frame
    tf2::toMsg(vBody, gt.twist.twist.linear);
    gtPub_->publish(gt);
  }

  void publishImage(int64_t stampNs) {
    const auto file = imageDir_ / (std::to_string(stampNs) + ".png");
    const cv::Mat img = cv::imread(file.string(), cv::IMREAD_GRAYSCALE);
    if (img.empty()) {
      RCLCPP_WARN(get_logger(), "Cannot read %s", file.c_str());
      return;
    }
    std_msgs::msg::Header header;
    header.stamp = stamp(stampNs);
    header.frame_id = kCameraFrame;
    imagePub_->publish(*cv_bridge::CvImage(header, "mono8", img).toImageMsg());
    cameraInfo_.header.stamp = header.stamp;
    infoPub_->publish(cameraInfo_);
  }

  std::filesystem::path imageDir_;
  double rate_;
  std::vector<CsvRow> imu_, gt_, images_;
  sensor_msgs::msg::CameraInfo cameraInfo_;
  std::size_t iImu_ = 0, iGt_ = 0, iImage_ = 0;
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
  rclcpp::spin(std::make_shared<EurocPlayer>());
  rclcpp::shutdown();
  return 0;
}
