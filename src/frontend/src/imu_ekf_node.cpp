#include "frontend/imu_ekf.hpp"

#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <std_msgs/msg/header.hpp>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_broadcaster.hpp>
#include <tf2_ros/transform_listener.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <deque>

namespace {

// IMU older than this (plus the init window) is integrated, or dropped before
// init, instead of waiting for features.
constexpr int64_t kMaxFrameLatencyNs = 7 * kNsPerSec / 2;
// A larger step back in time means the clock restarted (e.g. a looping bag);
// a smaller one is a late sample.
constexpr int64_t kClockResetNs = kNsPerSec;
// Features this far ahead of the IMU are on another clock, or the IMU has
// stopped.
constexpr int64_t kMaxFrameLeadNs = kNsPerSec;

constexpr int kQueueDepth = 10;
constexpr int kWarnPeriodMs = 2000;

int64_t toNs(const builtin_interfaces::msg::Time &t) {
  return rclcpp::Time(t).nanoseconds();
}

struct Frame {
  int64_t stampNs;
  std::vector<FeatureObs> features;
};

} // namespace

// MSCKF on IMU and the frontend's feature tracks. Starts from a static IMU
// window, once the sensor begins to move.
class ImuEkfNode : public rclcpp::Node {
public:
  ImuEkfNode() : Node("imu_ekf") {
    const auto imuTopic = declare_parameter<std::string>("imu_topic", "/imu/data_raw");
    const auto tracksTopic =
        declare_parameter<std::string>("tracks_topic", "/vslam/frontend/tracks");
    const auto cameraInfoTopic =
        declare_parameter<std::string>("camera_info_topic", "/camera/left/camera_info");
    worldFrame_ = declare_parameter<std::string>("world_frame", "odom_ned");
    imuFrame_ = declare_parameter<std::string>("imu_frame", "imu_link");
    cameraFrame_ = declare_parameter<std::string>("camera_frame", "cam0");

    // A Kalibr-format IMU file (e.g. EuRoC imu0/sensor.yaml) sets the noise
    // defaults; the noise parameters still override it.
    const auto calibFile = declare_parameter<std::string>("imu_calib_file", "");
    const YAML::Node calib = calibFile.empty() ? YAML::Node() : YAML::LoadFile(calibFile);
    noise_ = {
        declare_parameter("acc_noise", calib["accelerometer_noise_density"].as<double>(0.02)),
        declare_parameter("gyro_noise", calib["gyroscope_noise_density"].as<double>(0.002)),
        declare_parameter("acc_bias_walk", calib["accelerometer_random_walk"].as<double>(0.002)),
        declare_parameter("gyro_bias_walk", calib["gyroscope_random_walk"].as<double>(2e-5))};
    sigmaPx_ = declare_parameter("feature_sigma_px", 1.0);
    config_.maxClones = static_cast<std::size_t>(declare_parameter<int64_t>("max_clones", 11));
    config_.chi2Multiplier = declare_parameter("chi2_multiplier", 1.0);
    initWindowNs_ = static_cast<int64_t>(
        declare_parameter("init_window_s", 2.0) * static_cast<double>(kNsPerSec));
    initMaxDisparityPx_ = declare_parameter("init_max_disparity", 10.0);

    const auto sq = [](double x) { return x * x; };
    ImuEkf::ImuVec p0;
    p0 << Eigen::Vector3d::Constant(sq(declare_parameter("init_pos_std", 0.1))),
        Eigen::Vector3d::Constant(sq(declare_parameter("init_vel_std", 0.5))),
        Eigen::Vector3d::Constant(sq(declare_parameter("init_att_std", 0.02))),
        Eigen::Vector3d::Constant(sq(declare_parameter("init_acc_bias_std", 0.1))),
        Eigen::Vector3d::Constant(sq(declare_parameter("init_gyro_bias_std", 0.005)));
    P0_ = p0.asDiagonal();
    maxImuGapNs_ = static_cast<int64_t>(declare_parameter("max_imu_gap_s", 0.1) *
                                        static_cast<double>(kNsPerSec));

    tfBuffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
    tfListener_ = std::make_unique<tf2_ros::TransformListener>(*tfBuffer_);
    tfBroadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

    odomPub_ = create_publisher<nav_msgs::msg::Odometry>("/imu_ekf/odom", kQueueDepth);
    startPub_ = create_publisher<std_msgs::msg::Header>("/imu_ekf/start",
                                                        rclcpp::QoS(1).transient_local());
    imuSub_ = create_subscription<sensor_msgs::msg::Imu>(
        imuTopic, rclcpp::SensorDataQoS(),
        [this](sensor_msgs::msg::Imu::ConstSharedPtr m) { onImu(*m); });
    // The tracks are in rectified coordinates, so P holds the focal length.
    cameraInfoSub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
        cameraInfoTopic, kQueueDepth,
        [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr m) { fx_ = m->p[0]; });
    tracksSub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        tracksTopic, kQueueDepth,
        [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr m) { onTracks(*m); });
  }

private:
  void onImu(const sensor_msgs::msg::Imu &m) {
    ImuSample s{toNs(m.header.stamp), {}, {}};
    tf2::fromMsg(m.linear_acceleration, s.acc);
    tf2::fromMsg(m.angular_velocity, s.gyro);
    if (!imu_.empty()) {
      const int64_t dtNs = s.stampNs - imu_.back().stampNs;
      if (dtNs < -kClockResetNs || dtNs > maxImuGapNs_) {
        RCLCPP_WARN(get_logger(), "IMU stamp jumped by %.3f s, starting over", nsToSec(dtNs));
        imu_.clear();
        frames_.clear();
        ekf_.reset();
      } else if (dtNs <= 0) {
        return;
      }
    }
    imu_.push_back(s);
    while (imu_.back().stampNs - imu_.front().stampNs >
           initWindowNs_ + kMaxFrameLatencyNs) {
      if (ekf_)
        ekf_->predict(imu_.front());
      imu_.pop_front();
    }
    process();
  }

  // Fields x, y (normalised image coordinates) and id, see the frontend.
  void onTracks(const sensor_msgs::msg::PointCloud2 &m) {
    Frame f{toNs(m.header.stamp), {}};
    if (imu_.empty() || f.stampNs < imu_.front().stampNs ||
        f.stampNs > imu_.back().stampNs + kMaxFrameLeadNs ||
        (!frames_.empty() && f.stampNs <= frames_.back().stampNs)) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), kWarnPeriodMs,
                           "Features dropped: late, or not on the IMU clock");
      return;
    }
    sensor_msgs::PointCloud2ConstIterator<float> x(m, "x"), y(m, "y");
    sensor_msgs::PointCloud2ConstIterator<uint32_t> id(m, "id");
    for (; x != x.end(); ++x, ++y, ++id)
      f.features.push_back({*id, {*x, *y}});
    frames_.push_back(std::move(f));
    process();
  }

  // imu_ is never empty here.
  void process() {
    if (tfListener_) {
      try {
        config_.T_bc = tf2::transformToEigen(
            tfBuffer_->lookupTransform(imuFrame_, cameraFrame_, tf2::TimePointZero));
        tfListener_.reset(); // the mounting is fixed
        tfBuffer_.reset();
      } catch (const tf2::TransformException &e) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), kWarnPeriodMs, "No %s -> %s: %s",
                             imuFrame_.c_str(), cameraFrame_.c_str(), e.what());
        return;
      }
    }
    if (!ekf_ && !initialize())
      return;

    // Features are applied once IMU past their stamp has arrived.
    while (!frames_.empty() && imu_.back().stampNs > frames_.front().stampNs) {
      const Frame f = std::move(frames_.front());
      frames_.pop_front();
      if (f.stampNs <= ekf_->state().stampNs)
        continue;
      while (imu_.front().stampNs <= f.stampNs) {
        ekf_->predict(imu_.front());
        imu_.pop_front();
      }
      ekf_->predict({f.stampNs, imu_.front().acc, imu_.front().gyro});
      ekf_->addFrame(f.features);
      publish();
    }
  }

  bool initialize() {
    while (!frames_.empty() && frames_.front().stampNs < imu_.front().stampNs)
      frames_.pop_front(); // their IMU is gone
    if (!fx_) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), kWarnPeriodMs,
                           "Not initialised yet: no camera_info");
      return false;
    }
    // As OpenVINS: the camera stood still over the older half of the window
    // and moves in the newer half. The IMU alone cannot tell: motors running
    // on the ground shake it as much as flying.
    if (frames_.empty() ||
        frames_.front().stampNs > frames_.back().stampNs - initWindowNs_)
      return false;
    const auto firstAfter = [&](int64_t stampNs) {
      return *std::ranges::find_if(frames_,
                                   [&](const Frame &f) { return f.stampNs >= stampNs; });
    };
    const Frame &newest = frames_.back();
    const Frame &oldest = firstAfter(newest.stampNs - initWindowNs_);
    const Frame &middle = firstAfter(newest.stampNs - initWindowNs_ / 2);
    const double maxDisparity = initMaxDisparityPx_ / *fx_;
    const auto still = medianDisparity(oldest.features, middle.features);
    const auto moved = medianDisparity(middle.features, newest.features);
    const auto x0 = still && *still < maxDisparity && (!moved || *moved > maxDisparity)
                        ? initStatic(imu_, oldest.stampNs, middle.stampNs)
                        : std::nullopt;
    if (!x0) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), kWarnPeriodMs,
                           "Not initialised yet: waiting for the camera to rest, then move");
      return false;
    }
    config_.sigma = sigmaPx_ / *fx_;
    ekf_.emplace(noise_, config_, *x0, P0_);
    RCLCPP_INFO(get_logger(), "Initialised at rest, gyro bias %.4f %.4f %.4f rad/s",
                x0->bg.x(), x0->bg.y(), x0->bg.z());
    std_msgs::msg::Header startMsg; // a new world frame starts here
    startMsg.stamp = rclcpp::Time(x0->stampNs);
    startMsg.frame_id = worldFrame_;
    startPub_->publish(startMsg);
    publish();
    return true;
  }

  void publish() {
    const NavState &x = ekf_->state();
    nav_msgs::msg::Odometry odom;
    odom.header.stamp = rclcpp::Time(x.stampNs);
    odom.header.frame_id = worldFrame_;
    odom.child_frame_id = imuFrame_;
    odom.pose.pose = tf2::toMsg(x.pose());
    const Eigen::Vector3d vBody = x.q_wb.inverse() * x.v; // twist is in child frame
    tf2::toMsg(vBody, odom.twist.twist.linear);
    odomPub_->publish(odom);

    geometry_msgs::msg::TransformStamped tf = tf2::eigenToTransform(x.pose());
    tf.header = odom.header;
    tf.child_frame_id = imuFrame_;
    tfBroadcaster_->sendTransform(tf);
  }

  std::string worldFrame_, imuFrame_, cameraFrame_;
  ImuNoise noise_{};
  MsckfConfig config_{};
  double sigmaPx_;
  std::optional<double> fx_;
  int64_t initWindowNs_;
  double initMaxDisparityPx_;
  int64_t maxImuGapNs_;
  ImuEkf::ImuCov P0_;

  std::unique_ptr<tf2_ros::Buffer> tfBuffer_;
  std::unique_ptr<tf2_ros::TransformListener> tfListener_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tfBroadcaster_;

  std::deque<ImuSample> imu_;
  std::deque<Frame> frames_;
  std::optional<ImuEkf> ekf_;

  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odomPub_;
  rclcpp::Publisher<std_msgs::msg::Header>::SharedPtr startPub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imuSub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr cameraInfoSub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr tracksSub_;
};

int main(int argc, char *argv[]) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ImuEkfNode>());
  rclcpp::shutdown();
  return 0;
}
