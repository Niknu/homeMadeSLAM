#include "frontend/imu_sample.hpp"

#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/header.hpp>
#include <tf2_eigen/tf2_eigen.hpp>

#include <cmath>
#include <cstdlib>
#include <deque>
#include <vector>

namespace {

constexpr int kQueueDepth = 10;
constexpr int kGtQueueDepth = 100;
constexpr std::size_t kMaxGtBuffer = 1000; // 10 s at 100 Hz
constexpr int64_t kMaxGtOffsetNs = kNsPerSec / 50; // two samples at 100 Hz

int64_t stampNs(const nav_msgs::msg::Odometry &m) {
  return rclcpp::Time(m.header.stamp).nanoseconds();
}

// An EKF pose and the ground truth nearest to it in time, in its own world.
struct Match {
  int64_t stampNs;
  Eigen::Isometry3d ekf, gt;
};

// Least-squares yaw and translation that map the ground-truth positions onto
// the EKF ones. Roll and pitch are observable from gravity, so they are not fitted.
Eigen::Isometry3d alignPositionYaw(const std::vector<Match> &matches) {
  Eigen::Vector3d meanEkf = Eigen::Vector3d::Zero(), meanGt = Eigen::Vector3d::Zero();
  for (const auto &m : matches) {
    meanEkf += m.ekf.translation();
    meanGt += m.gt.translation();
  }
  meanEkf /= static_cast<double>(matches.size());
  meanGt /= static_cast<double>(matches.size());
  double cosSum = 0, sinSum = 0;
  for (const auto &m : matches) {
    const Eigen::Vector3d a = m.gt.translation() - meanGt, b = m.ekf.translation() - meanEkf;
    cosSum += a.x() * b.x() + a.y() * b.y();
    sinSum += a.x() * b.y() - a.y() * b.x();
  }
  const Eigen::AngleAxisd R(std::atan2(sinSum, cosSum), Eigen::Vector3d::UnitZ());
  return Eigen::Translation3d(meanEkf - R * meanGt) * R;
}

} // namespace

// Trajectories and their errors for Foxglove. Nothing in the pipeline
// subscribes to it. Translational errors [m]:
// - APE: after aligning all ground truth so far to the EKF by position and yaw.
// - RPE: of the motion over the last rpe_delta_s, which needs no alignment.
class VioViewer : public rclcpp::Node {
public:
  VioViewer() : Node("vio_viewer") {
    rpeDeltaNs_ = static_cast<int64_t>(declare_parameter("rpe_delta_s", 1.0) *
                                       static_cast<double>(kNsPerSec));
    ekfPub_ = create_publisher<nav_msgs::msg::Path>("/vio_viewer/ekf_path", kQueueDepth);
    gtPub_ = create_publisher<nav_msgs::msg::Path>("/vio_viewer/ground_truth_path", kQueueDepth);
    apePub_ = create_publisher<std_msgs::msg::Float64>("/vio_viewer/ape", kQueueDepth);
    apeRmsePub_ = create_publisher<std_msgs::msg::Float64>("/vio_viewer/ape_rmse", kQueueDepth);
    rpePub_ = create_publisher<std_msgs::msg::Float64>("/vio_viewer/rpe", kQueueDepth);
    rpeRmsePub_ = create_publisher<std_msgs::msg::Float64>("/vio_viewer/rpe_rmse", kQueueDepth);
    gtSub_ = create_subscription<nav_msgs::msg::Odometry>(
        "/ground_truth/odom", kGtQueueDepth, [this](nav_msgs::msg::Odometry::ConstSharedPtr m) {
          if (!gt_.empty() && stampNs(*m) < stampNs(gt_.back()))
            gt_.clear(); // the clock restarted
          gt_.push_back(*m);
          if (gt_.size() > kMaxGtBuffer)
            gt_.pop_front();
        });
    // The EKF starts in a new world.
    startSub_ = create_subscription<std_msgs::msg::Header>(
        "/imu_ekf/start", rclcpp::QoS(1).transient_local(),
        [this](std_msgs::msg::Header::ConstSharedPtr) {
          ekfPath_.poses.clear();
          gtPath_.poses.clear();
          matches_.clear();
          rpeFrom_ = 0;
          rpeSumSq_ = 0;
          rpeCount_ = 0;
        });
    ekfSub_ = create_subscription<nav_msgs::msg::Odometry>(
        "/imu_ekf/odom", kQueueDepth,
        [this](nav_msgs::msg::Odometry::ConstSharedPtr m) { onEkf(*m); });
  }

private:
  void onEkf(const nav_msgs::msg::Odometry &m) {
    const int64_t t = stampNs(m);
    Eigen::Isometry3d T_ekf;
    tf2::fromMsg(m.pose.pose, T_ekf);
    append(ekfPath_, m.header, T_ekf);
    ekfPub_->publish(ekfPath_);

    const auto offset = [t](const auto &gt) { return std::abs(stampNs(gt) - t); };
    while (gt_.size() > 1 && offset(gt_[1]) <= offset(gt_[0]))
      gt_.pop_front();
    if (gt_.empty() || offset(gt_.front()) > kMaxGtOffsetNs)
      return;
    Eigen::Isometry3d T_gt;
    tf2::fromMsg(gt_.front().pose.pose, T_gt);
    matches_.push_back({t, T_ekf, T_gt});

    // The alignment changes with every match, so the whole path moves with it.
    append(gtPath_, m.header, T_gt);
    const Eigen::Isometry3d T_align = alignPositionYaw(matches_);
    double apeSumSq = 0;
    for (std::size_t i = 0; i < matches_.size(); ++i) {
      const Eigen::Isometry3d T = T_align * matches_[i].gt;
      gtPath_.poses[i].pose = tf2::toMsg(T);
      apeSumSq += (matches_[i].ekf.translation() - T.translation()).squaredNorm();
    }
    gtPub_->publish(gtPath_);
    publish(*apePub_, (T_ekf.translation() - T_align * T_gt.translation()).norm());
    publish(*apeRmsePub_, std::sqrt(apeSumSq / static_cast<double>(matches_.size())));

    const int64_t from = t - rpeDeltaNs_;
    while (rpeFrom_ + 1 < matches_.size() && matches_[rpeFrom_ + 1].stampNs <= from)
      ++rpeFrom_;
    const Match &a = matches_[rpeFrom_];
    if (a.stampNs > from)
      return; // not rpe_delta_s of matches yet
    const Eigen::Isometry3d E = (a.gt.inverse() * T_gt).inverse() * (a.ekf.inverse() * T_ekf);
    const double rpe = E.translation().norm();
    rpeSumSq_ += rpe * rpe;
    ++rpeCount_;
    publish(*rpePub_, rpe);
    publish(*rpeRmsePub_, std::sqrt(rpeSumSq_ / static_cast<double>(rpeCount_)));
  }

  static void append(nav_msgs::msg::Path &path, const std_msgs::msg::Header &header,
                     const Eigen::Isometry3d &T) {
    path.header = header;
    geometry_msgs::msg::PoseStamped pose;
    pose.header = header;
    pose.pose = tf2::toMsg(T);
    path.poses.push_back(pose);
  }

  static void publish(rclcpp::Publisher<std_msgs::msg::Float64> &pub, double value) {
    std_msgs::msg::Float64 msg;
    msg.data = value;
    pub.publish(msg);
  }

  int64_t rpeDeltaNs_;
  std::deque<nav_msgs::msg::Odometry> gt_;
  std::vector<Match> matches_; // in step with gtPath_.poses
  std::size_t rpeFrom_ = 0;    // the latest match at least rpe_delta_s old
  double rpeSumSq_ = 0;
  std::size_t rpeCount_ = 0;
  nav_msgs::msg::Path ekfPath_, gtPath_;

  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr ekfPub_, gtPub_;
  rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr apePub_, apeRmsePub_, rpePub_,
      rpeRmsePub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr gtSub_, ekfSub_;
  rclcpp::Subscription<std_msgs::msg::Header>::SharedPtr startSub_;
};

int main(int argc, char *argv[]) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<VioViewer>());
  rclcpp::shutdown();
  return 0;
}
