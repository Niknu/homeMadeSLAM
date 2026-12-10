#pragma once

#include "imu/imu_sample.hpp"

#include <Eigen/Geometry>

#include <deque>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

// Continuous-time noise densities.
struct ImuNoise {
  double accNoise;     // m/s^2/sqrt(Hz)
  double gyroNoise;    // rad/s/sqrt(Hz)
  double accBiasWalk;  // m/s^3/sqrt(Hz)
  double gyroBiasWalk; // rad/s^2/sqrt(Hz)
};

struct MsckfConfig {
  Eigen::Isometry3d T_bc; // camera pose in the IMU body frame
  double sigma;           // feature noise, normalised image coordinates
  std::size_t maxClones;  // sliding window of camera poses
  double chi2Multiplier;  // on the 95% chi-squared gate
};

struct NavState {
  int64_t stampNs = 0;
  // World frame NED, body frame FRD.
  Eigen::Vector3d p = Eigen::Vector3d::Zero();
  Eigen::Vector3d v = Eigen::Vector3d::Zero();
  Eigen::Quaterniond q_wb = Eigen::Quaterniond::Identity();
  Eigen::Vector3d ba = Eigen::Vector3d::Zero();
  Eigen::Vector3d bg = Eigen::Vector3d::Zero();

  Eigen::Isometry3d pose() const { return Eigen::Translation3d(p) * q_wb; }
};

// A feature in one image, undistorted, normalised coordinates (x/z, y/z).
struct FeatureObs {
  uint64_t id;
  Eigen::Vector2d xy;
};

// MSCKF as in OpenVINS: error state [dp, dv, dtheta, dba, dbg] followed by
// the IMU poses [dp, dtheta] at the last images. A feature track updates
// these poses once it ends, with the feature itself projected out.
class ImuEkf {
public:
  // Offsets of the IMU error-state blocks.
  enum : int { P = 0, V = 3, TH = 6, BA = 9, BG = 12, kImuDim = 15, kCloneDim = 6 };
  using ImuVec = Eigen::Matrix<double, kImuDim, 1>;
  using ImuCov = Eigen::Matrix<double, kImuDim, kImuDim>;

  // x0.stampNs must be on the sample clock, e.g. the first sample's stamp.
  ImuEkf(const ImuNoise &noise, const MsckfConfig &config, const NavState &x0,
         const ImuCov &P0);
  // Propagates from the current state stamp to s.stampNs using s.
  void predict(const ImuSample &s);
  // The features of an image taken at the state's stamp.
  void addFrame(const std::vector<FeatureObs> &features);

  const NavState &state() const { return x_; }
  const Eigen::MatrixXd &covariance() const { return P_; }

private:
  struct Clone {
    Eigen::Vector3d p;
    Eigen::Quaterniond q_wb;
  };
  // (clone number, observation), oldest first.
  using Track = std::vector<std::pair<int64_t, Eigen::Vector2d>>;

  int64_t firstClone() const {
    return nextClone_ - static_cast<int64_t>(clones_.size());
  }
  Eigen::Vector3d inCamera(const Clone &k, const Eigen::Vector3d &pf) const;
  std::optional<Eigen::Vector3d> triangulate(const Track &track) const;
  // Residuals and Jacobians of the track's observations of world point pf.
  void linearize(const Track &track, const Eigen::Vector3d &pf,
                 Eigen::VectorXd &r, Eigen::MatrixXd &Hx,
                 Eigen::MatrixXd &Hf) const;
  void update(const std::vector<Track> &tracks);
  void removeOldestClone();

  ImuVec qDiag_; // continuous noise, per second
  MsckfConfig config_;
  NavState x_;
  Eigen::MatrixXd P_;
  std::deque<Clone> clones_;
  int64_t nextClone_ = 0; // number of the next clone; they are consecutive
  std::unordered_map<uint64_t, Track> tracks_;
};

// Median distance between the features two images share, in normalised
// coordinates; nullopt if they share none.
std::optional<double> medianDisparity(const std::vector<FeatureObs> &a,
                                      const std::vector<FeatureObs> &b);

// Start at rest over [fromNs, toNs] of imu: the state at the last sample
// there, gravity down, gyro bias the mean rate. nullopt with < 2 samples.
std::optional<NavState> initStatic(const std::deque<ImuSample> &imu,
                                   int64_t fromNs, int64_t toNs);
