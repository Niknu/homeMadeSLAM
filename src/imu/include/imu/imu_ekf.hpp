#pragma once

#include "imu/imu_sample.hpp"

#include <Eigen/Geometry>

// Continuous-time noise densities.
struct ImuNoise {
  double accNoise;     // m/s^2/sqrt(Hz)
  double gyroNoise;    // rad/s/sqrt(Hz)
  double accBiasWalk;  // m/s^3/sqrt(Hz)
  double gyroBiasWalk; // rad/s^2/sqrt(Hz)
};

struct NavState {
  int64_t stampNs = 0;
  // World frame (gravity-aligned, z up).
  Eigen::Vector3d p = Eigen::Vector3d::Zero();
  Eigen::Vector3d v = Eigen::Vector3d::Zero();
  Eigen::Quaterniond q_wb = Eigen::Quaterniond::Identity();
  Eigen::Vector3d ba = Eigen::Vector3d::Zero();
  Eigen::Vector3d bg = Eigen::Vector3d::Zero();
};

// Error-state EKF, error state [dp, dv, dtheta, dba, dbg].
class ImuEkf {
public:
  using Cov = Eigen::Matrix<double, 15, 15>;

  // x0.stampNs must be on the sample clock, e.g. the first sample's stamp.
  ImuEkf(const ImuNoise &noise, const NavState &x0, const Cov &P0,
         const Eigen::Vector3d &gravity_w = {0, 0, -9.81});
  // Propagates from the current state stamp to s.stampNs using s.
  void predict(const ImuSample &s);

  const NavState &state() const { return x_; }
  const Cov &covariance() const { return P_; }

private:
  Eigen::Matrix<double, 15, 1> qDiag_; // continuous noise, per second
  Eigen::Vector3d g_;
  NavState x_;
  Cov P_;
};
