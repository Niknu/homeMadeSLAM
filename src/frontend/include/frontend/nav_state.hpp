#pragma once

#include <Eigen/Geometry>

#include <cstdint>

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
