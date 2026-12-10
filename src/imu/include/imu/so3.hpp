#pragma once

#include <Eigen/Geometry>

inline Eigen::Matrix3d skew(const Eigen::Vector3d &w) {
  Eigen::Matrix3d S;
  S << 0, -w.z(), w.y(), //
      w.z(), 0, -w.x(),  //
      -w.y(), w.x(), 0;
  return S;
}

inline Eigen::Quaterniond expSO3(const Eigen::Vector3d &theta) {
  return Eigen::Quaterniond(
      Eigen::AngleAxisd(theta.norm(), theta.normalized()));
}
