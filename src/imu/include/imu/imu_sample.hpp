#pragma once

#include <Eigen/Core>

#include <cstdint>

constexpr int64_t kNsPerSec = 1'000'000'000;

struct ImuSample {
  int64_t stampNs;      // ns, one clock per stream
  Eigen::Vector3d acc;  // specific force (gravity included), body frame [m/s^2]
  Eigen::Vector3d gyro; // body frame [rad/s]
};
