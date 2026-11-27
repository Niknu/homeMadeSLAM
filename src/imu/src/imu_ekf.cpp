#include "imu/imu_ekf.hpp"

namespace {

// Offsets of the error-state blocks.
enum : int { P = 0, V = 3, TH = 6, BA = 9, BG = 12 };

Eigen::Matrix3d skew(const Eigen::Vector3d &w) {
  Eigen::Matrix3d S;
  S << 0, -w.z(), w.y(), //
      w.z(), 0, -w.x(),  //
      -w.y(), w.x(), 0;
  return S;
}

} // namespace

ImuEkf::ImuEkf(const ImuNoise &noise, const NavState &x0, const Cov &P0,
               const Eigen::Vector3d &gravity_w)
    : g_(gravity_w), x_(x0), P_(P0) {
  qDiag_.setZero();
  qDiag_.segment<3>(V).setConstant(noise.accNoise * noise.accNoise);
  qDiag_.segment<3>(TH).setConstant(noise.gyroNoise * noise.gyroNoise);
  qDiag_.segment<3>(BA).setConstant(noise.accBiasWalk * noise.accBiasWalk);
  qDiag_.segment<3>(BG).setConstant(noise.gyroBiasWalk * noise.gyroBiasWalk);
}

void ImuEkf::predict(const ImuSample &s) {
  const double dt =
      static_cast<double>(s.stampNs - x_.stampNs) / static_cast<double>(kNsPerSec);
  // Stale or duplicate samples (common on real IMU topics) would run the
  // propagation backward and subtract process noise.
  if (dt <= 0)
    return;
  const Eigen::Matrix3d R = x_.q_wb.toRotationMatrix();
  const Eigen::Vector3d f = s.acc - x_.ba;
  const Eigen::Vector3d w = s.gyro - x_.bg;
  const Eigen::Vector3d a = R * f + g_;
  const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();

  x_.p += x_.v * dt + 0.5 * a * dt * dt;
  x_.v += a * dt;
  const Eigen::Vector3d dtheta = w * dt;
  const double angle = dtheta.norm();
  if (angle > 0)
    x_.q_wb = (x_.q_wb * Eigen::Quaterniond(
                             Eigen::AngleAxisd(angle, dtheta / angle)))
                  .normalized();
  x_.stampNs = s.stampNs;

  Cov F = Cov::Identity();
  F.block<3, 3>(P, V) = I * dt;
  F.block<3, 3>(V, TH) = -R * skew(f) * dt;
  F.block<3, 3>(V, BA) = -R * dt;
  F.block<3, 3>(TH, TH) = I - skew(w) * dt;
  F.block<3, 3>(TH, BG) = -I * dt;

  P_ = F * P_ * F.transpose();
  P_.diagonal() += qDiag_ * dt;
}
