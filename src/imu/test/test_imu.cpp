#include "imu/imu_ekf.hpp"
#include "imu/kitti_oxts.hpp"

#include <gtest/gtest.h>

namespace {

const ImuNoise kNoise{2e-3, 2e-4, 3e-3, 2e-5};

constexpr double kGravity = 9.81;
constexpr int64_t kDtNs = 10'000'000; // 100 Hz
constexpr double kDtSec = static_cast<double>(kDtNs) / kNsPerSec;
constexpr double kTol = 1e-9;

// KITTI 2011_09_26_drive_0001_extract/oxts, not in git.
constexpr std::size_t kKittiSamples = 1166;
constexpr double kKittiDtTol = 1e-4;

// First row, oxts/data/0000000000.txt.
const Eigen::Vector3d kAcc0{-0.46226638089958, 0.10067496036089,
                            9.9857157556037};
const Eigen::Vector3d kGyro0{0.020750132629496, -0.00022189283850114,
                             -0.012884450415945};
constexpr double kRoll0 = 0.029969;
constexpr double kPitch0 = 0.015036;
constexpr double kYaw0 = -2.6021539803847;
const Eigen::Vector3d kVelFlu0{13.32184014222, -0.11325164746642,
                               -0.05583450726097}; // vf vl vu

} // namespace

TEST(KittiOxts, LoadsDrive0001) {
  if (!std::filesystem::exists(KITTI_OXTS_DIR))
    GTEST_SKIP() << "no KITTI data at " << KITTI_OXTS_DIR;
  const auto s = loadKittiOxts(KITTI_OXTS_DIR);
  ASSERT_EQ(s.size(), kKittiSamples);
  EXPECT_EQ(s[0].acc, kAcc0);
  EXPECT_EQ(s[0].gyro, kGyro0);
  for (std::size_t i = 1; i < s.size(); ++i)
    ASSERT_GT(s[i].stampNs, s[i - 1].stampNs);
  const double meanDt =
      static_cast<double>(s.back().stampNs - s.front().stampNs) / kNsPerSec /
      static_cast<double>(s.size() - 1);
  EXPECT_NEAR(meanDt, kDtSec, kKittiDtTol);
}

TEST(ImuEkf, StationaryStaysPut) {
  constexpr int kSteps = 100;
  constexpr double kP0 = 1e-6;
  ImuEkf ekf(kNoise, NavState{}, ImuEkf::Cov::Identity() * kP0);
  for (int i = 1; i <= kSteps; ++i)
    ekf.predict({i * kDtNs, {0, 0, kGravity}, Eigen::Vector3d::Zero()});
  EXPECT_LT(ekf.state().p.norm(), kTol);
  EXPECT_LT(ekf.state().v.norm(), kTol);
  EXPECT_TRUE(ekf.state().q_wb.isApprox(Eigen::Quaterniond::Identity()));
  EXPECT_GT(ekf.covariance()(0, 0), kP0);
}

TEST(ImuEkf, IntegratesYawRate) {
  constexpr int kSteps = 1000;
  constexpr double kYawRate = 0.1; // rad/s
  ImuEkf ekf(kNoise, NavState{}, ImuEkf::Cov::Zero());
  for (int i = 1; i <= kSteps; ++i)
    ekf.predict({i * kDtNs, {0, 0, kGravity}, {0, 0, kYawRate}});
  const Eigen::Vector3d fwd = ekf.state().q_wb * Eigen::Vector3d::UnitX();
  EXPECT_NEAR(std::atan2(fwd.y(), fwd.x()), kYawRate * kSteps * kDtSec, kTol);
}

TEST(ImuEkf, KittiSmoke) {
  if (!std::filesystem::exists(KITTI_OXTS_DIR))
    GTEST_SKIP() << "no KITTI data at " << KITTI_OXTS_DIR;
  constexpr double kP0 = 1e-4;
  const auto s = loadKittiOxts(KITTI_OXTS_DIR);
  const Eigen::Quaterniond yaw(
      Eigen::AngleAxisd(kYaw0, Eigen::Vector3d::UnitZ()));
  NavState x0{.stampNs = s[0].stampNs};
  x0.q_wb = yaw * Eigen::AngleAxisd(kPitch0, Eigen::Vector3d::UnitY()) *
            Eigen::AngleAxisd(kRoll0, Eigen::Vector3d::UnitX());
  x0.v = yaw * kVelFlu0; // vf/vl/vu are in the heading frame

  ImuEkf ekf(kNoise, x0, ImuEkf::Cov::Identity() * kP0);
  for (const auto &sample : s)
    ekf.predict(sample);

  EXPECT_TRUE(ekf.state().p.allFinite());
  EXPECT_TRUE(ekf.state().v.allFinite());
  const auto &P = ekf.covariance();
  EXPECT_TRUE(P.isApprox(P.transpose()));
  EXPECT_EQ(Eigen::LLT<ImuEkf::Cov>(P).info(), Eigen::Success);
}
