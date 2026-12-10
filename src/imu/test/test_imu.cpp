#include "imu/imu_ekf.hpp"
#include "imu/kitti_raw.hpp"

#include <Eigen/Eigenvalues>
#include <gtest/gtest.h>

#include <deque>
#include <random>

namespace {

const ImuNoise kNoise{2e-3, 2e-4, 3e-3, 2e-5};

const Eigen::Vector3d kGravityDown{0, 0, kGravity};
const Eigen::Vector3d kAccAtRestFrd{0, 0, -kGravity};
constexpr int64_t kDtNs = 10'000'000; // 100 Hz
constexpr double kDtSec = static_cast<double>(kDtNs) / kNsPerSec;
constexpr int kImuPerFrame = 10; // images at 10 Hz
constexpr double kTol = 1e-9;

// KITTI 2011_09_26_drive_0001, not in git.
constexpr std::size_t kKittiSamples = 1166;
constexpr double kKittiDtTol = 1e-4;
constexpr double kKittiGravityTol = 0.5; // m/s^2, car accelerates a little

// First row of oxts/data/0000000000.txt, KITTI FLU axes.
const Eigen::Vector3d kAcc0Flu{-0.46226638089958, 0.10067496036089,
                               9.9857157556037};
const Eigen::Vector3d kGyro0Flu{0.020750132629496, -0.00022189283850114,
                                -0.012884450415945};
const Eigen::Vector3d kFlipYz{1, -1, -1};

// Optical camera (z forward, x right, y down) about 1 m ahead of and above
// the FRD body, as on KITTI.
const Eigen::Isometry3d kTbc = [] {
  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  T.linear() << 0, 0, 1, //
      1, 0, 0,           //
      0, 1, 0;
  T.translation() = Eigen::Vector3d(1.1, 0.3, -0.7);
  return T;
}();
constexpr double kFx = 450.0; // px
const MsckfConfig kConfig{kTbc, 1.0 / kFx, 11, 1.0};

// Simulated motion: forward acceleration, a little lateral, turning.
const Eigen::Vector3d kSimAcc{0.5, 0.2, -kGravity};
const Eigen::Vector3d kSimGyro{0, 0, 0.1};
constexpr double kSimAccRate = 2.0;    // rad/s, of the varying part
constexpr double kSimVaryingAcc = 1.5; // m/s^2, its amplitude

struct Sim {
  std::vector<ImuSample> imu;
  std::vector<NavState> frames; // true state at each image
};

// Noiseless trajectory from x0, integrated with the filter's own propagation.
// varyingAcc is the amplitude of a sine on the forward acceleration.
Sim simulate(const NavState &x0, double seconds, double varyingAcc = 0.0) {
  ImuEkf truth(kNoise, kConfig, x0, ImuEkf::ImuCov::Zero());
  Sim sim{{}, {x0}};
  const int steps = static_cast<int>(seconds / kDtSec);
  for (int i = 1; i <= steps; ++i) {
    const Eigen::Vector3d acc =
        kSimAcc + Eigen::Vector3d(varyingAcc * std::sin(kSimAccRate * i * kDtSec), 0, 0);
    const ImuSample s{x0.stampNs + i * kDtNs, acc, kSimGyro};
    truth.predict(s);
    sim.imu.push_back(s);
    if (i % kImuPerFrame == 0)
      sim.frames.push_back(truth.state());
  }
  return sim;
}

} // namespace

TEST(KittiRaw, LoadsDrive0001) {
  if (!std::filesystem::exists(KITTI_OXTS_DIR))
    GTEST_SKIP() << "no KITTI data at " << KITTI_OXTS_DIR;
  const auto rows = loadKittiOxts(KITTI_OXTS_DIR);
  ASSERT_EQ(rows.size(), kKittiSamples);
  const ImuSample s0 = kittiImu(rows[0]);
  EXPECT_EQ(s0.acc, kAcc0Flu.cwiseProduct(kFlipYz));
  EXPECT_EQ(s0.gyro, kGyro0Flu.cwiseProduct(kFlipYz));
  for (std::size_t i = 1; i < rows.size(); ++i)
    ASSERT_GT(rows[i].stampNs, rows[i - 1].stampNs);
  const double meanDt =
      static_cast<double>(rows.back().stampNs - rows.front().stampNs) /
      kNsPerSec / static_cast<double>(rows.size() - 1);
  EXPECT_NEAR(meanDt, kDtSec, kKittiDtTol);
}

TEST(KittiRaw, GravityConsistentWithNed) {
  if (!std::filesystem::exists(KITTI_OXTS_DIR))
    GTEST_SKIP() << "no KITTI data at " << KITTI_OXTS_DIR;
  const auto rows = loadKittiOxts(KITTI_OXTS_DIR);
  const NavState x = kittiNavState(rows[0], rows[0]);
  EXPECT_LT(x.p.norm(), kTol);
  const Eigen::Vector3d expected = x.q_wb.inverse() * -kGravityDown;
  EXPECT_LT((kittiImu(rows[0]).acc - expected).norm(), kKittiGravityTol);
}

TEST(KittiRaw, Cam0InImu) {
  if (!std::filesystem::exists(KITTI_CALIB_DIR))
    GTEST_SKIP() << "no KITTI calibration at " << KITTI_CALIB_DIR;
  const Eigen::Isometry3d T = kittiCam0InImu(KITTI_CALIB_DIR);
  EXPECT_GT(T.translation().x(), 0.5); // ahead
  EXPECT_LT(T.translation().z(), 0.0); // above (FRD z down)
  const double cosOpticalToForward =
      (T.linear() * Eigen::Vector3d::UnitZ()).dot(Eigen::Vector3d::UnitX());
  EXPECT_GT(cosOpticalToForward, 0.99);
}

TEST(ImuEkf, StationaryStaysPut) {
  constexpr int kSteps = 100;
  constexpr double kP0 = 1e-6;
  ImuEkf ekf(kNoise, kConfig, NavState{}, ImuEkf::ImuCov::Identity() * kP0);
  for (int i = 1; i <= kSteps; ++i)
    ekf.predict({i * kDtNs, kAccAtRestFrd, Eigen::Vector3d::Zero()});
  EXPECT_LT(ekf.state().p.norm(), kTol);
  EXPECT_LT(ekf.state().v.norm(), kTol);
  EXPECT_TRUE(ekf.state().q_wb.isApprox(Eigen::Quaterniond::Identity()));
  EXPECT_GT(ekf.covariance()(0, 0), kP0);
}

TEST(ImuEkf, IntegratesYawRate) {
  constexpr int kSteps = 1000;
  constexpr double kYawRate = 0.1; // rad/s
  ImuEkf ekf(kNoise, kConfig, NavState{}, ImuEkf::ImuCov::Zero());
  for (int i = 1; i <= kSteps; ++i)
    ekf.predict({i * kDtNs, kAccAtRestFrd, {0, 0, kYawRate}});
  const Eigen::Vector3d fwd = ekf.state().q_wb * Eigen::Vector3d::UnitX();
  EXPECT_NEAR(std::atan2(fwd.y(), fwd.x()), kYawRate * kSteps * kDtSec, kTol);
}

TEST(ImuEkf, KittiSmoke) {
  if (!std::filesystem::exists(KITTI_OXTS_DIR))
    GTEST_SKIP() << "no KITTI data at " << KITTI_OXTS_DIR;
  constexpr double kP0 = 1e-4;
  const auto rows = loadKittiOxts(KITTI_OXTS_DIR);
  ImuEkf ekf(kNoise, kConfig, kittiNavState(rows[0], rows[0]),
             ImuEkf::ImuCov::Identity() * kP0);
  for (const auto &row : rows)
    ekf.predict(kittiImu(row));

  EXPECT_TRUE(ekf.state().p.allFinite());
  EXPECT_TRUE(ekf.state().v.allFinite());
  const auto &P = ekf.covariance();
  EXPECT_TRUE(P.isApprox(P.transpose()));
  EXPECT_EQ(Eigen::LLT<Eigen::MatrixXd>(P).info(), Eigen::Success);
}


// Landmarks in front of the camera, each tracked for a few images with 1 px
// noise. The IMU has biases the filter does not know.
TEST(Msckf, FeatureUpdatesBoundImuDrift) {
  constexpr double kSeconds = 30.0;
  constexpr double kSpeed = 2.0;          // m/s, at the start
  constexpr std::size_t kVisible = 100;   // landmarks per image
  constexpr double kHalfFov = 0.6;        // tan of the half field of view
  constexpr double kMinDepth = 1.0;       // m
  constexpr double kMaxErrorOfDrift = 0.05;
  const Eigen::Vector3d kAccBias{0.05, -0.05, 0.05};
  const Eigen::Vector3d kGyroBias{1e-3, -1e-3, 1e-3};

  NavState x0;
  x0.v = {kSpeed, 0, 0};
  Sim sim = simulate(x0, kSeconds, kSimVaryingAcc);
  for (auto &s : sim.imu) {
    s.acc += kAccBias;
    s.gyro += kGyroBias;
  }

  ImuEkf::ImuVec p0;
  p0 << Eigen::Matrix<double, 9, 1>::Constant(1e-6), Eigen::Vector3d::Constant(0.01),
      Eigen::Vector3d::Constant(1e-4);
  ImuEkf msckf(kNoise, kConfig, x0, p0.asDiagonal());
  ImuEkf imuOnly = msckf;

  std::mt19937 rng(1);
  std::uniform_real_distribution<double> bearing(-kHalfFov, kHalfFov), depth(5, 30);
  std::uniform_int_distribution<int> lifetime(3, 15); // images
  std::normal_distribution<double> noise(0, kConfig.sigma);
  struct Landmark {
    uint64_t id;
    Eigen::Vector3d p;
    int imagesLeft;
  };
  std::vector<Landmark> landmarks;
  uint64_t nextId = 0;

  std::size_t imu = 0;
  for (const NavState &truth : sim.frames) {
    for (; imu < sim.imu.size() && sim.imu[imu].stampNs <= truth.stampNs; ++imu) {
      msckf.predict(sim.imu[imu]);
      imuOnly.predict(sim.imu[imu]);
    }
    const Eigen::Isometry3d T_cw = (truth.pose() * kTbc).inverse();
    std::erase_if(landmarks, [&](const Landmark &l) {
      const Eigen::Vector3d c = T_cw * l.p;
      return l.imagesLeft == 0 || c.z() < kMinDepth ||
             std::abs(c.x() / c.z()) > kHalfFov || std::abs(c.y() / c.z()) > kHalfFov;
    });
    while (landmarks.size() < kVisible) {
      const double z = depth(rng);
      const Eigen::Vector3d c(bearing(rng) * z, bearing(rng) * z, z);
      landmarks.push_back({nextId++, T_cw.inverse() * c, lifetime(rng)});
    }
    std::vector<FeatureObs> features;
    for (auto &l : landmarks) {
      const Eigen::Vector3d c = T_cw * l.p;
      features.push_back({l.id, c.head<2>() / c.z() + Eigen::Vector2d(noise(rng), noise(rng))});
      --l.imagesLeft;
    }
    msckf.addFrame(features);
  }

  const Eigen::Vector3d p = sim.frames.back().p;
  const double drift = (imuOnly.state().p - p).norm();
  EXPECT_LT((msckf.state().p - p).norm(), kMaxErrorOfDrift * drift) << "drift " << drift;
  const auto &P = msckf.covariance();
  EXPECT_TRUE(P.isApprox(P.transpose()));
  // Semi-definite: the newest clone is a copy of the IMU pose.
  EXPECT_GT(Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(P).eigenvalues()(0), -1e-12);
}

TEST(InitStatic, GravityAndGyroBiasFromTheRange) {
  constexpr int kStill = 100, kSamples = 200; // still, then moving
  constexpr double kShake = 4.0;               // m/s^2
  const Eigen::Quaterniond q(Eigen::AngleAxisd(0.1, Eigen::Vector3d::UnitX()) *
                             Eigen::AngleAxisd(-0.2, Eigen::Vector3d::UnitY()));
  const Eigen::Vector3d bg{1e-3, -2e-3, 3e-3};
  std::deque<ImuSample> imu;
  for (int i = 0; i < kSamples; ++i)
    imu.push_back({i * kDtNs, q.inverse() * -kGravityDown, bg});
  for (int i = kStill; i < kSamples; ++i)
    imu[i].acc.x() += kShake;

  const auto x = initStatic(imu, 0, (kStill - 1) * kDtNs);
  ASSERT_TRUE(x.has_value());
  EXPECT_EQ(x->stampNs, (kStill - 1) * kDtNs);
  EXPECT_LT((x->bg - bg).norm(), kTol);
  const Eigen::Vector3d down = x->q_wb.inverse() * Eigen::Vector3d::UnitZ();
  EXPECT_LT((down - q.inverse() * Eigen::Vector3d::UnitZ()).norm(), kTol);
  EXPECT_FALSE(initStatic(imu, kSamples * kDtNs, (kSamples + 10) * kDtNs).has_value());
}

TEST(MedianDisparity, SharedFeaturesOnly) {
  const std::vector<FeatureObs> a{{1, {0, 0}}, {2, {0, 0}}, {3, {0, 0}}};
  const std::vector<FeatureObs> b{{1, {0.1, 0}}, {2, {0, 0.2}}, {3, {0.3, 0}}, {4, {9, 9}}};
  EXPECT_NEAR(*medianDisparity(a, b), 0.2, kTol);
  EXPECT_FALSE(medianDisparity(a, {{5, {0, 0}}}).has_value());
}
