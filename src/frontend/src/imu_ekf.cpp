#include "frontend/imu_ekf.hpp"
#include "frontend/so3.hpp"

#include <algorithm>
#include <cmath>

namespace {

const Eigen::Vector3d kGravityNed{0, 0, kGravity};

// Shorter tracks give too little parallax.
constexpr std::size_t kMinTrackLength = 3;
constexpr int kTriangulationIterations = 5;
constexpr double kMinDepth = 0.1;   // m
constexpr double kMaxDepth = 100.0; // m

// 95% quantile of chi-squared with dof degrees of freedom (Wilson-Hilferty).
double chi2Quantile95(Eigen::Index dof) {
  constexpr double kZ95 = 1.6449;
  const double k = static_cast<double>(dof);
  const double a = 2.0 / (9.0 * k);
  return k * std::pow(1.0 - a + kZ95 * std::sqrt(a), 3);
}

} // namespace

ImuEkf::ImuEkf(const ImuNoise &noise, const MsckfConfig &config,
               const NavState &x0, const ImuCov &P0)
    : config_(config), x_(x0), P_(P0) {
  qDiag_.setZero();
  qDiag_.segment<3>(V).setConstant(noise.accNoise * noise.accNoise);
  qDiag_.segment<3>(TH).setConstant(noise.gyroNoise * noise.gyroNoise);
  qDiag_.segment<3>(BA).setConstant(noise.accBiasWalk * noise.accBiasWalk);
  qDiag_.segment<3>(BG).setConstant(noise.gyroBiasWalk * noise.gyroBiasWalk);
}

void ImuEkf::predict(const ImuSample &s) {
  const double dt = nsToSec(s.stampNs - x_.stampNs);
  // Stale or duplicate samples (common on real IMU topics) would run the
  // propagation backward and subtract process noise.
  if (dt <= 0)
    return;
  const Eigen::Matrix3d R = x_.q_wb.toRotationMatrix();
  const Eigen::Vector3d f = s.acc - x_.ba;
  const Eigen::Vector3d w = s.gyro - x_.bg;
  const Eigen::Vector3d a = R * f + kGravityNed;
  const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();

  x_.p += x_.v * dt + 0.5 * a * dt * dt;
  x_.v += a * dt;
  x_.q_wb = (x_.q_wb * expSO3(w * dt)).normalized();
  x_.stampNs = s.stampNs;

  ImuCov F = ImuCov::Identity();
  F.block<3, 3>(P, V) = I * dt;
  F.block<3, 3>(V, TH) = -R * skew(f) * dt;
  F.block<3, 3>(V, BA) = -R * dt;
  F.block<3, 3>(TH, TH) = I - skew(w) * dt;
  F.block<3, 3>(TH, BG) = -I * dt;

  const Eigen::Index nClones = P_.rows() - kImuDim;
  P_.topLeftCorner<kImuDim, kImuDim>() =
      F * P_.topLeftCorner<kImuDim, kImuDim>() * F.transpose();
  P_.topLeftCorner<kImuDim, kImuDim>().diagonal() += qDiag_ * dt;
  // The clones stay put; only their correlation with the IMU state changes.
  P_.topRightCorner(kImuDim, nClones) = F * P_.topRightCorner(kImuDim, nClones);
  P_.bottomLeftCorner(nClones, kImuDim) =
      P_.topRightCorner(kImuDim, nClones).transpose();
}

void ImuEkf::addFrame(const std::vector<FeatureObs> &features) {
  // The clone's error is a copy of the IMU's dp and dtheta.
  const Eigen::Index n = P_.rows();
  P_.conservativeResize(n + kCloneDim, n + kCloneDim);
  P_.middleRows(n, 3) = P_.middleRows(P, 3);
  P_.middleRows(n + 3, 3) = P_.middleRows(TH, 3);
  P_.middleCols(n, 3) = P_.middleCols(P, 3);
  P_.middleCols(n + 3, 3) = P_.middleCols(TH, 3);
  clones_.push_back({x_.p, x_.q_wb});
  const int64_t clone = nextClone_++;

  for (const auto &f : features)
    tracks_[f.id].emplace_back(clone, f.xy);

  // Tracks that ended update the filter, and so do those seen by the oldest
  // clone once it is about to leave the window.
  const bool full = clones_.size() > config_.maxClones;
  const int64_t oldest = firstClone();
  std::vector<Track> finished;
  for (auto it = tracks_.begin(); it != tracks_.end();) {
    const Track &track = it->second;
    if (track.back().first != clone || (full && track.front().first == oldest)) {
      if (track.size() >= kMinTrackLength)
        finished.push_back(std::move(it->second));
      it = tracks_.erase(it);
    } else {
      ++it;
    }
  }
  update(finished);
  if (full)
    removeOldestClone();
}

Eigen::Vector3d ImuEkf::inCamera(const Clone &k, const Eigen::Vector3d &pf) const {
  return config_.T_bc.inverse() * (k.q_wb.conjugate() * (pf - k.p));
}

std::optional<Eigen::Vector3d> ImuEkf::triangulate(const Track &track) const {
  // Linear start: the point closest to all rays.
  Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
  Eigen::Vector3d b = Eigen::Vector3d::Zero();
  for (const auto &[c, xy] : track) {
    const Clone &k = clones_[c - firstClone()];
    const Eigen::Isometry3d T_wc = Eigen::Translation3d(k.p) * k.q_wb * config_.T_bc;
    const Eigen::Vector3d d = (T_wc.linear() * xy.homogeneous()).normalized();
    const Eigen::Matrix3d N = Eigen::Matrix3d::Identity() - d * d.transpose();
    A += N;
    b += N * T_wc.translation();
  }
  Eigen::Vector3d pf = A.ldlt().solve(b);

  // Then Gauss-Newton on the reprojection error.
  Eigen::VectorXd r;
  Eigen::MatrixXd Hx, Hf;
  for (int i = 0; i < kTriangulationIterations; ++i) {
    linearize(track, pf, r, Hx, Hf);
    pf += (Hf.transpose() * Hf).ldlt().solve(Hf.transpose() * r);
  }

  const bool valid = std::ranges::all_of(track, [&](const auto &obs) {
    const double z = inCamera(clones_[obs.first - firstClone()], pf).z();
    return z > kMinDepth && z < kMaxDepth; // false for NaN
  });
  return valid ? std::optional(pf) : std::nullopt;
}

void ImuEkf::linearize(const Track &track, const Eigen::Vector3d &pf,
                       Eigen::VectorXd &r, Eigen::MatrixXd &Hx,
                       Eigen::MatrixXd &Hf) const {
  const auto m = static_cast<Eigen::Index>(2 * track.size());
  r.resize(m);
  Hx = Eigen::MatrixXd::Zero(m, P_.cols());
  Hf.resize(m, 3);
  const Eigen::Matrix3d R_cb = config_.T_bc.linear().transpose();
  for (std::size_t i = 0; i < track.size(); ++i) {
    const auto &[c, xy] = track[i];
    const Clone &k = clones_[c - firstClone()];
    const Eigen::Matrix3d R_bw = k.q_wb.conjugate().toRotationMatrix();
    const Eigen::Vector3d p_b = R_bw * (pf - k.p);
    const Eigen::Vector3d p_c = R_cb * (p_b - config_.T_bc.translation());
    const double z = p_c.z();
    Eigen::Matrix<double, 2, 3> Jproj;
    Jproj << 1 / z, 0, -p_c.x() / (z * z), //
        0, 1 / z, -p_c.y() / (z * z);

    const auto row = static_cast<Eigen::Index>(2 * i);
    const Eigen::Index col = kImuDim + kCloneDim * (c - firstClone());
    r.segment<2>(row) = xy - p_c.head<2>() / z;
    // Errors as in predict: p + dp, q * exp(dtheta).
    Hx.block<2, 3>(row, col) = -Jproj * R_cb * R_bw;
    Hx.block<2, 3>(row, col + 3) = Jproj * R_cb * skew(p_b);
    Hf.block<2, 3>(row, 0) = Jproj * R_cb * R_bw;
  }
}

void ImuEkf::update(const std::vector<Track> &tracks) {
  const Eigen::Index n = P_.rows();
  const double var = config_.sigma * config_.sigma;
  std::vector<Eigen::MatrixXd> Hs;
  std::vector<Eigen::VectorXd> rs;
  Eigen::Index rows = 0;
  for (const auto &track : tracks) {
    const auto pf = triangulate(track);
    if (!pf)
      continue;
    Eigen::VectorXd r;
    Eigen::MatrixXd Hx, Hf;
    linearize(track, *pf, r, Hx, Hf);

    // Project the feature out: keep the part of the residual in the left
    // nullspace of Hf, which does not depend on the feature's position.
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(Hf);
    const Eigen::Index m = r.size() - 3;
    Eigen::MatrixXd H = (qr.householderQ().transpose() * Hx).bottomRows(m);
    Eigen::VectorXd ro = (qr.householderQ().transpose() * r).tail(m);

    const Eigen::MatrixXd S =
        H * P_ * H.transpose() + var * Eigen::MatrixXd::Identity(m, m);
    if (ro.dot(S.ldlt().solve(ro)) > config_.chi2Multiplier * chi2Quantile95(m))
      continue; // outlier: a mismatch or a moving point
    Hs.push_back(std::move(H));
    rs.push_back(std::move(ro));
    rows += m;
  }
  if (rows == 0)
    return;

  Eigen::MatrixXd H(rows, n);
  Eigen::VectorXd r(rows);
  for (Eigen::Index i = 0, row = 0; i < static_cast<Eigen::Index>(Hs.size()); ++i) {
    H.middleRows(row, Hs[i].rows()) = Hs[i];
    r.segment(row, rs[i].size()) = rs[i];
    row += rs[i].size();
  }
  // More rows than states: compress with QR, the noise stays isotropic.
  if (rows > n) {
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(H);
    r = (qr.householderQ().transpose() * r).head(n);
    H = qr.matrixQR().topRows(n).triangularView<Eigen::Upper>();
  }

  const Eigen::MatrixXd HP = H * P_;
  const Eigen::MatrixXd S =
      HP * H.transpose() + var * Eigen::MatrixXd::Identity(H.rows(), H.rows());
  const Eigen::MatrixXd K = S.ldlt().solve(HP).transpose(); // P H^T S^-1
  const Eigen::VectorXd dx = K * r;

  x_.p += dx.segment<3>(P);
  x_.v += dx.segment<3>(V);
  x_.q_wb = (x_.q_wb * expSO3(dx.segment<3>(TH))).normalized();
  x_.ba += dx.segment<3>(BA);
  x_.bg += dx.segment<3>(BG);
  for (std::size_t i = 0; i < clones_.size(); ++i) {
    const Eigen::Index o = kImuDim + kCloneDim * static_cast<Eigen::Index>(i);
    clones_[i].p += dx.segment<3>(o);
    clones_[i].q_wb = (clones_[i].q_wb * expSO3(dx.segment<3>(o + 3))).normalized();
  }

  // Joseph form keeps P positive definite. P is badly conditioned (global
  // position and yaw grow, relative clone poses stay small), so rounding
  // makes it asymmetric unless that is removed.
  const Eigen::MatrixXd IKH = Eigen::MatrixXd::Identity(n, n) - K * H;
  P_ = IKH * P_ * IKH.transpose() + var * K * K.transpose();
  P_ = 0.5 * (P_ + P_.transpose()).eval();
}

void ImuEkf::removeOldestClone() {
  const Eigen::Index rest = P_.rows() - kImuDim - kCloneDim;
  Eigen::MatrixXd Pn(kImuDim + rest, kImuDim + rest);
  Pn << P_.topLeftCorner(kImuDim, kImuDim), P_.topRightCorner(kImuDim, rest),
      P_.bottomLeftCorner(rest, kImuDim), P_.bottomRightCorner(rest, rest);
  P_ = std::move(Pn);
  clones_.pop_front();
}

std::optional<double> medianDisparity(const std::vector<FeatureObs> &a,
                                      const std::vector<FeatureObs> &b) {
  std::unordered_map<uint64_t, Eigen::Vector2d> inA;
  for (const auto &f : a)
    inA.emplace(f.id, f.xy);
  std::vector<double> d;
  for (const auto &f : b)
    if (const auto it = inA.find(f.id); it != inA.end())
      d.push_back((f.xy - it->second).norm());
  if (d.empty())
    return std::nullopt;
  std::nth_element(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(d.size() / 2), d.end());
  return d[d.size() / 2];
}

std::optional<NavState> initStatic(const std::deque<ImuSample> &imu,
                                   int64_t fromNs, int64_t toNs) {
  NavState x;
  Eigen::Vector3d f = Eigen::Vector3d::Zero();
  int n = 0;
  for (const auto &s : imu) {
    if (s.stampNs < fromNs || s.stampNs > toNs)
      continue;
    f += s.acc;
    x.bg += s.gyro;
    x.stampNs = s.stampNs;
    ++n;
  }
  if (n < 2)
    return std::nullopt;
  // At rest the specific force points up, -z in NED.
  x.q_wb = Eigen::Quaterniond::FromTwoVectors(f, -Eigen::Vector3d::UnitZ());
  x.bg /= n;
  return x;
}
