#include "frontend/local_ba.hpp"

#include <Eigen/Dense>

#include <opencv2/core/eigen.hpp>

#include <algorithm>

namespace {

constexpr double kHuberPx = 1.0;
constexpr double kMinDepth = 1e-3;
constexpr double kInitialLambda = 1e-4;
constexpr double kMinLambda = 1e-9;
constexpr double kLambdaDown = 0.1;
constexpr double kLambdaUp = 10;
constexpr std::size_t kMinObservations = 2;
constexpr double kMinRelativeDecrease = 1e-4;
constexpr double kBehindCameraPx = 1e3; // error of a point behind the camera
// Keep the normal matrices invertible when a block has no observations.
constexpr double kPointDamping = 1e-12;
constexpr double kPoseDamping = 1e-9;

using Mat23 = Eigen::Matrix<double, 2, 3>;
using Mat26 = Eigen::Matrix<double, 2, 6>;
using Mat63 = Eigen::Matrix<double, 6, 3>;

struct Pose {
  Eigen::Matrix3d R;
  Eigen::Vector3d t;
};

struct Problem {
  struct Obs {
    int pose;
    Eigen::Vector2d px;
  };
  std::vector<Pose> poses;
  std::vector<Eigen::Vector3d> X;
  std::vector<std::vector<Obs>> obs; // per point
  double fx, fy, cx, cy;

  // False if the point is behind the camera.
  bool project(const Pose &T, const Eigen::Vector3d &Xw, Eigen::Vector3d &Xc,
               Eigen::Vector2d &uv) const {
    Xc = T.R * Xw + T.t;
    if (Xc.z() < kMinDepth)
      return false;
    uv = {fx * Xc.x() / Xc.z() + cx, fy * Xc.y() / Xc.z() + cy};
    return true;
  }

  double cost() const {
    double c = 0;
    Eigen::Vector3d Xc;
    Eigen::Vector2d uv;
    for (std::size_t i = 0; i < X.size(); ++i)
      for (const auto &o : obs[i]) {
        const double e =
            project(poses[o.pose], X[i], Xc, uv) ? (uv - o.px).norm() : kBehindCameraPx;
        c += e <= kHuberPx ? e * e : kHuberPx * (2 * e - kHuberPx);
      }
    return c;
  }
};

} // namespace

void localBundleAdjustment(std::deque<WindowFrame> &window, int nFixed,
                           const cv::Matx33d &K, int iterations) {
  Problem pb{{}, {}, {}, K(0, 0), K(1, 1), K(0, 2), K(1, 2)};
  for (const auto &f : window) {
    Pose T;
    cv::cv2eigen(f.T_cw.get_minor<3, 3>(0, 0), T.R);
    cv::cv2eigen(f.T_cw.get_minor<3, 1>(0, 3), T.t);
    pb.poses.push_back(T);
  }

  const int firstId = window.front().id;
  std::vector<MapPoint *> pts;
  // Points last seen by a held frame cannot move a free pose. The others are
  // taken once, at the last frame that saw them.
  for (std::size_t w = nFixed; w < window.size(); ++w)
    for (const auto &p : window[w].points) {
      if (!p || p->obs.back().frame != window[w].id)
        continue;
      std::vector<Problem::Obs> obs;
      obs.reserve(p->obs.size());
      for (const auto &o : p->obs)
        if (o.frame >= firstId)
          obs.push_back({o.frame - firstId, {o.px.x, o.px.y}});
      if (obs.size() < kMinObservations)
        continue;
      pts.push_back(p.get());
      pb.X.emplace_back(p->X.x, p->X.y, p->X.z);
      pb.obs.push_back(std::move(obs));
    }

  const int nFree = static_cast<int>(window.size()) - nFixed;
  const int n = 6 * nFree;
  double lambda = kInitialLambda;
  double cost = pb.cost();

  Eigen::MatrixXd S(n, n); // only the lower triangle is complete
  Eigen::VectorXd b(n);
  std::vector<Eigen::Matrix3d> Vinv(pb.X.size());
  std::vector<Eigen::Vector3d> g(pb.X.size());
  std::vector<std::vector<std::pair<int, Mat63>>> W(pb.X.size());

  for (int it = 0; it < iterations; ++it) {
    S.setZero();
    b.setZero();
    for (std::size_t i = 0; i < pb.X.size(); ++i) {
      Eigen::Matrix3d V = Eigen::Matrix3d::Zero();
      g[i].setZero();
      W[i].clear();
      for (const auto &o : pb.obs[i]) {
        const Pose &T = pb.poses[o.pose];
        Eigen::Vector3d Xc;
        Eigen::Vector2d uv;
        if (!pb.project(T, pb.X[i], Xc, uv))
          continue;
        const Eigen::Vector2d e = o.px - uv;
        const double w = e.norm() <= kHuberPx ? 1.0 : kHuberPx / e.norm();
        Mat23 Jp;
        Jp << pb.fx / Xc.z(), 0, -pb.fx * Xc.x() / (Xc.z() * Xc.z()), //
            0, pb.fy / Xc.z(), -pb.fy * Xc.y() / (Xc.z() * Xc.z());
        const Mat23 Jx = Jp * T.R;
        V += w * Jx.transpose() * Jx;
        g[i] += w * Jx.transpose() * e;
        const int k = o.pose - nFixed;
        if (k < 0)
          continue;
        // Left perturbation: R <- Exp(dw) R, t <- Exp(dw) t + dt
        Mat26 Jc;
        Jc << -Jp.rowwise().cross(Xc.transpose()), Jp; // row x Xc = row [Xc]x
        S.block<6, 6>(6 * k, 6 * k) += w * Jc.transpose() * Jc;
        b.segment<6>(6 * k) += w * Jc.transpose() * e;
        W[i].emplace_back(k, w * Jc.transpose() * Jx);
      }
      V.diagonal() += lambda * V.diagonal() + Eigen::Vector3d::Constant(kPointDamping);
      Vinv[i] = V.inverse();
    }
    S.diagonal() += lambda * S.diagonal() + Eigen::VectorXd::Constant(n, kPoseDamping);
    for (std::size_t i = 0; i < pb.X.size(); ++i)
      for (const auto &[j, Wj] : W[i]) {
        const Mat63 WV = Wj * Vinv[i];
        b.segment<6>(6 * j) -= WV * g[i];
        for (const auto &[k, Wk] : W[i])
          if (k <= j)
            S.block<6, 6>(6 * j, 6 * k) -= WV * Wk.transpose();
      }
    const Eigen::VectorXd dc = S.ldlt().solve(b);

    const auto oldPoses = pb.poses;
    const auto oldX = pb.X;
    for (int k = 0; k < nFree; ++k) {
      const Eigen::Vector3d w = dc.segment<3>(6 * k);
      const Eigen::Matrix3d dR =
          Eigen::AngleAxisd(w.norm(), w.normalized()).toRotationMatrix();
      Pose &T = pb.poses[k + nFixed];
      T.R = dR * T.R;
      T.t = dR * T.t + dc.segment<3>(6 * k + 3);
    }
    for (std::size_t i = 0; i < pb.X.size(); ++i) {
      Eigen::Vector3d r = g[i];
      for (const auto &[k, Wk] : W[i])
        r -= Wk.transpose() * dc.segment<6>(6 * k);
      pb.X[i] += Vinv[i] * r;
    }

    const double newCost = pb.cost();
    if (newCost < cost) {
      const bool converged = cost - newCost < kMinRelativeDecrease * cost;
      cost = newCost;
      lambda = std::max(lambda * kLambdaDown, kMinLambda);
      if (converged)
        break;
    } else {
      pb.poses = oldPoses;
      pb.X = oldX;
      lambda *= kLambdaUp;
    }
  }

  for (std::size_t k = nFixed; k < window.size(); ++k) {
    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    T.topLeftCorner<3, 3>() = pb.poses[k].R;
    T.topRightCorner<3, 1>() = pb.poses[k].t;
    cv::eigen2cv(T, window[k].T_cw);
  }
  for (std::size_t i = 0; i < pts.size(); ++i)
    pts[i]->X = {pb.X[i].x(), pb.X[i].y(), pb.X[i].z()};
}
