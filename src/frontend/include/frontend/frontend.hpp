#pragma once

#include "frontend/local_ba.hpp"

#include <opencv2/core.hpp>

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

// Result of one processed frame, everything expressed in the world frame
// (= optical frame of the first camera).
struct FrameResult {
  cv::Mat T_wc; // 4x4 pose of the current camera in the world
  std::vector<cv::Point3f> pointsWorld;
  bool standingStill{false}; // pose held, keyframe kept
  bool scaleReset{false};    // tracking lost, scale re-guessed from last step
  double stepLength{0.0};    // camera motion since the previous keyframe
  int trackedPoints{0};      // PnP inliers (0 if the essential matrix was used)
  // Every keypoint of this frame with its track id; a matched keypoint
  // continues the track of its match in the last keyframe.
  std::vector<std::pair<uint64_t, cv::Point2f>> tracks;
};

// A processed frame. points[i] is the world point seen by keypoints[i], if
// one has been triangulated; these points carry the map scale forward.
struct TrackedFrame {
  std::vector<cv::KeyPoint> keypoints;
  cv::Mat descriptors;
  std::vector<std::shared_ptr<MapPoint>> points;
  std::vector<uint64_t> trackIds; // per keypoint
  cv::Mat T_cw; // world -> camera
};

class FrontendClass {
public:
  // Must be called before the first frame.
  void setK(const cv::Mat &newK) { K = newK.clone(); }
  // Length of the first step; it defines the unit of the whole map.
  void setTranslationScale(double s) { translationScale = s; }
  // Force the length of the next initialisation step (e.g. from ground
  // truth). Ignored while the frame is tracked against the map.
  void setNextStepLength(double length) { nextStepLength = length; }
  void setTrackingThresholds(int minInliers, double reprojPx,
                             double minParallax) {
    minPnpInliers = minInliers;
    pnpReprojPx = reprojPx;
    minParallaxDeg = minParallax;
  }
  void setStandstillThresholds(double flowPx, double staticFraction,
                               double minParallaxPx) {
    standstillFlowPx = flowPx;
    standstillStaticFraction = staticFraction;
    keyframeMinParallaxPx = minParallaxPx;
  }

  // With (almost) no baseline the essential matrix is degenerate: RANSAC fits
  // noise or a moving object and recoverPose returns an arbitrary rotation.
  // The car counts as standing still if a large share of the matches does not
  // move at all (static background, even while other cars drive by), or if
  // the median flow is too small to triangulate from.
  bool isStandingStill(const std::vector<cv::Point2f> &p1,
                       const std::vector<cv::Point2f> &p2) const;

  std::pair<std::vector<cv::KeyPoint>, cv::Mat> getFeatures(cv::Mat img);

  // queryIdx indexes descriptor1, trainIdx descriptor2
  std::vector<cv::DMatch> getBestFeatureMatches(const cv::Mat &descriptor1,
                                                const cv::Mat &descriptor2);

  static void drawEpilines(cv::Mat &img, const std::vector<cv::Vec3f> &lines,
                           const std::vector<cv::Point2f> &pts);

  void drawEpilinesShowImage(cv::Mat img1, cv::Mat img2,
                             std::vector<cv::Point2f> in1,
                             std::vector<cv::Point2f> in2, cv::Mat F);

  // Relative motion from the essential matrix (x2 = R*x1 + t), |t| = 1: the
  // scale is unknown, so this is only used to (re-)initialise the map.
  std::pair<cv::Mat, cv::Mat>
  poseEstimation(const std::vector<cv::Point2f> &point1,
                 const std::vector<cv::Point2f> &point2);

  static cv::Vec3d cameraCentre(const cv::Mat &T_cw);

  // Pose of the current frame from the world points seen by the previous one.
  // Because those points are already in the map's unit, the scale carries
  // over. Inlier points are handed on to cur.points.
  bool trackWithPnp(const std::vector<cv::DMatch> &matches,
                    TrackedFrame &cur) const;

  // Triangulates the matches that have no world point yet, from the two known
  // poses, so the points come out directly in the world frame and unit.
  // Returns the subset with enough parallax for the map.
  std::vector<cv::Point3f> triangulateNew(const std::vector<cv::DMatch> &matches,
                                          TrackedFrame &cur) const;

  // Returns the current camera pose and the newly triangulated points, both in
  // the world frame. Throws if the frame could not be tracked; in that case the
  // previous frame is kept so the next frame is matched against it.
  FrameResult processFrame(const cv::Mat &imageCurrent);

  void localMapping();
  void keyframeSelection();

private:
  // Adds the frame to the window and refines the window's poses and points.
  void refineWindow(TrackedFrame &cur);

  TrackedFrame prev{};              // last keyframe
  std::deque<WindowFrame> window{}; // last keyframes, oldest first
  int frameId{0};                   // id of the keyframe being processed
  uint64_t nextTrackId{0};
  cv::Mat K{};
  double translationScale{1.0};
  std::optional<double> nextStepLength{};
  double lastStepLength{1.0};
  double standstillFlowPx{1.0};
  double standstillStaticFraction{0.3};
  double keyframeMinParallaxPx{5.0};
  int minPnpInliers{30};
  double pnpReprojPx{2.0};
  double minParallaxDeg{1.0};
  bool initialized{false};
  bool scaleInitialized{false};
};
