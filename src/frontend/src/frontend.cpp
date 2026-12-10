#include "frontend/frontend.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <tuple>

namespace {

// Keyframes in the bundle adjustment. The older ones are held and carry the
// map's position and scale to the free ones.
constexpr int kWindowFrames = 20;
constexpr int kFreeFrames = 6;
constexpr int kBaIterations = 10;

} // namespace

bool FrontendClass::isStandingStill(const std::vector<cv::Point2f> &p1,
                                    const std::vector<cv::Point2f> &p2) const {
  std::vector<double> flow;
  flow.reserve(p1.size());
  std::size_t staticMatches = 0;
  for (std::size_t i = 0; i < p1.size(); ++i) {
    flow.push_back(cv::norm(p2[i] - p1[i]));
    if (flow.back() < standstillFlowPx)
      ++staticMatches;
  }

  if (staticMatches >= standstillStaticFraction * flow.size())
    return true;

  std::nth_element(flow.begin(), flow.begin() + flow.size() / 2, flow.end());
  return flow[flow.size() / 2] < keyframeMinParallaxPx;
}

std::pair<std::vector<cv::KeyPoint>, cv::Mat>
FrontendClass::getFeatures(cv::Mat img) {
  auto detector = cv::SIFT::create();

  std::vector<cv::KeyPoint> keypoints;
  cv::Mat descriptor;

  cv::Mat gray = img;
  if (img.channels() == 3)
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);

  detector->detectAndCompute(gray, cv::noArray(), keypoints, descriptor);

  return {keypoints, descriptor};
}

std::vector<cv::DMatch>
FrontendClass::getBestFeatureMatches(const cv::Mat &descriptor1,
                                     const cv::Mat &descriptor2) {

  cv::BFMatcher matcher(cv::NORM_L2); // cv::FlannBasedMatcher for big sets
  std::vector<std::vector<cv::DMatch>> knn;
  int numberOfNeigbors = 2;
  matcher.knnMatch(descriptor1, descriptor2, knn, numberOfNeigbors);

  const float ratio = 0.7f;
  std::vector<cv::DMatch> matches;
  for (const auto &m : knn) {
    if (m.size() == 2 && m[0].distance < ratio * m[1].distance) {
      matches.push_back(m[0]);
    }
  }

  std::size_t minimumValueForEssentialMatrixEquation = 8;
  if (matches.size() < minimumValueForEssentialMatrixEquation) {
    throw std::runtime_error("Not enough matches");
  }

  return matches;
}

void FrontendClass::drawEpilines(cv::Mat &img,
                                 const std::vector<cv::Vec3f> &lines,
                                 const std::vector<cv::Point2f> &pts) {
  std::mt19937 rng(42);
  std::uniform_int_distribution<int> dist(50, 255);

  for (size_t i = 0; i < lines.size(); ++i) {
    cv::Scalar color(dist(rng), dist(rng), dist(rng));
    const cv::Vec3f &l = lines[i]; // a*x + b*y + c = 0

    // Intersect the line with the left (x=0) and right (x=w) image borders.
    // Requires b != 0, i.e. the line is not vertical.
    if (std::abs(l[1]) < 1e-6f)
      continue;

    cv::Point p0(0, cvRound(-l[2] / l[1]));
    cv::Point p1(img.cols, cvRound(-(l[2] + l[0] * img.cols) / l[1]));

    cv::line(img, p0, p1, color, 1, cv::LINE_AA);
    cv::circle(img, pts[i], 5, color, -1, cv::LINE_AA);
  }
}

void FrontendClass::drawEpilinesShowImage(cv::Mat img1, cv::Mat img2,
                                          std::vector<cv::Point2f> in1,
                                          std::vector<cv::Point2f> in2,
                                          cv::Mat F) {
  // Draw a subset so the image stays readable
  const size_t maxLines = 50;
  if (in1.size() > maxLines) {
    in1.resize(maxLines);
    in2.resize(maxLines);
  }

  // 3. Epilines
  // Points from image 1 -> lines in image 2
  std::vector<cv::Vec3f> lines2;
  cv::computeCorrespondEpilines(in1, 1, F, lines2);
  // Points from image 2 -> lines in image 1
  std::vector<cv::Vec3f> lines1;
  cv::computeCorrespondEpilines(in2, 2, F, lines1);

  // 4. Draw
  cv::Mat out1 = img1.clone(), out2 = img2.clone();
  drawEpilines(out1, lines1, in1); // lines in img1, points of img1
  drawEpilines(out2, lines2, in2); // lines in img2, points of img2

  cv::Mat combined;
  cv::vconcat(out1, out2, combined);
  cv::imshow("Epipolar lines (left | right)", combined);
  cv::waitKey(0);
}

std::pair<cv::Mat, cv::Mat>
FrontendClass::poseEstimation(const std::vector<cv::Point2f> &point1,
                              const std::vector<cv::Point2f> &point2) {

  cv::Mat mask;
  cv::Mat E =
      cv::findEssentialMat(point1, point2, K, cv::RANSAC, 0.999, 1.0, mask);

  // find valid points
  std::vector<cv::Point2f> in1, in2;
  for (int i = 0; i < mask.rows; ++i)
    if (mask.at<uchar>(i)) {
      in1.push_back(point1[i]);
      in2.push_back(point2[i]);
    }

  /*
  cv::Mat F = K.inv().t() * E * K.inv();
  drawEpilinesShowImage(pastImage, currentImage, in1, in2, F);
  */
  cv::Mat R, t;
  // recoverPose uses K to normalise the points; passing only E would assume
  // focal=1, pp=(0,0).
  cv::recoverPose(E, in1, in2, K, R, t);

  /*
  // Transform R and t to homogeneous matrix
  cv::Mat hNew = cv::Mat::eye(4, 4, CV_64F);

  // Copy the 3x3 rotation matrix into the top-left block
  R.copyTo(hNew(cv::Rect(0, 0, 3, 3)));

  // Copy the 3x1 translation vector into the top-right column
  t.copyTo(hNew(cv::Rect(3, 0, 1, 3)));
  */

  return {R, t};
}

cv::Vec3d FrontendClass::cameraCentre(const cv::Mat &T_cw) {
  const cv::Matx44d T(T_cw);
  const cv::Matx33d R = T.get_minor<3, 3>(0, 0);
  return -(R.t() * cv::Vec3d(T(0, 3), T(1, 3), T(2, 3)));
}

bool FrontendClass::trackWithPnp(const std::vector<cv::DMatch> &matches,
                                 TrackedFrame &cur) const {
  std::vector<cv::Point3d> object;
  std::vector<cv::Point2d> image;
  std::vector<const cv::DMatch *> used;
  for (const auto &m : matches) {
    if (const auto &X = prev.points[m.queryIdx]) {
      object.push_back(X->X);
      image.emplace_back(cur.keypoints[m.trainIdx].pt);
      used.push_back(&m);
    }
  }
  if (static_cast<int>(object.size()) < minPnpInliers)
    return false;

  // Seed with the previous pose; the camera moves little between frames.
  cv::Mat rvec, tvec = prev.T_cw(cv::Rect(3, 0, 1, 3)).clone();
  cv::Rodrigues(prev.T_cw(cv::Rect(0, 0, 3, 3)), rvec);
  std::vector<int> inliers;
  if (!cv::solvePnPRansac(object, image, K, cv::noArray(), rvec, tvec, true,
                          100, pnpReprojPx, 0.999, inliers) ||
      static_cast<int>(inliers.size()) < minPnpInliers)
    return false;

  cv::Mat R;
  cv::Rodrigues(rvec, R);
  cur.T_cw = cv::Mat::eye(4, 4, CV_64F);
  R.copyTo(cur.T_cw(cv::Rect(0, 0, 3, 3)));
  tvec.copyTo(cur.T_cw(cv::Rect(3, 0, 1, 3)));

  for (int i : inliers)
    cur.points[used[i]->trainIdx] = prev.points[used[i]->queryIdx];
  return true;
}

std::vector<cv::Point3f>
FrontendClass::triangulateNew(const std::vector<cv::DMatch> &matches,
                              TrackedFrame &cur) const {
  std::vector<cv::Point2f> p0, p1;
  std::vector<int> curIdx;
  for (const auto &m : matches) {
    if (cur.points[m.trainIdx])
      continue;
    p0.push_back(prev.keypoints[m.queryIdx].pt);
    p1.push_back(cur.keypoints[m.trainIdx].pt);
    curIdx.push_back(m.trainIdx);
  }
  if (p0.empty())
    return {};

  cv::Mat X;
  cv::triangulatePoints(K * prev.T_cw.rowRange(0, 3),
                        K * cur.T_cw.rowRange(0, 3), p0, p1, X);
  X.convertTo(X, CV_64F);

  const cv::Matx44d T0(prev.T_cw), T1(cur.T_cw);
  const cv::Matx33d Kx(K);
  const cv::Vec3d C0 = cameraCentre(prev.T_cw), C1 = cameraCentre(cur.T_cw);
  const double maxCosParallax = std::cos(minParallaxDeg * CV_PI / 180.0);

  // In front of the camera and close to the measured pixel
  auto reprojects = [&](const cv::Matx44d &T, const cv::Vec3d &Xw,
                        const cv::Point2f &px) {
    const cv::Vec4d Xc = T * cv::Vec4d(Xw[0], Xw[1], Xw[2], 1.0);
    if (Xc[2] <= 0)
      return false;
    const cv::Vec3d uv = Kx * cv::Vec3d(Xc[0], Xc[1], Xc[2]);
    return std::hypot(uv[0] / uv[2] - px.x, uv[1] / uv[2] - px.y) <
           pnpReprojPx;
  };

  std::vector<cv::Point3f> newPoints;
  for (int i = 0; i < X.cols; ++i) {
    const double w = X.at<double>(3, i);
    if (std::abs(w) < 1e-12)
      continue;
    const cv::Vec3d Xw(X.at<double>(0, i) / w, X.at<double>(1, i) / w,
                       X.at<double>(2, i) / w);
    if (!reprojects(T0, Xw, p0[i]) || !reprojects(T1, Xw, p1[i]))
      continue;

    // Every point is used for tracking: filtering on the (noisy) parallax
    // keeps mostly points whose depth came out too small, and the scale
    // then shrinks frame by frame.
    cur.points[curIdx[i]] = std::make_shared<MapPoint>(
        MapPoint{cv::Point3d(Xw), {{frameId - 1, p0[i]}}});

    // Only well-conditioned points go to the published map; with a small
    // angle between the two rays the depth is mostly noise.
    const cv::Vec3d r0 = Xw - C0, r1 = Xw - C1;
    if (r0.dot(r1) / (cv::norm(r0) * cv::norm(r1)) <= maxCosParallax)
      newPoints.emplace_back(Xw[0], Xw[1], Xw[2]);
  }
  return newPoints;
}

FrameResult FrontendClass::processFrame(const cv::Mat &imageCurrent) {
  TrackedFrame cur;
  std::tie(cur.keypoints, cur.descriptors) = getFeatures(imageCurrent);
  cur.points.resize(cur.keypoints.size());
  cur.trackIds.resize(cur.keypoints.size());
  for (auto &id : cur.trackIds)
    id = nextTrackId++; // replaced below for matched keypoints

  const auto tracksOf = [](const TrackedFrame &f) {
    std::vector<std::pair<uint64_t, cv::Point2f>> tracks;
    for (std::size_t i = 0; i < f.keypoints.size(); ++i)
      tracks.emplace_back(f.trackIds[i], f.keypoints[i].pt);
    return tracks;
  };

  FrameResult result;
  if (!initialized) {
    cur.T_cw = cv::Mat::eye(4, 4, CV_64F);
    window.push_back({frameId++, cv::Matx44d(cur.T_cw), {}});
    prev = std::move(cur);
    initialized = true;
    result.T_wc = prev.T_cw.inv();
    result.tracks = tracksOf(prev);
    return result;
  }

  const auto matches = getBestFeatureMatches(prev.descriptors, cur.descriptors);
  std::vector<cv::Point2f> p1, p2;
  for (const auto &m : matches) {
    p1.push_back(prev.keypoints[m.queryIdx].pt);
    p2.push_back(cur.keypoints[m.trainIdx].pt);
    cur.trackIds[m.trainIdx] = prev.trackIds[m.queryIdx];
  }
  result.tracks = tracksOf(cur);

  if (isStandingStill(p1, p2)) {
    // Hold the pose and keep prev as keyframe, so parallax can build up
    nextStepLength.reset();
    result.T_wc = prev.T_cw.inv();
    result.standingStill = true;
    return result;
  }

  if (trackWithPnp(matches, cur)) {
    result.trackedPoints = static_cast<int>(
        std::count_if(cur.points.begin(), cur.points.end(),
                      [](const auto &p) { return p != nullptr; }));
  } else {
    // (Re-)initialise from the essential matrix. The first step length sets
    // the map unit; after a tracking loss the last step length is reused so
    // the unit stays roughly continuous.
    auto [R, t] = poseEstimation(p1, p2);
    double step = scaleInitialized ? lastStepLength : translationScale;
    if (nextStepLength)
      step = *nextStepLength;
    result.scaleReset = scaleInitialized;
    scaleInitialized = true;

    cv::Mat T_rel = cv::Mat::eye(4, 4, CV_64F);
    R.copyTo(T_rel(cv::Rect(0, 0, 3, 3)));
    cv::Mat(t * step).copyTo(T_rel(cv::Rect(3, 0, 1, 3)));
    cur.T_cw = T_rel * prev.T_cw;
  }
  nextStepLength.reset();

  result.pointsWorld = triangulateNew(matches, cur);
  refineWindow(cur);
  result.stepLength =
      cv::norm(cameraCentre(cur.T_cw) - cameraCentre(prev.T_cw));
  lastStepLength = result.stepLength;
  result.T_wc = cur.T_cw.inv();

  prev = std::move(cur);
  return result;
}

void FrontendClass::refineWindow(TrackedFrame &cur) {
  for (std::size_t i = 0; i < cur.points.size(); ++i)
    if (cur.points[i])
      cur.points[i]->obs.push_back({frameId, cur.keypoints[i].pt});
  window.push_back({frameId++, cv::Matx44d(cur.T_cw), cur.points});
  if (window.size() > kWindowFrames)
    window.pop_front();

  // Until the window fills up, only the first pose is held.
  const int n = static_cast<int>(window.size());
  const int held = std::max(1, n - kFreeFrames);
  localBundleAdjustment(window, held, cv::Matx33d(K), kBaIterations);

  cur.T_cw = cv::Mat(window[n - 1].T_cw);
  prev.T_cw = cv::Mat(window[n - 2].T_cw);
}

void FrontendClass::localMapping() {}

void FrontendClass::keyframeSelection() {}
