#pragma once

#include <opencv2/core.hpp>

#include <deque>
#include <memory>
#include <vector>

struct Observation {
  int frame; // index of the frame that made it
  cv::Point2d px;
};

struct MapPoint {
  cv::Point3d X; // world
  std::vector<Observation> obs;
};

struct WindowFrame {
  int id;
  cv::Matx44d T_cw;
  std::vector<std::shared_ptr<MapPoint>> points;
};

// Bundle adjustment over the window (consecutive ids, oldest first). The
// nFixed oldest poses are held; they carry the map's position and scale.
void localBundleAdjustment(std::deque<WindowFrame> &window, int nFixed,
                           const cv::Matx33d &K, int iterations);
