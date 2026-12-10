#pragma once

#include "imu/imu_ekf.hpp"

#include <array>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

// ENU <-> NED; its own inverse.
inline const Eigen::Matrix3d kNedFromEnu{{0, 1, 0}, {1, 0, 0}, {0, 0, -1}};

// Path of the index-th file in a KITTI raw sensor folder; ext with the dot.
std::filesystem::path kittiDataFile(const std::filesystem::path &sensorDir,
                                    std::size_t index, const char *ext);

// One line of a KITTI raw-data oxts/data/*.txt file, see oxts/dataformat.txt.
struct KittiOxtsRow {
  int64_t stampNs; // ns since Unix epoch, UTC
  std::array<double, 30> v;
};

// A KITTI timestamps.txt file ("2011-09-26 13:02:25.594360375" per line).
std::vector<int64_t> loadKittiTimestamps(const std::filesystem::path &file);

// A KITTI raw-data oxts folder (timestamps.txt + data/*.txt).
// Throws std::runtime_error on a missing or malformed file.
std::vector<KittiOxtsRow> loadKittiOxts(const std::filesystem::path &oxtsDir);

// Raw IMU, converted from KITTI's FLU body axes to FRD.
ImuSample kittiImu(const KittiOxtsRow &row);

// GPS/INS ground truth in NED (position relative to origin), body FRD.
NavState kittiNavState(const KittiOxtsRow &row, const KittiOxtsRow &origin);

// "key: v v v" lines of a KITTI calib_*.txt file; non-numeric lines skipped.
std::map<std::string, std::vector<double>>
readKittiCalib(const std::filesystem::path &file);

// Pose of the rectified cam0 (optical axes) in the FRD IMU body frame, from
// calib_imu_to_velo.txt, calib_velo_to_cam.txt and calib_cam_to_cam.txt.
Eigen::Isometry3d kittiCam0InImu(const std::filesystem::path &calibDir);
