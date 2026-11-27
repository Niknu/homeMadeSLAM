#pragma once

#include "imu/imu_sample.hpp"

#include <filesystem>
#include <vector>

// Raw IMU from a KITTI raw-data oxts folder (timestamps.txt + data/*.txt).
// Stamps are ns since Unix epoch, UTC. Throws std::runtime_error on a missing or malformed file.
std::vector<ImuSample> loadKittiOxts(const std::filesystem::path &oxtsDir);
