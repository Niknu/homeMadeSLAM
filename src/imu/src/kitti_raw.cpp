#include "imu/kitti_raw.hpp"

#include <cmath>
#include <ctime>
#include <format>
#include <fstream>
#include <iomanip>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

// Columns of oxts/data/*.txt, see oxts/dataformat.txt.
constexpr std::size_t kLat = 0, kLon = 1, kAlt = 2;
constexpr std::size_t kRoll = 3, kPitch = 4, kYaw = 5;
constexpr std::size_t kVn = 6, kVe = 7, kVu = 10;
constexpr std::size_t kAccCol = 11;  // ax ay az
constexpr std::size_t kGyroCol = 17; // wx wy wz

constexpr int kFileNameDigits = 10;
constexpr std::size_t kFractionDigits = 9; // fraction of second in ns
constexpr double kEarthRadius = 6378137.0; // m, as in the KITTI devkit

std::runtime_error parseError(const std::filesystem::path &p) {
  return std::runtime_error("KITTI: cannot parse " + p.string());
}

// "2011-09-26 13:02:25.594360375" -> ns since Unix epoch (UTC)
int64_t parseStamp(const std::string &line, const std::filesystem::path &p) {
  std::tm tm{};
  std::istringstream ss(line);
  ss >> std::get_time(&tm, "%Y-%m-%d %H:%M:%S");
  char dot = 0;
  std::string frac;
  if (!(ss >> dot >> frac) || dot != '.' || frac.size() != kFractionDigits)
    throw parseError(p);
  return static_cast<int64_t>(timegm(&tm)) * kNsPerSec + std::stoll(frac);
}

// KITTI uses ENU world and FLU body axes; the filter uses NED and FRD.
// The flip is its own inverse, so it maps both ways.
const Eigen::Matrix3d kFlipYz = Eigen::Vector3d(1, -1, -1).asDiagonal();

double deg2rad(double deg) { return deg * std::numbers::pi / 180.0; }

// Mercator projection of the KITTI devkit (latToScale / latlonToMercator).
Eigen::Vector3d mercator(const KittiOxtsRow &r, double scale) {
  const double lat = r.v[kLat], lon = r.v[kLon];
  return {scale * kEarthRadius * deg2rad(lon),
          scale * kEarthRadius *
              std::log(std::tan(std::numbers::pi / 4.0 + deg2rad(lat) / 2.0)),
          r.v[kAlt]};
}

const std::vector<double> &
calibValue(const std::map<std::string, std::vector<double>> &calib,
           const std::string &key, std::size_t n,
           const std::filesystem::path &file) {
  const auto it = calib.find(key);
  if (it == calib.end() || it->second.size() != n)
    throw parseError(file);
  return it->second;
}

Eigen::Matrix3d
calibMatrix3(const std::map<std::string, std::vector<double>> &calib,
             const std::string &key, const std::filesystem::path &file) {
  using Mat3Row = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;
  return Eigen::Map<const Mat3Row>(
      calibValue(calib, key, Mat3Row::SizeAtCompileTime, file).data());
}

// R (row-major 3x3) and T of a KITTI rigid-transform calibration file.
Eigen::Isometry3d readKittiRigid(const std::filesystem::path &file) {
  const auto calib = readKittiCalib(file);
  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  T.linear() = calibMatrix3(calib, "R", file);
  T.translation() =
      Eigen::Map<const Eigen::Vector3d>(calibValue(calib, "T", 3, file).data());
  return T;
}

} // namespace

std::filesystem::path kittiDataFile(const std::filesystem::path &sensorDir,
                                    std::size_t index, const char *ext) {
  return sensorDir / "data" /
         std::format("{:0{}}{}", index, kFileNameDigits, ext);
}

std::map<std::string, std::vector<double>>
readKittiCalib(const std::filesystem::path &file) {
  std::ifstream in(file);
  if (!in)
    throw parseError(file);
  std::map<std::string, std::vector<double>> calib;
  std::string line;
  while (std::getline(in, line)) {
    const auto colon = line.find(':');
    if (colon == std::string::npos)
      continue;
    std::istringstream ss(line.substr(colon + 1));
    std::vector<double> values;
    for (double x; ss >> x;)
      values.push_back(x);
    if (ss.eof())
      calib[line.substr(0, colon)] = std::move(values);
  }
  return calib;
}

Eigen::Isometry3d kittiCam0InImu(const std::filesystem::path &calibDir) {
  const auto camFile = calibDir / "calib_cam_to_cam.txt";
  const Eigen::Isometry3d rect(
      calibMatrix3(readKittiCalib(camFile), "R_rect_00", camFile));

  const Eigen::Isometry3d T_cam_imuFlu =
      rect * readKittiRigid(calibDir / "calib_velo_to_cam.txt") *
      readKittiRigid(calibDir / "calib_imu_to_velo.txt");
  return Eigen::Isometry3d(kFlipYz) * T_cam_imuFlu.inverse();
}

std::vector<int64_t> loadKittiTimestamps(const std::filesystem::path &file) {
  std::ifstream in(file);
  if (!in)
    throw parseError(file);
  std::vector<int64_t> stamps;
  std::string line;
  while (std::getline(in, line) && !line.empty())
    stamps.push_back(parseStamp(line, file));
  return stamps;
}

std::vector<KittiOxtsRow> loadKittiOxts(const std::filesystem::path &oxtsDir) {
  const auto stamps = loadKittiTimestamps(oxtsDir / "timestamps.txt");
  std::vector<KittiOxtsRow> rows(stamps.size());
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto dataFile = kittiDataFile(oxtsDir, i, ".txt");
    std::ifstream data(dataFile);
    rows[i].stampNs = stamps[i];
    for (double &x : rows[i].v)
      if (!(data >> x))
        throw parseError(dataFile);
  }
  return rows;
}

ImuSample kittiImu(const KittiOxtsRow &row) {
  return {row.stampNs,
          kFlipYz * Eigen::Map<const Eigen::Vector3d>(&row.v[kAccCol]),
          kFlipYz * Eigen::Map<const Eigen::Vector3d>(&row.v[kGyroCol])};
}

NavState kittiNavState(const KittiOxtsRow &row, const KittiOxtsRow &origin) {
  const double scale = std::cos(deg2rad(origin.v[kLat]));
  const Eigen::Matrix3d R_enu_flu =
      (Eigen::AngleAxisd(row.v[kYaw], Eigen::Vector3d::UnitZ()) *
       Eigen::AngleAxisd(row.v[kPitch], Eigen::Vector3d::UnitY()) *
       Eigen::AngleAxisd(row.v[kRoll], Eigen::Vector3d::UnitX()))
          .toRotationMatrix();
  NavState x;
  x.stampNs = row.stampNs;
  x.p = kNedFromEnu * (mercator(row, scale) - mercator(origin, scale));
  x.v = kNedFromEnu * Eigen::Vector3d(row.v[kVe], row.v[kVn], row.v[kVu]);
  x.q_wb = Eigen::Quaterniond(kNedFromEnu * R_enu_flu * kFlipYz);
  return x;
}
