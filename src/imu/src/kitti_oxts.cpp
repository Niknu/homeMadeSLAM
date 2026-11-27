#include "imu/kitti_oxts.hpp"

#include <array>
#include <ctime>
#include <format>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

// Column layout of oxts/data/*.txt, see oxts/dataformat.txt.
constexpr std::size_t kNumColumns = 30;
constexpr std::size_t kAccCol = 11;  // ax ay az
constexpr std::size_t kGyroCol = 17; // wx wy wz

constexpr int kFileNameDigits = 10;
constexpr std::size_t kFractionDigits = 9; // fraction of second in ns

std::runtime_error parseError(const std::filesystem::path &p) {
  return std::runtime_error("loadKittiOxts: cannot parse " + p.string());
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

} // namespace

std::vector<ImuSample> loadKittiOxts(const std::filesystem::path &oxtsDir) {
  const auto stampsFile = oxtsDir / "timestamps.txt";
  std::ifstream stamps(stampsFile);
  if (!stamps)
    throw parseError(stampsFile);

  std::vector<ImuSample> samples;
  std::string line;
  for (int i = 0; std::getline(stamps, line) && !line.empty(); ++i) {
    const auto dataFile =
        oxtsDir / "data" / std::format("{:0{}}.txt", i, kFileNameDigits);

    std::ifstream data(dataFile);
    std::array<double, kNumColumns> v{};
    for (double &x : v)
      if (!(data >> x))
        throw parseError(dataFile);

    samples.push_back({parseStamp(line, stampsFile),
                       Eigen::Map<const Eigen::Vector3d>(v.data() + kAccCol),
                       Eigen::Map<const Eigen::Vector3d>(v.data() + kGyroCol)});
  }
  return samples;
}
