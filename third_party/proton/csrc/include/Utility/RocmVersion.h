#ifndef PROTON_UTILITY_ROCM_VERSION_H_
#define PROTON_UTILITY_ROCM_VERSION_H_

#include <cstdio>
#include <string>

namespace proton {

class RocmVersion {
public:
  static int getMajor() {
    detectVersion();
    return major_;
  }

  static int getMinor() {
    detectVersion();
    return minor_;
  }

  static int getPatch() {
    detectVersion();
    return patch_;
  }

  static int getVersionCode() {
    detectVersion();
    return major_ * 10000 + minor_ * 100 + patch_;
  }

  static bool isAtLeast(int major, int minor = 0, int patch = 0) {
    int requiredVersion = major * 10000 + minor * 100 + patch;
    return getVersionCode() >= requiredVersion;
  }

  static std::string getVersionString() {
    detectVersion();
    return std::to_string(major_) + "." + std::to_string(minor_) + "." +
           std::to_string(patch_);
  }

private:
  static void detectVersion() {
    static bool detected = false;
    if (detected)
      return;

    // Try to read from /opt/rocm/.info/version
    FILE *fp = fopen("/opt/rocm/.info/version", "r");
    if (fp != nullptr) {
      if (fscanf(fp, "%d.%d.%d", &major_, &minor_, &patch_) >= 2) {
        fclose(fp);
        detected = true;
        return;
      }
      fclose(fp);
    }

    // Fallback: try /opt/rocm-<version>/.info/version
    for (int maj = 7; maj >= 5; --maj) {
      for (int min = 2; min >= 0; --min) {
        char path[256];
        snprintf(path, sizeof(path), "/opt/rocm-%d.%d.0/.info/version", maj, min);
        fp = fopen(path, "r");
        if (fp != nullptr) {
          if (fscanf(fp, "%d.%d.%d", &major_, &minor_, &patch_) >= 2) {
            fclose(fp);
            detected = true;
            return;
          }
          fclose(fp);
        }
      }
    }

    // Default to 6.0.0 if not found
    major_ = 6;
    minor_ = 0;
    patch_ = 0;
    detected = true;
  }

  static inline int major_ = 6;
  static inline int minor_ = 0;
  static inline int patch_ = 0;
};

// Helper function to check if we should use rocprofiler-sdk
inline bool shouldUseRocProfilerSDK() {
  return RocmVersion::isAtLeast(7, 0);
}

} // namespace proton

#endif // PROTON_UTILITY_ROCM_VERSION_H_
