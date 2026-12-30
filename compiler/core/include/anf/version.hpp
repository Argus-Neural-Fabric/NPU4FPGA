#ifndef ANF_VERSION_HPP
#define ANF_VERSION_HPP

// Mirror of repository root `compat.json` (verified by `scripts/check_compat.py`).
namespace anf::version {

constexpr const char* kCoreVersion               = "1.1.0";
constexpr int         kCoreSchemaVersion         = 1;
constexpr int         kBundleSchemaVersion       = 1;
constexpr int         kQuantProfileSchemaVersion = 1;
constexpr int         kQuantReportSchemaVersion  = 1;

constexpr const char* kIsaName             = "ANF-ISA-v1";
constexpr int         kIsaMajor            = 1;
constexpr int         kIsaMinor            = 0;

constexpr const char* kHwAbiCurrent        = "1.1.0";
constexpr const char* kHwAbiMin            = "1.0.0";
constexpr const char* kHwAbiMax            = "1.1.999";

}  // namespace anf::version

#endif  // ANF_VERSION_HPP
