#ifndef ANF_ANALYZER_HPP
#define ANF_ANALYZER_HPP

#include "anf/json.hpp"

#include <string>

namespace anf {

JsonValue analyze_bundle(const std::string& bundle_dir,
                             double freq_mhz = 250.0,
                             int axi_latency_cycles = 32);

}  // namespace anf

#endif  // ANF_ANALYZER_HPP
