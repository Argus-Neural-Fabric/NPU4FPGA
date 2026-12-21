#ifndef ANF_VM_INTERPRETER_HPP
#define ANF_VM_INTERPRETER_HPP

#include "anf/json.hpp"

#include <string>

namespace anf {

JsonValue verify_bundle_vm(const std::string& bundle_dir);

}  // namespace anf

#endif  // ANF_VM_INTERPRETER_HPP
