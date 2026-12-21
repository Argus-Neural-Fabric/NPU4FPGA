#ifndef ANF_TARGET_REGISTRY_HPP
#define ANF_TARGET_REGISTRY_HPP

#include "anf/json.hpp"
#include "anf/compiler.hpp"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace anf {

struct ParamSchema {
    std::string id;
    std::string type;          // "bool", "enum", "number", "path"
    std::string group_key;     // i18n group key
    std::string label_key;     // i18n label key
    std::string desc_key;      // i18n description key
    std::string default_label; // fallback if locale missing key
    std::string default_desc;
    JsonValue default_value;
    JsonValue min_value;
    JsonValue max_value;
    JsonValue step_value;
    std::vector<std::pair<std::string, std::string>> choices;  // (value, i18n_key)
    bool advanced = false;
};

struct MemoryBankSpec {
    std::string id;
    std::string label_key;
    std::string default_label;
    uint64_t capacity_bytes = 0;
    std::string color_hint;
};

class TargetBackend {
public:
    virtual ~TargetBackend() = default;
    virtual std::string id() const = 0;
    virtual std::string display_name() const = 0;
    virtual std::string isa_name() const = 0;
    virtual std::string min_hw_version() const = 0;
    virtual std::string arch_version() const = 0;
    virtual double default_freq_mhz() const = 0;
    virtual int lut_page_limit() const = 0;
    virtual int uram_total() const = 0;
    virtual std::vector<MemoryBankSpec> memory_banks() const = 0;
    virtual std::vector<ParamSchema> param_schemas() const = 0;
    virtual std::vector<std::string> supported_ops() const = 0;
    virtual JsonValue compile(const CompileOptions& opts,
                              const std::function<void(const std::string&, const JsonValue&)>& on_event) const = 0;
    JsonValue to_schema_json() const;
};

class TargetRegistry {
public:
    static TargetRegistry& instance();

    void register_backend(std::shared_ptr<TargetBackend> backend);
    const TargetBackend* find(const std::string& id) const;
    std::vector<std::shared_ptr<TargetBackend>> list() const;
    JsonValue schema_document() const;

private:
    std::vector<std::shared_ptr<TargetBackend>> backends_;
};

// Ensures built-in targets (kv260) are registered.
void register_builtin_targets();

// Generic operator lowering hook registry for future backend extensibility.
class OpLoweringRegistry {
public:
    using LowerFn = std::function<void(const std::string&)>;
    void register_op(const std::string& target_id, const std::string& op_type, LowerFn fn) {
        handlers_[target_id][op_type] = std::move(fn);
    }
    bool supports(const std::string& target_id, const std::string& op_type) const {
        auto it = handlers_.find(target_id);
        if (it == handlers_.end()) return false;
        return it->second.find(op_type) != it->second.end();
    }

private:
    std::map<std::string, std::map<std::string, LowerFn>> handlers_;
};

}  // namespace anf

#endif  // ANF_TARGET_REGISTRY_HPP
