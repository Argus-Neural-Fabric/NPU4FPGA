#include "anf/memory_planner.hpp"

#include <numeric>

namespace anf {

int lcm_int(int a, int b) {
    if (a <= 0) return b > 0 ? b : 1;
    if (b <= 0) return a;
    return (a / std::gcd(a, b)) * b;
}

void OnChipMemoryPlan::record_bypass(const std::string& kind,
                                     const std::string& tensor_name,
                                     int prod_idx,
                                     int cons_idx,
                                     uint64_t rd_saved,
                                     uint64_t wr_saved) {
    intermediate_rd_saved_bytes += rd_saved;
    intermediate_wr_saved_bytes += wr_saved;
    if (kind == "tail_add") ++tail_add_count;
    else if (kind == "inline_resize_concat") ++inline_resize_count;
    else if (kind == "inline_conv1x1_concat") ++inline_conv1x1_count;
    records.push_back({kind, tensor_name, prod_idx, cons_idx, rd_saved, wr_saved});
}

JsonValue OnChipMemoryPlan::to_json() const {
    JsonValue j = JsonValue::object();
    j.set("enabled", enabled);
    j.set("intermediate_rd_saved_bytes", intermediate_rd_saved_bytes);
    j.set("intermediate_wr_saved_bytes", intermediate_wr_saved_bytes);
    j.set("total_saved_bytes", intermediate_rd_saved_bytes + intermediate_wr_saved_bytes);
    j.set("tail_add_count", tail_add_count);
    j.set("inline_resize_count", inline_resize_count);
    j.set("inline_conv1x1_count", inline_conv1x1_count);
    JsonValue arr = JsonValue::array();
    for (const auto& r : records) {
        JsonValue rj = JsonValue::object();
        rj.set("kind", r.kind);
        rj.set("bypassed_tensor", r.bypassed_tensor);
        rj.set("producer_op_idx", r.producer_op_idx);
        rj.set("consumer_op_idx", r.consumer_op_idx);
        rj.set("rd_saved_bytes", r.rd_saved_bytes);
        rj.set("wr_saved_bytes", r.wr_saved_bytes);
        arr.push_back(std::move(rj));
    }
    j.set("bypasses", std::move(arr));
    return j;
}

}  // namespace anf
