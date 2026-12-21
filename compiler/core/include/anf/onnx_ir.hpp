#ifndef ANF_ONNX_IR_HPP
#define ANF_ONNX_IR_HPP

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace anf::onnx {

enum class DataType : int32_t {
    UNDEFINED = 0,
    FLOAT = 1,
    UINT8 = 2,
    INT8 = 3,
    UINT16 = 4,
    INT16 = 5,
    INT32 = 6,
    INT64 = 7,
    STRING = 8,
    BOOL = 9,
    FLOAT16 = 10,
    DOUBLE = 11,
};

struct TensorData {
    std::string name;
    DataType data_type = DataType::UNDEFINED;
    std::vector<int64_t> dims;
    std::vector<uint8_t> raw_bytes;  // normalized little-endian contiguous buffer

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : dims) n *= d;
        return n;
    }

    std::vector<double> to_double() const;
    std::vector<float> to_float() const;
    std::vector<int64_t> to_int64() const;
};

struct Attribute {
    enum class Type : int32_t {
        UNDEFINED = 0,
        FLOAT = 1,
        INT = 2,
        STRING = 3,
        TENSOR = 4,
        GRAPH = 5,
        FLOATS = 6,
        INTS = 7,
        STRINGS = 8,
    };

    std::string name;
    Type type = Type::UNDEFINED;
    float f = 0.0f;
    int64_t i = 0;
    std::string s;
    TensorData t;
    std::vector<float> floats;
    std::vector<int64_t> ints;
    std::vector<std::string> strings;
};

struct Node {
    std::string name;
    std::string op_type;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::vector<Attribute> attributes;

    const Attribute* find_attr(const std::string& key) const {
        for (const auto& a : attributes) {
            if (a.name == key) return &a;
        }
        return nullptr;
    }

    int64_t get_int(const std::string& key, int64_t def) const {
        auto* a = find_attr(key);
        return (a && a->type == Attribute::Type::INT) ? a->i : def;
    }

    double get_float_as_double(const std::string& key, double def) const {
        auto* a = find_attr(key);
        if (!a) return def;
        if (a->type == Attribute::Type::FLOAT) return static_cast<double>(a->f);
        if (a->type == Attribute::Type::INT) return static_cast<double>(a->i);
        return def;
    }

    std::string get_string(const std::string& key, const std::string& def) const {
        auto* a = find_attr(key);
        return (a && a->type == Attribute::Type::STRING) ? a->s : def;
    }

    std::vector<int64_t> get_ints(const std::string& key, const std::vector<int64_t>& def = {}) const {
        auto* a = find_attr(key);
        return (a && a->type == Attribute::Type::INTS) ? a->ints : def;
    }

    std::vector<float> get_floats(const std::string& key, const std::vector<float>& def = {}) const {
        auto* a = find_attr(key);
        return (a && a->type == Attribute::Type::FLOATS) ? a->floats : def;
    }
};

struct Dim {
    bool has_value = false;
    int64_t value = 0;
    std::string param;
};

struct ValueInfo {
    std::string name;
    DataType elem_type = DataType::FLOAT;
    std::vector<Dim> dims;
};

struct Graph {
    std::string name;
    std::vector<Node> nodes;
    std::map<std::string, TensorData> initializers;
    std::vector<ValueInfo> inputs;
    std::vector<ValueInfo> outputs;
    std::vector<ValueInfo> value_info;
};

struct Model {
    int64_t ir_version = 0;
    std::string producer_name;
    int64_t opset_version = 0;
    Graph graph;
};

Model load_onnx(const std::string& path);
Model parse_onnx_bytes(const uint8_t* data, size_t size);

// Resolves dynamic dim_params to 1 and runs static shape inference across supported operators.
void infer_shapes(Model& model, std::map<std::string, std::vector<int64_t>>& shapes);

}  // namespace anf::onnx

#endif  // ANF_ONNX_IR_HPP
