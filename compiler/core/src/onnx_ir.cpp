#include "anf/onnx_ir.hpp"
#include "anf/diagnostics.hpp"

#include <cstring>
#include <fstream>

namespace anf::onnx {

namespace {

class PbReader {
public:
    PbReader(const uint8_t* data, size_t len) : data_(data), len_(len), pos_(0) {}

    bool eof() const { return pos_ >= len_; }

    uint64_t read_varint() {
        uint64_t result = 0;
        int shift = 0;
        while (pos_ < len_) {
            uint8_t b = data_[pos_++];
            result |= static_cast<uint64_t>(b & 0x7Fu) << shift;
            if ((b & 0x80u) == 0) return result;
            shift += 7;
            if (shift >= 70) throw CompilerError("ANF_E_ONNX_PB", "Protobuf varint overflow");
        }
        throw CompilerError("ANF_E_ONNX_PB", "Unexpected EOF reading varint");
    }

    uint32_t read_fixed32() {
        if (pos_ + 4 > len_) throw CompilerError("ANF_E_ONNX_PB", "Unexpected EOF reading fixed32");
        uint32_t v = 0;
        std::memcpy(&v, data_ + pos_, 4);
        pos_ += 4;
        return v;
    }

    uint64_t read_fixed64() {
        if (pos_ + 8 > len_) throw CompilerError("ANF_E_ONNX_PB", "Unexpected EOF reading fixed64");
        uint64_t v = 0;
        std::memcpy(&v, data_ + pos_, 8);
        pos_ += 8;
        return v;
    }

    std::pair<const uint8_t*, size_t> read_bytes() {
        uint64_t n = read_varint();
        if (pos_ + n > len_) throw CompilerError("ANF_E_ONNX_PB", "Unexpected EOF reading length-delimited field");
        const uint8_t* p = data_ + pos_;
        pos_ += static_cast<size_t>(n);
        return {p, static_cast<size_t>(n)};
    }

    std::string read_string() {
        auto [p, n] = read_bytes();
        return std::string(reinterpret_cast<const char*>(p), n);
    }

    void skip(uint32_t wire_type) {
        switch (wire_type) {
            case 0: (void)read_varint(); break;
            case 1: (void)read_fixed64(); break;
            case 2: (void)read_bytes(); break;
            case 5: (void)read_fixed32(); break;
            default: throw CompilerError("ANF_E_ONNX_PB", "Unsupported protobuf wire type: " + std::to_string(wire_type));
        }
    }

private:
    const uint8_t* data_;
    size_t len_;
    size_t pos_;
};

template <typename T>
void append_raw(std::vector<uint8_t>& buf, T val) {
    size_t off = buf.size();
    buf.resize(off + sizeof(T));
    std::memcpy(buf.data() + off, &val, sizeof(T));
}

TensorData parse_tensor(const uint8_t* data, size_t len) {
    PbReader r(data, len);
    TensorData t;
    std::vector<uint8_t> float_raw, double_raw, int32_raw, int64_raw;
    bool has_raw = false;
    while (!r.eof()) {
        uint64_t tag = r.read_varint();
        uint32_t field = static_cast<uint32_t>(tag >> 3);
        uint32_t wt = static_cast<uint32_t>(tag & 7u);
        switch (field) {
            case 1:  // dims (repeated int64, packed or unpacked)
                if (wt == 2) {
                    auto [p, n] = r.read_bytes();
                    PbReader sub(p, n);
                    while (!sub.eof()) t.dims.push_back(static_cast<int64_t>(sub.read_varint()));
                } else {
                    t.dims.push_back(static_cast<int64_t>(r.read_varint()));
                }
                break;
            case 2:  // data_type
                t.data_type = static_cast<DataType>(static_cast<int32_t>(r.read_varint()));
                break;
            case 4:  // float_data
                if (wt == 2) {
                    auto [p, n] = r.read_bytes();
                    float_raw.insert(float_raw.end(), p, p + n);
                } else {
                    uint32_t u = r.read_fixed32();
                    append_raw(float_raw, u);
                }
                break;
            case 5:  // int32_data
                if (wt == 2) {
                    auto [p, n] = r.read_bytes();
                    PbReader sub(p, n);
                    while (!sub.eof()) append_raw(int32_raw, static_cast<int32_t>(sub.read_varint()));
                } else {
                    append_raw(int32_raw, static_cast<int32_t>(r.read_varint()));
                }
                break;
            case 7:  // int64_data
                if (wt == 2) {
                    auto [p, n] = r.read_bytes();
                    PbReader sub(p, n);
                    while (!sub.eof()) append_raw(int64_raw, static_cast<int64_t>(sub.read_varint()));
                } else {
                    append_raw(int64_raw, static_cast<int64_t>(r.read_varint()));
                }
                break;
            case 8:  // name
                t.name = r.read_string();
                break;
            case 9: {  // raw_data
                auto [p, n] = r.read_bytes();
                t.raw_bytes.assign(p, p + n);
                has_raw = true;
                break;
            }
            case 10:  // double_data
                if (wt == 2) {
                    auto [p, n] = r.read_bytes();
                    double_raw.insert(double_raw.end(), p, p + n);
                } else {
                    uint64_t u = r.read_fixed64();
                    append_raw(double_raw, u);
                }
                break;
            default:
                r.skip(wt);
                break;
        }
    }
    if (!has_raw) {
        if (t.data_type == DataType::FLOAT && !float_raw.empty()) t.raw_bytes = std::move(float_raw);
        else if (t.data_type == DataType::DOUBLE && !double_raw.empty()) t.raw_bytes = std::move(double_raw);
        else if (t.data_type == DataType::INT32 && !int32_raw.empty()) t.raw_bytes = std::move(int32_raw);
        else if (t.data_type == DataType::INT64 && !int64_raw.empty()) t.raw_bytes = std::move(int64_raw);
        else if ((t.data_type == DataType::INT8 || t.data_type == DataType::UINT8) && !int32_raw.empty()) {
            size_t cnt = int32_raw.size() / 4;
            t.raw_bytes.resize(cnt);
            for (size_t i = 0; i < cnt; ++i) {
                int32_t v = 0;
                std::memcpy(&v, int32_raw.data() + i * 4, 4);
                t.raw_bytes[i] = static_cast<uint8_t>(v & 0xFF);
            }
        }
    }
    return t;
}

Attribute parse_attribute(const uint8_t* data, size_t len) {
    PbReader r(data, len);
    Attribute a;
    while (!r.eof()) {
        uint64_t tag = r.read_varint();
        uint32_t field = static_cast<uint32_t>(tag >> 3);
        uint32_t wt = static_cast<uint32_t>(tag & 7u);
        switch (field) {
            case 1: a.name = r.read_string(); break;
            case 2: {
                uint32_t u = r.read_fixed32();
                std::memcpy(&a.f, &u, 4);
                break;
            }
            case 3: a.i = static_cast<int64_t>(r.read_varint()); break;
            case 4: a.s = r.read_string(); break;
            case 5: {
                auto [p, n] = r.read_bytes();
                a.t = parse_tensor(p, n);
                break;
            }
            case 7: {  // floats
                if (wt == 2) {
                    auto [p, n] = r.read_bytes();
                    for (size_t i = 0; i + 4 <= n; i += 4) {
                        float v;
                        std::memcpy(&v, p + i, 4);
                        a.floats.push_back(v);
                    }
                } else {
                    uint32_t u = r.read_fixed32();
                    float v;
                    std::memcpy(&v, &u, 4);
                    a.floats.push_back(v);
                }
                break;
            }
            case 8: {  // ints
                if (wt == 2) {
                    auto [p, n] = r.read_bytes();
                    PbReader sub(p, n);
                    while (!sub.eof()) a.ints.push_back(static_cast<int64_t>(sub.read_varint()));
                } else {
                    a.ints.push_back(static_cast<int64_t>(r.read_varint()));
                }
                break;
            }
            case 9: a.strings.push_back(r.read_string()); break;
            case 20: a.type = static_cast<Attribute::Type>(static_cast<int32_t>(r.read_varint())); break;
            default: r.skip(wt); break;
        }
    }
    return a;
}

Node parse_node(const uint8_t* data, size_t len) {
    PbReader r(data, len);
    Node node;
    while (!r.eof()) {
        uint64_t tag = r.read_varint();
        uint32_t field = static_cast<uint32_t>(tag >> 3);
        uint32_t wt = static_cast<uint32_t>(tag & 7u);
        switch (field) {
            case 1: node.inputs.push_back(r.read_string()); break;
            case 2: node.outputs.push_back(r.read_string()); break;
            case 3: node.name = r.read_string(); break;
            case 4: node.op_type = r.read_string(); break;
            case 5: {
                auto [p, n] = r.read_bytes();
                node.attributes.push_back(parse_attribute(p, n));
                break;
            }
            default: r.skip(wt); break;
        }
    }
    return node;
}

std::vector<Dim> parse_shape(const uint8_t* data, size_t len) {
    PbReader r(data, len);
    std::vector<Dim> dims;
    while (!r.eof()) {
        uint64_t tag = r.read_varint();
        uint32_t field = static_cast<uint32_t>(tag >> 3);
        uint32_t wt = static_cast<uint32_t>(tag & 7u);
        if (field == 1 && wt == 2) {
            auto [p, n] = r.read_bytes();
            PbReader d(p, n);
            Dim dim;
            while (!d.eof()) {
                uint64_t dt = d.read_varint();
                uint32_t df = static_cast<uint32_t>(dt >> 3);
                uint32_t dwt = static_cast<uint32_t>(dt & 7u);
                if (df == 1) {
                    dim.has_value = true;
                    dim.value = static_cast<int64_t>(d.read_varint());
                } else if (df == 2) {
                    dim.param = d.read_string();
                } else {
                    d.skip(dwt);
                }
            }
            dims.push_back(std::move(dim));
        } else {
            r.skip(wt);
        }
    }
    return dims;
}

ValueInfo parse_value_info(const uint8_t* data, size_t len) {
    PbReader r(data, len);
    ValueInfo vi;
    while (!r.eof()) {
        uint64_t tag = r.read_varint();
        uint32_t field = static_cast<uint32_t>(tag >> 3);
        uint32_t wt = static_cast<uint32_t>(tag & 7u);
        if (field == 1) {
            vi.name = r.read_string();
        } else if (field == 2 && wt == 2) {
            auto [tp, tn] = r.read_bytes();
            PbReader tr(tp, tn);
            while (!tr.eof()) {
                uint64_t tt = tr.read_varint();
                uint32_t tf = static_cast<uint32_t>(tt >> 3);
                uint32_t twt = static_cast<uint32_t>(tt & 7u);
                if (tf == 1 && twt == 2) {
                    auto [xp, xn] = tr.read_bytes();
                    PbReader xr(xp, xn);
                    while (!xr.eof()) {
                        uint64_t xt = xr.read_varint();
                        uint32_t xf = static_cast<uint32_t>(xt >> 3);
                        uint32_t xwt = static_cast<uint32_t>(xt & 7u);
                        if (xf == 1) {
                            vi.elem_type = static_cast<DataType>(static_cast<int32_t>(xr.read_varint()));
                        } else if (xf == 2 && xwt == 2) {
                            auto [sp, sn] = xr.read_bytes();
                            vi.dims = parse_shape(sp, sn);
                        } else {
                            xr.skip(xwt);
                        }
                    }
                } else {
                    tr.skip(twt);
                }
            }
        } else {
            r.skip(wt);
        }
    }
    return vi;
}

Graph parse_graph(const uint8_t* data, size_t len) {
    PbReader r(data, len);
    Graph g;
    while (!r.eof()) {
        uint64_t tag = r.read_varint();
        uint32_t field = static_cast<uint32_t>(tag >> 3);
        uint32_t wt = static_cast<uint32_t>(tag & 7u);
        switch (field) {
            case 1: {
                auto [p, n] = r.read_bytes();
                g.nodes.push_back(parse_node(p, n));
                break;
            }
            case 2: g.name = r.read_string(); break;
            case 5: {
                auto [p, n] = r.read_bytes();
                auto t = parse_tensor(p, n);
                g.initializers[t.name] = std::move(t);
                break;
            }
            case 11: {
                auto [p, n] = r.read_bytes();
                g.inputs.push_back(parse_value_info(p, n));
                break;
            }
            case 12: {
                auto [p, n] = r.read_bytes();
                g.outputs.push_back(parse_value_info(p, n));
                break;
            }
            case 13: {
                auto [p, n] = r.read_bytes();
                g.value_info.push_back(parse_value_info(p, n));
                break;
            }
            default: r.skip(wt); break;
        }
    }
    return g;
}

}  // namespace

std::vector<double> TensorData::to_double() const {
    size_t n = static_cast<size_t>(numel());
    std::vector<double> out(n, 0.0);
    if (n == 0) return out;
    if (data_type == DataType::FLOAT) {
        if (raw_bytes.size() < n * 4) throw CompilerError("ANF_E_ONNX_DATA", "Truncated FLOAT tensor: " + name);
        for (size_t i = 0; i < n; ++i) {
            float v;
            std::memcpy(&v, raw_bytes.data() + i * 4, 4);
            out[i] = static_cast<double>(v);
        }
    } else if (data_type == DataType::DOUBLE) {
        if (raw_bytes.size() < n * 8) throw CompilerError("ANF_E_ONNX_DATA", "Truncated DOUBLE tensor: " + name);
        std::memcpy(out.data(), raw_bytes.data(), n * 8);
    } else if (data_type == DataType::INT64) {
        if (raw_bytes.size() < n * 8) throw CompilerError("ANF_E_ONNX_DATA", "Truncated INT64 tensor: " + name);
        for (size_t i = 0; i < n; ++i) {
            int64_t v;
            std::memcpy(&v, raw_bytes.data() + i * 8, 8);
            out[i] = static_cast<double>(v);
        }
    } else if (data_type == DataType::INT32) {
        if (raw_bytes.size() < n * 4) throw CompilerError("ANF_E_ONNX_DATA", "Truncated INT32 tensor: " + name);
        for (size_t i = 0; i < n; ++i) {
            int32_t v;
            std::memcpy(&v, raw_bytes.data() + i * 4, 4);
            out[i] = static_cast<double>(v);
        }
    } else if (data_type == DataType::INT8) {
        if (raw_bytes.size() < n) throw CompilerError("ANF_E_ONNX_DATA", "Truncated INT8 tensor: " + name);
        for (size_t i = 0; i < n; ++i) {
            out[i] = static_cast<double>(static_cast<int8_t>(raw_bytes[i]));
        }
    } else if (data_type == DataType::UINT8) {
        if (raw_bytes.size() < n) throw CompilerError("ANF_E_ONNX_DATA", "Truncated UINT8 tensor: " + name);
        for (size_t i = 0; i < n; ++i) {
            out[i] = static_cast<double>(raw_bytes[i]);
        }
    } else {
        throw CompilerError("ANF_E_ONNX_DTYPE", "Unsupported tensor data_type for double conversion: " + name);
    }
    return out;
}

std::vector<float> TensorData::to_float() const {
    size_t n = static_cast<size_t>(numel());
    std::vector<float> out(n, 0.0f);
    if (n == 0) return out;
    if (data_type == DataType::FLOAT) {
        if (raw_bytes.size() < n * 4) throw CompilerError("ANF_E_ONNX_DATA", "Truncated FLOAT tensor: " + name);
        std::memcpy(out.data(), raw_bytes.data(), n * 4);
    } else {
        auto d = to_double();
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(d[i]);
    }
    return out;
}

std::vector<int64_t> TensorData::to_int64() const {
    size_t n = static_cast<size_t>(numel());
    std::vector<int64_t> out(n, 0);
    if (n == 0) return out;
    if (data_type == DataType::INT64) {
        if (raw_bytes.size() < n * 8) throw CompilerError("ANF_E_ONNX_DATA", "Truncated INT64 tensor: " + name);
        std::memcpy(out.data(), raw_bytes.data(), n * 8);
    } else if (data_type == DataType::INT32) {
        if (raw_bytes.size() < n * 4) throw CompilerError("ANF_E_ONNX_DATA", "Truncated INT32 tensor: " + name);
        for (size_t i = 0; i < n; ++i) {
            int32_t v;
            std::memcpy(&v, raw_bytes.data() + i * 4, 4);
            out[i] = v;
        }
    } else {
        auto d = to_double();
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(d[i]);
    }
    return out;
}

Model parse_onnx_bytes(const uint8_t* data, size_t size) {
    PbReader r(data, size);
    Model m;
    while (!r.eof()) {
        uint64_t tag = r.read_varint();
        uint32_t field = static_cast<uint32_t>(tag >> 3);
        uint32_t wt = static_cast<uint32_t>(tag & 7u);
        switch (field) {
            case 1: m.ir_version = static_cast<int64_t>(r.read_varint()); break;
            case 2: m.producer_name = r.read_string(); break;
            case 7: {
                auto [p, n] = r.read_bytes();
                m.graph = parse_graph(p, n);
                break;
            }
            case 8: {  // opset_import
                auto [p, n] = r.read_bytes();
                PbReader op(p, n);
                std::string dom;
                int64_t ver = 0;
                while (!op.eof()) {
                    uint64_t ot = op.read_varint();
                    uint32_t of = static_cast<uint32_t>(ot >> 3);
                    uint32_t owt = static_cast<uint32_t>(ot & 7u);
                    if (of == 1) dom = op.read_string();
                    else if (of == 2) ver = static_cast<int64_t>(op.read_varint());
                    else op.skip(owt);
                }
                if (dom.empty() || dom == "ai.onnx") m.opset_version = ver;
                break;
            }
            default: r.skip(wt); break;
        }
    }
    return m;
}

Model load_onnx(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw CompilerError("ANF_E_IO_READ", "Failed to open ONNX file: " + path);
    auto end_pos = ifs.tellg();
    if (end_pos < 0) throw CompilerError("ANF_E_IO_READ", "Failed to determine ONNX file size: " + path);
    auto sz = static_cast<size_t>(end_pos);
    ifs.seekg(0);
    std::vector<uint8_t> buf(sz);
    if (sz > 0) {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
        if (!ifs || static_cast<size_t>(ifs.gcount()) != sz) {
            throw CompilerError("ANF_E_IO_READ", "Short read on ONNX file: " + path);
        }
    }
    return parse_onnx_bytes(buf.data(), buf.size());
}

void infer_shapes(Model& model, std::map<std::string, std::vector<int64_t>>& shapes) {
    shapes.clear();
    auto& g = model.graph;

    for (auto& vi : g.inputs) {
        std::vector<int64_t> sh;
        for (auto& d : vi.dims) {
            if (!d.has_value && !d.param.empty()) {
                d.has_value = true;
                d.value = 1;
            }
            sh.push_back(d.has_value ? d.value : 1);
        }
        shapes[vi.name] = sh;
    }
    for (auto& vi : g.outputs) {
        for (auto& d : vi.dims) {
            if (!d.has_value && !d.param.empty()) {
                d.has_value = true;
                d.value = 1;
            }
        }
    }
    for (const auto& vi : g.value_info) {
        if (shapes.count(vi.name)) continue;
        bool ok = !vi.dims.empty();
        std::vector<int64_t> sh;
        for (const auto& d : vi.dims) {
            if (!d.has_value || d.value <= 0) { ok = false; break; }
            sh.push_back(d.value);
        }
        if (ok) shapes[vi.name] = sh;
    }
    for (const auto& kv : g.initializers) {
        shapes[kv.first] = kv.second.dims;
    }

    auto const_lookup = g.initializers;
    for (const auto& n : g.nodes) {
        if (n.op_type == "Constant") {
            auto* va = n.find_attr("value");
            if (va && !n.outputs.empty()) {
                const_lookup[n.outputs[0]] = va->t;
                shapes[n.outputs[0]] = va->t.dims;
            }
        }
    }

    for (const auto& n : g.nodes) {
        if (n.op_type == "Constant" || n.inputs.empty() || n.outputs.empty()) continue;
        auto it = shapes.find(n.inputs[0]);
        if (it == shapes.end()) continue;
        const auto& in0 = it->second;

        if (n.op_type == "Conv" || n.op_type == "ConvTranspose") {
            if (n.inputs.size() < 2) continue;
            std::vector<int64_t> wd;
            if (const_lookup.count(n.inputs[1])) wd = const_lookup.at(n.inputs[1]).dims;
            else if (shapes.count(n.inputs[1])) wd = shapes.at(n.inputs[1]);
            else continue;
            if (in0.size() == 4 && wd.size() == 4) {
                int64_t N = in0[0], H = in0[2], W = in0[3];
                auto ks = n.get_ints("kernel_shape", {wd[2], wd[3]});
                auto st = n.get_ints("strides", {1, 1});
                auto pd = n.get_ints("pads", {0, 0, 0, 0});
                int64_t pt = pd.size() > 0 ? pd[0] : 0;
                int64_t pl = pd.size() > 1 ? pd[1] : pt;
                int64_t pb = pd.size() > 2 ? pd[2] : pt;
                int64_t pr = pd.size() > 3 ? pd[3] : pl;
                if (n.op_type == "Conv") {
                    int64_t ho = (H + pt + pb - ks[0]) / st[0] + 1;
                    int64_t wo = (W + pl + pr - ks[1]) / st[1] + 1;
                    shapes[n.outputs[0]] = {N, wd[0], ho, wo};
                } else {
                    int64_t ho = (H - 1) * st[0] + ks[0] - pt - pb;
                    int64_t wo = (W - 1) * st[1] + ks[1] - pl - pr;
                    shapes[n.outputs[0]] = {N, wd[1], ho, wo};
                }
            }
        } else if (n.op_type == "BatchNormalization" || n.op_type == "Relu" ||
                   n.op_type == "Sigmoid" || n.op_type == "HardSwish" ||
                   n.op_type == "LeakyRelu" || n.op_type == "SiLU" ||
                   n.op_type == "Add" || n.op_type == "Mul" ||
                   n.op_type == "QuantizeLinear" || n.op_type == "DequantizeLinear") {
            shapes[n.outputs[0]] = in0;
        } else if (n.op_type == "MaxPool" || n.op_type == "AveragePool") {
            if (in0.size() == 4) {
                auto ks = n.get_ints("kernel_shape", {2, 2});
                auto st = n.get_ints("strides", {1, 1});
                auto pd = n.get_ints("pads", {0, 0, 0, 0});
                int64_t pt = pd.size() > 0 ? pd[0] : 0;
                int64_t pl = pd.size() > 1 ? pd[1] : pt;
                int64_t pb = pd.size() > 2 ? pd[2] : pt;
                int64_t pr = pd.size() > 3 ? pd[3] : pl;
                int64_t ho = (in0[2] + pt + pb - ks[0]) / st[0] + 1;
                int64_t wo = (in0[3] + pl + pr - ks[1]) / st[1] + 1;
                shapes[n.outputs[0]] = {in0[0], in0[1], ho, wo};
            }
        } else if (n.op_type == "GlobalAveragePool") {
            if (in0.size() == 4) shapes[n.outputs[0]] = {in0[0], in0[1], 1, 1};
        } else if (n.op_type == "Flatten") {
            if (!in0.empty()) {
                int64_t flat = 1;
                for (size_t i = 1; i < in0.size(); ++i) flat *= in0[i];
                shapes[n.outputs[0]] = {in0[0], flat};
            }
        } else if (n.op_type == "Reshape") {
            if (n.inputs.size() >= 2 && const_lookup.count(n.inputs[1])) {
                auto target = const_lookup.at(n.inputs[1]).to_int64();
                int64_t total = 1;
                for (auto d : in0) total *= d;
                int neg_idx = -1;
                int64_t known = 1;
                for (size_t i = 0; i < target.size(); ++i) {
                    if (target[i] == 0 && i < in0.size()) target[i] = in0[i];
                    if (target[i] == -1) neg_idx = static_cast<int>(i);
                    else known *= target[i];
                }
                if (neg_idx >= 0 && known > 0) target[neg_idx] = total / known;
                shapes[n.outputs[0]] = target;
            }
        } else if (n.op_type == "Gemm") {
            if (n.inputs.size() >= 2) {
                std::vector<int64_t> wd;
                if (const_lookup.count(n.inputs[1])) wd = const_lookup.at(n.inputs[1]).dims;
                else if (shapes.count(n.inputs[1])) wd = shapes.at(n.inputs[1]);
                if (wd.size() >= 2) {
                    int64_t tb = n.get_int("transB", 0);
                    int64_t co = tb ? wd[0] : wd[1];
                    shapes[n.outputs[0]] = {in0[0], co};
                }
            }
        } else if (n.op_type == "Concat") {
            int64_t axis = n.get_int("axis", 1);
            if (axis < 0) axis += static_cast<int64_t>(in0.size());
            auto out = in0;
            int64_t sum = in0[axis];
            for (size_t i = 1; i < n.inputs.size(); ++i) {
                auto sit = shapes.find(n.inputs[i]);
                if (sit != shapes.end()) sum += sit->second[axis];
            }
            out[axis] = sum;
            shapes[n.outputs[0]] = out;
        } else if (n.op_type == "Resize") {
            auto out = in0;
            if (n.inputs.size() >= 4 && !n.inputs[3].empty() && const_lookup.count(n.inputs[3])) {
                auto sz = const_lookup.at(n.inputs[3]).to_int64();
                if (sz.size() == out.size()) out = sz;
            } else if (n.inputs.size() >= 3 && !n.inputs[2].empty() && const_lookup.count(n.inputs[2])) {
                auto sc = const_lookup.at(n.inputs[2]).to_double();
                if (sc.size() == out.size()) {
                    for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<int64_t>(out[i] * sc[i]);
                }
            } else {
                auto sc = n.get_floats("scales");
                if (sc.size() == out.size()) {
                    for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<int64_t>(out[i] * sc[i]);
                }
            }
            shapes[n.outputs[0]] = out;
        } else if (n.op_type == "Split") {
            int64_t axis = n.get_int("axis", 1);
            if (axis < 0) axis += static_cast<int64_t>(in0.size());
            std::vector<int64_t> splits;
            auto attr_sp = n.get_ints("split");
            if (!attr_sp.empty()) {
                splits = attr_sp;
            } else if (n.inputs.size() >= 2 && !n.inputs[1].empty() && const_lookup.count(n.inputs[1])) {
                splits = const_lookup.at(n.inputs[1]).to_int64();
            } else {
                int64_t chunk = in0[axis] / static_cast<int64_t>(n.outputs.size());
                splits.assign(n.outputs.size(), chunk);
            }
            for (size_t i = 0; i < n.outputs.size() && i < splits.size(); ++i) {
                auto out = in0;
                out[axis] = splits[i];
                shapes[n.outputs[i]] = out;
            }
        }
    }
}

}  // namespace anf::onnx
