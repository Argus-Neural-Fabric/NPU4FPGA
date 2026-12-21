#ifndef ANF_JSON_HPP
#define ANF_JSON_HPP

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace anf {

class JsonValue {
public:
    enum class Type { Null, Bool, Int, Double, String, Array, Object };

    using Array = std::vector<JsonValue>;
    using Object = std::vector<std::pair<std::string, JsonValue>>;

    JsonValue() : type_(Type::Null) {}
    JsonValue(std::nullptr_t) : type_(Type::Null) {}
    JsonValue(bool b) : type_(Type::Bool), bool_(b) {}
    template <typename T, std::enable_if_t<std::is_integral_v<T> && !std::is_same_v<std::decay_t<T>, bool>, int> = 0>
    JsonValue(T i) : type_(Type::Int), int_(static_cast<int64_t>(i)) {}
    JsonValue(double d) : type_(Type::Double), double_(d) {}
    JsonValue(const char* s) : type_(Type::String), str_(s ? s : "") {}
    JsonValue(std::string s) : type_(Type::String), str_(std::move(s)) {}
    JsonValue(Array a) : type_(Type::Array), arr_(std::move(a)) {}
    JsonValue(Object o) : type_(Type::Object), obj_(std::move(o)) {}

    static JsonValue object() { return JsonValue(Object{}); }
    static JsonValue array() { return JsonValue(Array{}); }

    Type type() const noexcept { return type_; }
    bool is_null() const noexcept { return type_ == Type::Null; }
    bool is_bool() const noexcept { return type_ == Type::Bool; }
    bool is_int() const noexcept { return type_ == Type::Int; }
    bool is_double() const noexcept { return type_ == Type::Double; }
    bool is_number() const noexcept { return type_ == Type::Int || type_ == Type::Double; }
    bool is_string() const noexcept { return type_ == Type::String; }
    bool is_array() const noexcept { return type_ == Type::Array; }
    bool is_object() const noexcept { return type_ == Type::Object; }

    bool as_bool(bool def = false) const { return type_ == Type::Bool ? bool_ : def; }
    int64_t as_int(int64_t def = 0) const {
        if (type_ == Type::Int) return int_;
        if (type_ == Type::Double) return static_cast<int64_t>(double_);
        return def;
    }
    double as_double(double def = 0.0) const {
        if (type_ == Type::Double) return double_;
        if (type_ == Type::Int) return static_cast<double>(int_);
        return def;
    }
    const std::string& as_string() const {
        if (type_ != Type::String) throw std::runtime_error("JSON value is not a string");
        return str_;
    }
    std::string as_string_or(const std::string& def) const {
        return type_ == Type::String ? str_ : def;
    }
    const Array& as_array() const {
        if (type_ != Type::Array) throw std::runtime_error("JSON value is not an array");
        return arr_;
    }
    Array& as_array() {
        if (type_ != Type::Array) throw std::runtime_error("JSON value is not an array");
        return arr_;
    }
    const Object& as_object() const {
        if (type_ != Type::Object) throw std::runtime_error("JSON value is not an object");
        return obj_;
    }
    Object& as_object() {
        if (type_ != Type::Object) throw std::runtime_error("JSON value is not an object");
        return obj_;
    }

    bool contains(const std::string& key) const {
        if (type_ != Type::Object) return false;
        for (const auto& kv : obj_) {
            if (kv.first == key) return true;
        }
        return false;
    }

    const JsonValue& at(const std::string& key) const {
        if (type_ != Type::Object) throw std::runtime_error("JSON value is not an object");
        for (const auto& kv : obj_) {
            if (kv.first == key) return kv.second;
        }
        throw std::runtime_error("JSON missing key: " + key);
    }

    JsonValue& operator[](const std::string& key) {
        if (type_ != Type::Object) {
            type_ = Type::Object;
            obj_.clear();
        }
        for (auto& kv : obj_) {
            if (kv.first == key) return kv.second;
        }
        obj_.emplace_back(key, JsonValue{});
        return obj_.back().second;
    }

    void push_back(JsonValue v) {
        if (type_ != Type::Array) {
            type_ = Type::Array;
            arr_.clear();
        }
        arr_.push_back(std::move(v));
    }

    void set(const std::string& key, JsonValue v) {
        (*this)[key] = std::move(v);
    }

    std::string dump(int indent = -1) const {
        std::ostringstream oss;
        dump_to(oss, indent, 0);
        return oss.str();
    }

    static JsonValue parse(const std::string& text);

private:
    Type type_ = Type::Null;
    bool bool_ = false;
    int64_t int_ = 0;
    double double_ = 0.0;
    std::string str_;
    Array arr_;
    Object obj_;

    static void write_escaped(std::ostream& os, const std::string& s) {
        os << '"';
        for (unsigned char c : s) {
            switch (c) {
                case '"': os << "\\\""; break;
                case '\\': os << "\\\\"; break;
                case '\b': os << "\\b"; break;
                case '\f': os << "\\f"; break;
                case '\n': os << "\\n"; break;
                case '\r': os << "\\r"; break;
                case '\t': os << "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        os << buf;
                    } else {
                        os << static_cast<char>(c);
                    }
            }
        }
        os << '"';
    }

    static std::string format_double_python(double d) {
        if (!std::isfinite(d)) return "null";
        if (d == 0.0) return std::signbit(d) ? "-0.0" : "0.0";
        double ad = std::fabs(d);
        if (ad >= 1e-4 && ad < 1e9 && std::floor(d) == d) {
            char ibuf[64];
            std::snprintf(ibuf, sizeof(ibuf), "%.1f", d);
            return std::string(ibuf);
        }
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.15g", d);
        std::string s(buf);
        if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
            s += ".0";
        }
        return s;
    }

    void dump_to(std::ostream& os, int indent, int depth) const {
        auto nl = [&](int d) {
            if (indent >= 0) {
                os << '\n';
                for (int i = 0; i < d * indent; ++i) os << ' ';
            }
        };
        switch (type_) {
            case Type::Null: os << "null"; break;
            case Type::Bool: os << (bool_ ? "true" : "false"); break;
            case Type::Int: os << int_; break;
            case Type::Double: os << format_double_python(double_); break;
            case Type::String: write_escaped(os, str_); break;
            case Type::Array: {
                if (arr_.empty()) { os << "[]"; break; }
                os << '[';
                for (size_t i = 0; i < arr_.size(); ++i) {
                    if (i) os << ',';
                    nl(depth + 1);
                    arr_[i].dump_to(os, indent, depth + 1);
                }
                nl(depth);
                os << ']';
                break;
            }
            case Type::Object: {
                if (obj_.empty()) { os << "{}"; break; }
                os << '{';
                for (size_t i = 0; i < obj_.size(); ++i) {
                    if (i) os << ',';
                    nl(depth + 1);
                    write_escaped(os, obj_[i].first);
                    os << (indent >= 0 ? ": " : ":");
                    obj_[i].second.dump_to(os, indent, depth + 1);
                }
                nl(depth);
                os << '}';
                break;
            }
        }
    }
};

namespace detail {
class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s) {}

    JsonValue parse() {
        skip_ws();
        JsonValue v = parse_value();
        skip_ws();
        if (pos_ != s_.size()) throw std::runtime_error("Trailing data in JSON");
        return v;
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    char peek() const {
        if (pos_ >= s_.size()) throw std::runtime_error("Unexpected end of JSON");
        return s_[pos_];
    }

    JsonValue parse_value() {
        skip_ws();
        char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return JsonValue(parse_string());
        if (c == 't') return expect_lit("true", JsonValue(true));
        if (c == 'f') return expect_lit("false", JsonValue(false));
        if (c == 'n') return expect_lit("null", JsonValue(nullptr));
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw std::runtime_error(std::string("Unexpected JSON char: ") + c);
    }

    JsonValue expect_lit(const char* lit, JsonValue val) {
        size_t len = std::char_traits<char>::length(lit);
        if (s_.compare(pos_, len, lit) != 0) throw std::runtime_error(std::string("Expected ") + lit);
        pos_ += len;
        return val;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    uint32_t parse_hex4() {
        if (pos_ + 4 > s_.size()) throw std::runtime_error("Truncated unicode escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else throw std::runtime_error("Invalid unicode escape");
        }
        return v;
    }

    std::string parse_string() {
        if (peek() != '"') throw std::runtime_error("Expected '\"'");
        ++pos_;
        std::string out;
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= s_.size()) throw std::runtime_error("Unterminated escape");
                char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 2 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint32_t lo = parse_hex4();
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: throw std::runtime_error("Invalid escape sequence");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated string");
    }

    JsonValue parse_number() {
        size_t start = pos_;
        bool is_float = false;
        if (s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        std::string tok = s_.substr(start, pos_ - start);
        if (is_float) return JsonValue(std::strtod(tok.c_str(), nullptr));
        return JsonValue(static_cast<int64_t>(std::strtoll(tok.c_str(), nullptr, 10)));
    }

    JsonValue parse_array() {
        ++pos_;
        JsonValue arr = JsonValue::array();
        skip_ws();
        if (peek() == ']') { ++pos_; return arr; }
        while (true) {
            arr.push_back(parse_value());
            skip_ws();
            char c = peek();
            if (c == ']') { ++pos_; break; }
            if (c != ',') throw std::runtime_error("Expected ',' or ']'");
            ++pos_;
        }
        return arr;
    }

    JsonValue parse_object() {
        ++pos_;
        JsonValue obj = JsonValue::object();
        skip_ws();
        if (peek() == '}') { ++pos_; return obj; }
        while (true) {
            skip_ws();
            std::string k = parse_string();
            skip_ws();
            if (peek() != ':') throw std::runtime_error("Expected ':'");
            ++pos_;
            obj.set(k, parse_value());
            skip_ws();
            char c = peek();
            if (c == '}') { ++pos_; break; }
            if (c != ',') throw std::runtime_error("Expected ',' or '}'");
            ++pos_;
        }
        return obj;
    }
};
}  // namespace detail

inline JsonValue JsonValue::parse(const std::string& text) {
    return detail::JsonParser(text).parse();
}

inline void emit_ndjson_event(const std::string& type, const JsonValue& payload,
                              std::ostream& os = std::cout) {
    JsonValue ev = JsonValue::object();
    ev.set("event", type);
    for (const auto& kv : payload.as_object()) {
        ev.set(kv.first, kv.second);
    }
    os << ev.dump(-1) << '\n';
    os.flush();
}

}  // namespace anf

#endif  // ANF_JSON_HPP
