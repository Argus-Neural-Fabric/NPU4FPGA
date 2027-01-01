#ifndef ANF_NPY_NPZ_HPP
#define ANF_NPY_NPZ_HPP

#include "anf/diagnostics.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace anf {

struct NpyArray {
    std::string descr;  // e.g. "<f4", "|i1", "|u1", "<i4", "<i8", "<f8"
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) {
            if (d < 0) {
                throw CompilerError("ANF_E_NPY_HEADER", "Negative dimension in .npy shape");
            }
            if (d == 0) {
                n = 0;
                continue;
            }
            if (n > std::numeric_limits<int64_t>::max() / d) {
                throw CompilerError("ANF_E_NPY_HEADER", "Shape element count overflow in .npy header");
            }
            n *= d;
        }
        return n;
    }
};

namespace detail {

inline uint32_t crc32_ieee(const uint8_t* buf, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= buf[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 1u) ? ((crc >> 1) ^ 0xEDB88320u) : (crc >> 1);
        }
    }
    return ~crc;
}

inline uint16_t read_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline void append_u16_le(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
}

inline void append_u32_le(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
}

inline std::vector<uint8_t> build_npy_bytes(const std::string& descr,
                                            const std::vector<int64_t>& shape,
                                            const uint8_t* raw, size_t raw_size) {
    std::ostringstream hdr;
    hdr << "{'descr': '" << descr << "', 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) hdr << ", ";
        hdr << shape[i];
    }
    if (shape.size() == 1) hdr << ",";
    hdr << "), }";
    std::string h = hdr.str();

    // v1.0 header total size must be multiple of 64 bytes (10 + h.size() + pad + 1)
    uint8_t major = 1;
    size_t prefix = 10;
    size_t rem = (prefix + h.size() + 1) % 64;
    size_t pad = rem == 0 ? 0 : (64 - rem);
    size_t hlen = h.size() + pad + 1;
    if (hlen > 65535) {
        major = 2;
        prefix = 12;
        rem = (prefix + h.size() + 1) % 64;
        pad = rem == 0 ? 0 : (64 - rem);
        hlen = h.size() + pad + 1;
    }

    std::vector<uint8_t> out;
    out.reserve(prefix + hlen + raw_size);
    const uint8_t magic[6] = {0x93, 'N', 'U', 'M', 'P', 'Y'};
    out.insert(out.end(), magic, magic + 6);
    out.push_back(major);
    out.push_back(0);
    if (major == 1) {
        append_u16_le(out, static_cast<uint16_t>(hlen));
    } else {
        append_u32_le(out, static_cast<uint32_t>(hlen));
    }
    out.insert(out.end(), h.begin(), h.end());
    out.insert(out.end(), pad, ' ');
    out.push_back('\n');
    out.insert(out.end(), raw, raw + raw_size);
    return out;
}

inline size_t dtype_itemsize(const std::string& descr) {
    if (descr == "|i1" || descr == "|u1" || descr == "<i1" || descr == "<u1" || descr == ">i1" || descr == ">u1" || descr == "|b1") return 1;
    if (descr == "<i2" || descr == "<u2" || descr == "<f2") return 2;
    if (descr == "<i4" || descr == "<u4" || descr == "<f4") return 4;
    if (descr == "<i8" || descr == "<u8" || descr == "<f8") return 8;
    throw CompilerError("ANF_E_NPY_DTYPE", "Unsupported NumPy dtype: " + descr);
}

}  // namespace detail

inline void write_npy(const std::string& path, const std::string& descr,
                      const std::vector<int64_t>& shape,
                      const void* data, size_t nbytes) {
    auto bytes = detail::build_npy_bytes(descr, shape, static_cast<const uint8_t*>(data), nbytes);
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw CompilerError("ANF_E_IO_WRITE", "Failed to open file for write: " + path);
    ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!ofs) throw CompilerError("ANF_E_IO_WRITE", "Failed to write file: " + path);
}

inline NpyArray read_npy_bytes(const uint8_t* buf, size_t len) {
    if (len < 10 || buf[0] != 0x93 || std::memcmp(buf + 1, "NUMPY", 5) != 0) {
        throw CompilerError("ANF_E_NPY_MAGIC", "Invalid .npy file magic header");
    }
    uint8_t major = buf[6];
    uint32_t hlen = 0;
    size_t hdr_off = 0;
    if (major == 1) {
        hlen = static_cast<uint32_t>(buf[8]) | (static_cast<uint32_t>(buf[9]) << 8);
        hdr_off = 10;
    } else if (major == 2) {
        if (len < 12) throw CompilerError("ANF_E_NPY_HEADER", "Truncated .npy v2 header");
        hlen = static_cast<uint32_t>(buf[8]) | (static_cast<uint32_t>(buf[9]) << 8) |
               (static_cast<uint32_t>(buf[10]) << 16) | (static_cast<uint32_t>(buf[11]) << 24);
        hdr_off = 12;
    } else {
        throw CompilerError("ANF_E_NPY_VERSION", "Unsupported .npy format version");
    }
    if (hdr_off + hlen > len) throw CompilerError("ANF_E_NPY_HEADER", "Truncated .npy header body");
    std::string header(reinterpret_cast<const char*>(buf + hdr_off), hlen);

    // Parse 'descr'
    auto dpos = header.find("'descr'");
    if (dpos == std::string::npos) throw CompilerError("ANF_E_NPY_HEADER", "Missing descr in .npy header");
    auto q1 = header.find('\'', dpos + 7);
    auto q2 = (q1 == std::string::npos) ? std::string::npos : header.find('\'', q1 + 1);
    if (q1 == std::string::npos || q2 == std::string::npos) {
        // Handle double quotes just in case
        q1 = header.find('"', dpos + 7);
        q2 = (q1 == std::string::npos) ? std::string::npos : header.find('"', q1 + 1);
    }
    if (q1 == std::string::npos || q2 == std::string::npos) throw CompilerError("ANF_E_NPY_HEADER", "Malformed descr");
    NpyArray out;
    out.descr = header.substr(q1 + 1, q2 - q1 - 1);

    // Reject Fortran order
    auto fpos = header.find("'fortran_order'");
    if (fpos != std::string::npos) {
        auto tpos = header.find("True", fpos);
        auto cpos = header.find(',', fpos);
        if (tpos != std::string::npos && (cpos == std::string::npos || tpos < cpos)) {
            throw CompilerError("ANF_E_NPY_FORTRAN", "Fortran-order .npy arrays are not supported");
        }
    }

    // Parse 'shape'
    auto spos = header.find("'shape'");
    if (spos == std::string::npos) throw CompilerError("ANF_E_NPY_HEADER", "Missing shape in .npy header");
    auto lp = header.find('(', spos);
    auto rp = header.find(')', lp);
    if (lp == std::string::npos || rp == std::string::npos) throw CompilerError("ANF_E_NPY_HEADER", "Malformed shape");
    std::string st = header.substr(lp + 1, rp - lp - 1);
    size_t i = 0;
    while (i < st.size()) {
        while (i < st.size() && (st[i] == ' ' || st[i] == ',' || st[i] == '\t')) ++i;
        if (i >= st.size()) break;
        size_t j = i;
        while (j < st.size() && st[j] >= '0' && st[j] <= '9') ++j;
        if (j == i) throw CompilerError("ANF_E_NPY_HEADER", "Invalid shape token in .npy header");
        int64_t dim = 0;
        try {
            dim = std::stoll(st.substr(i, j - i));
        } catch (const std::invalid_argument&) {
            throw CompilerError("ANF_E_NPY_HEADER", "Invalid shape integer in .npy header");
        } catch (const std::out_of_range&) {
            throw CompilerError("ANF_E_NPY_HEADER", "Shape integer out of range in .npy header");
        }
        if (dim < 0) throw CompilerError("ANF_E_NPY_HEADER", "Negative shape integer in .npy header");
        out.shape.push_back(dim);
        i = j;
    }

    size_t payload_off = hdr_off + hlen;
    if (payload_off > len) throw CompilerError("ANF_E_NPY_TRUNC", "Truncated .npy header");
    int64_t nel = out.numel();
    size_t isz = detail::dtype_itemsize(out.descr);
    if (static_cast<uint64_t>(nel) > std::numeric_limits<size_t>::max() / isz) {
        throw CompilerError("ANF_E_NPY_HEADER", "Payload byte size overflow in .npy header");
    }
    size_t expected = static_cast<size_t>(nel) * isz;
    if (expected > len - payload_off) throw CompilerError("ANF_E_NPY_TRUNC", "Truncated .npy payload data");
    out.data.assign(buf + payload_off, buf + payload_off + expected);
    return out;
}

inline NpyArray read_npy(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw CompilerError("ANF_E_IO_READ", "Failed to open .npy file: " + path);
    auto end_pos = ifs.tellg();
    if (end_pos < 0) throw CompilerError("ANF_E_IO_READ", "Failed to determine .npy file size: " + path);
    auto sz = static_cast<size_t>(end_pos);
    ifs.seekg(0);
    std::vector<uint8_t> buf(sz);
    if (sz > 0) {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
        if (!ifs || static_cast<size_t>(ifs.gcount()) != sz) {
            throw CompilerError("ANF_E_IO_READ", "Short read on .npy file: " + path);
        }
    }
    return read_npy_bytes(buf.data(), buf.size());
}

struct NpzEntry {
    std::string name;  // without .npy extension
    std::string descr;
    std::vector<int64_t> shape;
    std::vector<uint8_t> raw;
};

inline void write_npz_stored(const std::string& path, const std::vector<NpzEntry>& entries) {
    struct LocalRec {
        std::string fname;
        uint32_t crc;
        uint32_t size;
        uint32_t offset;
    };
    if (entries.size() > 65535u) {
        throw CompilerError("ANF_E_NPZ_FORMAT", "Too many entries for ZIP32 .npz archive (>65535)");
    }
    std::vector<uint8_t> zip;
    std::vector<LocalRec> recs;
    recs.reserve(entries.size());

    for (const auto& e : entries) {
        std::string fname = e.name + ".npy";
        if (fname.size() > 65535u) {
            throw CompilerError("ANF_E_NPZ_FORMAT", "Entry filename too long for ZIP32 .npz archive: " + e.name);
        }
        auto blob = detail::build_npy_bytes(e.descr, e.shape, e.raw.data(), e.raw.size());
        if (blob.size() > 0xFFFFFFFFULL || zip.size() > 0xFFFFFFFFULL ||
            blob.size() + 30u + fname.size() > 0xFFFFFFFFULL - zip.size()) {
            throw CompilerError("ANF_E_NPZ_FORMAT", "Archive exceeds 4 GiB ZIP32 limit");
        }
        uint32_t crc = detail::crc32_ieee(blob.data(), blob.size());
        uint32_t off = static_cast<uint32_t>(zip.size());

        // Local file header (ZIP_STORED, method=0)
        detail::append_u32_le(zip, 0x04034B50u);
        detail::append_u16_le(zip, 20);  // version needed
        detail::append_u16_le(zip, 0);   // flags
        detail::append_u16_le(zip, 0);   // method = STORED
        detail::append_u16_le(zip, 0);   // mod time
        detail::append_u16_le(zip, 0);   // mod date
        detail::append_u32_le(zip, crc);
        detail::append_u32_le(zip, static_cast<uint32_t>(blob.size()));
        detail::append_u32_le(zip, static_cast<uint32_t>(blob.size()));
        detail::append_u16_le(zip, static_cast<uint16_t>(fname.size()));
        detail::append_u16_le(zip, 0);   // extra len
        zip.insert(zip.end(), fname.begin(), fname.end());
        zip.insert(zip.end(), blob.begin(), blob.end());
        recs.push_back({fname, crc, static_cast<uint32_t>(blob.size()), off});
    }

    if (zip.size() > 0xFFFFFFFFULL) {
        throw CompilerError("ANF_E_NPZ_FORMAT", "Archive central directory offset exceeds 4 GiB ZIP32 limit");
    }
    uint32_t cd_off = static_cast<uint32_t>(zip.size());
    for (const auto& r : recs) {
        detail::append_u32_le(zip, 0x02014B50u);
        detail::append_u16_le(zip, 20);  // version made by
        detail::append_u16_le(zip, 20);  // version needed
        detail::append_u16_le(zip, 0);   // flags
        detail::append_u16_le(zip, 0);   // method = STORED
        detail::append_u16_le(zip, 0);
        detail::append_u16_le(zip, 0);
        detail::append_u32_le(zip, r.crc);
        detail::append_u32_le(zip, r.size);
        detail::append_u32_le(zip, r.size);
        detail::append_u16_le(zip, static_cast<uint16_t>(r.fname.size()));
        detail::append_u16_le(zip, 0);   // extra
        detail::append_u16_le(zip, 0);   // comment
        detail::append_u16_le(zip, 0);   // disk
        detail::append_u16_le(zip, 0);   // internal attr
        detail::append_u32_le(zip, 0);   // external attr
        detail::append_u32_le(zip, r.offset);
        zip.insert(zip.end(), r.fname.begin(), r.fname.end());
    }
    uint32_t cd_size = static_cast<uint32_t>(zip.size()) - cd_off;

    // End of central directory
    detail::append_u32_le(zip, 0x06054B50u);
    detail::append_u16_le(zip, 0);
    detail::append_u16_le(zip, 0);
    detail::append_u16_le(zip, static_cast<uint16_t>(recs.size()));
    detail::append_u16_le(zip, static_cast<uint16_t>(recs.size()));
    detail::append_u32_le(zip, cd_size);
    detail::append_u32_le(zip, cd_off);
    detail::append_u16_le(zip, 0);

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw CompilerError("ANF_E_IO_WRITE", "Failed to open .npz file: " + path);
    ofs.write(reinterpret_cast<const char*>(zip.data()), static_cast<std::streamsize>(zip.size()));
    if (!ofs) throw CompilerError("ANF_E_IO_WRITE", "Failed to write .npz file: " + path);
}

struct NpzReadEntry {
    std::string name;  // entry name with trailing .npy stripped
    NpyArray array;
};

inline std::vector<NpzReadEntry> read_npz_bytes(const uint8_t* buf, size_t len) {
    if (len < 22) {
        throw CompilerError("ANF_E_NPZ_FORMAT", "Invalid or truncated .npz archive");
    }
    // Locate End of Central Directory record (0x06054B50) scanning backward up to 65557 bytes
    size_t min_pos = (len > 65557) ? (len - 65557) : 0;
    size_t eocd = std::string::npos;
    for (size_t pos = len - 22;; --pos) {
        if (detail::read_u32_le(buf + pos) == 0x06054B50u) {
            uint16_t comment_len = detail::read_u16_le(buf + pos + 20);
            if (pos + 22 + comment_len == len) {
                eocd = pos;
                break;
            }
        }
        if (pos == min_pos) break;
    }
    if (eocd == std::string::npos) {
        throw CompilerError("ANF_E_NPZ_FORMAT", "Could not locate ZIP central directory in .npz archive");
    }

    uint16_t total_entries = detail::read_u16_le(buf + eocd + 10);
    uint32_t cd_size = detail::read_u32_le(buf + eocd + 12);
    uint32_t cd_off = detail::read_u32_le(buf + eocd + 16);
    if (static_cast<size_t>(cd_off) + static_cast<size_t>(cd_size) > len) {
        throw CompilerError("ANF_E_NPZ_FORMAT", "Truncated ZIP central directory in .npz archive");
    }

    std::vector<NpzReadEntry> entries;
    entries.reserve(total_entries);
    size_t cur = cd_off;
    for (uint16_t idx = 0; idx < total_entries; ++idx) {
        if (cur + 46 > len || detail::read_u32_le(buf + cur) != 0x02014B50u) {
            throw CompilerError("ANF_E_NPZ_FORMAT", "Corrupt central directory entry in .npz archive");
        }
        uint16_t method = detail::read_u16_le(buf + cur + 10);
        uint32_t cd_crc = detail::read_u32_le(buf + cur + 16);
        uint32_t comp_sz = detail::read_u32_le(buf + cur + 20);
        uint32_t uncomp_sz = detail::read_u32_le(buf + cur + 24);
        uint16_t name_len = detail::read_u16_le(buf + cur + 28);
        uint16_t extra_len = detail::read_u16_le(buf + cur + 30);
        uint16_t comment_len = detail::read_u16_le(buf + cur + 32);
        uint32_t local_off = detail::read_u32_le(buf + cur + 42);
        if (cur + 46 + name_len + extra_len + comment_len > len) {
            throw CompilerError("ANF_E_NPZ_FORMAT", "Truncated central directory metadata in .npz archive");
        }
        std::string fname(reinterpret_cast<const char*>(buf + cur + 46), name_len);
        cur += 46 + name_len + extra_len + comment_len;

        if (fname.size() < 4 || fname.substr(fname.size() - 4) != ".npy") {
            continue;
        }
        if (method != 0) {
            throw CompilerError(
                "ANF_E_NPZ_COMPRESSED",
                "Compressed .npz entry '" + fname + "' (ZIP method=" + std::to_string(method) +
                    ") is not supported by zero-dependency anf-cc; save with np.savez (uncompressed) or pass through `anf quantize`");
        }
        if (comp_sz != uncomp_sz) {
            throw CompilerError("ANF_E_NPZ_FORMAT", "Mismatched ZIP stored sizes in .npz archive: " + fname);
        }
        if (static_cast<size_t>(local_off) > len || 30u > len - static_cast<size_t>(local_off) ||
            detail::read_u32_le(buf + local_off) != 0x04034B50u) {
            throw CompilerError("ANF_E_NPZ_FORMAT", "Invalid local file header in .npz archive");
        }
        uint16_t l_name = detail::read_u16_le(buf + local_off + 26);
        uint16_t l_extra = detail::read_u16_le(buf + local_off + 28);
        size_t hdr_span = 30u + static_cast<size_t>(l_name) + static_cast<size_t>(l_extra);
        if (hdr_span > len - static_cast<size_t>(local_off)) {
            throw CompilerError("ANF_E_NPZ_FORMAT", "Truncated local file header in .npz archive: " + fname);
        }
        size_t data_off = static_cast<size_t>(local_off) + hdr_span;
        size_t data_sz = comp_sz;
        if (data_sz > len - data_off) {
            throw CompilerError("ANF_E_NPZ_FORMAT", "Truncated .npy payload in .npz archive: " + fname);
        }
        if (cd_crc != 0 && detail::crc32_ieee(buf + data_off, data_sz) != cd_crc) {
            throw CompilerError("ANF_E_NPZ_FORMAT", "CRC-32 mismatch in .npz entry: " + fname);
        }
        std::string stem = fname.substr(0, fname.size() - 4);
        entries.push_back({std::move(stem), read_npy_bytes(buf + data_off, data_sz)});
    }

    std::sort(entries.begin(), entries.end(),
              [](const NpzReadEntry& a, const NpzReadEntry& b) { return a.name < b.name; });
    return entries;
}

inline std::vector<NpzReadEntry> read_npz(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw CompilerError("ANF_E_IO_READ", "Failed to open .npz file: " + path);
    auto end_pos = ifs.tellg();
    if (end_pos < 0) throw CompilerError("ANF_E_IO_READ", "Failed to determine .npz file size: " + path);
    auto sz = static_cast<size_t>(end_pos);
    ifs.seekg(0);
    std::vector<uint8_t> buf(sz);
    if (sz > 0) {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
        if (!ifs || static_cast<size_t>(ifs.gcount()) != sz) {
            throw CompilerError("ANF_E_IO_READ", "Short read on .npz file: " + path);
        }
    }
    return read_npz_bytes(buf.data(), buf.size());
}

}  // namespace anf

#endif  // ANF_NPY_NPZ_HPP
