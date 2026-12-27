#pragma once

#include "anf/anf_isa.hpp"
#include <algorithm>
#include <cstdint>

namespace anf::compact {

// Header: y[9:0], x[19:10], anchor[22:20], reserved[26:23], head[29:27], mode[31:30].
// Every record retains the original INT8 values. Padded lanes are never scores.
template<class Sink>
void pack(const isa::DecodedCmd& d, unsigned y, unsigned x, const int8_t* pixel, Sink emit) {
    const unsigned mode = (d.get("op_flags") >> 2) & 3;
    const int threshold = static_cast<int8_t>(d.get("ddr_stride"));
    const unsigned scores = d.get("cb_start"), payload = d.get("cb_end");
    const bool yolo = (d.get("op_flags") & isa::COMPACT_YOLO5) != 0;
    const unsigned anchors = yolo ? 3 : mode == isa::ANCHOR_3D_6A ? 6 : 1;
    for (unsigned a = 0; a < anchors; ++a) {
        const int8_t* cls = pixel + (yolo ? 6*a+4 : 3*a);
        const unsigned count = yolo ? 1 : anchors == 6 ? 3 : scores;
        if (*std::max_element(cls, cls+count) < threshold) continue;
        int8_t record[17*16] = {};
        const uint32_t header = y | x<<10 | a<<20 | uint32_t(d.get("lut_slot"))<<27 | mode<<30;
        for (unsigned i=0; i<4; ++i) record[i] = static_cast<int8_t>(header >> (8*i));
        unsigned bytes = 16;
        if (yolo) {
            std::copy_n(pixel+6*a, 6, record+4);
        } else if (mode == isa::ANCHOR_3D_6A) {
            std::copy_n(cls, 3, record+4);
            std::copy_n(pixel+80+2*a, 2, record+7);
            std::copy_n(pixel+32+7*a, 7, record+9);
        } else if (mode == isa::PIXEL_16B) {
            std::copy_n(pixel, scores, record+4);
            std::copy_n(pixel+16, payload, record+4+scores);
        } else {
            bytes = 16 * (1 + d.get("cb"));
            std::copy_n(pixel, scores, record+16);
            std::copy_n(pixel+16*d.get("cb0"), payload, record+16+16*d.get("cb0"));
        }
        emit(record, bytes);
    }
}

}  // namespace anf::compact
