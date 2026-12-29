// =============================================================================
// anf_version_pkg.sv - Hardware ABI Version, ISA Compatibility & Capability Bits
// Single source of truth mirror of repository root `compat.json`.
// Verified by `scripts/check_compat.py` and UVM `anf_smoke_test`.
// =============================================================================
`ifndef ANF_VERSION_PKG_SV
`define ANF_VERSION_PKG_SV

package anf_version_pkg;
    // Static magic signature ("ANF1")
    localparam logic [31:0] ANF_HW_SIGNATURE = 32'h414E_4631;

    // Hardware ABI SemVer packed as [31:16]=MAJOR, [15:8]=MINOR, [7:0]=PATCH
    localparam logic [15:0] ANF_HW_VER_MAJOR = 16'd1;
    localparam logic [7:0]  ANF_HW_VER_MINOR = 8'd1;
    localparam logic [7:0]  ANF_HW_VER_PATCH = 8'd0;
    localparam logic [31:0] ANF_HW_VERSION   = {ANF_HW_VER_MAJOR, ANF_HW_VER_MINOR, ANF_HW_VER_PATCH};

    // ISA Compatibility packed as [31:16]=ISA_MAJOR, [15:8]=ISA_MINOR, [7:0]=MIN_SW_MINOR
    localparam logic [15:0] ANF_ISA_VER_MAJOR    = 16'd1;
    localparam logic [7:0]  ANF_ISA_VER_MINOR    = 8'd0;
    localparam logic [7:0]  ANF_ISA_MIN_SW_MINOR = 8'd0;
    localparam logic [31:0] ANF_ISA_COMPAT       = {ANF_ISA_VER_MAJOR, ANF_ISA_VER_MINOR, ANF_ISA_MIN_SW_MINOR};

    // Hardware capability bit masks (CSR 0x28: REG_ABI_CAPS)
    // Legacy v1.0 bitstreams return 0x0000_0000 (CAPS_VALID == 0).
    localparam logic [31:0] ANF_CAP_VALID            = 32'h0000_0001;  // bit 0
    localparam logic [31:0] ANF_CAP_DUAL_ACT_BANK    = 32'h0000_0002;  // bit 1
    localparam logic [31:0] ANF_CAP_DYN_LUT_8PAGE    = 32'h0000_0004;  // bit 2
    localparam logic [31:0] ANF_CAP_DUAL_HP          = 32'h0000_0008;  // bit 3 (build-time)
    localparam logic [31:0] ANF_CAP_MMCM_CLK         = 32'h0000_0010;  // bit 4 (build-time)
    localparam logic [31:0] ANF_CAP_TIMING_300MHZ    = 32'h0000_0020;  // bit 5

    localparam logic [31:0] ANF_CAP_ST_COMPACT       = 32'h0000_0040;  // bit 6
    localparam logic [31:0] ANF_CAP_DUAL_CLK_2X      = 32'h0000_0080;  // bit 7 (build-time)

    // Intrinsic capabilities always present on this RTL baseline
    localparam logic [31:0] ANF_BASE_ABI_CAPS =
        ANF_CAP_VALID | ANF_CAP_DUAL_ACT_BANK | ANF_CAP_DYN_LUT_8PAGE | ANF_CAP_TIMING_300MHZ | ANF_CAP_ST_COMPACT;

    // Board identifier (CSR 0x34[15:8])
    localparam logic [7:0] ANF_BOARD_ID_KV260 = 8'd1;
endpackage

`endif
