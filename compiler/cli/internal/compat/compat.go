package compat

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/coreclient"
)

// Build-time injectable identity variables (populated by build.ps1 / build.sh via -ldflags).
var (
	FrontendVersion = "1.1.0"
	GitCommit       = "dev"
	BuildDate       = "unknown"
)

// Compatibility contract constants mirroring repository root `compat.json`.
// Verified by `scripts/check_compat.py`.
const (
	CoreSchemaMin         = 1
	CoreSchemaMax         = 1
	CoreVerMin            = "1.0.0"
	CoreVerMax            = "1.1.999"
	BundleSchemaMin       = 1
	BundleSchemaMax       = 1
	QuantProfileSchemaMin = 1
	QuantProfileSchemaMax = 1
	QuantReportSchemaMin  = 1
	QuantReportSchemaMax  = 1
	HWAbiMin              = "1.0.0"
	HWAbiMax              = "1.1.999"
	ISAMajor              = 1
	ISAMinorMin           = 0
	ISAMinorMax           = 0
)

// Status represents a single compatibility check outcome.
type Status string

const (
	StatusPending Status = "PENDING"
	StatusPass    Status = "PASS"
	StatusWarn    Status = "WARN"
	StatusFail    Status = "FAIL"
)

// SemVer holds parsed major.minor.patch integers.
type SemVer struct {
	Major int
	Minor int
	Patch int
}

func (v SemVer) String() string {
	return fmt.Sprintf("%d.%d.%d", v.Major, v.Minor, v.Patch)
}

var semverRe = regexp.MustCompile(`^[vV]?(\d+)\.(\d+)(?:\.(\d+))?`)
var isaRe = regexp.MustCompile(`^ANF-ISA-v(\d+)(?:\.(\d+))?$`)

// ParseSemVer parses "1.0", "v1.1.0", etc. into SemVer.
func ParseSemVer(s string) (SemVer, error) {
	m := semverRe.FindStringSubmatch(strings.TrimSpace(s))
	if m == nil {
		return SemVer{}, fmt.Errorf("invalid SemVer %q", s)
	}
	maj, _ := strconv.Atoi(m[1])
	min, _ := strconv.Atoi(m[2])
	pat := 0
	if m[3] != "" {
		pat, _ = strconv.Atoi(m[3])
	}
	return SemVer{Major: maj, Minor: min, Patch: pat}, nil
}

// ParseISA parses "ANF-ISA-v1" -> (1, 0) or "ANF-ISA-v1.2" -> (1, 2).
func ParseISA(s string) (int, int, error) {
	m := isaRe.FindStringSubmatch(strings.TrimSpace(s))
	if m == nil {
		return 0, 0, fmt.Errorf("invalid ISA identifier %q", s)
	}
	maj, _ := strconv.Atoi(m[1])
	min := 0
	if m[2] != "" {
		min, _ = strconv.Atoi(m[2])
	}
	return maj, min, nil
}

// CheckVersionRange enforces cross-major and minor-out-of-range failures.
// Patch differences within the same (major, minor) are allowed.
func CheckVersionRange(actual, minV, maxV SemVer) (Status, string) {
	if actual.Major != minV.Major || actual.Major != maxV.Major {
		return StatusFail, "major_mismatch"
	}
	if actual.Minor < minV.Minor || actual.Minor > maxV.Minor {
		return StatusFail, "minor_out_of_range"
	}
	return StatusPass, ""
}

// CheckItem records one compatibility diagnostic row with i18n keys and fix suggestions.
type CheckItem struct {
	ID            string `json:"id"`
	Status        Status `json:"status"`
	Overridden    bool   `json:"overridden,omitempty"`
	TitleKey      string `json:"title_key"`
	Actual        string `json:"actual"`
	Expected      string `json:"expected"`
	Detail        string `json:"detail,omitempty"`
	SuggestionKey string `json:"suggestion_key,omitempty"`
}

// Report aggregates all compatibility checks and overall pass/fail state.
type Report struct {
	FrontendVersion string      `json:"frontend_version"`
	GitCommit       string      `json:"git_commit"`
	BuildDate       string      `json:"build_date"`
	Platform        string      `json:"platform"`
	GoVersion       string      `json:"go_version"`
	CoreBin         string      `json:"core_bin,omitempty"`
	CoreVersion     string      `json:"core_version,omitempty"`
	CoreSchema      int         `json:"core_schema,omitempty"`
	BundleSchema    int         `json:"bundle_schema,omitempty"`
	HWAbiRange      string      `json:"hw_abi_range"`
	IgnoreCompat    bool        `json:"ignore_compat"`
	Overall         Status      `json:"overall"`
	HasFailure      bool        `json:"has_failure"`
	Items           []CheckItem `json:"items"`
}

// AnalyzeInput specifies optional paths to analyze alongside the core handshake.
type AnalyzeInput struct {
	CoreBin            string
	Schema             *coreclient.SchemaDocument
	BundleDir          string
	AllowPendingBundle bool // TUI may point to a future output directory.
	HWManifestPath     string
	IgnoreCompat       bool
}

type bundleManifest struct {
	Layout               string   `json:"layout"`
	ISA                  string   `json:"isa"`
	ISAMajor             *int     `json:"isa_major"`
	ISAMinor             *int     `json:"isa_minor"`
	BundleSchema         *int     `json:"bundle_schema"`
	CompilerVersion      string   `json:"compiler_version"`
	MinHWVersion         string   `json:"min_hw_version"`
	MaxHWVersion         string   `json:"max_hw_version"`
	RequiredCapabilities []string `json:"required_capabilities"`
}

type hwManifest struct {
	ManifestSchema int      `json:"manifest_schema"`
	HWVersion      string   `json:"hw_version"`
	SignatureHex   string   `json:"signature_hex"`
	AbiCapsHex     string   `json:"abi_caps_hex"`
	Capabilities   []string `json:"capabilities"`
	ISA            string   `json:"isa"`
	ISAMajor       *int     `json:"isa_major"`
	ISAMinor       *int     `json:"isa_minor"`
	GitSHA         string   `json:"git_sha"`
	GitDirty       bool     `json:"git_dirty"`
	Board          string   `json:"board"`
	TargetFreqMHz  float64  `json:"target_freq_mhz"`
	VivadoVersion  string   `json:"vivado_version"`
}

func (r *Report) add(item CheckItem) {
	if item.Status == StatusFail && r.IgnoreCompat {
		item.Status = StatusWarn
		item.Overridden = true
	}
	if item.Status == StatusFail {
		r.HasFailure = true
		r.Overall = StatusFail
	} else if item.Status == StatusWarn && r.Overall != StatusFail {
		r.Overall = StatusWarn
	} else if item.Status == StatusPending && r.Overall == StatusPass {
		r.Overall = StatusPending
	}
	r.Items = append(r.Items, item)
}

// Analyze performs full compatibility analysis across Frontend, Core, Bundle, and HW Manifest.
func Analyze(in AnalyzeInput) Report {
	rep := Report{
		FrontendVersion: FrontendVersion,
		GitCommit:       GitCommit,
		BuildDate:       BuildDate,
		Platform:        runtime.GOOS + "/" + runtime.GOARCH,
		GoVersion:       runtime.Version(),
		CoreBin:         in.CoreBin,
		HWAbiRange:      fmt.Sprintf("[%s, %s]", HWAbiMin, HWAbiMax),
		IgnoreCompat:    in.IgnoreCompat,
		Overall:         StatusPass,
		Items:           []CheckItem{},
	}

	// 1. Frontend <-> Core handshake
	if in.Schema == nil {
		rep.add(CheckItem{
			ID:            "core_handshake",
			Status:        StatusFail,
			TitleKey:      "compat.check.core_handshake",
			Actual:        "missing",
			Expected:      fmt.Sprintf("schema %d..%d, core %s..%s", CoreSchemaMin, CoreSchemaMax, CoreVerMin, CoreVerMax),
			Detail:        "core schema not loaded",
			SuggestionKey: "compat.suggest.core_missing",
		})
	} else {
		rep.CoreVersion = in.Schema.CoreVersion
		rep.CoreSchema = in.Schema.SchemaVersion
		rep.BundleSchema = in.Schema.BundleSchemaVersion

		if in.Schema.SchemaVersion < CoreSchemaMin || in.Schema.SchemaVersion > CoreSchemaMax {
			rep.add(CheckItem{
				ID:            "core_schema",
				Status:        StatusFail,
				TitleKey:      "compat.check.core_schema",
				Actual:        fmt.Sprintf("v%d", in.Schema.SchemaVersion),
				Expected:      fmt.Sprintf("v%d..v%d", CoreSchemaMin, CoreSchemaMax),
				Detail:        "core protocol schema_version outside frontend range",
				SuggestionKey: "compat.suggest.align_core_cli",
			})
		} else {
			rep.add(CheckItem{
				ID:       "core_schema",
				Status:   StatusPass,
				TitleKey: "compat.check.core_schema",
				Actual:   fmt.Sprintf("v%d", in.Schema.SchemaVersion),
				Expected: fmt.Sprintf("v%d..v%d", CoreSchemaMin, CoreSchemaMax),
			})
		}

		cv, err := ParseSemVer(in.Schema.CoreVersion)
		minCV, _ := ParseSemVer(CoreVerMin)
		maxCV, _ := ParseSemVer(CoreVerMax)
		if err != nil {
			rep.add(CheckItem{
				ID:            "core_version",
				Status:        StatusFail,
				TitleKey:      "compat.check.core_version",
				Actual:        in.Schema.CoreVersion,
				Expected:      fmt.Sprintf("%s..%s", CoreVerMin, CoreVerMax),
				Detail:        err.Error(),
				SuggestionKey: "compat.suggest.align_core_cli",
			})
		} else {
			st, reason := CheckVersionRange(cv, minCV, maxCV)
			sug := ""
			if st != StatusPass {
				sug = "compat.suggest.align_core_cli"
			}
			rep.add(CheckItem{
				ID:            "core_version",
				Status:        st,
				TitleKey:      "compat.check.core_version",
				Actual:        "v" + cv.String(),
				Expected:      fmt.Sprintf("v%s..v%s", CoreVerMin, CoreVerMax),
				Detail:        reason,
				SuggestionKey: sug,
			})
		}

		// Quantization profile & report schema handshake (catches pre-quant legacy v1.1.0 anf-cc).
		checkQuantSchema := func(id, titleKey string, got, lo, hi int) {
			if got < lo || got > hi {
				rep.add(CheckItem{
					ID:            id,
					Status:        StatusFail,
					TitleKey:      titleKey,
					Actual:        fmt.Sprintf("v%d", got),
					Expected:      fmt.Sprintf("v%d..v%d", lo, hi),
					Detail:        "core quantization schema version missing or outside frontend range",
					SuggestionKey: "compat.suggest.align_core_cli",
				})
			} else {
				rep.add(CheckItem{
					ID:       id,
					Status:   StatusPass,
					TitleKey: titleKey,
					Actual:   fmt.Sprintf("v%d", got),
					Expected: fmt.Sprintf("v%d..v%d", lo, hi),
				})
			}
		}
		checkQuantSchema("quant_profile_schema", "compat.check.quant_profile_schema",
			in.Schema.QuantProfileSchemaVersion, QuantProfileSchemaMin, QuantProfileSchemaMax)
		checkQuantSchema("quant_report_schema", "compat.check.quant_report_schema",
			in.Schema.QuantReportSchemaVersion, QuantReportSchemaMin, QuantReportSchemaMax)
	}

	// 2. Optional bundle manifest analysis
	var bm *bundleManifest
	bundleDir := coreclient.SanitizeInputPath(in.BundleDir)
	if in.AllowPendingBundle && bundleDir == "" {
		rep.add(CheckItem{ID: "bundle_read", Status: StatusPending, TitleKey: "compat.bundle_pending"})
	} else if bundleDir != "" {
		raw, err := os.ReadFile(filepath.Join(bundleDir, "manifest.json"))
		if in.AllowPendingBundle && os.IsNotExist(err) {
			rep.add(CheckItem{ID: "bundle_read", Status: StatusPending, TitleKey: "compat.bundle_pending"})
		} else if err != nil {
			rep.add(CheckItem{
				ID:            "bundle_read",
				Status:        StatusFail,
				TitleKey:      "compat.check.bundle_read",
				Actual:        "unreadable",
				Expected:      "valid manifest.json",
				Detail:        err.Error(),
				SuggestionKey: "compat.suggest.check_bundle_path",
			})
		} else {
			var parsed bundleManifest
			if jerr := json.Unmarshal(raw, &parsed); jerr != nil {
				rep.add(CheckItem{
					ID:            "bundle_read",
					Status:        StatusFail,
					TitleKey:      "compat.check.bundle_read",
					Actual:        "invalid JSON",
					Expected:      "valid manifest.json",
					Detail:        jerr.Error(),
					SuggestionKey: "compat.suggest.recompile_bundle",
				})
			} else {
				bm = &parsed
				// Layout check
				if bm.Layout != "nhwc16" {
					rep.add(CheckItem{
						ID:            "bundle_layout",
						Status:        StatusFail,
						TitleKey:      "compat.check.bundle_layout",
						Actual:        bm.Layout,
						Expected:      "nhwc16",
						SuggestionKey: "compat.suggest.recompile_bundle",
					})
				} else {
					rep.add(CheckItem{
						ID:       "bundle_layout",
						Status:   StatusPass,
						TitleKey: "compat.check.bundle_layout",
						Actual:   bm.Layout,
						Expected: "nhwc16",
					})
				}
				// Bundle schema check (legacy bundles omit bundle_schema -> assumed v1)
				bs := 1
				if bm.BundleSchema != nil {
					bs = *bm.BundleSchema
				}
				if bs < BundleSchemaMin || bs > BundleSchemaMax {
					rep.add(CheckItem{
						ID:            "bundle_schema",
						Status:        StatusFail,
						TitleKey:      "compat.check.bundle_schema",
						Actual:        fmt.Sprintf("v%d", bs),
						Expected:      fmt.Sprintf("v%d..v%d", BundleSchemaMin, BundleSchemaMax),
						SuggestionKey: "compat.suggest.recompile_bundle",
					})
				} else {
					rep.add(CheckItem{
						ID:       "bundle_schema",
						Status:   StatusPass,
						TitleKey: "compat.check.bundle_schema",
						Actual:   fmt.Sprintf("v%d", bs),
						Expected: fmt.Sprintf("v%d..v%d", BundleSchemaMin, BundleSchemaMax),
					})
				}
				// ISA check
				bMaj, bMin, isaErr := ParseISA(bm.ISA)
				if isaErr != nil {
					rep.add(CheckItem{
						ID:            "bundle_isa",
						Status:        StatusFail,
						TitleKey:      "compat.check.bundle_isa",
						Actual:        bm.ISA,
						Expected:      fmt.Sprintf("ANF-ISA-v%d.%d..%d", ISAMajor, ISAMinorMin, ISAMinorMax),
						Detail:        isaErr.Error(),
						SuggestionKey: "compat.suggest.upgrade_hw_or_recompile",
					})
				} else if bMaj != ISAMajor || bMin < ISAMinorMin || bMin > ISAMinorMax {
					rep.add(CheckItem{
						ID:            "bundle_isa",
						Status:        StatusFail,
						TitleKey:      "compat.check.bundle_isa",
						Actual:        fmt.Sprintf("v%d.%d", bMaj, bMin),
						Expected:      fmt.Sprintf("v%d.%d..%d", ISAMajor, ISAMinorMin, ISAMinorMax),
						SuggestionKey: "compat.suggest.upgrade_hw_or_recompile",
					})
				} else {
					rep.add(CheckItem{
						ID:       "bundle_isa",
						Status:   StatusPass,
						TitleKey: "compat.check.bundle_isa",
						Actual:   fmt.Sprintf("v%d.%d", bMaj, bMin),
						Expected: fmt.Sprintf("v%d.%d..%d", ISAMajor, ISAMinorMin, ISAMinorMax),
					})
				}
				// Bundle min_hw_version vs supported HW ABI range
				minHWStr := bm.MinHWVersion
				if minHWStr == "" {
					minHWStr = "1.0.0"
				}
				minHW, errMin := ParseSemVer(minHWStr)
				abiMin, _ := ParseSemVer(HWAbiMin)
				abiMax, _ := ParseSemVer(HWAbiMax)
				if errMin != nil {
					rep.add(CheckItem{
						ID:            "bundle_hw_range",
						Status:        StatusFail,
						TitleKey:      "compat.check.bundle_hw_range",
						Actual:        minHWStr,
						Expected:      fmt.Sprintf("v%s..v%s", HWAbiMin, HWAbiMax),
						Detail:        errMin.Error(),
						SuggestionKey: "compat.suggest.recompile_bundle",
					})
				} else {
					st, reason := CheckVersionRange(minHW, abiMin, abiMax)
					sug := ""
					if st != StatusPass {
						sug = "compat.suggest.upgrade_hw_or_recompile"
					}
					rep.add(CheckItem{
						ID:            "bundle_hw_range",
						Status:        st,
						TitleKey:      "compat.check.bundle_hw_range",
						Actual:        "min v" + minHW.String(),
						Expected:      fmt.Sprintf("v%s..v%s", HWAbiMin, HWAbiMax),
						Detail:        reason,
						SuggestionKey: sug,
					})
				}
			}
		}
	}

	// 3. Optional hardware manifest analysis
	if strings.TrimSpace(in.HWManifestPath) != "" {
		hp := coreclient.SanitizeInputPath(in.HWManifestPath)
		raw, err := os.ReadFile(hp)
		if err != nil {
			rep.add(CheckItem{
				ID:            "hw_manifest_read",
				Status:        StatusFail,
				TitleKey:      "compat.check.hw_read",
				Actual:        "unreadable",
				Expected:      "valid .hw_manifest.json",
				Detail:        err.Error(),
				SuggestionKey: "compat.suggest.check_hw_manifest",
			})
		} else {
			var hm hwManifest
			if jerr := json.Unmarshal(raw, &hm); jerr != nil {
				rep.add(CheckItem{
					ID:            "hw_manifest_read",
					Status:        StatusFail,
					TitleKey:      "compat.check.hw_read",
					Actual:        "invalid JSON",
					Expected:      "valid .hw_manifest.json",
					Detail:        jerr.Error(),
					SuggestionKey: "compat.suggest.rebuild_bitstream",
				})
			} else {
				hwV, errHW := ParseSemVer(hm.HWVersion)
				abiMin, _ := ParseSemVer(HWAbiMin)
				abiMax, _ := ParseSemVer(HWAbiMax)
				if errHW != nil {
					rep.add(CheckItem{
						ID:            "hw_version",
						Status:        StatusFail,
						TitleKey:      "compat.check.hw_version",
						Actual:        hm.HWVersion,
						Expected:      fmt.Sprintf("v%s..v%s", HWAbiMin, HWAbiMax),
						Detail:        errHW.Error(),
						SuggestionKey: "compat.suggest.rebuild_bitstream",
					})
				} else {
					st, reason := CheckVersionRange(hwV, abiMin, abiMax)
					sug := ""
					if st != StatusPass {
						sug = "compat.suggest.upgrade_toolchain"
					}
					rep.add(CheckItem{
						ID:            "hw_version",
						Status:        st,
						TitleKey:      "compat.check.hw_version",
						Actual:        fmt.Sprintf("v%s (git=%s)", hwV.String(), hm.GitSHA),
						Expected:      fmt.Sprintf("v%s..v%s", HWAbiMin, HWAbiMax),
						Detail:        reason,
						SuggestionKey: sug,
					})

					// Cross-check Bundle <-> HW Manifest when both are present
					if bm != nil {
						bMinHW, _ := ParseSemVer(firstNonEmpty(bm.MinHWVersion, "1.0.0"))
						bMaxHW, _ := ParseSemVer(firstNonEmpty(bm.MaxHWVersion, HWAbiMax))
						bst, breason := CheckVersionRange(hwV, bMinHW, bMaxHW)
						bsug := ""
						if bst != StatusPass {
							bsug = "compat.suggest.upgrade_hw_or_recompile"
						}
						rep.add(CheckItem{
							ID:            "bundle_vs_hw",
							Status:        bst,
							TitleKey:      "compat.check.bundle_vs_hw",
							Actual:        "HW v" + hwV.String(),
							Expected:      fmt.Sprintf("v%s..v%s", bMinHW.String(), bMaxHW.String()),
							Detail:        breason,
							SuggestionKey: bsug,
						})

						if len(bm.RequiredCapabilities) > 0 {
							capSet := make(map[string]bool, len(hm.Capabilities))
							for _, c := range hm.Capabilities {
								capSet[c] = true
							}
							var missing []string
							for _, req := range bm.RequiredCapabilities {
								if !capSet[req] {
									missing = append(missing, req)
								}
							}
							if len(missing) > 0 {
								rep.add(CheckItem{
									ID:            "hw_capabilities",
									Status:        StatusFail,
									TitleKey:      "compat.check.hw_caps",
									Actual:        "missing " + strings.Join(missing, ","),
									Expected:      strings.Join(bm.RequiredCapabilities, ","),
									SuggestionKey: "compat.suggest.rebuild_bitstream",
								})
							} else {
								rep.add(CheckItem{
									ID:       "hw_capabilities",
									Status:   StatusPass,
									TitleKey: "compat.check.hw_caps",
									Actual:   strings.Join(bm.RequiredCapabilities, ","),
									Expected: strings.Join(bm.RequiredCapabilities, ","),
								})
							}
						}
					}
				}

				if hm.GitDirty {
					rep.add(CheckItem{
						ID:            "hw_git_dirty",
						Status:        StatusWarn,
						TitleKey:      "compat.check.hw_dirty",
						Actual:        "dirty=true",
						Expected:      "dirty=false",
						SuggestionKey: "compat.suggest.rebuild_clean",
					})
				}
			}
		}
	}

	return rep
}

func firstNonEmpty(a, b string) string {
	if strings.TrimSpace(a) != "" {
		return a
	}
	return b
}
