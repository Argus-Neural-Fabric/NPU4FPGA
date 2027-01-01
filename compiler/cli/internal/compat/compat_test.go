package compat

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/coreclient"
)

func validSchema() *coreclient.SchemaDocument {
	return &coreclient.SchemaDocument{
		SchemaVersion:             1,
		BundleSchemaVersion:       1,
		QuantProfileSchemaVersion: 1,
		QuantReportSchemaVersion:  1,
		CoreVersion:               "1.1.0",
		MinHWABI:                  "1.0.0",
		MaxHWABI:                  "1.1.999",
		ISAMajor:                  1,
		ISAMinor:                  0,
	}
}

func TestAnalyzeCoreHandshake(t *testing.T) {
	rep := Analyze(AnalyzeInput{CoreBin: "/bin/anf-cc", Schema: validSchema()})
	if rep.Overall != StatusPass || rep.HasFailure {
		t.Fatalf("expected PASS, got %+v", rep)
	}

	bad := validSchema()
	bad.SchemaVersion = 2
	bad.CoreVersion = "2.0.0"
	repBad := Analyze(AnalyzeInput{Schema: bad})
	if repBad.Overall != StatusFail || !repBad.HasFailure {
		t.Fatalf("expected FAIL for v2 core, got %+v", repBad)
	}

	repIgnored := Analyze(AnalyzeInput{Schema: bad, IgnoreCompat: true})
	if repIgnored.Overall != StatusWarn || repIgnored.HasFailure {
		t.Fatalf("expected WARN with IgnoreCompat=true, got %+v", repIgnored)
	}

	// Legacy v1.1.0 core without quant schema fields (0) MUST fail handshake
	legacy := validSchema()
	legacy.QuantProfileSchemaVersion = 0
	legacy.QuantReportSchemaVersion = 0
	repLegacy := Analyze(AnalyzeInput{Schema: legacy})
	if repLegacy.Overall != StatusFail || !repLegacy.HasFailure {
		t.Fatalf("expected FAIL for legacy core missing quant schemas, got %+v", repLegacy)
	}
}

func TestAnalyzeBundleAndHWManifest(t *testing.T) {
	tmp := t.TempDir()
	bdir := filepath.Join(tmp, "bundle")
	if err := os.MkdirAll(bdir, 0o755); err != nil {
		t.Fatal(err)
	}
	bundleJSON := `{
  "layout": "nhwc16",
  "isa": "ANF-ISA-v1",
  "bundle_schema": 1,
  "compiler_version": "1.1.0",
  "min_hw_version": "1.1.0",
  "max_hw_version": "1.1.999",
  "required_capabilities": ["DUAL_ACT_BANK", "DYN_LUT_8PAGE"]
}`
	if err := os.WriteFile(filepath.Join(bdir, "manifest.json"), []byte(bundleJSON), 0o644); err != nil {
		t.Fatal(err)
	}

	hwOK := filepath.Join(tmp, "ok.hw_manifest.json")
	if err := os.WriteFile(hwOK, []byte(`{
  "hw_version": "1.1.0",
  "capabilities": ["CAPS_VALID", "DUAL_ACT_BANK", "DYN_LUT_8PAGE"],
  "git_sha": "496ea014",
  "git_dirty": false
}`), 0o644); err != nil {
		t.Fatal(err)
	}

	rep := Analyze(AnalyzeInput{Schema: validSchema(), BundleDir: bdir, HWManifestPath: hwOK})
	if rep.Overall != StatusPass || rep.HasFailure {
		t.Fatalf("expected PASS for compatible bundle+hw, got %+v", rep)
	}

	// Dirty flag produces WARN
	hwDirty := filepath.Join(tmp, "dirty.hw_manifest.json")
	if err := os.WriteFile(hwDirty, []byte(`{
  "hw_version": "1.1.0",
  "capabilities": ["CAPS_VALID", "DUAL_ACT_BANK", "DYN_LUT_8PAGE"],
  "git_sha": "496ea014",
  "git_dirty": true
}`), 0o644); err != nil {
		t.Fatal(err)
	}
	repDirty := Analyze(AnalyzeInput{Schema: validSchema(), BundleDir: bdir, HWManifestPath: hwDirty})
	if repDirty.Overall != StatusWarn || repDirty.HasFailure {
		t.Fatalf("expected WARN for dirty hw manifest, got %+v", repDirty)
	}

	// Legacy HW missing DYN_LUT_8PAGE and below min_hw_version 1.1.0 -> FAIL
	hwOld := filepath.Join(tmp, "old.hw_manifest.json")
	if err := os.WriteFile(hwOld, []byte(`{
  "hw_version": "1.0.0",
  "capabilities": ["CAPS_VALID", "DUAL_ACT_BANK"],
  "git_sha": "00000000",
  "git_dirty": false
}`), 0o644); err != nil {
		t.Fatal(err)
	}
	repOld := Analyze(AnalyzeInput{Schema: validSchema(), BundleDir: bdir, HWManifestPath: hwOld})
	if repOld.Overall != StatusFail || !repOld.HasFailure {
		t.Fatalf("expected FAIL for v1.0 HW vs v1.1 bundle, got %+v", repOld)
	}

	// Cross-major HW v2.0.0 -> FAIL; with IgnoreCompat -> WARN
	hwV2 := filepath.Join(tmp, "v2.hw_manifest.json")
	if err := os.WriteFile(hwV2, []byte(`{
  "hw_version": "2.0.0",
  "capabilities": ["CAPS_VALID", "DUAL_ACT_BANK", "DYN_LUT_8PAGE"],
  "git_sha": "12345678",
  "git_dirty": false
}`), 0o644); err != nil {
		t.Fatal(err)
	}
	repV2 := Analyze(AnalyzeInput{Schema: validSchema(), BundleDir: bdir, HWManifestPath: hwV2})
	if repV2.Overall != StatusFail {
		t.Fatalf("expected FAIL for v2 HW, got %+v", repV2)
	}
	repV2Ign := Analyze(AnalyzeInput{Schema: validSchema(), BundleDir: bdir, HWManifestPath: hwV2, IgnoreCompat: true})
	if repV2Ign.Overall != StatusWarn || repV2Ign.HasFailure {
		t.Fatalf("expected WARN with IgnoreCompat for v2 HW, got %+v", repV2Ign)
	}
}

func TestPatchDiffAllowedAndMinorRejected(t *testing.T) {
	lo, _ := ParseSemVer("1.0.0")
	hi, _ := ParseSemVer("1.1.999")
	if st, _ := CheckVersionRange(SemVer{1, 1, 7}, lo, hi); st != StatusPass {
		t.Fatalf("expected patch diff PASS, got %v", st)
	}
	if st, r := CheckVersionRange(SemVer{1, 2, 0}, lo, hi); st != StatusFail || r != "minor_out_of_range" {
		t.Fatalf("expected minor_out_of_range FAIL, got %v %q", st, r)
	}
	if st, r := CheckVersionRange(SemVer{2, 0, 0}, lo, hi); st != StatusFail || r != "major_mismatch" {
		t.Fatalf("expected major_mismatch FAIL, got %v %q", st, r)
	}
}

func TestPendingBundlePriority(t *testing.T) {
	dir := t.TempDir()
	in := AnalyzeInput{Schema: validSchema(), BundleDir: dir}
	check := func(expected Status) {
		t.Helper()
		rep := Analyze(in)
		if rep.Overall != expected || rep.HasFailure != (expected == StatusFail) {
			t.Fatalf("expected %s, got %+v", expected, rep)
		}
	}
	check(StatusFail) // Explicit CLI validation remains strict.
	in.AllowPendingBundle = true
	for _, path := range []string{"", filepath.Join(dir, "future"), dir} {
		in.BundleDir = path
		check(StatusPending)
	}
	in.Schema.SchemaVersion = 99
	check(StatusFail)
	in.IgnoreCompat = true
	check(StatusWarn)
	in.IgnoreCompat = false
	in.Schema = validSchema()
	in.HWManifestPath = filepath.Join(dir, "missing.hw_manifest.json")
	check(StatusFail)
	in.HWManifestPath = ""
	if err := os.WriteFile(filepath.Join(dir, "manifest.json"), []byte("{"), 0600); err != nil {
		t.Fatal(err)
	}
	check(StatusFail)
}
