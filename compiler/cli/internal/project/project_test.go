package project

import (
	"archive/zip"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSaveLoadBackupAndUnknownFieldPreservation(t *testing.T) {
	dir := t.TempDir()
	modelPath := filepath.Join(dir, "model.onnx")
	if err := os.WriteFile(modelPath, []byte("fake-onnx-data"), 0o644); err != nil {
		t.Fatal(err)
	}
	sum, err := FileSHA256(modelPath)
	if err != nil {
		t.Fatal(err)
	}

	m := &Manifest{
		ProjectSchemaVersion: ProjectSchemaVersion,
		Name:                 "demo_proj",
		CreatedBy:            CompilerMeta{FrontendVersion: "1.1.0", CoreVersion: "1.1.0", CoreSchema: 1, BundleSchema: 1, ISA: "ANF-ISA-v1"},
		Target:               "kv260",
		Model:                ModelRef{Path: RelOrClean(dir, modelPath), SHA256: sum, OriginalName: "model.onnx"},
		Quantize: QuantizeSpec{
			ActMethod: "minmax",
			Overrides: map[string]LayerOverrideSpec{"conv_0": {LayerName: "conv_0", ActMethod: "mse"}},
		},
		Compile: CompileSpec{ProfilePolicy: "keep_manual"},
	}
	if err := SaveManifest(dir, m, false); err != nil {
		t.Fatalf("SaveManifest failed: %v", err)
	}
	if m.Model.Path != "model.onnx" {
		t.Fatalf("expected relative model path, got %q", m.Model.Path)
	}

	// Inject unknown future fields directly on disk.
	manPath := filepath.Join(dir, ManifestFileName)
	raw, _ := os.ReadFile(manPath)
	var rawMap map[string]any
	_ = json.Unmarshal(raw, &rawMap)
	rawMap["future_flag"] = map[string]any{"enabled": true}
	patched, _ := json.MarshalIndent(rawMap, "", "  ")
	if err := os.WriteFile(manPath, patched, 0o644); err != nil {
		t.Fatal(err)
	}

	loadedDir, loaded, unknown, err := LoadManifest(dir)
	if err != nil {
		t.Fatalf("LoadManifest failed: %v", err)
	}
	if loadedDir != filepath.Clean(dir) {
		t.Fatalf("unexpected project dir: %s", loadedDir)
	}
	if len(unknown) != 1 || unknown[0] != "future_flag" {
		t.Fatalf("expected unknown=[future_flag], got %v", unknown)
	}

	// Overwrite save with backup MUST create anf_project.json.bak and preserve future_flag.
	loaded.Name = "demo_proj_v2"
	if err := SaveManifest(dir, loaded, true); err != nil {
		t.Fatalf("SaveManifest overwrite failed: %v", err)
	}
	if _, err := os.Stat(manPath + ".bak"); err != nil {
		t.Fatalf("expected backup file anf_project.json.bak: %v", err)
	}
	after, _ := os.ReadFile(manPath)
	if !strings.Contains(string(after), `"future_flag"`) {
		t.Fatalf("expected unknown field preserved after save, got:\n%s", string(after))
	}
}

func TestEvaluateCompatSeverities(t *testing.T) {
	dir := t.TempDir()
	modelPath := filepath.Join(dir, "m.onnx")
	_ = os.WriteFile(modelPath, []byte("onnx-v1"), 0o644)
	hash, _ := FileSHA256(modelPath)

	cur := CompilerMeta{FrontendVersion: "1.1.0", CoreVersion: "1.1.0", CoreSchema: 1, BundleSchema: 1, ISA: "ANF-ISA-v1"}
	base := &Manifest{
		ProjectSchemaVersion: ProjectSchemaVersion,
		CreatedBy:            cur,
		Model:                ModelRef{Path: "m.onnx", SHA256: hash},
	}

	// 1. Exact match -> OK
	evOK := EvaluateCompat(dir, base, nil, cur)
	if evOK.Overall != SeverityOK || evOK.RecommendRebuild {
		t.Fatalf("expected SeverityOK, got %+v", evOK)
	}

	// 2. Minor version diff -> WARN + RecommendRebuild + EnableDiffBaseline
	mWarn := *base
	mWarn.CreatedBy.CoreVersion = "1.2.0"
	evWarn := EvaluateCompat(dir, &mWarn, nil, cur)
	if evWarn.Overall != SeverityWarn || !evWarn.RecommendRebuild || !evWarn.EnableDiffBaseline {
		t.Fatalf("expected SeverityWarn with rebuild+diff hints, got %+v", evWarn)
	}

	// 3. Unknown keys -> SEVERE
	evUnk := EvaluateCompat(dir, base, []string{"quantize.new_algo"}, cur)
	if evUnk.Overall != SeveritySevere || !evUnk.RecommendRebuild {
		t.Fatalf("expected SeveritySevere for unknown keys, got %+v", evUnk)
	}

	// 4. Future schema -> SEVERE
	mFut := *base
	mFut.ProjectSchemaVersion = 99
	evFut := EvaluateCompat(dir, &mFut, nil, cur)
	if evFut.Overall != SeveritySevere {
		t.Fatalf("expected SeveritySevere for future schema, got %+v", evFut)
	}

	// 5. Major mismatch & ISA mismatch & SHA-256 mismatch -> SEVERE
	mMaj := *base
	mMaj.CreatedBy.FrontendVersion = "2.0.0"
	mMaj.CreatedBy.ISA = "ANF-ISA-v2"
	mMaj.Model.SHA256 = "deadbeef"
	evMaj := EvaluateCompat(dir, &mMaj, nil, cur)
	if evMaj.Overall != SeveritySevere || len(evMaj.Findings) < 3 {
		t.Fatalf("expected SeveritySevere with >=3 findings, got %+v", evMaj)
	}
}

func TestExportExtractLightweightAndFullPortableAndZipSlip(t *testing.T) {
	src := t.TempDir()
	qout := filepath.Join(src, "quant_out")
	_ = os.MkdirAll(qout, 0o755)
	_ = os.WriteFile(filepath.Join(qout, "quant_profile.json"), []byte(`{"p":1}`), 0o644)
	_ = os.WriteFile(filepath.Join(qout, "quant_report.json"), []byte(`{"r":1}`), 0o644)
	_ = os.WriteFile(filepath.Join(qout, "quant_report.html"), []byte(`<html></html>`), 0o644)
	onnx := filepath.Join(src, "net.onnx")
	_ = os.WriteFile(onnx, []byte("binary-onnx"), 0o644)
	calib := filepath.Join(src, "calib.npy")
	_ = os.WriteFile(calib, []byte("binary-calib"), 0o644)

	m := &Manifest{
		ProjectSchemaVersion: ProjectSchemaVersion,
		Name:                 "portable",
		CreatedBy:            CompilerMeta{FrontendVersion: "1.1.0", CoreVersion: "1.1.0", CoreSchema: 1, BundleSchema: 1, ISA: "ANF-ISA-v1"},
		Target:               "kv260",
		Model:                ModelRef{Path: "net.onnx"},
		Quantize: QuantizeSpec{
			OutDir:    "quant_out",
			CalibPath: "calib.npy",
			Snapshot: QuantSnapshotRef{
				ProfilePath: "quant_out/quant_profile.json",
				ReportPath:  "quant_out/quant_report.json",
				HTMLPath:    "quant_out/quant_report.html",
			},
		},
	}

	// Lightweight export
	lightZip := filepath.Join(t.TempDir(), "light"+ArchiveExt)
	ls, err := ExportPackage(src, m, ExportOptions{Mode: ExportLightweight, OutputZipPath: lightZip})
	if err != nil {
		t.Fatalf("light export failed: %v", err)
	}
	if ls.IncludedONX || ls.IncludedCal {
		t.Fatalf("lightweight archive must not include ONNX/calib: %+v", ls)
	}
	peek, err := PeekArchiveManifest(lightZip)
	if err != nil || peek.Name != "portable" {
		t.Fatalf("PeekArchiveManifest failed: %+v %v", peek, err)
	}

	// Full portable export + extract round-trip
	fullZip := filepath.Join(t.TempDir(), "full"+ArchiveExt)
	fs, err := ExportPackage(src, m, ExportOptions{Mode: ExportFullPortable, IncludeCalib: true, OutputZipPath: fullZip})
	if err != nil {
		t.Fatalf("full export failed: %v", err)
	}
	if !fs.IncludedONX || !fs.IncludedCal {
		t.Fatalf("full archive must include ONNX and calib: %+v", fs)
	}
	dest := filepath.Join(t.TempDir(), "extracted")
	if err := ExtractPackage(fullZip, dest); err != nil {
		t.Fatalf("ExtractPackage failed: %v", err)
	}
	_, lm, unk, err := LoadManifest(dest)
	if err != nil || len(unk) != 0 {
		t.Fatalf("LoadManifest extracted failed: unk=%v err=%v", unk, err)
	}
	if _, err := os.Stat(ResolvePath(dest, lm.Model.Path)); err != nil {
		t.Fatalf("expected bundled ONNX extracted at %s: %v", lm.Model.Path, err)
	}
	if _, err := os.Stat(ResolvePath(dest, lm.Quantize.CalibPath)); err != nil {
		t.Fatalf("expected bundled calib extracted at %s: %v", lm.Quantize.CalibPath, err)
	}

	// Zip Slip rejection test
	evilZip := filepath.Join(t.TempDir(), "evil.zip")
	f, _ := os.Create(evilZip)
	zw := zip.NewWriter(f)
	w, _ := zw.Create("../escape.txt")
	_, _ = w.Write([]byte("boom"))
	_ = zw.Close()
	_ = f.Close()
	if err := ExtractPackage(evilZip, filepath.Join(t.TempDir(), "safe")); err == nil {
		t.Fatal("expected ExtractPackage to reject Zip Slip path traversal")
	}
}
