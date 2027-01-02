package project

import (
	"archive/zip"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/quantreport"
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
		Tool:                 ToolName,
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
	if ManifestFileName != "anf_compiler.proj.json" || ArchiveExt != ".anfc.zip" {
		t.Fatalf("unexpected project constants: %q / %q", ManifestFileName, ArchiveExt)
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
	if loadedDir != filepath.Clean(dir) || loaded.Tool != ToolName {
		t.Fatalf("unexpected project dir/tool: %s / %q", loadedDir, loaded.Tool)
	}
	if len(unknown) != 1 || unknown[0] != "future_flag" {
		t.Fatalf("expected unknown=[future_flag], got %v", unknown)
	}

	// Overwrite save with backup MUST create anf_compiler.proj.json.bak and preserve future_flag.
	loaded.Name = "demo_proj_v2"
	if err := SaveManifest(dir, loaded, true); err != nil {
		t.Fatalf("SaveManifest overwrite failed: %v", err)
	}
	if _, err := os.Stat(manPath + ".bak"); err != nil {
		t.Fatalf("expected backup file %s.bak: %v", ManifestFileName, err)
	}
	after, _ := os.ReadFile(manPath)
	if !strings.Contains(string(after), `"future_flag"`) {
		t.Fatalf("expected unknown field preserved after save, got:\n%s", string(after))
	}
}

func TestEvaluateCompatSeveritiesAndToolCheck(t *testing.T) {
	dir := t.TempDir()
	modelPath := filepath.Join(dir, "m.onnx")
	_ = os.WriteFile(modelPath, []byte("onnx-v1"), 0o644)
	hash, _ := FileSHA256(modelPath)

	cur := CompilerMeta{FrontendVersion: "1.1.0", CoreVersion: "1.1.0", CoreSchema: 1, BundleSchema: 1, ISA: "ANF-ISA-v1"}
	base := &Manifest{
		ProjectSchemaVersion: ProjectSchemaVersion,
		Tool:                 ToolName,
		CreatedBy:            cur,
		Model:                ModelRef{Path: "m.onnx", SHA256: hash},
	}

	// 1. Exact match -> OK
	evOK := EvaluateCompat(dir, base, nil, cur)
	if evOK.Overall != SeverityOK || evOK.RecommendRebuild {
		t.Fatalf("expected SeverityOK, got %+v", evOK)
	}

	// 2. Wrong tool (e.g. anf-builder) -> SEVERE
	mTool := *base
	mTool.Tool = "anf-builder"
	evTool := EvaluateCompat(dir, &mTool, nil, cur)
	if evTool.Overall != SeveritySevere || !evTool.RecommendRebuild {
		t.Fatalf("expected SeveritySevere for tool mismatch, got %+v", evTool)
	}

	// 3. Minor version diff -> WARN + RecommendRebuild + EnableDiffBaseline
	mWarn := *base
	mWarn.CreatedBy.CoreVersion = "1.2.0"
	evWarn := EvaluateCompat(dir, &mWarn, nil, cur)
	if evWarn.Overall != SeverityWarn || !evWarn.RecommendRebuild || !evWarn.EnableDiffBaseline {
		t.Fatalf("expected SeverityWarn with rebuild+diff hints, got %+v", evWarn)
	}

	// 4. Unknown keys -> SEVERE
	evUnk := EvaluateCompat(dir, base, []string{"quantize.new_algo"}, cur)
	if evUnk.Overall != SeveritySevere || !evUnk.RecommendRebuild {
		t.Fatalf("expected SeveritySevere for unknown keys, got %+v", evUnk)
	}

	// 5. Future schema -> SEVERE
	mFut := *base
	mFut.ProjectSchemaVersion = 99
	evFut := EvaluateCompat(dir, &mFut, nil, cur)
	if evFut.Overall != SeveritySevere {
		t.Fatalf("expected SeveritySevere for future schema, got %+v", evFut)
	}

	// 6. Major mismatch & ISA mismatch & SHA-256 mismatch -> SEVERE
	mMaj := *base
	mMaj.CreatedBy.FrontendVersion = "2.0.0"
	mMaj.CreatedBy.ISA = "ANF-ISA-v2"
	mMaj.Model.SHA256 = "deadbeef"
	evMaj := EvaluateCompat(dir, &mMaj, nil, cur)
	if evMaj.Overall != SeveritySevere || len(evMaj.Findings) < 3 {
		t.Fatalf("expected SeveritySevere with >=3 findings, got %+v", evMaj)
	}
}

func TestManagedWhitelistCleanAndRollingHistory(t *testing.T) {
	dir := t.TempDir()
	// Create managed entries + an unrelated user file
	_ = os.MkdirAll(filepath.Join(dir, "quant_out"), 0o755)
	_ = os.MkdirAll(filepath.Join(dir, ".anf_quant_cache"), 0o755)
	_ = os.MkdirAll(filepath.Join(dir, ".history"), 0o755)
	_ = os.WriteFile(filepath.Join(dir, ManifestFileName), []byte(`{}`), 0o644)
	_ = os.WriteFile(filepath.Join(dir, "keep_me.txt"), []byte("user data"), 0o644)

	managed := ListManagedEntries(dir)
	if len(managed) != 4 {
		t.Fatalf("expected 4 managed entries, got %v", managed)
	}
	if err := CleanManagedEntries(dir); err != nil {
		t.Fatalf("CleanManagedEntries failed: %v", err)
	}
	if len(ListManagedEntries(dir)) != 0 {
		t.Fatalf("expected all managed entries removed, got %v", ListManagedEntries(dir))
	}
	if got, err := os.ReadFile(filepath.Join(dir, "keep_me.txt")); err != nil || string(got) != "user data" {
		t.Fatalf("unrelated user file MUST be preserved on hard overwrite: %v %q", err, string(got))
	}

	// Rolling lightweight history cap (12 saves -> keeps latest 10, strips histograms)
	for i := 0; i < 12; i++ {
		rep := &quantreport.Report{
			Summary: quantreport.Summary{ActMethod: "minmax", OutputSQNRdB: float64(20 + i), TotalLayers: 1},
			Layers: []quantreport.LayerMetrics{
				{OpIdx: 0, Name: "conv_0", SQNRdB: float64(20 + i), FP32Hist: []float64{1, 2, 3}, INT8Hist: []float64{1, 2, 3}},
			},
		}
		if _, err := SaveLightweightHistory(dir, rep); err != nil {
			t.Fatalf("SaveLightweightHistory #%d failed: %v", i, err)
		}
		time.Sleep(2 * time.Millisecond)
	}
	hist := ListHistory(dir)
	if len(hist) != MaxHistoryEntries {
		t.Fatalf("expected history capped at %d, got %d", MaxHistoryEntries, len(hist))
	}
	latest, err := quantreport.LoadReport(hist[0].FullPath)
	if err != nil {
		t.Fatalf("LoadReport history entry failed: %v", err)
	}
	if len(latest.Layers[0].FP32Hist) != 0 || len(latest.Layers[0].INT8Hist) != 0 {
		t.Fatalf("expected heavy histograms stripped from lightweight history snapshot")
	}
	if hist[0].OutputSQNRdB != 31 {
		t.Fatalf("expected newest history entry OutputSQNRdB=31, got %v", hist[0].OutputSQNRdB)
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
		Tool:                 ToolName,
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
	if err != nil || peek.Name != "portable" || peek.Tool != ToolName {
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

func checkProjectStructVsMap(t *testing.T, typ reflect.Type, schema map[string]any, prefix string) {
	t.Helper()
	seen := make(map[string]bool)
	for i := 0; i < typ.NumField(); i++ {
		f := typ.Field(i)
		tag := f.Tag.Get("json")
		if tag == "" || tag == "-" {
			continue
		}
		name := strings.Split(tag, ",")[0]
		if name == "" || name == "-" {
			continue
		}
		full := name
		if prefix != "" {
			full = prefix + "." + name
		}
		seen[name] = true
		sub, ok := schema[name]
		if !ok {
			t.Errorf("DRIFT: Manifest field %q missing from knownProjectKeys", full)
			continue
		}
		ft := f.Type
		if ft.Kind() == reflect.Ptr {
			ft = ft.Elem()
		}
		if ft.Kind() == reflect.Struct {
			subMap, isMap := sub.(map[string]any)
			if !isMap {
				t.Errorf("DRIFT: Manifest field %q is struct but knownProjectKeys entry is not map", full)
				continue
			}
			checkProjectStructVsMap(t, ft, subMap, full)
		} else if sub != nil {
			t.Errorf("DRIFT: Manifest leaf/map field %q should be nil in knownProjectKeys", full)
		}
	}
	for k := range schema {
		if !seen[k] {
			full := k
			if prefix != "" {
				full = prefix + "." + k
			}
			t.Errorf("DRIFT: knownProjectKeys entry %q missing from Manifest struct", full)
		}
	}
}

func TestProjectManifestReflectNoDrift(t *testing.T) {
	checkProjectStructVsMap(t, reflect.TypeOf(Manifest{}), knownProjectKeys, "")

	dir := t.TempDir()
	m := &Manifest{
		ProjectSchemaVersion: ProjectSchemaVersion,
		Tool:                 ToolName,
		Name:                 "reflect_check",
		CreatedBy:            CompilerMeta{FrontendVersion: "1.1.0", CoreVersion: "1.1.0", CoreSchema: 1, BundleSchema: 1, ISA: "ANF-ISA-v1", HWAbi: "1.0.0..1.1.999", GitCommit: "abc"},
		Target:               "kv260",
		Model:                ModelRef{Path: "m.onnx", SHA256: "00", OriginalName: "m.onnx"},
		Quantize: QuantizeSpec{
			OutDir:    "quant_out",
			CalibPath: "calib",
			Overrides: map[string]LayerOverrideSpec{"c0": {LayerName: "c0", ActMethod: "mse"}},
			Snapshot:  QuantSnapshotRef{ProfilePath: "quant_out/quant_profile.json", ReportPath: "quant_out/quant_report.json", HTMLPath: "quant_out/quant_report.html", GeneratedByCoreVersion: "1.1.0"},
		},
		Compile: CompileSpec{OutDir: "bundle_out", ProfilePolicy: "auto_latest", Params: map[string]any{"pipeline": "auto"}},
	}
	if err := SaveManifest(dir, m, false); err != nil {
		t.Fatal(err)
	}
	_, _, unk, err := LoadManifest(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(unk) > 0 {
		t.Fatalf("DRIFT: populated Manifest reported unknown keys on reload: %v", unk)
	}
}

func TestExtractPackageSafeMergeAndSecurity(t *testing.T) {
	// 1. Create a valid source project archive
	src := t.TempDir()
	m := &Manifest{
		ProjectSchemaVersion: ProjectSchemaVersion,
		Tool:                 ToolName,
		Name:                 "merge_src",
		Target:               "kv260",
	}
	if err := SaveManifest(src, m, false); err != nil {
		t.Fatal(err)
	}
	zipPath := filepath.Join(t.TempDir(), "merge_src"+ArchiveExt)
	if _, err := ExportPackage(src, m, ExportOptions{Mode: ExportLightweight, OutputZipPath: zipPath}); err != nil {
		t.Fatal(err)
	}

	// 2. Existing project dir: safe merge preserves bundle_out/, .history/, .anf_quant_cache/, user file, and writes .bak
	dstProj := t.TempDir()
	if err := SaveManifest(dstProj, &Manifest{ProjectSchemaVersion: ProjectSchemaVersion, Tool: ToolName, Name: "old_name"}, false); err != nil {
		t.Fatal(err)
	}
	_ = os.MkdirAll(filepath.Join(dstProj, "bundle_out"), 0o755)
	_ = os.WriteFile(filepath.Join(dstProj, "bundle_out", "keep.bin"), []byte("bundle"), 0o644)
	_ = os.MkdirAll(filepath.Join(dstProj, ".anf_quant_cache"), 0o755)
	_ = os.WriteFile(filepath.Join(dstProj, ".anf_quant_cache", "cache.bin"), []byte("cache"), 0o644)
	_ = os.WriteFile(filepath.Join(dstProj, "user_notes.txt"), []byte("do not wipe"), 0o644)

	if err := ExtractPackage(zipPath, dstProj); err != nil {
		t.Fatalf("safe merge ExtractPackage failed: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dstProj, ManifestFileName+".bak")); err != nil {
		t.Fatalf("expected manifest backup after safe merge: %v", err)
	}
	for _, keep := range []string{
		filepath.Join(dstProj, "bundle_out", "keep.bin"),
		filepath.Join(dstProj, ".anf_quant_cache", "cache.bin"),
		filepath.Join(dstProj, "user_notes.txt"),
	} {
		if _, err := os.Stat(keep); err != nil {
			t.Fatalf("expected %s preserved on safe merge: %v", keep, err)
		}
	}

	// 3. Existing non-empty NON-project dir MUST be rejected (never silently wiped)
	nonProj := t.TempDir()
	_ = os.WriteFile(filepath.Join(nonProj, "important.txt"), []byte("keep"), 0o644)
	err := ExtractPackage(zipPath, nonProj)
	if !errors.Is(err, ErrDestNotEmptyNonProject) {
		t.Fatalf("expected ErrDestNotEmptyNonProject, got %v", err)
	}
	if got, rerr := os.ReadFile(filepath.Join(nonProj, "important.txt")); rerr != nil || string(got) != "keep" {
		t.Fatalf("non-project file was harmed: %v %q", rerr, string(got))
	}

	// 4. Reject ADS ':', Windows drive letter, and symlink entry
	for _, bad := range []struct {
		name string
		mode os.FileMode
	}{
		{"foo:stream.txt", 0o644},
		{`C:\evil.txt`, 0o644},
		{"/abs.txt", 0o644},
		{"link", os.ModeSymlink | 0o777},
	} {
		badZip := filepath.Join(t.TempDir(), "bad.anfc.zip")
		f, _ := os.Create(badZip)
		zw := zip.NewWriter(f)
		fh := &zip.FileHeader{Name: bad.name, Method: zip.Deflate}
		fh.SetMode(bad.mode)
		w, _ := zw.CreateHeader(fh)
		_, _ = w.Write([]byte("x"))
		_ = zw.Close()
		_ = f.Close()

		if err := ExtractPackage(badZip, filepath.Join(t.TempDir(), "out")); err == nil {
			t.Fatalf("expected error for malicious entry %q (mode=%v)", bad.name, bad.mode)
		}
	}
}

func TestVersionPrefixNormalizationAndAssetOnlySeverity(t *testing.T) {
	dir := t.TempDir()
	modelPath := filepath.Join(dir, "m.onnx")
	if err := os.WriteFile(modelPath, []byte("onnx-bytes"), 0o644); err != nil {
		t.Fatal(err)
	}
	hash, err := FileSHA256(modelPath)
	if err != nil {
		t.Fatal(err)
	}
	cur := CompilerMeta{FrontendVersion: "1.1.0", CoreVersion: "1.1.0", CoreSchema: 1, BundleSchema: 1, ISA: "ANF-ISA-v1"}

	// Leading 'v' vs plain SemVer must match without warning
	mPref := &Manifest{
		ProjectSchemaVersion: ProjectSchemaVersion,
		Tool:                 ToolName,
		CreatedBy:            CompilerMeta{FrontendVersion: "v1.1.0", CoreVersion: "V1.1.0", CoreSchema: 1, BundleSchema: 1, ISA: "ANF-ISA-v1"},
		Model:                ModelRef{Path: "m.onnx", SHA256: hash},
	}
	evPref := EvaluateCompat(dir, mPref, nil, cur)
	if evPref.Overall != SeverityOK || evPref.HasVersionOrSchemaIssue {
		t.Fatalf("expected v1.1.0 vs 1.1.0 to evaluate SeverityOK, got %+v", evPref)
	}

	// Missing model / calib / snapshot hash drift MUST NOT set HasVersionOrSchemaIssue
	mAsset := &Manifest{
		ProjectSchemaVersion: ProjectSchemaVersion,
		Tool:                 ToolName,
		CreatedBy:            cur,
		Model:                ModelRef{Path: "missing.onnx"},
		Quantize:             QuantizeSpec{CalibPath: "missing_calib"},
	}
	evAsset := EvaluateCompat(dir, mAsset, nil, cur)
	if evAsset.Overall != SeverityWarn || evAsset.HasVersionOrSchemaIssue {
		t.Fatalf("expected asset-only warnings with HasVersionOrSchemaIssue=false, got %+v", evAsset)
	}

	// Version mismatch MUST set HasVersionOrSchemaIssue=true
	mVer := *mPref
	mVer.CreatedBy.CoreVersion = "1.2.0"
	evVer := EvaluateCompat(dir, &mVer, nil, cur)
	if evVer.Overall != SeverityWarn || !evVer.HasVersionOrSchemaIssue {
		t.Fatalf("expected version diff to set HasVersionOrSchemaIssue=true, got %+v", evVer)
	}
}

func TestLightweightExportRewritesExternalRelativePathsAndLightCopy(t *testing.T) {
	ws := t.TempDir()
	projDir := filepath.Join(ws, "proj")
	if err := os.MkdirAll(filepath.Join(projDir, "quant_out"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(projDir, HistoryDirName), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(projDir, ".anf_quant_cache"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(projDir, "bundle_out"), 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(filepath.Join(projDir, "quant_out", "quant_profile.json"), []byte(`{"p":1}`), 0o644)
	_ = os.WriteFile(filepath.Join(projDir, HistoryDirName, "h1.json"), []byte(`{"h":1}`), 0o644)
	_ = os.WriteFile(filepath.Join(projDir, ".anf_quant_cache", "big.bin"), []byte("cache"), 0o644)
	_ = os.WriteFile(filepath.Join(projDir, "bundle_out", "b.bin"), []byte("bundle"), 0o644)

	onnxPath := filepath.Join(ws, "demo.onnx")
	calibPath := filepath.Join(ws, "calib.npy")
	_ = os.WriteFile(onnxPath, []byte("onnx-content"), 0o644)
	_ = os.WriteFile(calibPath, []byte("calib-content"), 0o644)
	onnxHash, _ := FileSHA256(onnxPath)

	cur := CompilerMeta{FrontendVersion: "1.1.0", CoreVersion: "1.1.0", CoreSchema: 1, BundleSchema: 1, ISA: "ANF-ISA-v1"}
	m := &Manifest{
		ProjectSchemaVersion: ProjectSchemaVersion,
		Tool:                 ToolName,
		Name:                 "rel_demo",
		CreatedBy:            cur,
		Model:                ModelRef{Path: "../demo.onnx", SHA256: onnxHash, OriginalName: "demo.onnx"},
		Quantize: QuantizeSpec{
			OutDir:    "quant_out",
			CalibPath: "../calib.npy",
			Snapshot:  QuantSnapshotRef{ProfilePath: "quant_out/quant_profile.json"},
		},
		Compile: CompileSpec{
			Params: map[string]any{"sample": "../calib.npy"},
		},
	}

	// Lightweight export extracted into nested folder on same host must pass EvaluateCompat with SeverityOK
	zipPath := filepath.Join(ws, "rel_demo"+ArchiveExt)
	if _, err := ExportPackage(projDir, m, ExportOptions{Mode: ExportLightweight, OutputZipPath: zipPath}); err != nil {
		t.Fatalf("lightweight ExportPackage failed: %v", err)
	}
	extDir := filepath.Join(ws, "extracted", "rel_demo")
	if err := ExtractPackage(zipPath, extDir); err != nil {
		t.Fatalf("ExtractPackage failed: %v", err)
	}
	_, lm, unk, err := LoadManifest(extDir)
	if err != nil || len(unk) != 0 {
		t.Fatalf("LoadManifest extracted failed: unk=%v err=%v", unk, err)
	}
	ev := EvaluateCompat(extDir, lm, unk, cur)
	if ev.Overall != SeverityOK || len(ev.Findings) != 0 {
		t.Fatalf("expected lightweight re-opened archive on same host to evaluate SeverityOK with 0 findings, got %+v", ev)
	}

	// CopyLightProjectArtifacts copies quant_out & .history, skips .anf_quant_cache & bundle_out
	dstCopy := filepath.Join(ws, "copy_dst")
	if err := CopyLightProjectArtifacts(projDir, dstCopy); err != nil {
		t.Fatalf("CopyLightProjectArtifacts failed: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dstCopy, "quant_out", "quant_profile.json")); err != nil {
		t.Fatalf("expected quant_out copied: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dstCopy, HistoryDirName, "h1.json")); err != nil {
		t.Fatalf("expected .history copied: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dstCopy, ".anf_quant_cache")); !os.IsNotExist(err) {
		t.Fatalf("expected .anf_quant_cache skipped, got err=%v", err)
	}
	if _, err := os.Stat(filepath.Join(dstCopy, "bundle_out")); !os.IsNotExist(err) {
		t.Fatalf("expected bundle_out skipped, got err=%v", err)
	}

	// Self-nesting guard must reject copying into quant_out/sub
	if err := CopyLightProjectArtifacts(projDir, filepath.Join(projDir, "quant_out", "sub")); err == nil {
		t.Fatal("expected CopyLightProjectArtifacts to reject copying into quant_out/sub")
	}
	if runtime.GOOS == "windows" {
		upperSrc := strings.ToUpper(projDir)
		lowerNested := filepath.Join(strings.ToLower(projDir), "QUANT_OUT", "sub")
		if !SameDirPath(projDir, upperSrc) {
			t.Fatalf("expected SameDirPath true for Windows case-variant %q vs %q", projDir, upperSrc)
		}
		if !PathWithinDir(lowerNested, filepath.Join(projDir, "quant_out")) {
			t.Fatalf("expected PathWithinDir true for Windows case-variant nested path")
		}
		if err := CopyLightProjectArtifacts(upperSrc, lowerNested); err == nil {
			t.Fatal("expected Windows case-variant nested copy to be rejected")
		}
		if err := CopyLightProjectArtifacts(projDir, upperSrc); err != nil {
			t.Fatalf("expected Windows case-variant same-dir copy to no-op cleanly, got %v", err)
		}
	}
}
