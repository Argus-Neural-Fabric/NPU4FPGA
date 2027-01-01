package coreclient

import (
	"context"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestSanitizeInputPathAndArgs(t *testing.T) {
	raw := "\ufeff\u202a\"D:\\models\\res\x00net18.onnx\"\r\n"
	got := SanitizeInputPath(raw)
	want := `D:\models\resnet18.onnx`
	if got != want {
		t.Fatalf("SanitizeInputPath: got %q, want %q", got, want)
	}

	req := CompileRequest{
		Target:   "kv260\x00",
		ONNXPath: `"C:\a\b\x00model.onnx"`,
		OutDir:   " 'C:\\out\\dir'\r\n",
		Params: map[string]any{
			"sample": "\u202a\"C:\\s\\in\x00.npy\"",
		},
	}
	args := BuildCompileArgs(req)
	joined := strings.Join(args, " ")
	if strings.ContainsRune(joined, 0) {
		t.Fatalf("BuildCompileArgs leaked NUL byte: %q", joined)
	}
	if strings.Contains(joined, `"`) || strings.Contains(joined, `'`) {
		t.Fatalf("BuildCompileArgs leaked surrounding quotes: %q", joined)
	}
}

func TestBuildCompileArgs(t *testing.T) {
	req := CompileRequest{
		Target:   "kv260",
		ONNXPath: "m.onnx",
		OutDir:   "out",
		Params: map[string]any{
			"pipeline":          "detection",
			"dual_bank":         false,
			"opt_clear_tail":    false,
			"opt_strip_fuse":    true,
			"max_halo_overhead": 0.25,
			"freq_mhz":          200.0,
			"verify":            true,
		},
	}
	got := BuildCompileArgs(req)
	want := []string{
		"compile", "--onnx", "m.onnx", "--out", "out", "--json-events",
		"--target", "kv260",
		"--param", "dual_bank=false",
		"--param", "freq_mhz=200",
		"--param", "max_halo_overhead=0.25",
		"--param", "opt_clear_tail=false",
		"--param", "opt_strip_fuse=true",
		"--param", "pipeline=detection",
		"--param", "verify=true",
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("args mismatch:\n got=%v\nwant=%v", got, want)
	}
}

func TestTargetsWithRealCoreIfPresent(t *testing.T) {
	bin, err := DiscoverCoreBin(filepath.Join("..", "..", "..", "core", "build", "anf-cc.exe"))
	if err != nil {
		t.Skip("anf-cc.exe not built in default path; skipping live schema check")
	}
	c := &Client{CoreBin: bin}
	doc, err := c.GetTargets(context.Background())
	if err != nil {
		t.Fatalf("GetTargets failed: %v", err)
	}
	if doc.SchemaVersion != 1 || len(doc.Targets) == 0 {
		t.Fatalf("unexpected schema: %+v", doc)
	}
	if doc.Targets[0].ID != "kv260" {
		t.Fatalf("expected kv260, got %s", doc.Targets[0].ID)
	}
	if len(doc.Targets[0].Params) < 5 {
		t.Fatalf("expected >=5 dynamic params, got %d", len(doc.Targets[0].Params))
	}
}

func TestBuildCompileArgsWithSchemaValidation(t *testing.T) {
	tgt := &TargetSchema{
		ID: "kv260",
		Params: []ParamSchema{
			{ID: "pipeline", Type: "enum"},
			{ID: "dual_bank", Type: "bool"},
		},
	}
	okReq := CompileRequest{
		Target:   "kv260",
		ONNXPath: "m.onnx",
		OutDir:   "out",
		Params:   map[string]any{"pipeline": "auto", "dual_bank": true},
	}
	if _, err := BuildCompileArgsWithSchema(okReq, tgt, false); err != nil {
		t.Fatalf("expected valid params accepted, got: %v", err)
	}

	badReq := CompileRequest{
		Target:   "kv260",
		ONNXPath: "m.onnx",
		OutDir:   "out",
		Params:   map[string]any{"pipeline": "auto", "future_opt": "yes"},
	}
	if _, err := BuildCompileArgsWithSchema(badReq, tgt, false); err == nil {
		t.Fatal("expected error for unknown param without ignoreCompat")
	}
	args, err := BuildCompileArgsWithSchema(badReq, tgt, true)
	if err != nil {
		t.Fatalf("expected override with ignoreCompat=true, got: %v", err)
	}
	joined := strings.Join(args, " ")
	if !strings.Contains(joined, "--ignore-compat") || !strings.Contains(joined, "future_opt=yes") {
		t.Fatalf("expected --ignore-compat and future_opt=yes in args: %s", joined)
	}
}

func TestBuildQuantizeArgsCacheFlags(t *testing.T) {
	req := QuantizeRequest{
		ONNXPath: "m.onnx",
		OutDir:   "qout",
		Method:   "percentile",
		CacheDir: `D:\cache\.anf_quant_cache`,
		NoCache:  true,
	}
	got := BuildQuantizeArgs(req)
	joined := strings.Join(got, " ")
	if !strings.Contains(joined, `--cache-dir D:\cache\.anf_quant_cache`) || !strings.Contains(joined, "--no-cache") {
		t.Fatalf("expected cache flags in quantize args, got: %s", joined)
	}
}

func TestApplyEnvPassthroughAndOverride(t *testing.T) {
	t.Setenv("ANF_OOC", "0")
	t.Setenv("ANF_THREADS", "4")
	t.Setenv("ANF_OOC_MEM_MB", "256")

	// Unset client fields MUST preserve host env vars (H1 fix)
	c := &Client{}
	cmd := exec.Command("noop")
	c.applyEnv(cmd)
	envMap := func(env []string) map[string]string {
		m := make(map[string]string)
		for _, kv := range env {
			if k, v, ok := strings.Cut(kv, "="); ok {
				m[k] = v
			}
		}
		return m
	}
	m1 := envMap(cmd.Env)
	if m1["ANF_OOC"] != "0" || m1["ANF_THREADS"] != "4" || m1["ANF_OOC_MEM_MB"] != "256" {
		t.Fatalf("expected host env passthrough, got OOC=%q THREADS=%q MEM=%q", m1["ANF_OOC"], m1["ANF_THREADS"], m1["ANF_OOC_MEM_MB"])
	}

	// Explicit overrides replace host env vars
	c2 := &Client{Threads: 8, ThreadsSet: true, OOCDisabled: false, OOCSet: true, OOCMemMB: 1024, OOCMemSet: true}
	cmd2 := exec.Command("noop")
	c2.applyEnv(cmd2)
	m2 := envMap(cmd2.Env)
	if m2["ANF_OOC"] != "1" || m2["ANF_THREADS"] != "8" || m2["ANF_OOC_MEM_MB"] != "1024" {
		t.Fatalf("expected explicit override, got OOC=%q THREADS=%q MEM=%q", m2["ANF_OOC"], m2["ANF_THREADS"], m2["ANF_OOC_MEM_MB"])
	}

	// Repeatable layer_override slice
	args := BuildCompileArgs(CompileRequest{
		ONNXPath: "m.onnx",
		OutDir:   "out",
		Params:   map[string]any{"layer_override": []string{"c0:method=mse", "c1:method=minmax"}},
	})
	joined := strings.Join(args, " ")
	if !strings.Contains(joined, "--param layer_override=c0:method=mse --param layer_override=c1:method=minmax") {
		t.Fatalf("expected repeatable layer_override params, got: %s", joined)
	}
}
