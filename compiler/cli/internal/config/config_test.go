package config

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/pkg/workbench"
)

func strPtr(s string) *string   { return &s }
func boolPtr(b bool) *bool      { return &b }
func intPtr(i int) *int         { return &i }
func floatPtr(f float64) *float64 { return &f }

func TestRenderTemplateNullDefaults(t *testing.T) {
	raw := RenderTemplate(nil)
	stripped := workbench.StripJSONC(raw)
	var cfg CompilerConfig
	if err := json.Unmarshal(stripped, &cfg); err != nil {
		t.Fatalf("template failed to parse as JSONC: %v\n%s", err, string(raw))
	}
	if cfg.ConfigSchemaVersion == nil || *cfg.ConfigSchemaVersion != ConfigSchemaVersion {
		t.Fatalf("expected config_schema_version=%d, got %v", ConfigSchemaVersion, cfg.ConfigSchemaVersion)
	}
	if cfg.Settings.Language != nil || cfg.Settings.Theme != nil || cfg.Settings.MouseSupport != nil ||
		cfg.View.NavigatorPanel != nil || cfg.View.LogDrawerMode != nil || cfg.View.HomeBanner != nil ||
		cfg.Quantize.MaxSamples != nil || cfg.Quantize.IncrementalCache != nil || cfg.Compile.ProfilePolicy != nil {
		t.Fatalf("expected all template fields to decode as nil, got %+v", cfg)
	}
	text := string(raw)
	for _, key := range []string{"language", "theme", "mouse_support", "ascii_fallback", "navigator_panel", "log_drawer_mode", "home_banner", "histogram_mode", "risk_thresholds", "profile_policy"} {
		if !strings.Contains(text, `"`+key+`"`) {
			t.Fatalf("template missing expected key %q", key)
		}
	}
}

func TestTwoLayerInheritanceAndExplicitFalseZero(t *testing.T) {
	home := t.TempDir()
	work := t.TempDir()

	globalPath := filepath.Join(home, filepath.FromSlash(RelConfigPath))
	wsPath := filepath.Join(work, filepath.FromSlash(RelConfigPath))
	if err := os.MkdirAll(filepath.Dir(globalPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(wsPath), 0o755); err != nil {
		t.Fatal(err)
	}

	globalJSON := `{
  // global user defaults
  "config_schema_version": 1,
  "settings": { "theme": "tokyo_night", "mouse_support": true, "language": "en-US" },
  "quantize": { "max_samples": 16, "histogram_mode": "linear" }
}`
	wsJSON := `{
  "config_schema_version": 1,
  "settings": { "theme": null, "language": "", "mouse_support": false },
  "quantize": { "max_samples": 0, }
}`
	if err := os.WriteFile(globalPath, []byte(globalJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(wsPath, []byte(wsJSON), 0o644); err != nil {
		t.Fatal(err)
	}

	res := LoadFromDirs(home, work)
	if !res.GlobalLoaded || !res.WorkspaceLoaded {
		t.Fatalf("expected both global and workspace loaded: %+v", res)
	}
	if len(res.Warnings) != 0 {
		t.Fatalf("unexpected warnings: %v", res.Warnings)
	}
	// Inherited from global because workspace had null / ""
	if res.Effective.Settings.Theme == nil || *res.Effective.Settings.Theme != "tokyo_night" {
		t.Fatalf("expected theme inherited as tokyo_night, got %v", res.Effective.Settings.Theme)
	}
	if res.Effective.Settings.Language == nil || *res.Effective.Settings.Language != "en-US" {
		t.Fatalf("expected language inherited as en-US, got %v", res.Effective.Settings.Language)
	}
	if res.Effective.Quantize.HistogramMode == nil || *res.Effective.Quantize.HistogramMode != "linear" {
		t.Fatalf("expected histogram_mode inherited as linear, got %v", res.Effective.Quantize.HistogramMode)
	}
	// Explicit false and 0 in workspace MUST override global true and 16
	if res.Effective.Settings.MouseSupport == nil || *res.Effective.Settings.MouseSupport != false {
		t.Fatalf("expected explicit mouse_support=false override, got %v", res.Effective.Settings.MouseSupport)
	}
	if res.Effective.Quantize.MaxSamples == nil || *res.Effective.Quantize.MaxSamples != 0 {
		t.Fatalf("expected explicit max_samples=0 override, got %v", res.Effective.Quantize.MaxSamples)
	}
}

func TestUnknownKeysSchemaMismatchAndSaveRoundTrip(t *testing.T) {
	home := t.TempDir()
	work := t.TempDir()
	wsPath := filepath.Join(work, filepath.FromSlash(RelConfigPath))
	if err := os.MkdirAll(filepath.Dir(wsPath), 0o755); err != nil {
		t.Fatal(err)
	}
	bad := `{
  "config_schema_version": 99,
  "settings": { "theme": "unknown_theme", "future_opt": 123 },
  "extra_root": true
}`
	if err := os.WriteFile(wsPath, []byte(bad), 0o644); err != nil {
		t.Fatal(err)
	}
	res := LoadFromDirs(home, work)
	if len(res.UnknownKeys) != 2 {
		t.Fatalf("expected 2 unknown keys, got %v", res.UnknownKeys)
	}
	if len(res.Warnings) < 4 {
		t.Fatalf("expected schema + unknown + enum warnings, got %v", res.Warnings)
	}
	if res.Effective.Settings.Theme != nil {
		t.Fatalf("expected invalid enum theme ignored, got %v", *res.Effective.Settings.Theme)
	}

	// Save round-trip
	saveDir := t.TempDir()
	savePath := WorkspaceConfigPath(saveDir)
	want := &CompilerConfig{
		Settings: SettingsConfig{
			Language:         strPtr("zh-CN"),
			Theme:            strPtr("high_contrast"),
			MouseSupport:     boolPtr(false),
			ASCIIFallback:    boolPtr(true),
			IgnoreCompatGate: boolPtr(true),
		},
		View: ViewConfig{
			NavigatorPanel: boolPtr(false),
			LogDrawerMode:  strPtr("docked"),
			HomeBanner:     strPtr("text_only"),
		},
		Target: TargetConfig{Backend: strPtr("kv260")},
		Quantize: QuantizeConfig{
			LayoutPreset:     strPtr("2pane"),
			HistogramMode:    strPtr("diff"),
			IncrementalCache: boolPtr(false),
			ImagePreset:      strPtr("yolo"),
			ActivationMethod: strPtr("percentile"),
			Percentile:       floatPtr(99.9),
			WeightMethod:     strPtr("per_channel_mse"),
			MaxSamples:       intPtr(0),
			BiasCorrection:   boolPtr(true),
			CLE:              boolPtr(true),
			Sensitivity:      boolPtr(false),
			RiskThresholds: RiskThresholdsConfig{
				PassSQNRdB:  floatPtr(18),
				WarnSQNRdB:  floatPtr(12),
				PassCosine:  floatPtr(0.99),
				WarnCosine:  floatPtr(0.96),
				WarnClipPct: floatPtr(2.5),
				HighClipPct: floatPtr(9.0),
			},
		},
		Compile: CompileConfig{
			ProfilePolicy:      strPtr("keep_manual"),
			VerifyAfterCompile: boolPtr(true),
		},
	}
	if err := SaveConfig(savePath, want); err != nil {
		t.Fatalf("SaveConfig failed: %v", err)
	}
	rt := LoadFromDirs("", saveDir)
	if len(rt.Warnings) != 0 {
		t.Fatalf("round-trip produced unexpected warnings: %v", rt.Warnings)
	}
	if rt.Effective.Quantize.RiskThresholds.PassSQNRdB == nil || *rt.Effective.Quantize.RiskThresholds.PassSQNRdB != 18 {
		t.Fatalf("round-trip lost pass_sqnr_db: %+v", rt.Effective.Quantize.RiskThresholds)
	}
	if rt.Effective.Compile.ProfilePolicy == nil || *rt.Effective.Compile.ProfilePolicy != "keep_manual" {
		t.Fatalf("round-trip lost profile_policy: %+v", rt.Effective.Compile)
	}
}

func jsonTagName(f reflect.StructField) string {
	tag := f.Tag.Get("json")
	if tag == "" || tag == "-" {
		return ""
	}
	return strings.Split(tag, ",")[0]
}

func checkStructVsSchemaMap(t *testing.T, typ reflect.Type, schema map[string]any, prefix string) {
	t.Helper()
	seen := make(map[string]bool)
	for i := 0; i < typ.NumField(); i++ {
		f := typ.Field(i)
		name := jsonTagName(f)
		if name == "" {
			continue
		}
		full := name
		if prefix != "" {
			full = prefix + "." + name
		}
		seen[name] = true
		sub, ok := schema[name]
		if !ok {
			t.Errorf("DRIFT: struct field %q exists in CompilerConfig but is missing from knownSchemaMap", full)
			continue
		}
		ft := f.Type
		if ft.Kind() == reflect.Ptr {
			ft = ft.Elem()
		}
		if ft.Kind() == reflect.Struct {
			subMap, isMap := sub.(map[string]any)
			if !isMap {
				t.Errorf("DRIFT: %q is struct in Go but not nested map in knownSchemaMap", full)
				continue
			}
			checkStructVsSchemaMap(t, ft, subMap, full)
		} else if sub != nil {
			t.Errorf("DRIFT: leaf field %q should have nil in knownSchemaMap", full)
		}
	}
	for k := range schema {
		if !seen[k] {
			full := k
			if prefix != "" {
				full = prefix + "." + k
			}
			t.Errorf("DRIFT: key %q exists in knownSchemaMap but is missing from CompilerConfig struct", full)
		}
	}
}

func fillAllPointers(v reflect.Value, idx *int) {
	for i := 0; i < v.NumField(); i++ {
		f := v.Field(i)
		if !f.CanSet() {
			continue
		}
		switch f.Kind() {
		case reflect.Struct:
			fillAllPointers(f, idx)
		case reflect.Ptr:
			*idx++
			switch f.Type().Elem().Kind() {
			case reflect.String:
				s := "val"
				f.Set(reflect.ValueOf(&s))
			case reflect.Bool:
				b := (*idx%2 == 0)
				f.Set(reflect.ValueOf(&b))
			case reflect.Int:
				n := *idx
				f.Set(reflect.ValueOf(&n))
			case reflect.Float64:
				fl := float64(*idx) + 0.25
				f.Set(reflect.ValueOf(&fl))
			}
		}
	}
}

func assertAllMerged(t *testing.T, dst, src reflect.Value, prefix string) {
	t.Helper()
	typ := dst.Type()
	for i := 0; i < dst.NumField(); i++ {
		name := jsonTagName(typ.Field(i))
		if name == "" {
			continue
		}
		full := name
		if prefix != "" {
			full = prefix + "." + name
		}
		df, sf := dst.Field(i), src.Field(i)
		if df.Kind() == reflect.Struct {
			assertAllMerged(t, df, sf, full)
			continue
		}
		if df.Kind() == reflect.Ptr {
			if df.IsNil() {
				t.Errorf("DRIFT: mergeConfig forgot field %q (nil after merge)", full)
				continue
			}
			if !reflect.DeepEqual(df.Elem().Interface(), sf.Elem().Interface()) {
				t.Errorf("DRIFT: mergeConfig mismatch on %q: got=%v want=%v", full, df.Elem().Interface(), sf.Elem().Interface())
			}
		}
	}
}

func collectLeafKeys(typ reflect.Type) []string {
	var out []string
	for i := 0; i < typ.NumField(); i++ {
		f := typ.Field(i)
		name := jsonTagName(f)
		if name == "" {
			continue
		}
		ft := f.Type
		if ft.Kind() == reflect.Ptr {
			ft = ft.Elem()
		}
		if ft.Kind() == reflect.Struct {
			out = append(out, collectLeafKeys(ft)...)
		} else {
			out = append(out, name)
		}
	}
	return out
}

func TestConfigSchemaReflectNoDrift(t *testing.T) {
	// 1. Bidirectional equality between CompilerConfig struct tags and knownSchemaMap.
	checkStructVsSchemaMap(t, reflect.TypeOf(CompilerConfig{}), knownSchemaMap, "")

	// 2. Every leaf field must appear in RenderTemplate(nil) and parse with zero warnings.
	tpl := RenderTemplate(nil)
	tplStr := string(tpl)
	for _, key := range collectLeafKeys(reflect.TypeOf(CompilerConfig{})) {
		if !strings.Contains(tplStr, `"`+key+`"`) {
			t.Errorf("DRIFT: config key %q missing from RenderTemplate(nil)", key)
		}
	}
	dir := t.TempDir()
	wsPath := WorkspaceConfigPath(dir)
	if err := workbench.AtomicWriteFile(wsPath, tpl, 0o644); err != nil {
		t.Fatal(err)
	}
	res := LoadFromDirs("", dir)
	if len(res.Warnings) > 0 || len(res.UnknownKeys) > 0 {
		t.Fatalf("DRIFT: RenderTemplate(nil) produced warnings=%v unknown=%v", res.Warnings, res.UnknownKeys)
	}

	// 3. mergeConfig must copy EVERY pointer field in CompilerConfig.
	var src, dst CompilerConfig
	seq := 0
	fillAllPointers(reflect.ValueOf(&src).Elem(), &seq)
	mergeConfig(&dst, &src)
	assertAllMerged(t, reflect.ValueOf(&dst).Elem(), reflect.ValueOf(&src).Elem(), "")
}
