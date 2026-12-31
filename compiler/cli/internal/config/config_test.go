package config

import (
	"encoding/json"
	"os"
	"path/filepath"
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
