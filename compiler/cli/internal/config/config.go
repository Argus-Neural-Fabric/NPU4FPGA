package config

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/pkg/workbench"
)

// ConfigSchemaVersion is the current persistent configuration schema version.
const ConfigSchemaVersion = 1

// RelConfigPath is the workspace/global relative path to the persistent config file.
const RelConfigPath = ".anf/compiler_cfg.json"

// CompilerConfig holds layered persistent preferences.
// All fields are pointers so JSON null (and "" for strings) means "unset / inherit default",
// while explicit false or 0 overrides defaults.
type CompilerConfig struct {
	ConfigSchemaVersion *int           `json:"config_schema_version"`
	Settings            SettingsConfig `json:"settings"`
	View                ViewConfig     `json:"view"`
	Target              TargetConfig   `json:"target"`
	Quantize            QuantizeConfig `json:"quantize"`
	Compile             CompileConfig  `json:"compile"`
}

// SettingsConfig corresponds to the top-bar Settings menu.
type SettingsConfig struct {
	Language         *string `json:"language"`
	Theme            *string `json:"theme"`
	MouseSupport     *bool   `json:"mouse_support"`
	ASCIIFallback    *bool   `json:"ascii_fallback"`
	IgnoreCompatGate *bool   `json:"ignore_compat_gate"`
	AutoSaveProject  *bool   `json:"auto_save_project"`
	Threads          *int    `json:"threads"`
	OOCParallel      *bool   `json:"ooc_parallel"`
	OOCMemMB         *int    `json:"ooc_mem_mb"`
}

// ViewConfig corresponds to the top-bar View menu and Home banner contextual menu.
type ViewConfig struct {
	NavigatorPanel *bool   `json:"navigator_panel"`
	LogDrawerMode  *string `json:"log_drawer_mode"`
	HomeBanner     *string `json:"home_banner"`
}

// TargetConfig corresponds to the top-bar Target menu.
type TargetConfig struct {
	Backend *string `json:"backend"`
}

// QuantizeConfig corresponds to the Quantize page setup and contextual tools.
type QuantizeConfig struct {
	LayoutPreset     *string              `json:"layout_preset"`
	HistogramMode    *string              `json:"histogram_mode"`
	IncrementalCache *bool                `json:"incremental_cache"`
	ImagePreset      *string              `json:"image_preset"`
	ActivationMethod *string              `json:"activation_method"`
	Percentile       *float64             `json:"percentile"`
	WeightMethod     *string              `json:"weight_method"`
	MaxSamples       *int                 `json:"max_samples"`
	BiasCorrection   *bool                `json:"bias_correction"`
	CLE              *bool                `json:"cle"`
	Sensitivity      *bool                `json:"sensitivity"`
	RiskThresholds   RiskThresholdsConfig `json:"risk_thresholds"`
}

// RiskThresholdsConfig corresponds to the Risk Grading Thresholds modal.
type RiskThresholdsConfig struct {
	PassSQNRdB  *float64 `json:"pass_sqnr_db"`
	WarnSQNRdB  *float64 `json:"warn_sqnr_db"`
	PassCosine  *float64 `json:"pass_cosine"`
	WarnCosine  *float64 `json:"warn_cosine"`
	WarnClipPct *float64 `json:"warn_clip_pct"`
	HighClipPct *float64 `json:"high_clip_pct"`
}

// CompileConfig corresponds to the Compile page and Compile contextual menu.
type CompileConfig struct {
	ProfilePolicy      *string `json:"profile_policy"`
	VerifyAfterCompile *bool   `json:"verify_after_compile"`
}

// LoadResult describes the merged persistent config and any diagnostics.
type LoadResult struct {
	Effective       CompilerConfig
	GlobalPath      string
	GlobalLoaded    bool
	WorkspacePath   string
	WorkspaceLoaded bool
	UnknownKeys     []string
	Warnings        []string
}

// GlobalConfigPath returns ~/.anf/compiler_cfg.json (or empty if home dir unavailable).
func GlobalConfigPath() string {
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return ""
	}
	return filepath.Join(home, filepath.FromSlash(RelConfigPath))
}

// WorkspaceConfigPath returns <workDir>/.anf/compiler_cfg.json.
func WorkspaceConfigPath(workDir string) string {
	if strings.TrimSpace(workDir) == "" {
		return ""
	}
	return filepath.Join(workDir, filepath.FromSlash(RelConfigPath))
}

// LoadDefault loads global (~/.anf/compiler_cfg.json) overlaid by cwd (./.anf/compiler_cfg.json).
func LoadDefault() LoadResult {
	home, _ := os.UserHomeDir()
	wd, _ := os.Getwd()
	return LoadFromDirs(home, wd)
}

// LoadFromDirs loads global config from homeDir and overlays workspace config from workDir.
func LoadFromDirs(homeDir, workDir string) LoadResult {
	res := LoadResult{}
	if homeDir != "" {
		res.GlobalPath = filepath.Join(homeDir, filepath.FromSlash(RelConfigPath))
	}
	if workDir != "" {
		res.WorkspacePath = filepath.Join(workDir, filepath.FromSlash(RelConfigPath))
	}

	unknownSet := map[string]bool{}
	loadOne := func(path string, label string) (*CompilerConfig, bool) {
		if path == "" {
			return nil, false
		}
		raw, err := os.ReadFile(path)
		if err != nil {
			if !errors.Is(err, os.ErrNotExist) {
				res.Warnings = append(res.Warnings, fmt.Sprintf("%s config read error (%s): %v", label, path, err))
			}
			return nil, false
		}
		stripped := workbench.StripJSONC(raw)
		if len(bytes.TrimSpace(stripped)) == 0 {
			res.Warnings = append(res.Warnings, fmt.Sprintf("%s config is empty (%s)", label, path))
			return nil, false
		}

		var rawMap map[string]any
		if err := json.Unmarshal(stripped, &rawMap); err != nil {
			res.Warnings = append(res.Warnings, fmt.Sprintf("%s config JSONC parse error (%s): %v", label, path, err))
			return nil, false
		}
		for _, k := range findUnknownKeys(rawMap, knownSchemaMap, "") {
			unknownSet[k] = true
			res.Warnings = append(res.Warnings, fmt.Sprintf("%s config unknown key %q (%s)", label, k, path))
		}

		var cfg CompilerConfig
		if err := json.Unmarshal(stripped, &cfg); err != nil {
			res.Warnings = append(res.Warnings, fmt.Sprintf("%s config decode error (%s): %v", label, path, err))
			return nil, false
		}
		if cfg.ConfigSchemaVersion != nil && *cfg.ConfigSchemaVersion != ConfigSchemaVersion {
			res.Warnings = append(res.Warnings, fmt.Sprintf(
				"%s config schema version mismatch (%s): got v%d, expected v%d — unknown/changed keys may behave unexpectedly",
				label, path, *cfg.ConfigSchemaVersion, ConfigSchemaVersion))
		}
		validateConfig(&cfg, label, path, &res.Warnings)
		return &cfg, true
	}

	// Avoid loading the exact same file twice if workDir == homeDir (handles symlinks / case-insensitive FS).
	sameFile := res.GlobalPath != "" && res.WorkspacePath != "" &&
		filepath.Clean(res.GlobalPath) == filepath.Clean(res.WorkspacePath)
	if !sameFile && res.GlobalPath != "" && res.WorkspacePath != "" {
		if gi, gerr := os.Stat(res.GlobalPath); gerr == nil {
			if wi, werr := os.Stat(res.WorkspacePath); werr == nil && os.SameFile(gi, wi) {
				sameFile = true
			}
		}
	}

	if !sameFile {
		if gcfg, ok := loadOne(res.GlobalPath, "global"); ok {
			res.GlobalLoaded = true
			mergeConfig(&res.Effective, gcfg)
		}
	}
	if wcfg, ok := loadOne(res.WorkspacePath, "workspace"); ok {
		res.WorkspaceLoaded = true
		mergeConfig(&res.Effective, wcfg)
	}

	for k := range unknownSet {
		res.UnknownKeys = append(res.UnknownKeys, k)
	}
	sort.Strings(res.UnknownKeys)
	return res
}

var knownSchemaMap = map[string]any{
	"config_schema_version": nil,
	"settings": map[string]any{
		"language":           nil,
		"theme":              nil,
		"mouse_support":      nil,
		"ascii_fallback":     nil,
		"ignore_compat_gate": nil,
		"auto_save_project":  nil,
		"threads":            nil,
		"ooc_parallel":       nil,
		"ooc_mem_mb":         nil,
	},
	"view": map[string]any{
		"navigator_panel": nil,
		"log_drawer_mode": nil,
		"home_banner":     nil,
	},
	"target": map[string]any{
		"backend": nil,
	},
	"quantize": map[string]any{
		"layout_preset":     nil,
		"histogram_mode":    nil,
		"incremental_cache": nil,
		"image_preset":      nil,
		"activation_method": nil,
		"percentile":        nil,
		"weight_method":     nil,
		"max_samples":       nil,
		"bias_correction":   nil,
		"cle":               nil,
		"sensitivity":       nil,
		"risk_thresholds": map[string]any{
			"pass_sqnr_db":  nil,
			"warn_sqnr_db":  nil,
			"pass_cosine":   nil,
			"warn_cosine":   nil,
			"warn_clip_pct": nil,
			"high_clip_pct": nil,
		},
	},
	"compile": map[string]any{
		"profile_policy":       nil,
		"verify_after_compile": nil,
	},
}

func findUnknownKeys(raw map[string]any, schema map[string]any, prefix string) []string {
	var out []string
	for k, v := range raw {
		full := k
		if prefix != "" {
			full = prefix + "." + k
		}
		subSchema, ok := schema[k]
		if !ok {
			out = append(out, full)
			continue
		}
		if sm, isObj := subSchema.(map[string]any); isObj {
			if vm, vIsObj := v.(map[string]any); vIsObj {
				out = append(out, findUnknownKeys(vm, sm, full)...)
			}
		}
	}
	sort.Strings(out)
	return out
}

func checkEnum(ptr **string, field string, allowed []string, label, path string, warnings *[]string) {
	if *ptr == nil {
		return
	}
	val := strings.TrimSpace(**ptr)
	if val == "" {
		*ptr = nil
		return
	}
	for _, a := range allowed {
		if val == a {
			return
		}
	}
	*warnings = append(*warnings, fmt.Sprintf("%s config invalid %s=%q (%s); allowed: %s (ignored)",
		label, field, val, path, strings.Join(allowed, "|")))
	*ptr = nil
}

func validateConfig(cfg *CompilerConfig, label, path string, warnings *[]string) {
	var themeIDs []string
	for _, th := range workbench.Themes() {
		themeIDs = append(themeIDs, th.ID)
	}
	checkEnum(&cfg.Settings.Theme, "settings.theme", themeIDs, label, path, warnings)
	checkEnum(&cfg.View.LogDrawerMode, "view.log_drawer_mode", []string{"hidden", "collapsed", "docked", "expanded"}, label, path, warnings)
	checkEnum(&cfg.View.HomeBanner, "view.home_banner", []string{"icon_and_text", "text_only", "off"}, label, path, warnings)
	checkEnum(&cfg.Quantize.LayoutPreset, "quantize.layout_preset", []string{"4pane", "3pane", "2pane"}, label, path, warnings)
	checkEnum(&cfg.Quantize.HistogramMode, "quantize.histogram_mode", []string{"log", "diff", "linear"}, label, path, warnings)
	checkEnum(&cfg.Quantize.ImagePreset, "quantize.image_preset", []string{"auto", "yolo", "imagenet", "raw-01", "custom"}, label, path, warnings)
	checkEnum(&cfg.Quantize.ActivationMethod, "quantize.activation_method", []string{"minmax", "percentile", "entropy", "mse"}, label, path, warnings)
	checkEnum(&cfg.Quantize.WeightMethod, "quantize.weight_method", []string{"per_channel_minmax", "per_channel_mse"}, label, path, warnings)
	checkEnum(&cfg.Compile.ProfilePolicy, "compile.profile_policy", []string{"auto_latest", "keep_manual"}, label, path, warnings)

	// Normalize empty strings to nil so "" acts identically to null ("inherit default").
	normStr := func(p **string) {
		if *p != nil && strings.TrimSpace(**p) == "" {
			*p = nil
		}
	}
	normStr(&cfg.Settings.Language)
	normStr(&cfg.Target.Backend)

	if cfg.Quantize.Percentile != nil && (*cfg.Quantize.Percentile <= 50 || *cfg.Quantize.Percentile > 100) {
		*warnings = append(*warnings, fmt.Sprintf("%s config invalid quantize.percentile=%v (%s); must be in (50, 100] (ignored)", label, *cfg.Quantize.Percentile, path))
		cfg.Quantize.Percentile = nil
	}
	if cfg.Quantize.MaxSamples != nil && *cfg.Quantize.MaxSamples < 0 {
		*warnings = append(*warnings, fmt.Sprintf("%s config invalid quantize.max_samples=%d (%s); must be >= 0 (ignored)", label, *cfg.Quantize.MaxSamples, path))
		cfg.Quantize.MaxSamples = nil
	}
	if cfg.Settings.Threads != nil && (*cfg.Settings.Threads < 0 || *cfg.Settings.Threads > 32) {
		*warnings = append(*warnings, fmt.Sprintf("%s config invalid settings.threads=%d (%s); must be in [0, 32] (ignored)", label, *cfg.Settings.Threads, path))
		cfg.Settings.Threads = nil
	}
	if cfg.Settings.OOCMemMB != nil && *cfg.Settings.OOCMemMB != 0 && (*cfg.Settings.OOCMemMB < 64 || *cfg.Settings.OOCMemMB > 8192) {
		*warnings = append(*warnings, fmt.Sprintf("%s config invalid settings.ooc_mem_mb=%d (%s); must be 0 or in [64, 8192] (ignored)", label, *cfg.Settings.OOCMemMB, path))
		cfg.Settings.OOCMemMB = nil
	}
	rt := &cfg.Quantize.RiskThresholds
	if rt.PassSQNRdB != nil && rt.WarnSQNRdB != nil && *rt.PassSQNRdB < *rt.WarnSQNRdB {
		*warnings = append(*warnings, fmt.Sprintf("%s config invalid quantize.risk_thresholds: pass_sqnr_db (%v) < warn_sqnr_db (%v) (ignored)", label, *rt.PassSQNRdB, *rt.WarnSQNRdB))
		rt.PassSQNRdB = nil
		rt.WarnSQNRdB = nil
	}
	if rt.PassCosine != nil && (*rt.PassCosine < -1 || *rt.PassCosine > 1) {
		*warnings = append(*warnings, fmt.Sprintf("%s config invalid quantize.risk_thresholds.pass_cosine=%v (ignored)", label, *rt.PassCosine))
		rt.PassCosine = nil
	}
	if rt.WarnCosine != nil && (*rt.WarnCosine < -1 || *rt.WarnCosine > 1) {
		*warnings = append(*warnings, fmt.Sprintf("%s config invalid quantize.risk_thresholds.warn_cosine=%v (ignored)", label, *rt.WarnCosine))
		rt.WarnCosine = nil
	}
	if rt.PassCosine != nil && rt.WarnCosine != nil && *rt.PassCosine < *rt.WarnCosine {
		*warnings = append(*warnings, fmt.Sprintf("%s config invalid quantize.risk_thresholds: pass_cosine (%v) < warn_cosine (%v) (ignored)", label, *rt.PassCosine, *rt.WarnCosine))
		rt.PassCosine = nil
		rt.WarnCosine = nil
	}
	if rt.WarnClipPct != nil && rt.HighClipPct != nil && *rt.WarnClipPct > *rt.HighClipPct {
		*warnings = append(*warnings, fmt.Sprintf("%s config invalid quantize.risk_thresholds: warn_clip_pct (%v) > high_clip_pct (%v) (ignored)", label, *rt.WarnClipPct, *rt.HighClipPct))
		rt.WarnClipPct = nil
		rt.HighClipPct = nil
	}
}

func mergeStr(dst **string, src *string) {
	if src != nil && strings.TrimSpace(*src) != "" {
		v := strings.TrimSpace(*src)
		*dst = &v
	}
}
func mergeBool(dst **bool, src *bool) {
	if src != nil {
		v := *src
		*dst = &v
	}
}
func mergeInt(dst **int, src *int) {
	if src != nil {
		v := *src
		*dst = &v
	}
}
func mergeFloat(dst **float64, src *float64) {
	if src != nil {
		v := *src
		*dst = &v
	}
}

func mergeConfig(dst *CompilerConfig, src *CompilerConfig) {
	mergeInt(&dst.ConfigSchemaVersion, src.ConfigSchemaVersion)

	mergeStr(&dst.Settings.Language, src.Settings.Language)
	mergeStr(&dst.Settings.Theme, src.Settings.Theme)
	mergeBool(&dst.Settings.MouseSupport, src.Settings.MouseSupport)
	mergeBool(&dst.Settings.ASCIIFallback, src.Settings.ASCIIFallback)
	mergeBool(&dst.Settings.IgnoreCompatGate, src.Settings.IgnoreCompatGate)
	mergeBool(&dst.Settings.AutoSaveProject, src.Settings.AutoSaveProject)
	mergeInt(&dst.Settings.Threads, src.Settings.Threads)
	mergeBool(&dst.Settings.OOCParallel, src.Settings.OOCParallel)
	mergeInt(&dst.Settings.OOCMemMB, src.Settings.OOCMemMB)

	mergeBool(&dst.View.NavigatorPanel, src.View.NavigatorPanel)
	mergeStr(&dst.View.LogDrawerMode, src.View.LogDrawerMode)
	mergeStr(&dst.View.HomeBanner, src.View.HomeBanner)

	mergeStr(&dst.Target.Backend, src.Target.Backend)

	mergeStr(&dst.Quantize.LayoutPreset, src.Quantize.LayoutPreset)
	mergeStr(&dst.Quantize.HistogramMode, src.Quantize.HistogramMode)
	mergeBool(&dst.Quantize.IncrementalCache, src.Quantize.IncrementalCache)
	mergeStr(&dst.Quantize.ImagePreset, src.Quantize.ImagePreset)
	mergeStr(&dst.Quantize.ActivationMethod, src.Quantize.ActivationMethod)
	mergeFloat(&dst.Quantize.Percentile, src.Quantize.Percentile)
	mergeStr(&dst.Quantize.WeightMethod, src.Quantize.WeightMethod)
	mergeInt(&dst.Quantize.MaxSamples, src.Quantize.MaxSamples)
	mergeBool(&dst.Quantize.BiasCorrection, src.Quantize.BiasCorrection)
	mergeBool(&dst.Quantize.CLE, src.Quantize.CLE)
	mergeBool(&dst.Quantize.Sensitivity, src.Quantize.Sensitivity)

	mergeFloat(&dst.Quantize.RiskThresholds.PassSQNRdB, src.Quantize.RiskThresholds.PassSQNRdB)
	mergeFloat(&dst.Quantize.RiskThresholds.WarnSQNRdB, src.Quantize.RiskThresholds.WarnSQNRdB)
	mergeFloat(&dst.Quantize.RiskThresholds.PassCosine, src.Quantize.RiskThresholds.PassCosine)
	mergeFloat(&dst.Quantize.RiskThresholds.WarnCosine, src.Quantize.RiskThresholds.WarnCosine)
	mergeFloat(&dst.Quantize.RiskThresholds.WarnClipPct, src.Quantize.RiskThresholds.WarnClipPct)
	mergeFloat(&dst.Quantize.RiskThresholds.HighClipPct, src.Quantize.RiskThresholds.HighClipPct)

	mergeStr(&dst.Compile.ProfilePolicy, src.Compile.ProfilePolicy)
	mergeBool(&dst.Compile.VerifyAfterCompile, src.Compile.VerifyAfterCompile)
}

func fmtStr(p *string) string {
	if p == nil || strings.TrimSpace(*p) == "" {
		return "null"
	}
	b, _ := json.Marshal(strings.TrimSpace(*p))
	return string(b)
}
func fmtBool(p *bool) string {
	if p == nil {
		return "null"
	}
	if *p {
		return "true"
	}
	return "false"
}
func fmtInt(p *int) string {
	if p == nil {
		return "null"
	}
	return strconv.Itoa(*p)
}
func fmtFloat(p *float64) string {
	if p == nil {
		return "null"
	}
	return strconv.FormatFloat(*p, 'g', -1, 64)
}

// RenderTemplate emits a self-documented JSONC config containing all keys.
// When cfg is nil, every configurable key is rendered as null (inherit default).
func RenderTemplate(cfg *CompilerConfig) []byte {
	var c CompilerConfig
	if cfg != nil {
		c = *cfg
	}
	ver := ConfigSchemaVersion
	if c.ConfigSchemaVersion != nil && *c.ConfigSchemaVersion > 0 {
		ver = *c.ConfigSchemaVersion
	}

	var b strings.Builder
	b.WriteString("// ANF Compiler persistent configuration (JSONC: supports // comments and trailing commas)\n")
	b.WriteString("// Priority: Builtin Defaults < ~/.anf/compiler_cfg.json < ./.anf/compiler_cfg.json < CLI flags\n")
	b.WriteString("// Leave a value as null (or \"\" for strings) to keep the default / inherited value.\n")
	b.WriteString("{\n")
	fmt.Fprintf(&b, "  \"config_schema_version\": %d, // 配置文件架构版本 (当前: %d)\n\n", ver, ConfigSchemaVersion)

	b.WriteString("  // 设置 (Settings)\n")
	b.WriteString("  \"settings\": {\n")
	fmt.Fprintf(&b, "    \"language\": %s,           // 界面语言 (language): \"zh-CN\" | \"en-US\"\n", fmtStr(c.Settings.Language))
	fmt.Fprintf(&b, "    \"theme\": %s,              // 配色主题 (theme): \"slate_cyan\" | \"tokyo_night\" | \"cyberpunk\" | \"macaron\" | \"terminal_native\" | \"high_contrast\"\n", fmtStr(c.Settings.Theme))
	fmt.Fprintf(&b, "    \"mouse_support\": %s,      // 鼠标支持 (mouse support): true | false\n", fmtBool(c.Settings.MouseSupport))
	fmt.Fprintf(&b, "    \"ascii_fallback\": %s,     // ASCII 兼容模式 (ascii fallback): true | false\n", fmtBool(c.Settings.ASCIIFallback))
	fmt.Fprintf(&b, "    \"ignore_compat_gate\": %s, // 忽略兼容门禁 (ignore compat gate): true | false\n", fmtBool(c.Settings.IgnoreCompatGate))
	fmt.Fprintf(&b, "    \"auto_save_project\": %s,  // 自动保存工程 (auto-save project): true | false\n", fmtBool(c.Settings.AutoSaveProject))
	fmt.Fprintf(&b, "    \"threads\": %s,            // CPU 并行线程数 (threads): 0=自动 | 1..32\n", fmtInt(c.Settings.Threads))
	fmt.Fprintf(&b, "    \"ooc_parallel\": %s,       // OOC 多核并行 (OOC parallel, 敏感度/多样本/求解器): true | false (默认 true)\n", fmtBool(c.Settings.OOCParallel))
	fmt.Fprintf(&b, "    \"ooc_mem_mb\": %s          // OOC 内存上限 MB (OOC memory cap): 0=默认 512 | 64..8192\n", fmtInt(c.Settings.OOCMemMB))
	b.WriteString("  },\n\n")

	b.WriteString("  // 视图 (View) & 首页横幅 (Home Banner)\n")
	b.WriteString("  \"view\": {\n")
	fmt.Fprintf(&b, "    \"navigator_panel\": %s,    // 左侧导航栏 (navigator panel): true | false\n", fmtBool(c.View.NavigatorPanel))
	fmt.Fprintf(&b, "    \"log_drawer_mode\": %s,    // 日志抽屉模式 (log drawer mode): \"hidden\" | \"collapsed\" | \"docked\" | \"expanded\"\n", fmtStr(c.View.LogDrawerMode))
	fmt.Fprintf(&b, "    \"home_banner\": %s         // 首页横幅 (Home Banner): \"icon_and_text\" | \"text_only\" | \"off\"\n", fmtStr(c.View.HomeBanner))
	b.WriteString("  },\n\n")

	b.WriteString("  // 目标 (Target)\n")
	b.WriteString("  \"target\": {\n")
	fmt.Fprintf(&b, "    \"backend\": %s             // 目标硬件后端 (target): \"kv260\"\n", fmtStr(c.Target.Backend))
	b.WriteString("  },\n\n")

	b.WriteString("  // 量化校准 (Quantize)\n")
	b.WriteString("  \"quantize\": {\n")
	fmt.Fprintf(&b, "    \"layout_preset\": %s,      // 窗格布局预设 (layout): \"4pane\" | \"3pane\" | \"2pane\"\n", fmtStr(c.Quantize.LayoutPreset))
	fmt.Fprintf(&b, "    \"histogram_mode\": %s,     // 直方图比例 (histogram mode): \"log\" | \"diff\" | \"linear\"\n", fmtStr(c.Quantize.HistogramMode))
	fmt.Fprintf(&b, "    \"incremental_cache\": %s,  // 增量量化缓存 (incremental cache): true | false\n", fmtBool(c.Quantize.IncrementalCache))
	fmt.Fprintf(&b, "    \"image_preset\": %s,       // 图像预处理预设 (preset): \"auto\" | \"yolo\" | \"imagenet\" | \"raw-01\" | \"custom\"\n", fmtStr(c.Quantize.ImagePreset))
	fmt.Fprintf(&b, "    \"activation_method\": %s,  // 激活校准算法 (method): \"minmax\" | \"percentile\" | \"entropy\" | \"mse\"\n", fmtStr(c.Quantize.ActivationMethod))
	fmt.Fprintf(&b, "    \"percentile\": %s,         // 截断百分位 (percentile): (50, 100], 例如 99.99\n", fmtFloat(c.Quantize.Percentile))
	fmt.Fprintf(&b, "    \"weight_method\": %s,      // 权重量化算法 (weight_method): \"per_channel_minmax\" | \"per_channel_mse\"\n", fmtStr(c.Quantize.WeightMethod))
	fmt.Fprintf(&b, "    \"max_samples\": %s,        // 最大样本数 (max_samples): >= 0 (0 表示全部)\n", fmtInt(c.Quantize.MaxSamples))
	fmt.Fprintf(&b, "    \"bias_correction\": %s,    // 逐通道偏差校正 (bias correction): true | false\n", fmtBool(c.Quantize.BiasCorrection))
	fmt.Fprintf(&b, "    \"cle\": %s,                // 跨层权重均衡 (CLE): true | false\n", fmtBool(c.Quantize.CLE))
	fmt.Fprintf(&b, "    \"sensitivity\": %s,        // 敏感度隔离扫描 (sensitivity): true | false\n", fmtBool(c.Quantize.Sensitivity))
	b.WriteString("    // 风险分级阈值 (Risk Thresholds)\n")
	b.WriteString("    \"risk_thresholds\": {\n")
	fmt.Fprintf(&b, "      \"pass_sqnr_db\": %s,     // 正常 SQNR >= (dB) (PASS)\n", fmtFloat(c.Quantize.RiskThresholds.PassSQNRdB))
	fmt.Fprintf(&b, "      \"warn_sqnr_db\": %s,     // 告警 SQNR >= (dB) (WARN)\n", fmtFloat(c.Quantize.RiskThresholds.WarnSQNRdB))
	fmt.Fprintf(&b, "      \"pass_cosine\": %s,      // 正常 Cosine >= (PASS)\n", fmtFloat(c.Quantize.RiskThresholds.PassCosine))
	fmt.Fprintf(&b, "      \"warn_cosine\": %s,      // 告警 Cosine >= (WARN)\n", fmtFloat(c.Quantize.RiskThresholds.WarnCosine))
	fmt.Fprintf(&b, "      \"warn_clip_pct\": %s,    // 告警 Clip <= (%%) (WARN)\n", fmtFloat(c.Quantize.RiskThresholds.WarnClipPct))
	fmt.Fprintf(&b, "      \"high_clip_pct\": %s     // 高危 Clip > (%%) (HIGH)\n", fmtFloat(c.Quantize.RiskThresholds.HighClipPct))
	b.WriteString("    }\n")
	b.WriteString("  },\n\n")

	b.WriteString("  // 编译部署 (Compile)\n")
	b.WriteString("  \"compile\": {\n")
	fmt.Fprintf(&b, "    \"profile_policy\": %s,       // 量化档案绑定策略 (profile policy): \"auto_latest\" | \"keep_manual\"\n", fmtStr(c.Compile.ProfilePolicy))
	fmt.Fprintf(&b, "    \"verify_after_compile\": %s  // 编译后 VM 校验 (verify): true | false\n", fmtBool(c.Compile.VerifyAfterCompile))
	b.WriteString("  }\n")
	b.WriteString("}\n")
	return []byte(b.String())
}

// EnsureTemplateFile creates path with the full null JSONC template if it does not already exist.
func EnsureTemplateFile(path string) (created bool, err error) {
	if _, statErr := os.Stat(path); statErr == nil {
		return false, nil
	} else if !errors.Is(statErr, os.ErrNotExist) {
		return false, statErr
	}
	if err := workbench.AtomicWriteFile(path, RenderTemplate(nil), 0o644); err != nil {
		return false, err
	}
	return true, nil
}

// SaveConfig writes cfg as a documented JSONC file atomically.
func SaveConfig(path string, cfg *CompilerConfig) error {
	return workbench.AtomicWriteFile(path, RenderTemplate(cfg), 0o644)
}
