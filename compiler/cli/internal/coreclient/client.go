package coreclient

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
)

// Client invokes the standalone native compiler core (anf-cc) via JSON/NDJSON subprocess protocol (zero CGO).
type Client struct {
	CoreBin     string
	Threads     int  // 0 = auto / inherit env unless ThreadsSet; 1..32 = explicit ANF_THREADS
	ThreadsSet  bool // true when Threads was explicitly configured (config or CLI/TUI)
	OOCDisabled bool // true = explicit ANF_OOC=0
	OOCSet      bool // true when OOCDisabled was explicitly configured (config or CLI/TUI); false preserves host ANF_OOC
	OOCMemMB    int  // 0 = default (512 MB); 64..8192 = explicit ANF_OOC_MEM_MB
	OOCMemSet   bool // true when OOCMemMB was explicitly configured
}

func (c *Client) applyEnv(cmd *exec.Cmd) {
	if c == nil {
		return
	}
	stripThreads := c.ThreadsSet || c.Threads > 0
	stripOOC := c.OOCSet || c.OOCDisabled
	stripOOCMem := c.OOCMemSet || (c.OOCMemMB >= 64 && c.OOCMemMB <= 8192)
	base := os.Environ()
	env := make([]string, 0, len(base)+3)
	for _, kv := range base {
		if stripThreads && strings.HasPrefix(kv, "ANF_THREADS=") {
			continue
		}
		if stripOOC && strings.HasPrefix(kv, "ANF_OOC=") {
			continue
		}
		if stripOOCMem && strings.HasPrefix(kv, "ANF_OOC_MEM_MB=") {
			continue
		}
		env = append(env, kv)
	}
	if stripThreads && c.Threads > 0 {
		env = append(env, fmt.Sprintf("ANF_THREADS=%d", c.Threads))
	}
	if stripOOC {
		if c.OOCDisabled {
			env = append(env, "ANF_OOC=0")
		} else {
			env = append(env, "ANF_OOC=1")
		}
	}
	if stripOOCMem && c.OOCMemMB >= 64 && c.OOCMemMB <= 8192 {
		env = append(env, fmt.Sprintf("ANF_OOC_MEM_MB=%d", c.OOCMemMB))
	}
	cmd.Env = env
}

// SchemaDocument mirrors `anf-cc targets --json`.
type SchemaDocument struct {
	SchemaVersion             int            `json:"schema_version"`
	BundleSchemaVersion       int            `json:"bundle_schema_version,omitempty"`
	QuantProfileSchemaVersion int            `json:"quant_profile_schema_version,omitempty"`
	QuantReportSchemaVersion  int            `json:"quant_report_schema_version,omitempty"`
	CoreVersion               string         `json:"core_version"`
	ISA                 string         `json:"isa,omitempty"`
	ISAMajor            int            `json:"isa_major,omitempty"`
	ISAMinor            int            `json:"isa_minor,omitempty"`
	MinHWABI            string         `json:"min_hw_abi,omitempty"`
	MaxHWABI            string         `json:"max_hw_abi,omitempty"`
	Targets             []TargetSchema `json:"targets"`
}

// TargetSchema describes a hardware target backend and its dynamic parameter schema.
type TargetSchema struct {
	ID             string           `json:"id"`
	DisplayName    string           `json:"display_name"`
	ISA            string           `json:"isa"`
	MinHWVersion   string           `json:"min_hw_version"`
	ArchVersion    string           `json:"arch_version"`
	DefaultFreqMHz float64          `json:"default_freq_mhz"`
	LUTPageLimit   int              `json:"lut_page_limit"`
	URAMTotal      int              `json:"uram_total"`
	MemoryBanks    []MemoryBankSpec `json:"memory_banks"`
	SupportedOps   []string         `json:"supported_ops"`
	Params         []ParamSchema    `json:"params"`
}

// MemoryBankSpec describes an on-chip memory bank for frontend gauges.
type MemoryBankSpec struct {
	ID            string `json:"id"`
	LabelKey      string `json:"label_key"`
	DefaultLabel  string `json:"default_label"`
	CapacityBytes uint64 `json:"capacity_bytes"`
	ColorHint     string `json:"color_hint"`
}

// ParamChoice represents an enum choice.
type ParamChoice struct {
	Value    string `json:"value"`
	LabelKey string `json:"label_key"`
}

// ParamSchema self-describes a configurable backend parameter.
type ParamSchema struct {
	ID           string        `json:"id"`
	Type         string        `json:"type"` // bool, enum, number, path
	GroupKey     string        `json:"group_key"`
	LabelKey     string        `json:"label_key"`
	DescKey      string        `json:"desc_key"`
	DefaultLabel string        `json:"default_label"`
	DefaultDesc  string        `json:"default_desc"`
	Default      any           `json:"default"`
	Min          *float64      `json:"min,omitempty"`
	Max          *float64      `json:"max,omitempty"`
	Step         *float64      `json:"step,omitempty"`
	Choices      []ParamChoice `json:"choices,omitempty"`
	Advanced     bool          `json:"advanced"`
}

// CoreEvent represents a single NDJSON event emitted by `anf-cc compile --json-events`.
type CoreEvent struct {
	Event    string         `json:"event"` // progress, result, error
	Stage    string         `json:"stage,omitempty"`
	Percent  int            `json:"percent,omitempty"`
	I18nKey  string         `json:"i18n_key,omitempty"`
	Code     string           `json:"code,omitempty"`
	Message  string           `json:"message,omitempty"`
	Issues   []map[string]any `json:"issues,omitempty"`
	Raw      map[string]any   `json:"-"`
	Bundle   string           `json:"bundle_dir,omitempty"`
	OK       bool             `json:"ok,omitempty"`
	Manifest map[string]any   `json:"manifest,omitempty"`
	Analysis map[string]any   `json:"analysis,omitempty"`
	Verify   map[string]any   `json:"verify,omitempty"`
}

// CoreError carries structured diagnostic details and optional node-level issues from anf-cc.
type CoreError struct {
	Code    string
	Message string
	Issues  []map[string]any
}

func (e *CoreError) Error() string {
	return fmt.Sprintf("[%s] %s", e.Code, e.Message)
}

// QuantizeRequest holds a quantization / calibration request for `anf-cc quantize`.
type QuantizeRequest struct {
	ONNXPath        string   `json:"onnx_path"`
	OutDir          string   `json:"out_dir"`
	Pipeline        string   `json:"pipeline,omitempty"`
	CalibPath       string   `json:"calib_path,omitempty"`
	Method          string   `json:"method,omitempty"`
	Percentile      float64  `json:"percentile,omitempty"`
	WeightMethod    string   `json:"weight_method,omitempty"`
	MaxSamples      int      `json:"max_samples,omitempty"`
	HistBins        int      `json:"hist_bins,omitempty"`
	ProfilePath     string   `json:"profile_path,omitempty"`
	BiasCorrection  bool     `json:"bias_correction,omitempty"`
	CLE             bool     `json:"cle,omitempty"`
	Sensitivity     bool     `json:"sensitivity,omitempty"`
	SensitivityTopK int      `json:"sensitivity_top_k,omitempty"`
	DumpOutputsPath string   `json:"dump_outputs_path,omitempty"`
	CacheDir        string   `json:"cache_dir,omitempty"`
	NoCache         bool     `json:"no_cache,omitempty"`
	LayerOverrides  []string `json:"layer_overrides,omitempty"`
}

// CompileRequest holds a dynamic schema-driven compilation request.
type CompileRequest struct {
	Target       string         `json:"target"`
	ONNXPath     string         `json:"onnx_path"`
	OutDir       string         `json:"out_dir"`
	Params       map[string]any `json:"params"`
	IgnoreCompat bool           `json:"ignore_compat,omitempty"`
}

// DiscoverCoreBin locates anf-cc / anf-cc.exe via explicit flag -> env -> sibling/build dirs -> PATH.
func DiscoverCoreBin(explicit string) (string, error) {
	if explicit != "" {
		if abs, err := filepath.Abs(explicit); err == nil {
			if st, err := os.Stat(abs); err == nil && !st.IsDir() {
				return abs, nil
			}
		}
		if st, err := os.Stat(explicit); err == nil && !st.IsDir() {
			return explicit, nil
		}
		return "", fmt.Errorf("explicit core binary not found: %s", explicit)
	}
	if env := os.Getenv("ANF_CORE_BIN"); env != "" {
		if st, err := os.Stat(env); err == nil && !st.IsDir() {
			return env, nil
		}
	}
	name := "anf-cc"
	if runtime.GOOS == "windows" {
		name = "anf-cc.exe"
	}
	if exe, err := os.Executable(); err == nil {
		dir := filepath.Dir(exe)
		candidates := []string{
			filepath.Join(dir, name),
			filepath.Join(dir, "..", "core", "build", name),
			filepath.Join(dir, "..", "core", "build", "Release", name),
		}
		for _, c := range candidates {
			if st, err := os.Stat(c); err == nil && !st.IsDir() {
				if abs, err := filepath.Abs(c); err == nil {
					return abs, nil
				}
				return c, nil
			}
		}
	}
	cwdCandidates := []string{
		filepath.Join("..", "core", "build", name),
		filepath.Join("core", "build", name),
		filepath.Join(".", name),
	}
	for _, c := range cwdCandidates {
		if st, err := os.Stat(c); err == nil && !st.IsDir() {
			if abs, err := filepath.Abs(c); err == nil {
				return abs, nil
			}
			return c, nil
		}
	}
	if p, err := exec.LookPath(name); err == nil {
		return p, nil
	}
	return "", errors.New("anf-cc not found")
}

// NewClient constructs a Client using DiscoverCoreBin.
func NewClient(explicit string) (*Client, error) {
	bin, err := DiscoverCoreBin(explicit)
	if err != nil {
		return nil, err
	}
	return &Client{CoreBin: bin}, nil
}

// SanitizeInputPath strips NUL/control characters, BOM/BiDi marks, surrounding
// whitespace, and matching surrounding quotes (e.g. Windows "Copy as path").
func SanitizeInputPath(s string) string {
	cleaned := sanitizeArg(s)
	cleaned = strings.TrimSpace(cleaned)
	if len(cleaned) >= 2 {
		first, last := cleaned[0], cleaned[len(cleaned)-1]
		if (first == '"' && last == '"') || (first == '\'' && last == '\'') {
			cleaned = strings.TrimSpace(cleaned[1 : len(cleaned)-1])
		}
	}
	return cleaned
}

// sanitizeArg strips NUL, ASCII control characters, and Unicode BOM/directional marks
// that cause CreateProcess on Windows to fail with "fork/exec ...: invalid argument".
func sanitizeArg(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for _, r := range s {
		if r < 0x20 || r == 0x7f {
			continue
		}
		if r == '\ufeff' || r == '\u200e' || r == '\u200f' ||
			(r >= '\u202a' && r <= '\u202e') || (r >= '\u2066' && r <= '\u2069') {
			continue
		}
		b.WriteRune(r)
	}
	return b.String()
}

func (c *Client) runJSON(ctx context.Context, args ...string) ([]byte, error) {
	safeArgs := make([]string, len(args))
	for i, a := range args {
		safeArgs[i] = sanitizeArg(a)
	}
	cmd := exec.CommandContext(ctx, c.CoreBin, safeArgs...)
	c.applyEnv(cmd)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()
	if err != nil {
		if stdout.Len() > 0 {
			return stdout.Bytes(), fmt.Errorf("anf-cc failed (%s): %w: %s", c.CoreBin, err, strings.TrimSpace(stdout.String()))
		}
		if stderr.Len() > 0 {
			return nil, fmt.Errorf("anf-cc failed (%s): %w: %s", c.CoreBin, err, strings.TrimSpace(stderr.String()))
		}
		return nil, fmt.Errorf("anf-cc failed (%s): %w", c.CoreBin, err)
	}
	return stdout.Bytes(), nil
}

// GetTargets fetches the self-describing backend & parameter schema from anf-cc.
func (c *Client) GetTargets(ctx context.Context) (*SchemaDocument, error) {
	raw, err := c.runJSON(ctx, "targets", "--json")
	if err != nil {
		return nil, err
	}
	var doc SchemaDocument
	if err := json.Unmarshal(raw, &doc); err != nil {
		return nil, fmt.Errorf("invalid targets schema JSON: %w", err)
	}
	return &doc, nil
}

// InspectModel runs `anf-cc inspect`.
func (c *Client) InspectModel(ctx context.Context, onnxPath string) (map[string]any, error) {
	raw, err := c.runJSON(ctx, "inspect", "--onnx", SanitizeInputPath(onnxPath), "--json")
	if err != nil {
		return nil, err
	}
	var out map[string]any
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// AnalyzeBundle runs `anf-cc analyze`.
func (c *Client) AnalyzeBundle(ctx context.Context, bundleDir string, freqMHz float64) (map[string]any, error) {
	args := []string{"analyze", "--bundle", SanitizeInputPath(bundleDir), "--json"}
	if freqMHz > 0 {
		args = append(args, "--freq", strconv.FormatFloat(freqMHz, 'f', -1, 64))
	}
	raw, err := c.runJSON(ctx, args...)
	if err != nil {
		return nil, err
	}
	var out map[string]any
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// VerifyBundle runs `anf-cc verify`.
func (c *Client) VerifyBundle(ctx context.Context, bundleDir string) (map[string]any, error) {
	raw, err := c.runJSON(ctx, "verify", "--bundle", SanitizeInputPath(bundleDir), "--json")
	if err != nil && len(raw) == 0 {
		return nil, err
	}
	var out map[string]any
	if jerr := json.Unmarshal(raw, &out); jerr != nil {
		if err != nil {
			return nil, err
		}
		return nil, jerr
	}
	return out, err
}

// BuildCompileArgsWithSchema validates parameter keys against the target schema (if provided)
// and translates the request into generic --param flags.
func BuildCompileArgsWithSchema(req CompileRequest, target *TargetSchema, ignoreCompat bool) ([]string, error) {
	if target != nil && len(target.Params) > 0 && len(req.Params) > 0 {
		allowed := make(map[string]bool, len(target.Params))
		for _, p := range target.Params {
			allowed[p.ID] = true
		}
		var unknown []string
		for k := range req.Params {
			if !allowed[k] {
				unknown = append(unknown, k)
			}
		}
		if len(unknown) > 0 {
			sort.Strings(unknown)
			if !ignoreCompat && !req.IgnoreCompat {
				return nil, fmt.Errorf("parameter(s) not declared by target %q schema: %s (pass --ignore-compat to override)",
					target.ID, strings.Join(unknown, ", "))
			}
		}
	}
	req.IgnoreCompat = req.IgnoreCompat || ignoreCompat
	return BuildCompileArgs(req), nil
}

// BuildCompileArgs translates a schema-driven CompileRequest into generic --param flags so future backends need no frontend changes.
func BuildCompileArgs(req CompileRequest) []string {
	args := []string{
		"compile",
		"--onnx", SanitizeInputPath(req.ONNXPath),
		"--out", SanitizeInputPath(req.OutDir),
		"--json-events",
	}
	if req.Target != "" {
		args = append(args, "--target", sanitizeArg(req.Target))
	}
	if req.IgnoreCompat {
		args = append(args, "--ignore-compat")
	}
	if len(req.Params) == 0 {
		return args
	}
	keys := make([]string, 0, len(req.Params))
	for k := range req.Params {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		v := req.Params[k]
		if v == nil {
			continue
		}
		var formatted string
		switch x := v.(type) {
		case []string:
			for _, item := range x {
				item = strings.TrimSpace(sanitizeArg(item))
				if item != "" {
					args = append(args, "--param", sanitizeArg(k)+"="+item)
				}
			}
			continue
		case bool:
			formatted = strconv.FormatBool(x)
		case string:
			if k == "sample" || k == "quant_profile" {
				x = SanitizeInputPath(x)
			} else {
				x = strings.TrimSpace(sanitizeArg(x))
			}
			if x == "" {
				continue
			}
			formatted = x
		case float64:
			formatted = strconv.FormatFloat(x, 'f', -1, 64)
		case int:
			formatted = strconv.Itoa(x)
		case int64:
			formatted = strconv.FormatInt(x, 10)
		default:
			formatted = sanitizeArg(fmt.Sprint(x))
		}
		args = append(args, "--param", sanitizeArg(k)+"="+formatted)
	}
	return args
}

// BuildQuantizeArgs translates a QuantizeRequest into `anf-cc quantize` CLI args.
func BuildQuantizeArgs(req QuantizeRequest) []string {
	args := []string{
		"quantize",
		"--onnx", SanitizeInputPath(req.ONNXPath),
		"--out", SanitizeInputPath(req.OutDir),
		"--json-events",
	}
	if req.Pipeline != "" {
		args = append(args, "--pipeline", sanitizeArg(req.Pipeline))
	}
	if req.CalibPath != "" {
		args = append(args, "--calib", SanitizeInputPath(req.CalibPath))
	}
	if req.Method != "" {
		args = append(args, "--method", sanitizeArg(req.Method))
	}
	if req.Percentile > 0 {
		args = append(args, "--percentile", strconv.FormatFloat(req.Percentile, 'f', -1, 64))
	}
	if req.WeightMethod != "" {
		args = append(args, "--weight-method", sanitizeArg(req.WeightMethod))
	}
	if req.MaxSamples > 0 {
		args = append(args, "--max-samples", strconv.Itoa(req.MaxSamples))
	}
	if req.HistBins > 0 {
		args = append(args, "--hist-bins", strconv.Itoa(req.HistBins))
	}
	if req.ProfilePath != "" {
		args = append(args, "--profile", SanitizeInputPath(req.ProfilePath))
	}
	if req.BiasCorrection {
		args = append(args, "--bias-correction")
	}
	if req.CLE {
		args = append(args, "--cle")
	}
	if req.Sensitivity {
		args = append(args, "--sensitivity")
		if req.SensitivityTopK > 0 {
			args = append(args, "--sensitivity-top-k", strconv.Itoa(req.SensitivityTopK))
		}
	}
	if req.DumpOutputsPath != "" {
		args = append(args, "--dump-outputs", SanitizeInputPath(req.DumpOutputsPath))
	}
	if req.CacheDir != "" {
		args = append(args, "--cache-dir", SanitizeInputPath(req.CacheDir))
	}
	if req.NoCache {
		args = append(args, "--no-cache")
	}
	for _, ov := range req.LayerOverrides {
		if strings.TrimSpace(ov) != "" {
			args = append(args, "--layer-override", sanitizeArg(ov))
		}
	}
	return args
}

// QuantizeStream runs `anf-cc quantize --json-events` and streams NDJSON progress/result events.
func (c *Client) QuantizeStream(ctx context.Context, req QuantizeRequest, onEvent func(CoreEvent)) (*CoreEvent, error) {
	return c.runStream(ctx, BuildQuantizeArgs(req), onEvent)
}

// CompileStream runs `anf-cc compile --json-events` and invokes onEvent for each NDJSON event.
func (c *Client) CompileStream(ctx context.Context, req CompileRequest, onEvent func(CoreEvent)) (*CoreEvent, error) {
	return c.runStream(ctx, BuildCompileArgs(req), onEvent)
}

func (c *Client) runStream(ctx context.Context, args []string, onEvent func(CoreEvent)) (*CoreEvent, error) {
	cmd := exec.CommandContext(ctx, c.CoreBin, args...)
	c.applyEnv(cmd)
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("anf-cc start failed (%s): %w", c.CoreBin, err)
	}

	var result *CoreEvent
	var errEvent *CoreEvent
	scanner := bufio.NewScanner(stdout)
	scanner.Buffer(make([]byte, 0, 64*1024), 16*1024*1024)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var ev CoreEvent
		if jerr := json.Unmarshal([]byte(line), &ev); jerr != nil {
			continue
		}
		var raw map[string]any
		_ = json.Unmarshal([]byte(line), &raw)
		ev.Raw = raw
		if onEvent != nil {
			onEvent(ev)
		}
		switch ev.Event {
		case "result":
			cp := ev
			result = &cp
		case "error":
			cp := ev
			errEvent = &cp
		}
	}
	scanErr := scanner.Err()
	waitErr := cmd.Wait()
	label := "command"
	if len(args) > 0 && strings.TrimSpace(args[0]) != "" {
		label = args[0]
	}
	if errEvent != nil {
		return nil, &CoreError{
			Code:    errEvent.Code,
			Message: errEvent.Message,
			Issues:  errEvent.Issues,
		}
	}
	if scanErr != nil {
		return nil, fmt.Errorf("anf-cc %s stdout read error: %w", label, scanErr)
	}
	if waitErr != nil {
		return nil, fmt.Errorf("anf-cc %s failed: %w: %s", label, waitErr, strings.TrimSpace(stderr.String()))
	}
	if result == nil {
		return nil, fmt.Errorf("anf-cc %s exited without result event", label)
	}
	return result, nil
}
