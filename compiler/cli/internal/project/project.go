package project

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"time"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/pkg/workbench"
)

const (
	// ProjectSchemaVersion is the current anf_compiler.proj.json schema version.
	ProjectSchemaVersion = 1
	// ToolName uniquely identifies projects owned by ANF Compiler (vs future ANF Builder).
	ToolName = "anf-compiler"
	// ManifestFileName is the project manifest filename stored inside a project directory.
	ManifestFileName = "anf_compiler.proj.json"
	// ArchiveExt is the portable project archive suffix.
	ArchiveExt = ".anfc.zip"
)

// ManagedSubpaths is the strict whitelist of files/directories owned by ANF Compiler inside a project dir.
// Hard overwrite removes ONLY entries in this whitelist so unrelated user files are never touched.
var ManagedSubpaths = []string{
	ManifestFileName,
	ManifestFileName + ".bak",
	"quant_out",
	"bundle_out",
	".anf_quant_cache",
	HistoryDirName,
	"assets",
}

// ListManagedEntries returns the existing ANF-managed entries present inside projectDir.
func ListManagedEntries(projectDir string) []string {
	var found []string
	if strings.TrimSpace(projectDir) == "" {
		return found
	}
	for _, rel := range ManagedSubpaths {
		if _, err := os.Stat(filepath.Join(projectDir, rel)); err == nil {
			found = append(found, rel)
		}
	}
	return found
}

// CleanManagedEntries removes ONLY whitelisted ANF-managed entries inside projectDir.
// Unrelated user files in projectDir are strictly preserved. Uses Lstat so dangling symlinks are handled cleanly.
func CleanManagedEntries(projectDir string) error {
	if strings.TrimSpace(projectDir) == "" {
		return fmt.Errorf("project directory is empty")
	}
	for _, rel := range ManagedSubpaths {
		target := filepath.Join(projectDir, rel)
		if _, err := os.Lstat(target); err != nil {
			continue
		}
		if err := os.RemoveAll(target); err != nil {
			return fmt.Errorf("remove managed entry %s: %w", rel, err)
		}
	}
	return nil
}

// SameDirPath reports whether a and b refer to the same directory path,
// using os.SameFile when both exist and case-folding on Windows.
func SameDirPath(a, b string) bool {
	if strings.TrimSpace(a) == "" || strings.TrimSpace(b) == "" {
		return false
	}
	absA, errA := filepath.Abs(a)
	absB, errB := filepath.Abs(b)
	if errA != nil {
		absA = a
	}
	if errB != nil {
		absB = b
	}
	absA = filepath.Clean(absA)
	absB = filepath.Clean(absB)
	if ia, err1 := os.Stat(absA); err1 == nil {
		if ib, err2 := os.Stat(absB); err2 == nil {
			if os.SameFile(ia, ib) {
				return true
			}
		}
	}
	if runtime.GOOS == "windows" {
		return strings.EqualFold(absA, absB)
	}
	return absA == absB
}

// PathWithinDir reports whether target equals dir or resides strictly inside dir,
// using case-insensitive comparison on Windows.
func PathWithinDir(target, dir string) bool {
	if strings.TrimSpace(target) == "" || strings.TrimSpace(dir) == "" {
		return false
	}
	if SameDirPath(target, dir) {
		return true
	}
	absT, errT := filepath.Abs(target)
	absD, errD := filepath.Abs(dir)
	if errT != nil {
		absT = target
	}
	if errD != nil {
		absD = dir
	}
	absT = filepath.Clean(absT)
	absD = filepath.Clean(absD)
	sep := string(os.PathSeparator)
	prefix := absD
	if !strings.HasSuffix(prefix, sep) {
		prefix += sep
	}
	if runtime.GOOS == "windows" {
		return strings.HasPrefix(strings.ToLower(absT), strings.ToLower(prefix))
	}
	return strings.HasPrefix(absT, prefix)
}

// CopyLightProjectArtifacts copies lightweight project artifacts (quant_out and .history)
// from srcDir to dstDir while explicitly skipping heavy cache (.anf_quant_cache), bundle_out,
// and manifest files. Symlinks are skipped and files are written atomically.
func CopyLightProjectArtifacts(srcDir, dstDir string) error {
	if strings.TrimSpace(srcDir) == "" || strings.TrimSpace(dstDir) == "" {
		return nil
	}
	absSrc, err := filepath.Abs(srcDir)
	if err != nil {
		return err
	}
	absDst, err := filepath.Abs(dstDir)
	if err != nil {
		return err
	}
	if SameDirPath(absSrc, absDst) {
		return nil
	}
	for _, sub := range []string{"quant_out", HistoryDirName} {
		srcSub := filepath.Join(absSrc, sub)
		info, serr := os.Lstat(srcSub)
		if serr != nil || !info.IsDir() || info.Mode()&os.ModeSymlink != 0 {
			continue
		}
		// Guard against copying a directory into itself (case-folded on Windows).
		if PathWithinDir(absDst, srcSub) {
			return fmt.Errorf("cannot copy %s into a subdirectory of itself (%s)", srcSub, absDst)
		}
		dstSub := filepath.Join(absDst, sub)
		if err := filepath.WalkDir(srcSub, func(path string, d fs.DirEntry, werr error) error {
			if werr != nil {
				return werr
			}
			if d.Type()&os.ModeSymlink != 0 {
				return nil
			}
			rel, rerr := filepath.Rel(srcSub, path)
			if rerr != nil {
				return rerr
			}
			target := filepath.Join(dstSub, rel)
			if d.IsDir() {
				return os.MkdirAll(target, 0o755)
			}
			return copyFileAtomic(path, target)
		}); err != nil {
			return fmt.Errorf("copy %s: %w", sub, err)
		}
	}
	return nil
}

// CompilerMeta records compiler toolchain identity and contract versions.
type CompilerMeta struct {
	FrontendVersion string `json:"frontend_version,omitempty"`
	CoreVersion     string `json:"core_version,omitempty"`
	CoreSchema      int    `json:"core_schema,omitempty"`
	BundleSchema    int    `json:"bundle_schema,omitempty"`
	ISA             string `json:"isa,omitempty"`
	HWAbi           string `json:"hw_abi,omitempty"`
	GitCommit       string `json:"git_commit,omitempty"`
}

// ModelRef stores a model reference (relative when possible) plus integrity hash.
type ModelRef struct {
	Path            string `json:"path,omitempty"`
	SHA256          string `json:"sha256,omitempty"`
	InspectedSHA256 string `json:"inspected_sha256,omitempty"`
	OriginalName    string `json:"original_name,omitempty"`
}

// LayerOverrideSpec mirrors one per-layer quantization override entry.
type LayerOverrideSpec struct {
	LayerName    string `json:"layer_name,omitempty"`
	OutName      string `json:"out_name,omitempty"`
	ActMethod    string `json:"act_method,omitempty"`
	Percentile   string `json:"percentile,omitempty"`
	WeightMethod string `json:"weight_method,omitempty"`
	FixedScale   string `json:"fixed_scale,omitempty"`
	BiasCorrect  string `json:"bias_correct,omitempty"`
}

// RiskThresholdsSpec mirrors configurable risk grading thresholds.
type RiskThresholdsSpec struct {
	PassSQNR    float64 `json:"pass_sqnr"`
	WarnSQNR    float64 `json:"warn_sqnr"`
	PassCos     float64 `json:"pass_cos"`
	WarnCos     float64 `json:"warn_cos"`
	WarnClipPct float64 `json:"warn_clip_pct"`
	HighClipPct float64 `json:"high_clip_pct"`
}

// QuantSnapshotRef references frozen quantization outputs inside a project.
type QuantSnapshotRef struct {
	ProfilePath            string `json:"profile_path,omitempty"`
	ProfileSHA256          string `json:"profile_sha256,omitempty"`
	ReportPath             string `json:"report_path,omitempty"`
	ReportSHA256           string `json:"report_sha256,omitempty"`
	HTMLPath               string `json:"html_path,omitempty"`
	GeneratedByCoreVersion string `json:"generated_by_core_version,omitempty"`
}

// QuantizeSpec captures quantization setup, overrides, thresholds, and frozen snapshots.
type QuantizeSpec struct {
	OutDir         string                       `json:"out_dir,omitempty"`
	CalibPath      string                       `json:"calib_path,omitempty"`
	Preset         string                       `json:"preset,omitempty"`
	ActMethod      string                       `json:"act_method,omitempty"`
	Percentile     float64                      `json:"percentile,omitempty"`
	WeightMethod   string                       `json:"weight_method,omitempty"`
	MaxSamples     int                          `json:"max_samples"`
	BiasCorrection bool                         `json:"bias_correction"`
	CLE            bool                         `json:"cle"`
	Sensitivity    bool                         `json:"sensitivity"`
	UseCache       bool                         `json:"use_cache"`
	DumpOutputs    string                       `json:"dump_outputs,omitempty"`
	Overrides      map[string]LayerOverrideSpec `json:"overrides,omitempty"`
	RiskThresholds RiskThresholdsSpec           `json:"risk_thresholds"`
	Snapshot       QuantSnapshotRef             `json:"snapshot"`
}

// CompileSpec captures compile bindings, policy, and schema-driven target parameters.
type CompileSpec struct {
	OutDir             string         `json:"out_dir,omitempty"`
	ProfilePolicy      string         `json:"profile_policy,omitempty"`
	VerifyAfterCompile bool           `json:"verify_after_compile"`
	Params             map[string]any `json:"params,omitempty"`
}

// Manifest is the top-level anf_compiler.proj.json representation.
type Manifest struct {
	ProjectSchemaVersion int                        `json:"project_schema_version"`
	Tool                 string                     `json:"tool"`
	Name                 string                     `json:"name"`
	CreatedAt            string                     `json:"created_at"`
	UpdatedAt            string                     `json:"updated_at"`
	CreatedBy            CompilerMeta               `json:"created_by"`
	Target               string                     `json:"target"`
	Model                ModelRef                   `json:"model"`
	Quantize             QuantizeSpec               `json:"quantize"`
	Compile              CompileSpec                `json:"compile"`
	UnknownFields        map[string]json.RawMessage `json:"-"`
}

// FileSHA256 computes the lowercase hex SHA-256 digest of a regular file.
func FileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// RelOrClean converts p to a slash-normalized relative path from projectDir when inside
// projectDir or at most one parent up; otherwise returns the cleaned path.
func RelOrClean(projectDir, p string) string {
	p = strings.TrimSpace(p)
	if p == "" {
		return ""
	}
	if strings.TrimSpace(projectDir) == "" {
		return filepath.ToSlash(filepath.Clean(p))
	}
	absDir, err1 := filepath.Abs(projectDir)
	absP, err2 := filepath.Abs(p)
	if err1 == nil && err2 == nil {
		if rel, err := filepath.Rel(absDir, absP); err == nil {
			slashed := filepath.ToSlash(rel)
			if !strings.HasPrefix(slashed, "../../") && slashed != "../.." {
				return slashed
			}
		}
		return filepath.ToSlash(absP)
	}
	return filepath.ToSlash(filepath.Clean(p))
}

// ResolvePath resolves a stored manifest path against projectDir when relative.
func ResolvePath(projectDir, p string) string {
	p = strings.TrimSpace(p)
	if p == "" {
		return ""
	}
	native := filepath.FromSlash(p)
	if filepath.IsAbs(native) || strings.TrimSpace(projectDir) == "" {
		return filepath.Clean(native)
	}
	return filepath.Clean(filepath.Join(projectDir, native))
}

// InspectExistingProject returns the existing manifest in dir if anf_compiler.proj.json exists and parses.
func InspectExistingProject(dir string) (*Manifest, bool) {
	if strings.TrimSpace(dir) == "" {
		return nil, false
	}
	path := filepath.Join(dir, ManifestFileName)
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, false
	}
	var m Manifest
	if err := json.Unmarshal(raw, &m); err != nil {
		return &Manifest{Name: filepath.Base(dir)}, true
	}
	return &m, true
}

// SaveManifest atomically writes anf_compiler.proj.json into projectDir.
// When createBackup is true and an existing manifest is present, copies it to anf_compiler.proj.json.bak first.
// Any preserved UnknownFields from newer versions are merged back at the top level.
func SaveManifest(projectDir string, m *Manifest, createBackup bool) error {
	if strings.TrimSpace(projectDir) == "" {
		return fmt.Errorf("project directory is empty")
	}
	if m == nil {
		return fmt.Errorf("manifest is nil")
	}
	if err := os.MkdirAll(projectDir, 0o755); err != nil {
		return err
	}
	manifestPath := filepath.Join(projectDir, ManifestFileName)
	if createBackup {
		if oldRaw, err := os.ReadFile(manifestPath); err == nil {
			_ = workbench.AtomicWriteFile(manifestPath+".bak", oldRaw, 0o644)
		}
	}

	now := time.Now().UTC().Format(time.RFC3339)
	out := *m
	if out.ProjectSchemaVersion == 0 {
		out.ProjectSchemaVersion = ProjectSchemaVersion
	}
	if strings.TrimSpace(out.Tool) == "" {
		out.Tool = ToolName
	}
	if out.CreatedAt == "" {
		out.CreatedAt = now
	}
	out.UpdatedAt = now

	baseBytes, err := json.Marshal(&out)
	if err != nil {
		return err
	}
	var merged map[string]json.RawMessage
	if err := json.Unmarshal(baseBytes, &merged); err != nil {
		return err
	}
	for k, v := range out.UnknownFields {
		if _, exists := merged[k]; !exists {
			merged[k] = v
		}
	}
	pretty, err := json.MarshalIndent(merged, "", "  ")
	if err != nil {
		return err
	}
	pretty = append(pretty, '\n')
	return workbench.AtomicWriteFile(manifestPath, pretty, 0o644)
}

var knownProjectKeys = map[string]any{
	"project_schema_version": nil,
	"tool":                   nil,
	"name":                   nil,
	"created_at":             nil,
	"updated_at":             nil,
	"created_by": map[string]any{
		"frontend_version": nil,
		"core_version":     nil,
		"core_schema":      nil,
		"bundle_schema":    nil,
		"isa":              nil,
		"hw_abi":           nil,
		"git_commit":       nil,
	},
	"target": nil,
	"model": map[string]any{
		"path":             nil,
		"sha256":           nil,
		"inspected_sha256": nil,
		"original_name":    nil,
	},
	"quantize": map[string]any{
		"out_dir":         nil,
		"calib_path":      nil,
		"preset":          nil,
		"act_method":      nil,
		"percentile":      nil,
		"weight_method":   nil,
		"max_samples":     nil,
		"bias_correction": nil,
		"cle":             nil,
		"sensitivity":     nil,
		"use_cache":       nil,
		"dump_outputs":    nil,
		"overrides":       nil,
		"risk_thresholds": map[string]any{
			"pass_sqnr":     nil,
			"warn_sqnr":     nil,
			"pass_cos":      nil,
			"warn_cos":      nil,
			"warn_clip_pct": nil,
			"high_clip_pct": nil,
		},
		"snapshot": map[string]any{
			"profile_path":              nil,
			"profile_sha256":            nil,
			"report_path":               nil,
			"report_sha256":             nil,
			"html_path":                 nil,
			"generated_by_core_version": nil,
		},
	},
	"compile": map[string]any{
		"out_dir":              nil,
		"profile_policy":       nil,
		"verify_after_compile": nil,
		"params":               nil,
	},
}

func collectUnknownProjectKeys(raw map[string]any, schema map[string]any, prefix string) []string {
	var out []string
	for k, v := range raw {
		full := k
		if prefix != "" {
			full = prefix + "." + k
		}
		sub, ok := schema[k]
		if !ok {
			out = append(out, full)
			continue
		}
		if sm, isObj := sub.(map[string]any); isObj {
			if vm, vIsObj := v.(map[string]any); vIsObj {
				out = append(out, collectUnknownProjectKeys(vm, sm, full)...)
			}
		}
	}
	sort.Strings(out)
	return out
}

// LoadManifest reads anf_compiler.proj.json from a project directory or explicit manifest path.
// It detects unknown keys recursively, preserves unknown top-level JSON fields for round-trip safety,
// and applies memory-only migration hooks without altering the file on disk.
func LoadManifest(projectDirOrFile string) (projectDir string, m *Manifest, unknownKeys []string, err error) {
	cleaned := strings.TrimSpace(projectDirOrFile)
	if cleaned == "" {
		return "", nil, nil, fmt.Errorf("project path is empty")
	}
	info, statErr := os.Stat(cleaned)
	if statErr != nil {
		return "", nil, nil, statErr
	}
	var manifestPath string
	if info.IsDir() {
		projectDir = filepath.Clean(cleaned)
		manifestPath = filepath.Join(projectDir, ManifestFileName)
	} else {
		manifestPath = filepath.Clean(cleaned)
		projectDir = filepath.Dir(manifestPath)
	}
	raw, err := os.ReadFile(manifestPath)
	if err != nil {
		return "", nil, nil, err
	}
	return parseManifestBytes(projectDir, raw)
}

func parseManifestBytes(projectDir string, raw []byte) (string, *Manifest, []string, error) {
	var rawAny map[string]any
	if err := json.Unmarshal(raw, &rawAny); err != nil {
		return "", nil, nil, fmt.Errorf("parse %s: %w", ManifestFileName, err)
	}
	unknownKeys := collectUnknownProjectKeys(rawAny, knownProjectKeys, "")

	var m Manifest
	if err := json.Unmarshal(raw, &m); err != nil {
		return "", nil, nil, fmt.Errorf("decode %s: %w", ManifestFileName, err)
	}

	var rawMsgs map[string]json.RawMessage
	if err := json.Unmarshal(raw, &rawMsgs); err == nil {
		for k, v := range rawMsgs {
			if _, ok := knownProjectKeys[k]; !ok {
				if m.UnknownFields == nil {
					m.UnknownFields = make(map[string]json.RawMessage)
				}
				m.UnknownFields[k] = v
			}
		}
	}

	migrateInMemory(&m)
	return projectDir, &m, unknownKeys, nil
}

// migrateInMemory upgrades older project schemas strictly in memory without rewriting disk.
// Original m.ProjectSchemaVersion is preserved so EvaluateCompat can still warn the user.
func migrateInMemory(m *Manifest) {
	if m.Quantize.Overrides == nil {
		m.Quantize.Overrides = make(map[string]LayerOverrideSpec)
	}
	if m.Compile.Params == nil {
		m.Compile.Params = make(map[string]any)
	}
	if m.Compile.ProfilePolicy == "" {
		m.Compile.ProfilePolicy = "auto_latest"
	}
}
