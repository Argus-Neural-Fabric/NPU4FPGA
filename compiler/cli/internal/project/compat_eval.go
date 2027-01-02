package project

import (
	"fmt"
	"os"
	"strconv"
	"strings"
)

// CompatSeverity categorizes cross-version or integrity risk when opening a project.
type CompatSeverity int

const (
	SeverityOK CompatSeverity = iota
	SeverityWarn
	SeveritySevere
)

// Finding describes one concrete compatibility or integrity issue.
type Finding struct {
	Severity CompatSeverity
	Code     string
	Message  string
}

// CompatEval summarizes all compatibility findings for opening a project.
type CompatEval struct {
	Overall                 CompatSeverity
	Findings                []Finding
	RecommendRebuild        bool
	EnableDiffBaseline      bool
	HasVersionOrSchemaIssue bool
}

func (e *CompatEval) add(sev CompatSeverity, code, msg string) {
	e.Findings = append(e.Findings, Finding{Severity: sev, Code: code, Message: msg})
	if sev > e.Overall {
		e.Overall = sev
	}
}

func parseSemVer(v string) (major, minor, patch int, ok bool) {
	s := strings.TrimSpace(v)
	s = strings.TrimPrefix(s, "v")
	if idx := strings.IndexAny(s, "-+"); idx >= 0 {
		s = s[:idx]
	}
	parts := strings.Split(s, ".")
	if len(parts) < 2 {
		return 0, 0, 0, false
	}
	maj, err1 := strconv.Atoi(parts[0])
	min, err2 := strconv.Atoi(parts[1])
	pat := 0
	var err3 error
	if len(parts) >= 3 {
		pat, err3 = strconv.Atoi(parts[2])
	}
	if err1 != nil || err2 != nil || err3 != nil {
		return 0, 0, 0, false
	}
	return maj, min, pat, true
}

func compareVersionPair(label, saved, current string, eval *CompatEval) {
	normVer := func(v string) string {
		v = strings.TrimSpace(v)
		v = strings.TrimPrefix(v, "v")
		v = strings.TrimPrefix(v, "V")
		return v
	}
	saved = normVer(saved)
	current = normVer(current)
	if saved == "" || current == "" || saved == current {
		return
	}
	smaj, smin, spat, sok := parseSemVer(saved)
	cmaj, cmin, cpat, cok := parseSemVer(current)
	if !sok || !cok {
		eval.add(SeverityWarn, "VERSION_DIFF_"+strings.ToUpper(label),
			fmt.Sprintf("%s version differs (project=%s, current=%s); behavior may vary.", label, saved, current))
		eval.RecommendRebuild = true
		eval.EnableDiffBaseline = true
		eval.HasVersionOrSchemaIssue = true
		return
	}
	if smaj != cmaj {
		eval.add(SeveritySevere, "MAJOR_MISMATCH_"+strings.ToUpper(label),
			fmt.Sprintf("%s major version mismatch (project=%s, current=%s); breaking changes likely.", label, saved, current))
		eval.RecommendRebuild = true
		eval.EnableDiffBaseline = true
		eval.HasVersionOrSchemaIssue = true
		return
	}
	if smin != cmin || spat != cpat {
		eval.add(SeverityWarn, "VERSION_DIFF_"+strings.ToUpper(label),
			fmt.Sprintf("%s version differs (project=%s, current=%s); quantization/fusion output may differ.", label, saved, current))
		eval.RecommendRebuild = true
		eval.EnableDiffBaseline = true
		eval.HasVersionOrSchemaIssue = true
		return
	}
	// Exact string differs while numeric M.m.p matches -> prerelease/build metadata differs.
	eval.add(SeverityWarn, "VERSION_PRERELEASE_DIFF_"+strings.ToUpper(label),
		fmt.Sprintf("%s prerelease/build suffix differs (project=%s, current=%s); behavior may vary.", label, saved, current))
	eval.RecommendRebuild = true
	eval.EnableDiffBaseline = true
	eval.HasVersionOrSchemaIssue = true
}

// EvaluateCompat evaluates schema, unknown fields, compiler/ISA versions, and asset integrity.
// No discrepancy is ever silenced; risky or unknown fields always escalate loudly.
func EvaluateCompat(projectDir string, m *Manifest, unknownKeys []string, cur CompilerMeta) CompatEval {
	var eval CompatEval
	if m == nil {
		eval.add(SeveritySevere, "MISSING_MANIFEST", "Project manifest is missing.")
		eval.RecommendRebuild = true
		eval.HasVersionOrSchemaIssue = true
		return eval
	}

	if strings.TrimSpace(m.Tool) == "" {
		eval.add(SeveritySevere, "TOOL_MISSING",
			fmt.Sprintf("Project manifest is missing required 'tool' field (expected %q).", ToolName))
		eval.RecommendRebuild = true
		eval.HasVersionOrSchemaIssue = true
	} else if m.Tool != ToolName {
		eval.add(SeveritySevere, "TOOL_MISMATCH",
			fmt.Sprintf("Project belongs to tool %q, not %q.", m.Tool, ToolName))
		eval.RecommendRebuild = true
		eval.HasVersionOrSchemaIssue = true
	}

	if m.ProjectSchemaVersion > ProjectSchemaVersion {
		eval.add(SeveritySevere, "PROJECT_SCHEMA_NEWER",
			fmt.Sprintf("Project schema v%d is newer than supported v%d; unknown behavior/data loss risk.",
				m.ProjectSchemaVersion, ProjectSchemaVersion))
		eval.RecommendRebuild = true
		eval.HasVersionOrSchemaIssue = true
	} else if m.ProjectSchemaVersion < ProjectSchemaVersion {
		eval.add(SeveritySevere, "PROJECT_SCHEMA_OLDER",
			fmt.Sprintf("Project schema v%d is older than current v%d; in-memory migration required.",
				m.ProjectSchemaVersion, ProjectSchemaVersion))
		eval.RecommendRebuild = true
		eval.EnableDiffBaseline = true
		eval.HasVersionOrSchemaIssue = true
	}

	if len(unknownKeys) > 0 {
		eval.add(SeveritySevere, "UNKNOWN_KEYS",
			fmt.Sprintf("Unknown project configuration key(s): %s (compatibility cannot be guaranteed).",
				strings.Join(unknownKeys, ", ")))
		eval.RecommendRebuild = true
		eval.HasVersionOrSchemaIssue = true
	}

	compareVersionPair("frontend", m.CreatedBy.FrontendVersion, cur.FrontendVersion, &eval)
	compareVersionPair("core", m.CreatedBy.CoreVersion, cur.CoreVersion, &eval)

	if m.CreatedBy.CoreSchema != 0 && cur.CoreSchema != 0 && m.CreatedBy.CoreSchema != cur.CoreSchema {
		eval.add(SeveritySevere, "CORE_SCHEMA_MISMATCH",
			fmt.Sprintf("Core protocol schema mismatch (project=v%d, current=v%d).",
				m.CreatedBy.CoreSchema, cur.CoreSchema))
		eval.RecommendRebuild = true
		eval.HasVersionOrSchemaIssue = true
	}
	if m.CreatedBy.BundleSchema != 0 && cur.BundleSchema != 0 && m.CreatedBy.BundleSchema != cur.BundleSchema {
		eval.add(SeveritySevere, "BUNDLE_SCHEMA_MISMATCH",
			fmt.Sprintf("Bundle schema mismatch (project=v%d, current=v%d).",
				m.CreatedBy.BundleSchema, cur.BundleSchema))
		eval.RecommendRebuild = true
		eval.HasVersionOrSchemaIssue = true
	}
	if m.CreatedBy.ISA != "" && cur.ISA != "" && m.CreatedBy.ISA != cur.ISA {
		eval.add(SeveritySevere, "ISA_MISMATCH",
			fmt.Sprintf("Target ISA mismatch (project=%s, current=%s).",
				m.CreatedBy.ISA, cur.ISA))
		eval.RecommendRebuild = true
		eval.HasVersionOrSchemaIssue = true
	}
	if m.CreatedBy.HWAbi != "" && cur.HWAbi != "" && m.CreatedBy.HWAbi != cur.HWAbi {
		eval.add(SeverityWarn, "HW_ABI_DIFF",
			fmt.Sprintf("HW ABI range differs (project=%s, current=%s).",
				m.CreatedBy.HWAbi, cur.HWAbi))
		eval.RecommendRebuild = true
		eval.HasVersionOrSchemaIssue = true
	}
	if m.Quantize.Snapshot.GeneratedByCoreVersion != "" && cur.CoreVersion != "" &&
		m.Quantize.Snapshot.GeneratedByCoreVersion != cur.CoreVersion {
		compareVersionPair("snapshot_core", m.Quantize.Snapshot.GeneratedByCoreVersion, cur.CoreVersion, &eval)
	}
	checkSnapHash := func(label, relPath, expected string) {
		if strings.TrimSpace(relPath) == "" || strings.TrimSpace(expected) == "" {
			return
		}
		resolved := ResolvePath(projectDir, relPath)
		if info, err := os.Stat(resolved); err != nil || info.IsDir() {
			return
		}
		got, err := FileSHA256(resolved)
		if err != nil {
			eval.add(SeverityWarn, label+"_HASH_ERR", fmt.Sprintf("Failed to hash %s (%s): %v", label, resolved, err))
		} else if !strings.EqualFold(got, expected) {
			eval.add(SeverityWarn, label+"_SHA256_MISMATCH",
				fmt.Sprintf("%s SHA-256 mismatch for %s (expected %.12s..., got %.12s...); snapshot may be stale or modified.",
					label, resolved, expected, got))
			eval.EnableDiffBaseline = true
		}
	}
	checkSnapHash("PROFILE", m.Quantize.Snapshot.ProfilePath, m.Quantize.Snapshot.ProfileSHA256)
	checkSnapHash("REPORT", m.Quantize.Snapshot.ReportPath, m.Quantize.Snapshot.ReportSHA256)

	// Verify ONNX presence and integrity (SHA-256).
	if strings.TrimSpace(m.Model.Path) != "" {
		resolved := ResolvePath(projectDir, m.Model.Path)
		if info, err := os.Stat(resolved); err != nil || info.IsDir() {
			eval.add(SeverityWarn, "MODEL_MISSING",
				fmt.Sprintf("Referenced ONNX model not found on this machine: %s (reports remain viewable).", resolved))
		} else if strings.TrimSpace(m.Model.SHA256) != "" {
			gotHash, herr := FileSHA256(resolved)
			if herr != nil {
				eval.add(SeverityWarn, "MODEL_HASH_ERR",
					fmt.Sprintf("Failed to hash ONNX model (%s): %v", resolved, herr))
			} else if !strings.EqualFold(gotHash, m.Model.SHA256) {
				eval.add(SeveritySevere, "MODEL_SHA256_MISMATCH",
					fmt.Sprintf("ONNX SHA-256 mismatch for %s (expected %.12s..., got %.12s...); model file changed.",
						resolved, m.Model.SHA256, gotHash))
				eval.RecommendRebuild = true
			}
		}
	}

	if strings.TrimSpace(m.Quantize.CalibPath) != "" {
		calibResolved := ResolvePath(projectDir, m.Quantize.CalibPath)
		if _, err := os.Stat(calibResolved); err != nil {
			eval.add(SeverityWarn, "CALIB_MISSING",
				fmt.Sprintf("Calibration path not found on this machine: %s", calibResolved))
		}
	}

	return eval
}
