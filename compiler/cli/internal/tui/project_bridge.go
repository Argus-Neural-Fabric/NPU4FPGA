package tui

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/compat"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/coreclient"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/project"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/pkg/workbench"
)

type riskModalButton struct {
	Label  string
	Danger bool
	Run    func() tea.Cmd
}

type overwriteMode int

const (
	overwritePrompt overwriteMode = iota
	overwriteSoft
	overwriteHard
)

type projectModalKind int

const (
	projModalNew projectModalKind = iota
	projModalSaveAs
	projModalSaveAsOpen
)

type projectModalState struct {
	// New / Save As Project modal
	modalKind       projectModalKind
	newCursor       int // 0=name, 1=parentDir, 2=createSubdir toggle, 3=create/save, 4=cancel
	newName         string
	newParentDir    string
	newCreateSubdir bool
	newEdit         bool
	newBuf          string
	pendingSrcDir   string
	pendingMan      *project.Manifest
	pendingEval     project.CompatEval

	// Export Project modal
	expCursor       int
	expMode         project.ExportMode
	expIncludeCalib bool
	expOutZip       string
	expEdit         bool
	expBuf          string

	// Shared Confirm / Risk Warning modal
	riskTitle   string
	riskLines   []string
	riskSevere  bool
	riskButtons []riskModalButton
	riskCursor  int
}

func (s *projectModalState) effectiveNewProjectDir() string {
	parent := coreclient.SanitizeInputPath(s.newParentDir)
	if parent == "" {
		parent = "."
	}
	name := strings.TrimSpace(s.newName)
	if s.newCreateSubdir && name != "" {
		return filepath.Join(parent, name)
	}
	return parent
}

func (m *Model) currentCompilerMeta() project.CompilerMeta {
	meta := project.CompilerMeta{
		FrontendVersion: compat.FrontendVersion,
		HWAbi:           compat.HWAbiMin + ".." + compat.HWAbiMax,
		GitCommit:       compat.GitCommit,
		ISA:             fmt.Sprintf("ANF-ISA-v%d", compat.ISAMajor),
	}
	if m.Session.Schema != nil {
		meta.CoreVersion = m.Session.Schema.CoreVersion
		meta.CoreSchema = m.Session.Schema.SchemaVersion
		meta.BundleSchema = m.Session.Schema.BundleSchemaVersion
		if m.Session.Schema.ISA != "" {
			meta.ISA = m.Session.Schema.ISA
		}
	}
	return meta
}

// SetProjectOutDirs binds quantization and compile output directories strictly inside projectDir
// so nothing leaks into the launch CWD.
func (m *Model) SetProjectOutDirs(projectDir string) {
	if strings.TrimSpace(projectDir) == "" {
		return
	}
	m.quantize.outDir = filepath.Join(projectDir, "quant_out")
	m.Session.SetOutDir(filepath.Join(projectDir, "bundle_out"))
}

func (m *Model) buildManifest(projectDir, name string) *project.Manifest {
	if strings.TrimSpace(name) == "" {
		name = filepath.Base(projectDir)
	}
	tgtID := ""
	if t := m.Session.CurrentTarget(); t != nil {
		tgtID = t.ID
	}
	modRef := project.ModelRef{}
	if m.Session.ONNXPath != "" {
		modRef.Path = project.RelOrClean(projectDir, m.Session.ONNXPath)
		modRef.OriginalName = filepath.Base(m.Session.ONNXPath)
		modRef.InspectedSHA256 = m.Session.InspectedSHA256
		if h, err := m.Session.CachedFileSHA256(m.Session.ONNXPath); err == nil {
			modRef.SHA256 = h
		}
	}
	paramsCopy := make(map[string]any, len(m.Session.Params))
	for k, v := range m.Session.Params {
		if k == "quant_profile" || k == "sample" {
			if s, ok := v.(string); ok && s != "" {
				paramsCopy[k] = project.RelOrClean(projectDir, s)
				continue
			}
		}
		paramsCopy[k] = v
	}
	man := &project.Manifest{
		ProjectSchemaVersion: project.ProjectSchemaVersion,
		Tool:                 project.ToolName,
		Name:                 name,
		CreatedBy:            m.currentCompilerMeta(),
		Target:               tgtID,
		Model:                modRef,
		Quantize:             m.quantize.ExportProjectSpec(projectDir),
		Compile: project.CompileSpec{
			OutDir:             project.RelOrClean(projectDir, m.Session.OutDir),
			ProfilePolicy:      m.compile.ProfilePolicyName(),
			VerifyAfterCompile: m.Session.VerifyAfterCompile,
			Params:             paramsCopy,
		},
	}
	if m.Session.ProjectManifest != nil {
		man.CreatedAt = m.Session.ProjectManifest.CreatedAt
		man.UnknownFields = m.Session.ProjectManifest.UnknownFields
	}
	return man
}

// OpenNewProjectModal opens the New Project dialog with create-subdir safeguard enabled by default.
func (m *Model) OpenNewProjectModal() {
	base := m.activeWorkDir()
	if base == "" {
		base = "."
	}
	defaultName := "anf_project"
	if m.Session.ONNXPath != "" {
		stem := strings.TrimSuffix(filepath.Base(m.Session.ONNXPath), filepath.Ext(m.Session.ONNXPath))
		if stem != "" {
			defaultName = stem + "_proj"
		}
	}
	m.projState.modalKind = projModalNew
	m.projState.pendingSrcDir = ""
	m.projState.pendingMan = nil
	m.projState.pendingEval = project.CompatEval{}
	m.projState.newName = defaultName
	m.projState.newParentDir = base
	m.projState.newCreateSubdir = true
	m.projState.newCursor = 0
	m.projState.newEdit = false
	m.projState.newBuf = ""
	m.WB.OpenCustomModal("project_new")
}

// OpenSaveProjectAsModal opens the Save Project As dialog targeting a new directory.
func (m *Model) OpenSaveProjectAsModal() {
	base := m.activeWorkDir()
	if m.Session.ProjectDir != "" {
		base = filepath.Dir(m.Session.ProjectDir)
	}
	if base == "" {
		base = "."
	}
	defaultName := "anf_project"
	if m.Session.ProjectName != "" {
		defaultName = m.Session.ProjectName + "_copy"
	} else if m.Session.ONNXPath != "" {
		stem := strings.TrimSuffix(filepath.Base(m.Session.ONNXPath), filepath.Ext(m.Session.ONNXPath))
		if stem != "" {
			defaultName = stem + "_proj"
		}
	}
	m.projState.modalKind = projModalSaveAs
	m.projState.pendingSrcDir = ""
	m.projState.pendingMan = nil
	m.projState.pendingEval = project.CompatEval{}
	m.projState.newName = defaultName
	m.projState.newParentDir = base
	m.projState.newCreateSubdir = true
	m.projState.newCursor = 0
	m.projState.newEdit = false
	m.projState.newBuf = ""
	m.WB.OpenCustomModal("project_new")
}

// OpenSaveAsFromWarning opens the Save As New Project & Open dialog from a compatibility warning modal.
func (m *Model) OpenSaveAsFromWarning(srcDir string, man *project.Manifest, eval project.CompatEval) {
	baseName := ""
	if man != nil {
		baseName = strings.TrimSpace(man.Name)
	}
	if baseName == "" {
		baseName = filepath.Base(srcDir)
	}
	if baseName == "" || baseName == "." {
		baseName = "anf_project"
	}
	suffix := "_copy"
	if eval.HasVersionOrSchemaIssue {
		suffix = "_migrated"
	}
	parent := filepath.Dir(srcDir)
	if parent == "" {
		parent = m.activeWorkDir()
	}
	m.projState.modalKind = projModalSaveAsOpen
	m.projState.pendingSrcDir = srcDir
	m.projState.pendingMan = man
	m.projState.pendingEval = eval
	m.projState.newName = baseName + suffix
	m.projState.newParentDir = parent
	m.projState.newCreateSubdir = true
	m.projState.newCursor = 0
	m.projState.newEdit = false
	m.projState.newBuf = ""
	m.WB.OpenCustomModal("project_new")
}

// OpenExportProjectModal opens the Export Project Package (.anfc.zip) dialog.
func (m *Model) OpenExportProjectModal() {
	name := m.Session.ProjectName
	if name == "" {
		if m.Session.ONNXPath != "" {
			name = strings.TrimSuffix(filepath.Base(m.Session.ONNXPath), filepath.Ext(m.Session.ONNXPath))
		} else {
			name = "anf_project"
		}
	}
	base := m.Session.ProjectDir
	if base == "" {
		base = m.activeWorkDir()
	}
	m.projState.expOutZip = filepath.Join(base, name+project.ArchiveExt)
	m.projState.expMode = project.ExportLightweight
	m.projState.expIncludeCalib = false
	m.projState.expCursor = 0
	m.projState.expEdit = false
	m.projState.expBuf = ""
	m.WB.OpenCustomModal("project_export")
}

func (m *Model) openRiskModalButtons(title string, lines []string, severe bool, buttons []riskModalButton) {
	m.projState.riskTitle = title
	m.projState.riskLines = lines
	m.projState.riskSevere = severe
	m.projState.riskButtons = buttons
	m.projState.riskCursor = maxInt(0, len(buttons)-1) // Default to Cancel for safety!
	m.WB.OpenCustomModal("project_risk")
}

func (m *Model) promptOverwriteDir(dir string, existing *project.Manifest, onSoft, onHard func() tea.Cmd) {
	loc := m.Session.Loc
	managed := project.ListManagedEntries(dir)
	managedStr := "-"
	if len(managed) > 0 {
		managedStr = strings.Join(managed, ", ")
	}
	infoLines := []string{
		loc.TFallback("project.overwrite_msg", "Directory already contains an ANF project:"),
		"  " + dir,
		fmt.Sprintf("  %s : %s", loc.T("project.field_name"), valueOrDash(existing.Name)),
		fmt.Sprintf("  %s : %s", loc.T("project.field_model"), valueOrDash(existing.Model.OriginalName)),
		fmt.Sprintf("  %s : v%s / core %s", loc.T("project.field_version"), valueOrDash(existing.CreatedBy.FrontendVersion), valueOrDash(existing.CreatedBy.CoreVersion)),
		"",
		fmt.Sprintf("  %s : %s", loc.T("project.overwrite_managed"), managedStr),
		loc.TFallback("project.overwrite_hint", "Soft keeps outputs/cache (backs up .bak). Hard deletes ONLY the listed ANF-managed entries."),
	}
	buttons := []riskModalButton{
		{Label: loc.T("project.btn_soft_overwrite"), Run: onSoft},
		{Label: loc.T("project.btn_hard_overwrite"), Danger: true, Run: onHard},
		{Label: loc.T("project.btn_cancel")},
	}
	m.openRiskModalButtons(
		loc.TFallback("project.overwrite_title", "Project Already Exists — Choose Overwrite Mode"),
		infoLines,
		false,
		buttons,
	)
}

func (m *Model) promptOverwriteZip(zipPath string, opts project.ExportOptions) {
	loc := m.Session.Loc
	lines := []string{
		loc.TFallback("project.overwrite_zip_msg", "Archive file already exists:"),
		"  " + zipPath,
	}
	if info, serr := os.Stat(zipPath); serr == nil {
		lines = append(lines, fmt.Sprintf("  %s : %d B · %s",
			loc.T("project.overwrite_zip_meta"), info.Size(), info.ModTime().Format("2006-01-02 15:04:05")))
	}
	if peek, err := project.PeekArchiveManifest(zipPath); err == nil {
		lines = append(lines, fmt.Sprintf("  %s : %s (model=%s, v%s)",
			loc.T("project.field_name"), peek.Name, valueOrDash(peek.Model.OriginalName), valueOrDash(peek.CreatedBy.FrontendVersion)))
	}
	tsName := strings.TrimSuffix(zipPath, project.ArchiveExt)
	if tsName == zipPath {
		tsName = strings.TrimSuffix(zipPath, filepath.Ext(zipPath))
	}
	stamp := ""
	if info, serr := os.Stat(zipPath); serr == nil {
		stamp = info.ModTime().Format("20060102_150405")
	}
	if stamp == "" {
		stamp = "copy"
	}
	tsZip := tsName + "_" + stamp + project.ArchiveExt
	for i := 1; ; i++ {
		if _, err := os.Stat(tsZip); os.IsNotExist(err) {
			break
		}
		tsZip = fmt.Sprintf("%s_%s_%d%s", tsName, stamp, i, project.ArchiveExt)
	}
	m.openRiskModalButtons(
		loc.TFallback("project.overwrite_title", "Overwrite Existing Archive?"),
		lines,
		false,
		[]riskModalButton{
			{Label: loc.T("project.btn_export_timestamped"), Run: func() tea.Cmd {
				tsOpts := opts
				tsOpts.OutputZipPath = tsZip
				return m.ExecuteExportPackage(tsOpts, true)
			}},
			{Label: loc.T("project.btn_overwrite_zip_bak"), Danger: true, Run: func() tea.Cmd {
				if err := copyFileStreamAtomic(zipPath, zipPath+".bak"); err != nil {
					m.WB.Log(loc.T("error.generic", map[string]any{"msg": err.Error()}))
				}
				return m.ExecuteExportPackage(opts, true)
			}},
			{Label: loc.T("project.btn_cancel")},
		},
	)
}

// CreateOrSaveProject validates directory overwrite safety, binds output dirs inside dir,
// and writes anf_compiler.proj.json (supporting soft and whitelist-only hard overwrite).
func (m *Model) CreateOrSaveProject(dir, name string, forceOverwrite bool) tea.Cmd {
	mode := overwritePrompt
	if forceOverwrite {
		mode = overwriteSoft
	}
	return m.createOrSaveProjectMode(dir, name, mode)
}

func (m *Model) copyQuantSnapshotsIfMissing(srcOutDir, dstOutDir string) {
	if strings.TrimSpace(srcOutDir) == "" || strings.TrimSpace(dstOutDir) == "" {
		return
	}
	if filepath.Clean(srcOutDir) == filepath.Clean(dstOutDir) {
		return
	}
	for _, fn := range []string{"quant_profile.json", "quant_report.json", "quant_report.html"} {
		src := filepath.Join(srcOutDir, fn)
		dst := filepath.Join(dstOutDir, fn)
		if info, err := os.Stat(src); err != nil || info.IsDir() {
			continue
		}
		if _, err := os.Stat(dst); err == nil {
			continue
		}
		_ = os.MkdirAll(dstOutDir, 0o755)
		_ = copyFileStreamAtomic(src, dst)
	}
}

func (m *Model) rebindCopiedQuantArtifacts(dstDir, prevQuantOut string) {
	qout := filepath.Join(dstDir, "quant_out")
	prof := filepath.Join(qout, "quant_profile.json")
	if info, err := os.Stat(prof); err == nil && !info.IsDir() {
		m.quantize.profPath = prof
		m.Session.LatestQuantProfile = prof
		cur, ok := m.Session.Params["quant_profile"].(string)
		keepManualExternal := m.compile.ProfilePolicyName() == "keep_manual" &&
			ok && cur != "" &&
			(prevQuantOut == "" || !project.PathWithinDir(cur, prevQuantOut))
		if !keepManualExternal && (!ok || cur != "") {
			m.Session.Params["quant_profile"] = prof
		}
	}
	html := filepath.Join(qout, "quant_report.html")
	if info, err := os.Stat(html); err == nil && !info.IsDir() {
		m.quantize.htmlPath = html
	}
}

func (m *Model) buildMigratedManifest(srcDir, dstDir, name string, srcMan *project.Manifest, hardSameDir bool) *project.Manifest {
	if strings.TrimSpace(name) == "" {
		name = filepath.Base(dstDir)
	}
	curMeta := m.currentCompilerMeta()
	var man project.Manifest
	if srcMan != nil {
		man = *srcMan
	}
	man.ProjectSchemaVersion = project.ProjectSchemaVersion
	man.Tool = project.ToolName
	man.Name = name
	man.CreatedAt = ""
	man.CreatedBy = curMeta
	man.UnknownFields = nil

	// Preserve model metadata even when the ONNX file is missing on this host (MODEL_MISSING).
	if strings.TrimSpace(man.Model.Path) != "" {
		absM := project.ResolvePath(srcDir, man.Model.Path)
		man.Model.Path = project.RelOrClean(dstDir, absM)
		if info, err := os.Stat(absM); err == nil && !info.IsDir() {
			if man.Model.OriginalName == "" {
				man.Model.OriginalName = filepath.Base(absM)
			}
			if man.Model.SHA256 == "" {
				if h, herr := m.Session.CachedFileSHA256(absM); herr == nil {
					man.Model.SHA256 = h
				}
			}
		}
	}

	// Copy overrides map so source manifest is never mutated.
	if srcMan != nil && srcMan.Quantize.Overrides != nil {
		ovs := make(map[string]project.LayerOverrideSpec, len(srcMan.Quantize.Overrides))
		for k, v := range srcMan.Quantize.Overrides {
			ovs[k] = v
		}
		man.Quantize.Overrides = ovs
	}
	man.Quantize.OutDir = "quant_out"
	if strings.TrimSpace(man.Quantize.CalibPath) != "" {
		man.Quantize.CalibPath = project.RelOrClean(dstDir, project.ResolvePath(srcDir, man.Quantize.CalibPath))
	}
	if hardSameDir {
		man.Quantize.Snapshot = project.QuantSnapshotRef{}
	} else {
		qout := filepath.Join(dstDir, "quant_out")
		snap := project.QuantSnapshotRef{}
		hasSnap := false
		if info, err := os.Stat(filepath.Join(qout, "quant_profile.json")); err == nil && !info.IsDir() {
			snap.ProfilePath = "quant_out/quant_profile.json"
			if h, herr := project.FileSHA256(filepath.Join(qout, "quant_profile.json")); herr == nil {
				snap.ProfileSHA256 = h
			}
			hasSnap = true
		}
		if info, err := os.Stat(filepath.Join(qout, "quant_report.json")); err == nil && !info.IsDir() {
			snap.ReportPath = "quant_out/quant_report.json"
			if h, herr := project.FileSHA256(filepath.Join(qout, "quant_report.json")); herr == nil {
				snap.ReportSHA256 = h
			}
			hasSnap = true
		}
		if info, err := os.Stat(filepath.Join(qout, "quant_report.html")); err == nil && !info.IsDir() {
			snap.HTMLPath = "quant_out/quant_report.html"
			hasSnap = true
		}
		if hasSnap {
			snap.GeneratedByCoreVersion = curMeta.CoreVersion
		}
		man.Quantize.Snapshot = snap
	}

	paramsCopy := make(map[string]any)
	if srcMan != nil {
		for k, v := range srcMan.Compile.Params {
			paramsCopy[k] = v
		}
	}
	if s, ok := paramsCopy["sample"].(string); ok && strings.TrimSpace(s) != "" {
		paramsCopy["sample"] = project.RelOrClean(dstDir, project.ResolvePath(srcDir, s))
	}
	if oldProf, ok := paramsCopy["quant_profile"].(string); ok && strings.TrimSpace(oldProf) != "" {
		resolved := project.ResolvePath(srcDir, oldProf)
		dstProf := filepath.Join(dstDir, "quant_out", "quant_profile.json")
		srcQOut := filepath.Join(srcDir, "quant_out")
		_, dstProfErr := os.Stat(dstProf)
		keepManualExternal := man.Compile.ProfilePolicy == "keep_manual" &&
			(srcDir == "" || !project.PathWithinDir(resolved, srcQOut))
		if !hardSameDir && dstProfErr == nil && !keepManualExternal {
			paramsCopy["quant_profile"] = "quant_out/quant_profile.json"
		} else {
			paramsCopy["quant_profile"] = project.RelOrClean(dstDir, resolved)
		}
	}
	man.Compile.OutDir = "bundle_out"
	man.Compile.Params = paramsCopy
	return &man
}

func (m *Model) createOrSaveProjectMode(dir, name string, mode overwriteMode) tea.Cmd {
	dir = coreclient.SanitizeInputPath(dir)
	if dir == "" {
		m.WB.SetError(m.Session.Loc.T("project.err_empty_dir"))
		return nil
	}
	if mode == overwritePrompt {
		if existing, ok := project.InspectExistingProject(dir); ok {
			m.promptOverwriteDir(
				dir,
				existing,
				func() tea.Cmd { return m.createOrSaveProjectMode(dir, name, overwriteSoft) },
				func() tea.Cmd { return m.createOrSaveProjectMode(dir, name, overwriteHard) },
			)
			return nil
		}
	}
	prevQuantOut := m.quantize.outDir
	if mode == overwriteHard {
		m.WB.CancelActiveTask()
		if err := project.CleanManagedEntries(dir); err != nil {
			m.WB.SetError(err.Error())
			m.WB.Log(m.Session.Loc.T("error.generic", map[string]any{"msg": err.Error()}))
			return nil
		}
		m.quantize.Reset()
		m.Session.ProjectManifest = nil
		m.Session.LatestQuantProfile = ""
		m.Session.Params["quant_profile"] = ""
	} else if m.quantize.report != nil && prevQuantOut != "" &&
		!project.SameDirPath(prevQuantOut, filepath.Join(dir, "quant_out")) {
		m.copyQuantSnapshotsIfMissing(prevQuantOut, filepath.Join(dir, "quant_out"))
		m.rebindCopiedQuantArtifacts(dir, prevQuantOut)
	}
	// Bind quant/bundle output dirs strictly inside the project directory before writing manifest.
	m.SetProjectOutDirs(dir)
	man := m.buildManifest(dir, name)
	if err := project.SaveManifest(dir, man, mode == overwriteSoft); err != nil {
		m.WB.SetError(err.Error())
		m.WB.Log(m.Session.Loc.T("error.generic", map[string]any{"msg": err.Error()}))
		return nil
	}
	m.Session.ProjectDir = dir
	m.Session.ProjectName = man.Name
	m.Session.ProjectManifest = man
	m.Session.ProjectDirty = false
	m.Session.ProjectInMemoryOnly = false
	m.Session.ProjectCompat = &project.CompatEval{Overall: project.SeverityOK}
	m.WB.SetError("")
	m.WB.SetStatus("status.project_saved")
	m.WB.Log(m.Session.Loc.TFallback("log.project_saved", "Project saved: {path}", map[string]any{"path": filepath.Join(dir, project.ManifestFileName)}))
	return nil
}

// SaveProjectAs saves the current session/project into dstDir copying lightweight artifacts
// (quant_out and .history) while leaving the original project directory untouched.
func (m *Model) SaveProjectAs(dstDir, name string, forceOverwrite bool) tea.Cmd {
	mode := overwritePrompt
	if forceOverwrite {
		mode = overwriteSoft
	}
	return m.saveProjectAsMode(dstDir, name, mode)
}

func (m *Model) saveProjectAsMode(dstDir, name string, mode overwriteMode) tea.Cmd {
	dstDir = coreclient.SanitizeInputPath(dstDir)
	if dstDir == "" {
		m.WB.SetError(m.Session.Loc.T("project.err_empty_dir"))
		return nil
	}
	if mode == overwritePrompt {
		if existing, ok := project.InspectExistingProject(dstDir); ok {
			m.promptOverwriteDir(
				dstDir,
				existing,
				func() tea.Cmd { return m.saveProjectAsMode(dstDir, name, overwriteSoft) },
				func() tea.Cmd { return m.saveProjectAsMode(dstDir, name, overwriteHard) },
			)
			return nil
		}
	}
	srcDir := m.Session.ProjectDir
	prevQuantOut := m.quantize.outDir
	sameDir := srcDir != "" && project.SameDirPath(srcDir, dstDir)
	hardSameDir := mode == overwriteHard && sameDir

	if mode == overwriteHard {
		m.WB.CancelActiveTask()
		if err := project.CleanManagedEntries(dstDir); err != nil {
			m.WB.SetError(err.Error())
			m.WB.Log(m.Session.Loc.T("error.generic", map[string]any{"msg": err.Error()}))
			return nil
		}
		if sameDir {
			m.quantize.Reset()
			m.Session.ProjectManifest = nil
			m.Session.LatestQuantProfile = ""
			m.Session.Params["quant_profile"] = ""
		}
	}
	if !hardSameDir {
		if srcDir != "" && !sameDir {
			if err := project.CopyLightProjectArtifacts(srcDir, dstDir); err != nil {
				m.WB.SetError(err.Error())
				m.WB.Log(m.Session.Loc.T("error.generic", map[string]any{"msg": err.Error()}))
				return nil
			}
		} else if srcDir == "" && m.quantize.report != nil && prevQuantOut != "" {
			m.copyQuantSnapshotsIfMissing(prevQuantOut, filepath.Join(dstDir, "quant_out"))
		}
	}

	// Snapshot mutable session/quantize paths so a SaveManifest failure rolls them back cleanly.
	oldOutDir := m.Session.OutDir
	oldQuantOut := m.quantize.outDir
	oldProf := m.quantize.profPath
	oldHTML := m.quantize.htmlPath
	oldLatestProf := m.Session.LatestQuantProfile
	oldParamProf, oldParamExists := m.Session.Params["quant_profile"]
	oldManifest := m.Session.ProjectManifest

	m.SetProjectOutDirs(dstDir)
	if !hardSameDir {
		m.rebindCopiedQuantArtifacts(dstDir, prevQuantOut)
	}
	man := m.buildManifest(dstDir, name)
	if m.Session.ONNXPath == "" && oldManifest != nil && strings.TrimSpace(oldManifest.Model.Path) != "" {
		man.Model = oldManifest.Model
		if srcDir != "" {
			man.Model.Path = project.RelOrClean(dstDir, project.ResolvePath(srcDir, oldManifest.Model.Path))
		}
	}
	man.CreatedAt = ""
	man.ProjectSchemaVersion = project.ProjectSchemaVersion
	man.Tool = project.ToolName
	man.CreatedBy = m.currentCompilerMeta()
	man.UnknownFields = nil
	if err := project.SaveManifest(dstDir, man, mode == overwriteSoft); err != nil {
		m.Session.OutDir = oldOutDir
		m.quantize.outDir = oldQuantOut
		m.quantize.profPath = oldProf
		m.quantize.htmlPath = oldHTML
		m.Session.LatestQuantProfile = oldLatestProf
		if oldParamExists {
			m.Session.Params["quant_profile"] = oldParamProf
		} else {
			delete(m.Session.Params, "quant_profile")
		}
		m.WB.SetError(err.Error())
		m.WB.Log(m.Session.Loc.T("error.generic", map[string]any{"msg": err.Error()}))
		return nil
	}
	m.Session.ProjectDir = dstDir
	m.Session.ProjectName = man.Name
	m.Session.ProjectManifest = man
	m.Session.ProjectDirty = false
	m.Session.ProjectInMemoryOnly = false
	m.Session.ProjectCompat = &project.CompatEval{Overall: project.SeverityOK}
	m.WB.SetError("")
	m.WB.SetStatus("status.project_saved")
	m.WB.Log(m.Session.Loc.TFallback("log.project_saved_as", "Project saved as: {path}", map[string]any{"path": filepath.Join(dstDir, project.ManifestFileName)}))
	return nil
}

// SaveAsNewProjectAndOpen migrates a warned/older project into a new dstDir (copying lightweight
// artifacts quant_out and .history), writes a clean current-version manifest, and opens it
// without modifying srcDir on disk. Disk migration completes strictly BEFORE mutating session state.
func (m *Model) SaveAsNewProjectAndOpen(srcDir, dstDir, name string, man *project.Manifest, eval project.CompatEval, forceOverwrite bool) tea.Cmd {
	mode := overwritePrompt
	if forceOverwrite {
		mode = overwriteSoft
	}
	return m.saveAsNewProjectAndOpenMode(srcDir, dstDir, name, man, eval, mode)
}

func (m *Model) saveAsNewProjectAndOpenMode(srcDir, dstDir, name string, man *project.Manifest, eval project.CompatEval, mode overwriteMode) tea.Cmd {
	dstDir = coreclient.SanitizeInputPath(dstDir)
	if dstDir == "" {
		m.WB.SetError(m.Session.Loc.T("project.err_empty_dir"))
		return nil
	}
	if mode == overwritePrompt {
		if existing, ok := project.InspectExistingProject(dstDir); ok {
			m.promptOverwriteDir(
				dstDir,
				existing,
				func() tea.Cmd { return m.saveAsNewProjectAndOpenMode(srcDir, dstDir, name, man, eval, overwriteSoft) },
				func() tea.Cmd { return m.saveAsNewProjectAndOpenMode(srcDir, dstDir, name, man, eval, overwriteHard) },
			)
			return nil
		}
	}
	sameDir := srcDir != "" && project.SameDirPath(srcDir, dstDir)
	hardSameDir := mode == overwriteHard && sameDir
	if mode == overwriteHard {
		m.WB.CancelActiveTask()
		if err := project.CleanManagedEntries(dstDir); err != nil {
			m.WB.SetError(err.Error())
			m.WB.Log(m.Session.Loc.T("error.generic", map[string]any{"msg": err.Error()}))
			return nil
		}
	}
	if !hardSameDir && srcDir != "" && !sameDir {
		if err := project.CopyLightProjectArtifacts(srcDir, dstDir); err != nil {
			m.WB.SetError(err.Error())
			m.WB.Log(m.Session.Loc.T("error.generic", map[string]any{"msg": err.Error()}))
			return nil
		}
	}
	newMan := m.buildMigratedManifest(srcDir, dstDir, name, man, hardSameDir)
	if err := project.SaveManifest(dstDir, newMan, mode == overwriteSoft); err != nil {
		m.WB.SetError(err.Error())
		m.WB.Log(m.Session.Loc.T("error.generic", map[string]any{"msg": err.Error()}))
		return nil
	}
	newEval := project.EvaluateCompat(dstDir, newMan, nil, m.currentCompilerMeta())
	bgInspect := m.applyLoadedProject(dstDir, newMan, newEval, false)
	m.WB.SetError("")
	m.WB.SetStatus("status.project_saved")
	m.WB.Log(m.Session.Loc.TFallback("log.project_saved_as", "Project saved as: {path}", map[string]any{"path": filepath.Join(dstDir, project.ManifestFileName)}))
	return bgInspect
}

func copyFileStreamAtomic(srcPath, dstPath string) error {
	in, err := os.Open(srcPath)
	if err != nil {
		return err
	}
	inClosed := false
	defer func() {
		if !inClosed {
			_ = in.Close()
		}
	}()
	tmp, err := os.CreateTemp(filepath.Dir(dstPath), "."+filepath.Base(dstPath)+".tmp.*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpName)
		}
	}()
	if _, err := io.Copy(tmp, in); err != nil {
		_ = tmp.Close()
		return err
	}
	inClosed = true
	if err := in.Close(); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := workbench.AtomicReplaceFile(tmpName, dstPath, 0o644); err != nil {
		return err
	}
	cleanup = false
	return nil
}

func (m *Model) resetSessionForProjectSwitch() {
	m.WB.CancelActiveTask()
	m.Session.ClearONNXPath()
	m.Session.CompileRes = nil
	m.Session.Analysis = nil
	m.Session.VerifyRes = nil
	m.Session.LatestQuantProfile = ""
	m.Session.VerifyAfterCompile = false
	m.Session.ResetParamsFromSchema()
	m.inspect.status = workbench.StatusIdle
	m.inspect.scroll = 0
	m.inspect.activeTaskID = 0
	m.compile.status = workbench.StatusIdle
	m.compile.evCh = nil
	m.compile.activeTaskID = 0
	m.compile.cursor = 0
	m.compile.edit = false
	m.compile.editBuf = ""
	m.analyze.status = workbench.StatusIdle
	m.analyze.activeTaskID = 0
	m.verify.status = workbench.StatusIdle
	m.verify.activeTaskID = 0
	m.verify.cursor = 0
	m.quantize.Reset()
	m.WB.RefreshLayout()
}

func (m *Model) autoSaveActiveProjectCmd() tea.Cmd {
	if m.Session.ProjectDir == "" || m.Session.ProjectInMemoryOnly {
		return nil
	}
	dir := m.Session.ProjectDir
	man := m.buildManifest(dir, m.Session.ProjectName)
	m.Session.autoSaveGen++
	gen := m.Session.autoSaveGen
	m.Session.ProjectManifest = man
	m.Session.ProjectDirty = false
	return func() tea.Msg {
		err := project.SaveManifest(dir, man, false)
		return autoSaveDoneMsg{gen: gen, path: filepath.Join(dir, project.ManifestFileName), err: err}
	}
}

func (m *Model) autoSaveActiveProject() {
	if m.Session.ProjectDir == "" || m.Session.ProjectInMemoryOnly {
		return
	}
	man := m.buildManifest(m.Session.ProjectDir, m.Session.ProjectName)
	if err := project.SaveManifest(m.Session.ProjectDir, man, false); err != nil {
		m.WB.Log(m.Session.Loc.T("error.generic", map[string]any{"msg": err.Error()}))
		return
	}
	m.Session.ProjectManifest = man
	m.Session.ProjectDirty = false
	m.WB.Log(m.Session.Loc.TFallback("log.project_autosaved", "Auto-saved project: {path}", map[string]any{
		"path": filepath.Join(m.Session.ProjectDir, project.ManifestFileName),
	}))
}

// SaveActiveProject saves the active project (or opens Save As / New Project if in-memory or none active).
func (m *Model) SaveActiveProject() tea.Cmd {
	if m.Session.ProjectDir == "" {
		m.OpenNewProjectModal()
		return nil
	}
	if m.Session.ProjectInMemoryOnly {
		m.OpenSaveProjectAsModal()
		return nil
	}
	return m.createOrSaveProjectMode(m.Session.ProjectDir, m.Session.ProjectName, overwriteSoft)
}

// ExecuteExportPackage exports the current workspace/project to an .anfc.zip archive.
func (m *Model) ExecuteExportPackage(opts project.ExportOptions, forceOverwrite bool) tea.Cmd {
	outZip := coreclient.SanitizeInputPath(opts.OutputZipPath)
	if outZip == "" {
		m.WB.SetError(m.Session.Loc.T("project.err_empty_dir"))
		return nil
	}
	if !strings.HasSuffix(strings.ToLower(outZip), ".zip") {
		outZip += project.ArchiveExt
	}
	opts.OutputZipPath = outZip
	if !forceOverwrite {
		if _, err := os.Stat(outZip); err == nil {
			m.promptOverwriteZip(outZip, opts)
			return nil
		}
	}
	baseDir := m.Session.ProjectDir
	if baseDir == "" {
		baseDir = m.activeWorkDir()
	}
	name := m.Session.ProjectName
	if name == "" {
		name = strings.TrimSuffix(filepath.Base(outZip), project.ArchiveExt)
		name = strings.TrimSuffix(name, ".zip")
	}
	man := m.buildManifest(baseDir, name)
	sum, err := project.ExportPackage(baseDir, man, opts)
	if err != nil {
		m.WB.SetError(err.Error())
		m.WB.Log(m.Session.Loc.T("error.generic", map[string]any{"msg": err.Error()}))
		return nil
	}
	m.WB.SetError("")
	m.WB.SetStatus("status.project_exported")
	m.WB.Log(m.Session.Loc.TFallback("log.project_exported", "Exported project package: {path} ({files} files, {bytes} B)", map[string]any{
		"path":  sum.ZipPath,
		"files": sum.FileCount,
		"bytes": sum.TotalBytes,
	}))
	return nil
}

// OpenProjectPath opens a project directory, anf_compiler.proj.json, or .anfc.zip archive.
// Cross-version differences, tool mismatch, or unknown fields ALWAYS halt in ConfirmRiskModal (never silent).
func (m *Model) OpenProjectPath(path string) tea.Cmd {
	cleaned := coreclient.SanitizeInputPath(path)
	if cleaned == "" {
		return nil
	}
	lower := strings.ToLower(cleaned)
	if strings.HasSuffix(lower, ".zip") {
		stem := strings.TrimSuffix(filepath.Base(cleaned), project.ArchiveExt)
		if stem == filepath.Base(cleaned) {
			stem = strings.TrimSuffix(filepath.Base(cleaned), filepath.Ext(cleaned))
		}
		destDir := filepath.Join(filepath.Dir(cleaned), stem)
		extractAndOpen := func(cleanFirst bool) tea.Cmd {
			if cleanFirst {
				if err := project.CleanManagedEntries(destDir); err != nil {
					m.WB.SetError(err.Error())
					return nil
				}
			}
			if err := project.ExtractPackage(cleaned, destDir); err != nil {
				if errors.Is(err, project.ErrDestNotEmptyNonProject) {
					m.WB.SetError(m.Session.Loc.TFallback("project.err_dest_nonproject",
						"Cannot extract: directory exists and is not an ANF project ({path})",
						map[string]any{"path": destDir}))
				} else {
					m.WB.SetError(err.Error())
				}
				m.WB.Log(m.Session.Loc.T("error.generic", map[string]any{"msg": err.Error()}))
				return nil
			}
			m.WB.Log(m.Session.Loc.TFallback("log.project_extracted", "Extracted project package to: {path}", map[string]any{"path": destDir}))
			return m.openProjectDir(destDir)
		}
		if existing, ok := project.InspectExistingProject(destDir); ok {
			m.promptOverwriteDir(destDir, existing,
				func() tea.Cmd { return extractAndOpen(false) },
				func() tea.Cmd { return extractAndOpen(true) },
			)
			return nil
		}
		return extractAndOpen(false)
	}
	return m.openProjectDir(cleaned)
}

func (m *Model) openProjectDir(dirOrFile string) tea.Cmd {
	projDir, man, unknownKeys, err := project.LoadManifest(dirOrFile)
	if err != nil {
		m.WB.SetError(err.Error())
		m.WB.Log(m.Session.Loc.T("error.generic", map[string]any{"msg": err.Error()}))
		return nil
	}
	eval := project.EvaluateCompat(projDir, man, unknownKeys, m.currentCompilerMeta())
	if eval.Overall == project.SeverityOK {
		return m.applyLoadedProject(projDir, man, eval, false)
	}

	loc := m.Session.Loc
	severe := eval.Overall == project.SeveritySevere
	titleKey := "project.asset_warn_title"
	if severe {
		titleKey = "project.severe_title"
	} else if eval.HasVersionOrSchemaIssue {
		titleKey = "project.warn_title"
	}
	var lines []string
	lines = append(lines, fmt.Sprintf("%s : %s (%s)", loc.T("project.field_name"), valueOrDash(man.Name), projDir))
	lines = append(lines, fmt.Sprintf("%s : anf v%s / core v%s / schema v%d",
		loc.T("project.field_version"),
		valueOrDash(man.CreatedBy.FrontendVersion),
		valueOrDash(man.CreatedBy.CoreVersion),
		man.ProjectSchemaVersion))
	lines = append(lines, "")
	for _, f := range eval.Findings {
		prefix := "[WARN]"
		if f.Severity == project.SeveritySevere {
			prefix = "[SEVERE]"
		}
		lines = append(lines, fmt.Sprintf(" %s %s", prefix, f.Message))
	}
	if eval.RecommendRebuild {
		lines = append(lines, "", loc.TFallback("project.recommend_rebuild",
			"Recommendation: rebuild this project with the current compiler version. Unknown/version mismatches carry risk."))
	}
	lines = append(lines, loc.TFallback("project.mem_only_note",
		"'Save As New Project' migrates to a new folder; 'In-Memory' never modifies disk anf_compiler.proj.json (Ctrl+S opens Save As)."))

	m.openRiskModalButtons(
		loc.T(titleKey),
		lines,
		severe,
		[]riskModalButton{
			{Label: loc.TFallback("project.btn_save_as_open", "Save As New Project & Open (Recommended)"), Run: func() tea.Cmd {
				m.OpenSaveAsFromWarning(projDir, man, eval)
				return nil
			}},
			{Label: loc.TFallback("project.btn_open_anyway", "Open Anyway (In-Memory)"), Danger: severe, Run: func() tea.Cmd {
				return m.applyLoadedProject(projDir, man, eval, true)
			}},
			{Label: loc.TFallback("project.btn_cancel", "Cancel")},
		},
	)
	return nil
}

func (m *Model) applyLoadedProject(projDir string, man *project.Manifest, eval project.CompatEval, inMemoryOnly bool) tea.Cmd {
	m.resetSessionForProjectSwitch()
	m.Session.ProjectDir = projDir
	m.Session.ProjectName = man.Name
	m.Session.ProjectManifest = man
	m.Session.ProjectDirty = false
	m.Session.ProjectInMemoryOnly = inMemoryOnly
	ev := eval
	m.Session.ProjectCompat = &ev

	// Default output dirs inside projectDir unless explicitly stored in manifest.
	m.SetProjectOutDirs(projDir)

	if man.Target != "" && m.Session.Schema != nil {
		for i, t := range m.Session.Schema.Targets {
			if t.ID == man.Target {
				m.Session.TargetIdx = i
				m.Session.ResetParamsFromSchema()
				break
			}
		}
	}
	var bgInspect tea.Cmd
	if man.Model.Path != "" {
		resolvedONNX := project.ResolvePath(projDir, man.Model.Path)
		if _, err := os.Stat(resolvedONNX); err == nil {
			m.Session.SetONNXPath(resolvedONNX)
			m.inspect.status = workbench.StatusIdle
			if man.Model.InspectedSHA256 != "" {
				if curH, herr := m.Session.CachedFileSHA256(resolvedONNX); herr == nil && strings.EqualFold(curH, man.Model.InspectedSHA256) {
					m.Session.InspectedSHA256 = man.Model.InspectedSHA256
					m.inspect.status = workbench.StatusPass
					if m.Session.Client != nil && m.Session.ModelInfo == nil {
						bgInspect = m.inspect.StartInspect()
					}
				}
			}
		} else {
			m.Session.ClearONNXPath()
			m.inspect.status = workbench.StatusIdle
		}
	}
	if man.Compile.OutDir != "" {
		m.Session.SetOutDir(project.ResolvePath(projDir, man.Compile.OutDir))
	}
	if man.Compile.ProfilePolicy != "" {
		m.compile.SetProfilePolicyByName(man.Compile.ProfilePolicy)
	}
	m.Session.VerifyAfterCompile = man.Compile.VerifyAfterCompile
	for k, v := range man.Compile.Params {
		if k == "quant_profile" || k == "sample" {
			if s, ok := v.(string); ok && s != "" {
				m.Session.Params[k] = project.ResolvePath(projDir, s)
				continue
			}
		}
		m.Session.Params[k] = v
	}

	m.quantize.ApplyProjectSpec(projDir, man.Quantize, eval.EnableDiffBaseline)
	if m.quantize.profPath != "" && m.Session.Params["quant_profile"] == "" {
		m.Session.LatestQuantProfile = m.quantize.profPath
		m.Session.Params["quant_profile"] = m.quantize.profPath
	}

	m.WB.SetStatus("status.project_opened")
	m.WB.Log(m.Session.Loc.TFallback("log.project_opened", "Project opened: {name} ({dir})", map[string]any{
		"name": man.Name,
		"dir":  projDir,
	}))
	for _, f := range eval.Findings {
		m.WB.Log(fmt.Sprintf("[PROJECT %s] %s", f.Code, f.Message))
	}
	if m.quantize.report != nil {
		m.WB.Navigate("quantize")
	} else if m.Session.ONNXPath != "" {
		m.WB.Navigate("inspect")
	} else {
		m.WB.Navigate("home")
	}
	return bgInspect
}

func existingOrParentDir(p string) string {
	cur := coreclient.SanitizeInputPath(p)
	if cur == "" {
		return "."
	}
	for {
		if info, err := os.Stat(cur); err == nil && info.IsDir() {
			return cur
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return "."
		}
		cur = parent
	}
}

func projectNewBox(w, h int) (mw, mh int) {
	return minInt(78, maxInt(50, w-6)), 10 // 8 inner lines (name, parent, subdir, preview, create, cancel, blank, hint) + 2 borders
}

func projectExportBox(w, h int) (mw, mh int) {
	return minInt(76, maxInt(50, w-8)), 9 // 7 inner lines + 2 borders
}

func (m *Model) projectRiskBodyAndBox(w, h int) (body []string, mw, mh int) {
	mw = minInt(84, maxInt(54, w-6))
	innerW := mw - 4
	btnCount := len(m.projState.riskButtons)
	if btnCount < 1 {
		btnCount = 1
	}
	overhead := btnCount + 4 // blank + divider + buttons + 2 borders
	for _, ln := range m.projState.riskLines {
		body = append(body, workbench.WrapDisplay(ln, innerW)...)
	}
	maxBody := maxInt(2, (h-4)-overhead)
	if len(body) > maxBody {
		body = append(body[:maxBody-1], "…")
	}
	mh = len(body) + overhead
	return body, mw, mh
}

func (m *Model) registerProjectModals() {
	commitNewProjectEdit := func() {
		if !m.projState.newEdit {
			return
		}
		if m.projState.newCursor == 0 {
			m.projState.newName = strings.TrimSpace(m.projState.newBuf)
		} else if m.projState.newCursor == 1 {
			m.projState.newParentDir = coreclient.SanitizeInputPath(m.projState.newBuf)
		}
		m.projState.newEdit = false
	}
	commitExportProjectEdit := func() {
		if !m.projState.expEdit {
			return
		}
		m.projState.expOutZip = coreclient.SanitizeInputPath(m.projState.expBuf)
		m.projState.expEdit = false
	}
	m.WB.RegisterModal(workbench.CustomModal{
		ID: "project_new",
		HandleMouse: func(msg tea.MouseMsg, w, h int) tea.Cmd {
			mw, mh := projectNewBox(w, h)
			mx, my := workbench.CenterBounds(w, h, mw, mh)
			if msg.Action != tea.MouseActionPress || msg.Button != tea.MouseButtonLeft {
				return nil
			}
			if msg.X < mx || msg.X >= mx+mw || msg.Y < my || msg.Y >= my+mh {
				m.WB.CloseModal()
				return nil
			}
			ly := msg.Y - my
			if ly == 0 && msg.X-mx >= mw-8 {
				m.WB.CloseModal()
				return nil
			}
			// Inner rows: 1=name(cur0), 2=parent(cur1), 3=subdir(cur2), 4=preview(ro), 5=create(cur3), 6=cancel(cur4)
			if m.projState.newEdit {
				commitNewProjectEdit()
			}
			switch ly {
			case 1:
				m.projState.newCursor = 0
				m.projState.newEdit = true
				m.projState.newBuf = m.projState.newName
			case 2:
				m.projState.newCursor = 1
				m.WB.OpenPicker(m.Session.Loc.T("picker.open_project_dir"), existingOrParentDir(m.projState.newParentDir), workbench.PickerDir, nil, func(sel string) tea.Cmd {
					if sel != "" {
						m.projState.newParentDir = sel
					}
					return nil
				})
			case 3:
				m.projState.newCursor = 2
				m.projState.newCreateSubdir = !m.projState.newCreateSubdir
			case 5:
				m.projState.newCursor = 3
				target := m.projState.effectiveNewProjectDir()
				m.WB.CloseModal()
				switch m.projState.modalKind {
				case projModalSaveAs:
					return m.SaveProjectAs(target, m.projState.newName, false)
				case projModalSaveAsOpen:
					return m.SaveAsNewProjectAndOpen(m.projState.pendingSrcDir, target, m.projState.newName, m.projState.pendingMan, m.projState.pendingEval, false)
				default:
					return m.CreateOrSaveProject(target, m.projState.newName, false)
				}
			case 6:
				m.projState.newCursor = 4
				m.WB.CloseModal()
			}
			return nil
		},
		HandleKey: func(msg tea.KeyMsg) (bool, tea.Cmd) {
			key := msg.String()
			if m.projState.newEdit {
				switch key {
				case "esc":
					m.projState.newEdit = false
				case "enter":
					commitNewProjectEdit()
				case "backspace":
					r := []rune(m.projState.newBuf)
					if len(r) > 0 {
						m.projState.newBuf = string(r[:len(r)-1])
					}
				default:
					for _, r := range msg.Runes {
						if isPrintableInputRune(r) {
							m.projState.newBuf += string(r)
						}
					}
				}
				return true, nil
			}
			switch key {
			case "esc", "q":
				m.WB.CloseModal()
			case "up", "k":
				if m.projState.newCursor > 0 {
					m.projState.newCursor--
				}
			case "down", "j":
				if m.projState.newCursor < 4 {
					m.projState.newCursor++
				}
			case "e":
				if m.projState.newCursor == 1 {
					m.projState.newEdit = true
					m.projState.newBuf = m.projState.newParentDir
				} else if m.projState.newCursor == 0 {
					m.projState.newEdit = true
					m.projState.newBuf = m.projState.newName
				}
			case "enter", " ":
				switch m.projState.newCursor {
				case 0:
					m.projState.newEdit = true
					m.projState.newBuf = m.projState.newName
				case 1:
					m.WB.OpenPicker(m.Session.Loc.T("picker.open_project_dir"), existingOrParentDir(m.projState.newParentDir), workbench.PickerDir, nil, func(sel string) tea.Cmd {
						if sel != "" {
							m.projState.newParentDir = sel
						}
						return nil
					})
				case 2:
					m.projState.newCreateSubdir = !m.projState.newCreateSubdir
				case 3:
					target := m.projState.effectiveNewProjectDir()
					m.WB.CloseModal()
					switch m.projState.modalKind {
					case projModalSaveAs:
						return true, m.SaveProjectAs(target, m.projState.newName, false)
					case projModalSaveAsOpen:
						return true, m.SaveAsNewProjectAndOpen(m.projState.pendingSrcDir, target, m.projState.newName, m.projState.pendingMan, m.projState.pendingEval, false)
					default:
						return true, m.CreateOrSaveProject(target, m.projState.newName, false)
					}
				case 4:
					m.WB.CloseModal()
				}
			}
			return true, nil
		},
		Render: func(w, h int, th workbench.Theme, ascii bool) string {
			loc := m.Session.Loc
			mw, mh := projectNewBox(w, h)
			innerW := mw - 4
			browseTag := loc.T("project.btn_browse")
			browseW := lipgloss.Width(browseTag) + 1
			row := func(idx int, label, val string) string {
				ptr := "  "
				if m.projState.newCursor == idx {
					ptr = "▸ "
				}
				prefix := ptr + workbench.PadRight(label, 20) + " : "
				pw := lipgloss.Width(prefix)
				if idx == 1 && !m.projState.newEdit {
					valAvail := maxInt(8, innerW-pw-browseW)
					left := prefix + workbench.TailFit(val, valAvail)
					gap := maxInt(1, innerW-lipgloss.Width(left)-lipgloss.Width(browseTag))
					txt := left + strings.Repeat(" ", gap) + browseTag
					if m.projState.newCursor == idx {
						return lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(workbench.PadRight(workbench.SliceColumns(txt, 0, innerW), innerW))
					}
					return left + strings.Repeat(" ", gap) + fg(th.Accent, false).Render(browseTag)
				}
				valAvail := maxInt(10, innerW-pw)
				if m.projState.newCursor == idx && m.projState.newEdit {
					val = workbench.InlineEditValue(m.projState.newBuf, valAvail, loc.T("input.enter_confirm"))
				}
				txt := prefix + val
				if m.projState.newCursor == idx {
					return lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(workbench.PadRight(workbench.Truncate(txt, innerW), innerW))
				}
				return workbench.Truncate(txt, innerW)
			}
			subdirStr := "○ " + loc.T("label.off")
			if m.projState.newCreateSubdir {
				subdirStr = fg(th.Green, true).Render("● " + loc.T("label.on"))
			}
			previewPrefix := "  " + workbench.PadRight(loc.T("project.field_actual_dir"), 20) + " : "
			previewLine := fg(th.Muted, false).Render(previewPrefix + workbench.TailFit(m.projState.effectiveNewProjectDir(), maxInt(10, innerW-lipgloss.Width(previewPrefix))))

			titleKey := "project.new_title"
			submitKey := "project.btn_create_save"
			switch m.projState.modalKind {
			case projModalSaveAs:
				titleKey = "project.save_as_title"
				submitKey = "project.btn_save_as"
			case projModalSaveAsOpen:
				titleKey = "project.save_as_open_title"
				submitKey = "project.btn_save_as_open_submit"
			}
			lines := []string{
				row(0, loc.T("project.field_name"), m.projState.newName),
				row(1, loc.T("project.field_parent_dir"), m.projState.newParentDir),
				row(2, loc.T("project.field_create_subdir"), subdirStr),
				previewLine,
				row(3, loc.T(submitKey), "⏎"),
				row(4, loc.T("project.btn_cancel"), "Esc"),
				"",
				fg(th.Muted, false).Render(loc.T("project.modal_hint")),
			}
			box := workbench.TitledBox(loc.T(titleKey), "Esc", strings.Join(lines, "\n"), mw, mh, true, th, ascii)
			return workbench.CenterOverlay(box, w, h)
		},
	})

	m.WB.RegisterModal(workbench.CustomModal{
		ID: "project_export",
		HandleMouse: func(msg tea.MouseMsg, w, h int) tea.Cmd {
			mw, mh := projectExportBox(w, h)
			mx, my := workbench.CenterBounds(w, h, mw, mh)
			if msg.Action != tea.MouseActionPress || msg.Button != tea.MouseButtonLeft {
				return nil
			}
			if msg.X < mx || msg.X >= mx+mw || msg.Y < my || msg.Y >= my+mh {
				m.WB.CloseModal()
				return nil
			}
			ly := msg.Y - my
			if ly == 0 && msg.X-mx >= mw-8 {
				m.WB.CloseModal()
				return nil
			}
			row := ly - 1
			if row >= 0 && row <= 4 {
				if m.projState.expEdit {
					commitExportProjectEdit()
				}
				m.projState.expCursor = row
				switch row {
				case 0:
					if m.projState.expMode == project.ExportLightweight {
						m.projState.expMode = project.ExportFullPortable
					} else {
						m.projState.expMode = project.ExportLightweight
					}
				case 1:
					m.projState.expIncludeCalib = !m.projState.expIncludeCalib
				case 2:
					baseName := filepath.Base(m.projState.expOutZip)
					if baseName == "" || baseName == "." {
						baseName = "anf_project" + project.ArchiveExt
					}
					m.WB.OpenPicker(m.Session.Loc.T("picker.open_export_dir"), existingOrParentDir(filepath.Dir(m.projState.expOutZip)), workbench.PickerDir, nil, func(sel string) tea.Cmd {
						if sel != "" {
							m.projState.expOutZip = filepath.Join(sel, baseName)
						}
						return nil
					})
				case 3:
					m.WB.CloseModal()
					return m.ExecuteExportPackage(project.ExportOptions{
						Mode:          m.projState.expMode,
						IncludeCalib:  m.projState.expIncludeCalib,
						OutputZipPath: m.projState.expOutZip,
					}, false)
				case 4:
					m.WB.CloseModal()
				}
			}
			return nil
		},
		HandleKey: func(msg tea.KeyMsg) (bool, tea.Cmd) {
			key := msg.String()
			if m.projState.expEdit {
				switch key {
				case "esc":
					m.projState.expEdit = false
				case "enter":
					commitExportProjectEdit()
				case "backspace":
					r := []rune(m.projState.expBuf)
					if len(r) > 0 {
						m.projState.expBuf = string(r[:len(r)-1])
					}
				default:
					for _, r := range msg.Runes {
						if isPrintableInputRune(r) {
							m.projState.expBuf += string(r)
						}
					}
				}
				return true, nil
			}
			switch key {
			case "esc", "q":
				m.WB.CloseModal()
			case "up", "k":
				if m.projState.expCursor > 0 {
					m.projState.expCursor--
				}
			case "down", "j":
				if m.projState.expCursor < 4 {
					m.projState.expCursor++
				}
			case "e":
				if m.projState.expCursor == 2 {
					m.projState.expEdit = true
					m.projState.expBuf = m.projState.expOutZip
				}
			case "enter", " ":
				switch m.projState.expCursor {
				case 0:
					if m.projState.expMode == project.ExportLightweight {
						m.projState.expMode = project.ExportFullPortable
					} else {
						m.projState.expMode = project.ExportLightweight
					}
				case 1:
					m.projState.expIncludeCalib = !m.projState.expIncludeCalib
				case 2:
					baseName := filepath.Base(m.projState.expOutZip)
					if baseName == "" || baseName == "." {
						baseName = "anf_project" + project.ArchiveExt
					}
					m.WB.OpenPicker(m.Session.Loc.T("picker.open_export_dir"), existingOrParentDir(filepath.Dir(m.projState.expOutZip)), workbench.PickerDir, nil, func(sel string) tea.Cmd {
						if sel != "" {
							m.projState.expOutZip = filepath.Join(sel, baseName)
						}
						return nil
					})
				case 3:
					m.WB.CloseModal()
					return true, m.ExecuteExportPackage(project.ExportOptions{
						Mode:          m.projState.expMode,
						IncludeCalib:  m.projState.expIncludeCalib,
						OutputZipPath: m.projState.expOutZip,
					}, false)
				case 4:
					m.WB.CloseModal()
				}
			}
			return true, nil
		},
		Render: func(w, h int, th workbench.Theme, ascii bool) string {
			loc := m.Session.Loc
			mw, mh := projectExportBox(w, h)
			innerW := mw - 4
			browseTag := loc.T("project.btn_browse")
			browseW := lipgloss.Width(browseTag) + 1
			modeStr := loc.T("project.export_light")
			if m.projState.expMode == project.ExportFullPortable {
				modeStr = loc.T("project.export_full")
			}
			calStr := loc.T("label.off")
			if m.projState.expIncludeCalib {
				calStr = loc.T("label.on")
			}
			row := func(idx int, label, val string) string {
				ptr := "  "
				if m.projState.expCursor == idx {
					ptr = "▸ "
				}
				prefix := ptr + workbench.PadRight(label, 18) + " : "
				pw := lipgloss.Width(prefix)
				if idx == 2 && !m.projState.expEdit {
					valAvail := maxInt(8, innerW-pw-browseW)
					left := prefix + workbench.TailFit(val, valAvail)
					gap := maxInt(1, innerW-lipgloss.Width(left)-lipgloss.Width(browseTag))
					txt := left + strings.Repeat(" ", gap) + browseTag
					if m.projState.expCursor == idx {
						return lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(workbench.PadRight(workbench.SliceColumns(txt, 0, innerW), innerW))
					}
					return left + strings.Repeat(" ", gap) + fg(th.Accent, false).Render(browseTag)
				}
				valAvail := maxInt(10, innerW-pw)
				if m.projState.expCursor == idx && m.projState.expEdit {
					val = workbench.InlineEditValue(m.projState.expBuf, valAvail, loc.T("input.enter_confirm"))
				}
				txt := prefix + val
				if m.projState.expCursor == idx {
					return lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(workbench.PadRight(workbench.Truncate(txt, innerW), innerW))
				}
				return workbench.Truncate(txt, innerW)
			}
			lines := []string{
				row(0, loc.T("project.field_mode"), modeStr),
				row(1, loc.T("project.field_calib"), calStr),
				row(2, loc.T("project.field_archive"), m.projState.expOutZip),
				row(3, loc.T("project.btn_export"), "⏎"),
				row(4, loc.T("project.btn_cancel"), "Esc"),
				"",
				fg(th.Muted, false).Render(loc.T("project.modal_hint")),
			}
			box := workbench.TitledBox(loc.T("project.export_title"), "Esc", strings.Join(lines, "\n"), mw, mh, true, th, ascii)
			return workbench.CenterOverlay(box, w, h)
		},
	})

	m.WB.RegisterModal(workbench.CustomModal{
		ID: "project_risk",
		HandleMouse: func(msg tea.MouseMsg, w, h int) tea.Cmd {
			if msg.Action != tea.MouseActionPress || msg.Button != tea.MouseButtonLeft {
				return nil
			}
			body, mw, mh := m.projectRiskBodyAndBox(w, h)
			mx, my := workbench.CenterBounds(w, h, mw, mh)
			if msg.X < mx || msg.X >= mx+mw || msg.Y < my || msg.Y >= my+mh {
				m.WB.CloseModal()
				return nil
			}
			ly := msg.Y - my
			if ly == 0 && msg.X-mx >= mw-8 {
				m.WB.CloseModal()
				return nil
			}
			firstBtnY := 1 + len(body) + 2 // border + body + blank + divider
			btnIdx := ly - firstBtnY
			if btnIdx >= 0 && btnIdx < len(m.projState.riskButtons) {
				cb := m.projState.riskButtons[btnIdx].Run
				m.WB.CloseModal()
				if cb != nil {
					return cb()
				}
			}
			return nil
		},
		HandleKey: func(msg tea.KeyMsg) (bool, tea.Cmd) {
			n := len(m.projState.riskButtons)
			if n == 0 {
				m.WB.CloseModal()
				return true, nil
			}
			switch msg.String() {
			case "esc", "q":
				m.WB.CloseModal()
			case "up", "k", "left":
				if m.projState.riskCursor > 0 {
					m.projState.riskCursor--
				}
			case "down", "j", "right":
				if m.projState.riskCursor+1 < n {
					m.projState.riskCursor++
				}
			case "enter", " ":
				idx := m.projState.riskCursor
				if idx >= 0 && idx < n {
					cb := m.projState.riskButtons[idx].Run
					m.WB.CloseModal()
					if cb != nil {
						return true, cb()
					}
					return true, nil
				}
				m.WB.CloseModal()
			}
			return true, nil
		},
		Render: func(w, h int, th workbench.Theme, ascii bool) string {
			body, mw, mh := m.projectRiskBodyAndBox(w, h)
			innerW := mw - 4
			accentCol := th.Amber
			if m.projState.riskSevere {
				accentCol = th.Red
			}
			var lines []string
			for _, wl := range body {
				if strings.HasPrefix(wl, " [SEVERE]") {
					lines = append(lines, fg(th.Red, true).Render(wl))
				} else if strings.HasPrefix(wl, " [WARN]") {
					lines = append(lines, fg(th.Amber, true).Render(wl))
				} else {
					lines = append(lines, wl)
				}
			}
			divCh := "─"
			if ascii {
				divCh = "-"
			}
			lines = append(lines, "", fg(accentCol, false).Render(strings.Repeat(divCh, innerW)))
			for idx, btn := range m.projState.riskButtons {
				ptr := "  "
				if m.projState.riskCursor == idx {
					ptr = "▸ "
				}
				txt := ptr + btn.Label
				if m.projState.riskCursor == idx {
					bg := th.SelectionBg
					if btn.Danger {
						bg = th.Red
					}
					lines = append(lines, lipgloss.NewStyle().Background(bg).Foreground(th.SelectionFg).Bold(true).Render(workbench.PadRight(workbench.Truncate(txt, innerW), innerW)))
				} else if btn.Danger {
					lines = append(lines, fg(th.Red, false).Render(workbench.Truncate(txt, innerW)))
				} else {
					lines = append(lines, workbench.Truncate(txt, innerW))
				}
			}
			customTh := th
			customTh.BorderFocus = accentCol
			customTh.Accent = accentCol
			box := workbench.TitledBox(m.projState.riskTitle, "Esc", strings.Join(lines, "\n"), mw, mh, true, customTh, ascii)
			return workbench.CenterOverlay(box, w, h)
		},
	})
}
