package tui

import (
	"fmt"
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

type projectModalState struct {
	// New Project modal
	newCursor int
	newName   string
	newDir    string
	newEdit   bool
	newBuf    string

	// Export Project modal
	expCursor       int
	expMode         project.ExportMode
	expIncludeCalib bool
	expOutZip       string
	expEdit         bool
	expBuf          string

	// Shared Confirm / Risk Warning modal
	riskTitle        string
	riskLines        []string
	riskSevere       bool
	riskConfirmLabel string
	riskCancelLabel  string
	riskCursor       int // 0 = confirm, 1 = cancel
	riskOnConfirm    func() tea.Cmd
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
		if h, err := project.FileSHA256(m.Session.ONNXPath); err == nil {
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

// OpenNewProjectModal opens the New Project dialog.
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
	m.projState.newName = defaultName
	m.projState.newDir = filepath.Join(base, defaultName)
	m.projState.newCursor = 0
	m.projState.newEdit = false
	m.projState.newBuf = ""
	m.WB.OpenCustomModal("project_new")
}

// OpenExportProjectModal opens the Export Project Package (.anfproj.zip) dialog.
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

func (m *Model) openConfirmRiskModal(title string, lines []string, severe bool, confirmLabel, cancelLabel string, onConfirm func() tea.Cmd) {
	m.projState.riskTitle = title
	m.projState.riskLines = lines
	m.projState.riskSevere = severe
	m.projState.riskConfirmLabel = confirmLabel
	m.projState.riskCancelLabel = cancelLabel
	m.projState.riskCursor = 1 // Default to Cancel for safety!
	m.projState.riskOnConfirm = onConfirm
	m.WB.OpenCustomModal("project_risk")
}

func (m *Model) promptOverwriteDir(dir string, existing *project.Manifest, onConfirmed func() tea.Cmd) {
	loc := m.Session.Loc
	infoLines := []string{
		loc.TFallback("project.overwrite_msg", "Directory already contains an ANF project:"),
		"  " + dir,
		fmt.Sprintf("  %s : %s", loc.T("project.field_name"), valueOrDash(existing.Name)),
		fmt.Sprintf("  %s : %s", loc.T("project.field_model"), valueOrDash(existing.Model.OriginalName)),
		fmt.Sprintf("  %s : v%s / core %s", loc.T("project.field_version"), valueOrDash(existing.CreatedBy.FrontendVersion), valueOrDash(existing.CreatedBy.CoreVersion)),
		"",
		loc.TFallback("project.overwrite_hint", "Overwriting keeps a backup copy (anf_project.json.bak)."),
	}
	m.openConfirmRiskModal(
		loc.TFallback("project.overwrite_title", "Project Already Exists — Overwrite?"),
		infoLines,
		false,
		loc.TFallback("project.btn_overwrite", "Overwrite (keep .bak)"),
		loc.TFallback("project.btn_cancel", "Cancel"),
		onConfirmed,
	)
}

func (m *Model) promptOverwriteZip(zipPath string, onConfirmed func() tea.Cmd) {
	loc := m.Session.Loc
	lines := []string{
		loc.TFallback("project.overwrite_zip_msg", "Archive file already exists:"),
		"  " + zipPath,
	}
	if peek, err := project.PeekArchiveManifest(zipPath); err == nil {
		lines = append(lines, fmt.Sprintf("  %s : %s (v%s)", loc.T("project.field_name"), peek.Name, valueOrDash(peek.CreatedBy.FrontendVersion)))
	}
	m.openConfirmRiskModal(
		loc.TFallback("project.overwrite_title", "Overwrite Existing Archive?"),
		lines,
		false,
		loc.TFallback("project.btn_overwrite", "Overwrite"),
		loc.TFallback("project.btn_cancel", "Cancel"),
		onConfirmed,
	)
}

// CreateOrSaveProject validates directory overwrite safety and writes anf_project.json.
func (m *Model) CreateOrSaveProject(dir, name string, forceOverwrite bool) tea.Cmd {
	dir = coreclient.SanitizeInputPath(dir)
	if dir == "" {
		m.WB.SetError(m.Session.Loc.T("project.err_empty_dir"))
		return nil
	}
	if !forceOverwrite {
		if existing, ok := project.InspectExistingProject(dir); ok {
			m.promptOverwriteDir(dir, existing, func() tea.Cmd {
				return m.CreateOrSaveProject(dir, name, true)
			})
			return nil
		}
	}
	man := m.buildManifest(dir, name)
	if err := project.SaveManifest(dir, man, forceOverwrite); err != nil {
		m.WB.SetError(err.Error())
		m.WB.Log(m.Session.Loc.T("error.generic", map[string]any{"msg": err.Error()}))
		return nil
	}
	m.Session.ProjectDir = dir
	m.Session.ProjectName = man.Name
	m.Session.ProjectManifest = man
	m.Session.ProjectCompat = &project.CompatEval{Overall: project.SeverityOK}
	m.WB.SetError("")
	m.WB.SetStatus("status.project_saved")
	m.WB.Log(m.Session.Loc.TFallback("log.project_saved", "Project saved: {path}", map[string]any{"path": filepath.Join(dir, project.ManifestFileName)}))
	return nil
}

// SaveActiveProject saves the active project (or opens the New Project dialog if none is active).
func (m *Model) SaveActiveProject() tea.Cmd {
	if m.Session.ProjectDir == "" {
		m.OpenNewProjectModal()
		return nil
	}
	return m.CreateOrSaveProject(m.Session.ProjectDir, m.Session.ProjectName, true)
}

// ExecuteExportPackage exports the current workspace/project to an .anfproj.zip archive.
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
			m.promptOverwriteZip(outZip, func() tea.Cmd {
				return m.ExecuteExportPackage(opts, true)
			})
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

// OpenProjectPath opens a project directory, anf_project.json, or .anfproj.zip archive.
// Cross-version differences or unknown fields ALWAYS halt in ConfirmRiskModal (never silent).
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
		extractAndOpen := func() tea.Cmd {
			if err := project.ExtractPackage(cleaned, destDir); err != nil {
				m.WB.SetError(err.Error())
				m.WB.Log(m.Session.Loc.T("error.generic", map[string]any{"msg": err.Error()}))
				return nil
			}
			m.WB.Log(m.Session.Loc.TFallback("log.project_extracted", "Extracted project package to: {path}", map[string]any{"path": destDir}))
			return m.openProjectDir(destDir)
		}
		if existing, ok := project.InspectExistingProject(destDir); ok {
			m.promptOverwriteDir(destDir, existing, extractAndOpen)
			return nil
		}
		return extractAndOpen()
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
		return m.applyLoadedProject(projDir, man, eval)
	}

	loc := m.Session.Loc
	severe := eval.Overall == project.SeveritySevere
	titleKey := "project.warn_title"
	if severe {
		titleKey = "project.severe_title"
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
		"Continuing loads the project strictly in memory (anf_project.json on disk is NOT modified)."))

	m.openConfirmRiskModal(
		loc.T(titleKey),
		lines,
		severe,
		loc.TFallback("project.btn_open_anyway", "Open Anyway (In-Memory)"),
		loc.TFallback("project.btn_cancel", "Cancel"),
		func() tea.Cmd {
			return m.applyLoadedProject(projDir, man, eval)
		},
	)
	return nil
}

func (m *Model) applyLoadedProject(projDir string, man *project.Manifest, eval project.CompatEval) tea.Cmd {
	m.Session.ProjectDir = projDir
	m.Session.ProjectName = man.Name
	m.Session.ProjectManifest = man
	ev := eval
	m.Session.ProjectCompat = &ev

	if man.Target != "" && m.Session.Schema != nil {
		for i, t := range m.Session.Schema.Targets {
			if t.ID == man.Target {
				m.Session.TargetIdx = i
				m.Session.ResetParamsFromSchema()
				break
			}
		}
	}
	if man.Model.Path != "" {
		resolvedONNX := project.ResolvePath(projDir, man.Model.Path)
		if _, err := os.Stat(resolvedONNX); err == nil {
			m.Session.SetONNXPath(resolvedONNX)
		} else {
			m.Session.ClearONNXPath()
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
		if (k == "quant_profile" || k == "sample") {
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
	return nil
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
	return minInt(74, maxInt(48, w-8)), 8 // 6 inner lines + 2 borders
}

func projectExportBox(w, h int) (mw, mh int) {
	return minInt(76, maxInt(50, w-8)), 9 // 7 inner lines + 2 borders
}

func (m *Model) projectRiskBodyAndBox(w, h int) (body []string, mw, mh int) {
	mw = minInt(82, maxInt(54, w-6))
	innerW := mw - 4
	for _, ln := range m.projState.riskLines {
		body = append(body, workbench.WrapDisplay(ln, innerW)...)
	}
	maxBody := maxInt(2, (h-4)-6)
	if len(body) > maxBody {
		body = append(body[:maxBody-1], "…")
	}
	mh = len(body) + 6 // body + blank + divider + 2 button lines + 2 borders
	return body, mw, mh
}

func (m *Model) registerProjectModals() {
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
			row := ly - 1
			if row >= 0 && row <= 3 {
				m.projState.newCursor = row
				m.projState.newEdit = false
				switch row {
				case 0:
					m.projState.newEdit = true
					m.projState.newBuf = m.projState.newName
				case 1:
					m.WB.OpenPicker(m.Session.Loc.T("picker.open_project_dir"), existingOrParentDir(m.projState.newDir), workbench.PickerDir, nil, func(sel string) tea.Cmd {
						if sel != "" {
							m.projState.newDir = sel
						}
						return nil
					})
				case 2:
					m.WB.CloseModal()
					return m.CreateOrSaveProject(m.projState.newDir, m.projState.newName, false)
				case 3:
					m.WB.CloseModal()
				}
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
					if m.projState.newCursor == 0 {
						m.projState.newName = strings.TrimSpace(m.projState.newBuf)
					} else if m.projState.newCursor == 1 {
						m.projState.newDir = coreclient.SanitizeInputPath(m.projState.newBuf)
					}
					m.projState.newEdit = false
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
				if m.projState.newCursor < 3 {
					m.projState.newCursor++
				}
			case "e":
				if m.projState.newCursor == 1 {
					m.projState.newEdit = true
					m.projState.newBuf = m.projState.newDir
				}
			case "enter", " ":
				switch m.projState.newCursor {
				case 0:
					m.projState.newEdit = true
					m.projState.newBuf = m.projState.newName
				case 1:
					m.WB.OpenPicker(m.Session.Loc.T("picker.open_project_dir"), existingOrParentDir(m.projState.newDir), workbench.PickerDir, nil, func(sel string) tea.Cmd {
						if sel != "" {
							m.projState.newDir = sel
						}
						return nil
					})
				case 2:
					m.WB.CloseModal()
					return true, m.CreateOrSaveProject(m.projState.newDir, m.projState.newName, false)
				case 3:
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
				prefix := ptr + workbench.PadRight(label, 16) + " : "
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
					val = workbench.TailFit(m.projState.newBuf, maxInt(4, valAvail-1)) + "█"
				}
				txt := prefix + val
				if m.projState.newCursor == idx {
					return lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(workbench.PadRight(workbench.Truncate(txt, innerW), innerW))
				}
				return workbench.Truncate(txt, innerW)
			}
			lines := []string{
				row(0, loc.T("project.field_name"), m.projState.newName),
				row(1, loc.T("project.field_dir"), m.projState.newDir),
				row(2, loc.T("project.btn_create_save"), "⏎"),
				row(3, loc.T("project.btn_cancel"), "Esc"),
				"",
				fg(th.Muted, false).Render(loc.T("project.modal_hint")),
			}
			box := workbench.TitledBox(loc.T("project.new_title"), "Esc", strings.Join(lines, "\n"), mw, mh, true, th, ascii)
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
				m.projState.expCursor = row
				m.projState.expEdit = false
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
					m.projState.expOutZip = coreclient.SanitizeInputPath(m.projState.expBuf)
					m.projState.expEdit = false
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
					val = workbench.TailFit(m.projState.expBuf, maxInt(4, valAvail-1)) + "█"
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
			_, mw, mh := m.projectRiskBodyAndBox(w, h)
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
			if ly == mh-3 {
				cb := m.projState.riskOnConfirm
				m.WB.CloseModal()
				if cb != nil {
					return cb()
				}
			} else if ly == mh-2 {
				m.WB.CloseModal()
			}
			return nil
		},
		HandleKey: func(msg tea.KeyMsg) (bool, tea.Cmd) {
			switch msg.String() {
			case "esc", "q":
				m.WB.CloseModal()
			case "up", "k", "left":
				m.projState.riskCursor = 0
			case "down", "j", "right":
				m.projState.riskCursor = 1
			case "enter", " ":
				if m.projState.riskCursor == 0 {
					cb := m.projState.riskOnConfirm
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
			btnRow := func(idx int, label string) string {
				ptr := "  "
				if m.projState.riskCursor == idx {
					ptr = "▸ "
				}
				txt := ptr + label
				if m.projState.riskCursor == idx {
					return lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(workbench.PadRight(workbench.Truncate(txt, innerW), innerW))
				}
				return txt
			}
			lines = append(lines,
				"",
				fg(accentCol, false).Render(strings.Repeat(divCh, innerW)),
				btnRow(0, m.projState.riskConfirmLabel),
				btnRow(1, m.projState.riskCancelLabel),
			)
			customTh := th
			customTh.BorderFocus = accentCol
			customTh.Accent = accentCol
			box := workbench.TitledBox(m.projState.riskTitle, "Esc", strings.Join(lines, "\n"), mw, mh, true, customTh, ascii)
			return workbench.CenterOverlay(box, w, h)
		},
	})
}
