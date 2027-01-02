package tui

import (
	"fmt"
	"os"
	"runtime"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/coreclient"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/i18n"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/project"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/quantreport"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/pkg/workbench"
)

// Model wraps the pluggable Workbench shell and compiler PagePlugins while preserving the public tea.Model API.
type Model struct {
	WB      *workbench.Workbench
	Session *CompilerSession

	home      *HomePlugin
	inspect   *InspectPlugin
	quantize  *QuantizePlugin
	compile   *CompilePlugin
	analyze   *AnalyzePlugin
	verify    *VerifyPlugin
	projState *projectModalState
}

// NewModel creates the ANF Compiler Workbench assembled on top of pkg/workbench.
func NewModel(client *coreclient.Client, schema *coreclient.SchemaDocument, loc *i18n.Bundle, initialONNX, initialOut string) Model {
	if initialOut == "" {
		initialOut = "./bundle_out"
	}
	wd, _ := os.Getwd()
	s := &CompilerSession{
		Client:          client,
		Schema:          schema,
		Loc:             loc,
		WorkDir:         wd,
		ONNXPath:        initialONNX,
		OutDir:          initialOut,
		Params:          make(map[string]any),
		CompatBundleDir: initialOut,
		OOCParallel:     client == nil || !client.OOCDisabled,
		OOCMemMB: func() int {
			if client != nil {
				return client.OOCMemMB
			}
			return 0
		}(),
	}
	if initialONNX != "" {
		s.SetONNXPath(initialONNX)
	}
	s.ResetParamsFromSchema()
	s.RunCompatAnalysis()

	m := Model{Session: s, projState: &projectModalState{}}
	m.inspect = newInspectPlugin(s)
	m.quantize = newQuantizePlugin(s)
	m.compile = newCompilePlugin(s)
	m.analyze = newAnalyzePlugin(s)
	m.verify = newVerifyPlugin(s)

	openGlobal := func(kind string) tea.Cmd {
		switch kind {
		case "onnx":
			m.WB.OpenPicker(loc.T("picker.open_onnx"), s.ONNXPath, workbench.PickerFile, []string{".onnx"}, func(sel string) tea.Cmd {
				if sel == "" {
					s.ClearONNXPath()
					s.MarkProjectDirty(m.WB)
					return nil
				}
				s.SetONNXPath(sel)
				s.MarkProjectDirty(m.WB)
				m.WB.Navigate("inspect")
				return m.inspect.StartInspect()
			})
		case "bundle":
			m.WB.OpenPicker(loc.T("picker.open_bundle"), s.OutDir, workbench.PickerDir, nil, func(sel string) tea.Cmd {
				if sel == "" {
					return nil
				}
				s.SetOutDir(sel)
				m.WB.Navigate("analyze")
				return m.analyze.StartAnalyze()
			})
		case "report":
			m.WB.OpenPicker(loc.T("picker.open_report"), m.quantize.outDir, workbench.PickerFile, []string{".json"}, func(sel string) tea.Cmd {
				if sel == "" {
					return nil
				}
				rep, err := quantreport.LoadReport(sel)
				if err != nil {
					m.WB.SetError(err.Error())
					m.WB.Log("Load quant report failed: " + err.Error())
					return nil
				}
				m.quantize.SetReport(rep)
				m.WB.Navigate("quantize")
				m.WB.Log("Loaded quant report: " + sel)
				return nil
			})
		case "new_project":
			m.OpenNewProjectModal()
		case "open_project":
			m.WB.OpenPicker(loc.T("picker.open_project"), m.activeWorkDir(), workbench.PickerAny, []string{".json", ".zip"}, func(sel string) tea.Cmd {
				if sel == "" {
					return nil
				}
				return m.OpenProjectPath(sel)
			})
		case "save_project":
			return m.SaveActiveProject()
		case "save_project_as":
			m.OpenSaveProjectAsModal()
		case "export_project":
			m.OpenExportProjectModal()
		}
		return nil
	}
	m.home = newHomePlugin(s, openGlobal)

	m.WB = workbench.New(workbench.Config{
		AppName:      "ANF Compiler",
		Loc:          loc,
		AboutModalID: "about",
		OnSave: func() tea.Cmd {
			return m.SaveActiveProject()
		},
		ContextBadge: func(th workbench.Theme, maxW int) string {
			base := s.ShortBase(s.ONNXPath)
			if s.ONNXPath == "" {
				base = ""
			}
			if s.ProjectName != "" {
				ramSuffix := ""
				if s.ProjectInMemoryOnly {
					ramSuffix = " (RAM)"
				}
				if s.ProjectDirty {
					label := "[" + s.ProjectName + "*" + ramSuffix + " Ctrl+S]"
					if lipgloss.Width(label)+2 > maxW {
						label = "[" + s.ProjectName + "*" + ramSuffix + "]"
					}
					pill := lipgloss.NewStyle().Background(th.Amber).Foreground(lipgloss.Color("#0f172a")).Bold(true).Render(" " + label + " ")
					if base != "" && lipgloss.Width(label)+4+len(base) <= maxW+8 {
						return pill + " " + lipgloss.NewStyle().Foreground(th.Muted).Render(workbench.Truncate(base, 18))
					}
					return pill
				}
				txt := "[" + s.ProjectName + ramSuffix + "]"
				if base != "" {
					txt += " " + base
				}
				return lipgloss.NewStyle().Foreground(th.Muted).Render(workbench.Truncate(txt, maxW))
			}
			if base == "" {
				return ""
			}
			return lipgloss.NewStyle().Foreground(th.Muted).Render(workbench.Truncate(base, 24))
		},
		ContextSummary: func() string {
			base := s.ShortBase(s.ONNXPath)
			if s.ONNXPath == "" {
				base = ""
			}
			if s.ProjectName != "" {
				tag := "[" + s.ProjectName
				if s.ProjectDirty {
					tag += "*"
				}
				if s.ProjectInMemoryOnly {
					tag += " (RAM)"
				}
				tag += "]"
				if base != "" {
					return tag + " " + base
				}
				return tag
			}
			return base
		},
		FileItems: func() []workbench.MenuItemSpec {
			return []workbench.MenuItemSpec{
				{Key: 'n', Label: loc.T("menu.item.new_project"), Run: func() tea.Cmd { return openGlobal("new_project") }},
				{Key: 'p', Label: loc.T("menu.item.open_project"), Run: func() tea.Cmd { return openGlobal("open_project") }},
				{Key: 's', Label: loc.T("menu.item.save_project"), Detail: "Ctrl+S", Run: func() tea.Cmd { return openGlobal("save_project") }},
				{Key: 'a', Label: loc.T("menu.item.save_project_as"), Run: func() tea.Cmd { return openGlobal("save_project_as") }},
				{Key: 'x', Label: loc.T("menu.item.export_project"), Run: func() tea.Cmd { return openGlobal("export_project") }},
				{Key: 'o', Label: loc.T("menu.item.open_onnx"), Run: func() tea.Cmd { return openGlobal("onnx") }},
				{Key: 'b', Label: loc.T("menu.item.open_bundle"), Run: func() tea.Cmd { return openGlobal("bundle") }},
				{Key: 'q', Label: loc.T("menu.item.open_report"), Run: func() tea.Cmd { return openGlobal("report") }},
			}
		},
		TargetLabel: func() string {
			if t := s.CurrentTarget(); t != nil {
				if t.ID == "kv260" {
					return "K26 SOM"
				}
				return t.ID
			}
			return "-"
		},
		TargetItems: func() []workbench.MenuItemSpec {
			var items []workbench.MenuItemSpec
			if s.Schema != nil {
				for i, t := range s.Schema.Targets {
					idx := i
					sel := i == s.TargetIdx
					items = append(items, workbench.MenuItemSpec{
						Key:     rune('1' + i),
						Label:   s.FormatTargetLabel(t.ID),
						Checked: &sel,
						Detail:  t.DisplayName,
						Run: func() tea.Cmd {
							s.TargetIdx = idx
							s.ResetParamsFromSchema()
							s.MarkProjectDirty(m.WB)
							m.WB.Log(fmt.Sprintf("Target switched to %s", s.Schema.Targets[idx].ID))
							return nil
						},
					})
				}
			}
			items = append(items, workbench.MenuItemSpec{
				Key:   'c',
				Label: loc.T("menu.item.compat"),
				Run: func() tea.Cmd {
					s.RunCompatAnalysis()
					m.WB.OpenCustomModal("compat")
					return nil
				},
			})
			return items
		},
		SettingsItems: func() []workbench.MenuItemSpec {
			ign := s.IgnoreCompat
			autoSave := s.AutoSaveProject
			return []workbench.MenuItemSpec{
				{Key: 'i', Label: loc.T("menu.item.ignore_compat"), Checked: &ign, Run: func() tea.Cmd {
					s.IgnoreCompat = !s.IgnoreCompat
					s.RunCompatAnalysis()
					return nil
				}},
				{Key: 'p', Label: loc.T("menu.item.auto_save_project"), Checked: &autoSave, Run: func() tea.Cmd {
					s.AutoSaveProject = !s.AutoSaveProject
					return nil
				}},
				{Key: 'n', Label: loc.T("menu.item.cpu_threads"), Detail: func() string {
					hw := runtime.NumCPU()
					thTxt := loc.T("cpu.auto", map[string]any{"cap": AutoThreadsCap(hw), "total": hw})
					if s.Threads > 0 {
						thTxt = loc.T("cpu.cores", map[string]any{"n": s.Threads})
					}
					oocTxt := loc.T("cpu.ooc_off")
					if s.OOCParallel {
						oocTxt = loc.T("cpu.ooc_on")
					}
					return thTxt + "·" + oocTxt
				}(), Run: func() tea.Cmd {
					s.ThreadsEdit = false
					s.OOCMemEdit = false
					m.WB.OpenCustomModal("threads")
					return nil
				}},
				{Key: 'c', Label: loc.T("menu.item.open_config_ws"), Detail: ".anf", Run: func() tea.Cmd {
					return m.OpenConfigInEditor(false)
				}},
				{Key: 'o', Label: loc.T("menu.item.open_config_global"), Detail: "~/.anf", Run: func() tea.Cmd {
					return m.OpenConfigInEditor(true)
				}},
				{Key: 's', Label: loc.T("menu.item.save_config_ws"), Run: func() tea.Cmd {
					_ = m.SavePersistentConfig(false)
					return nil
				}},
				{Key: 'u', Label: loc.T("menu.item.save_config_global"), Run: func() tea.Cmd {
					_ = m.SavePersistentConfig(true)
					return nil
				}},
				{Key: 'r', Label: loc.T("menu.item.reload_config"), Run: func() tea.Cmd {
					return m.ReloadPersistentConfig()
				}},
			}
		},
	})

	m.WB.RegisterModal(s.CompatModal(m.WB))
	m.WB.RegisterModal(s.AboutModal(m.WB))
	m.WB.RegisterModal(s.ThreadsModal(m.WB))
	m.registerProjectModals()
	m.WB.RegisterPage(m.home)
	m.WB.RegisterPage(m.inspect)
	m.WB.RegisterPage(m.quantize)
	m.WB.RegisterPage(m.compile)
	m.WB.RegisterPage(m.analyze)
	m.WB.RegisterPage(m.verify)

	s.CheckPrereqInspect = func(onContinue func() tea.Cmd) bool {
		if s.ONNXPath == "" {
			return false
		}
		if s.InspectedSHA256 != "" {
			if curH, herr := s.CachedFileSHA256(s.ONNXPath); herr != nil || !strings.EqualFold(curH, s.InspectedSHA256) {
				s.InspectedSHA256 = ""
				s.ModelInfo = nil
				m.inspect.status = workbench.StatusIdle
			}
		}
		if s.InspectedSHA256 == "" && m.inspect.status == workbench.StatusPass {
			m.inspect.status = workbench.StatusIdle
		}
		if m.inspect.Status() == workbench.StatusPass {
			return false
		}
		m.openRiskModalButtons(
			loc.T("flow.prereq_inspect_title"),
			[]string{
				loc.T("flow.prereq_inspect_body"),
				"  ONNX : " + s.ONNXPath,
			},
			false,
			[]riskModalButton{
				{Label: loc.T("flow.btn_run_inspect_continue"), Run: func() tea.Cmd {
					s.PendingAfterInspect = onContinue
					return m.inspect.StartInspect()
				}},
				{Label: loc.T("project.btn_cancel")},
			},
		)
		m.projState.riskCursor = 0 // Default to convenient 1-click "Run Inspect & Continue"
		return true
	}

	s.CheckInMemoryWriteGuard = func(targetOut string) bool {
		if !s.ProjectInMemoryOnly || strings.TrimSpace(s.ProjectDir) == "" {
			return false
		}
		if !project.PathWithinDir(targetOut, s.ProjectDir) {
			return false
		}
		m.openRiskModalButtons(
			loc.T("project.ram_guard_title"),
			[]string{
				loc.T("project.ram_guard_body"),
				"  " + s.ProjectDir,
				"  → " + targetOut,
			},
			false,
			[]riskModalButton{
				{Label: loc.T("project.btn_save_as"), Run: func() tea.Cmd {
					m.OpenSaveProjectAsModal()
					return nil
				}},
				{Label: loc.T("project.btn_cancel")},
			},
		)
		m.projState.riskCursor = 0
		return true
	}

	m.WB.Bus().Subscribe("project.dirty", func(_ any) {
		if m.Session.ProjectDir != "" && m.Session.AutoSaveProject && !m.Session.ProjectInMemoryOnly {
			// Flag pending async save; dispatched off the main render path in Update().
			m.Session.ProjectDirty = true
		}
	})

	if client != nil {
		m.WB.Log(loc.T("log.core_found", map[string]any{"path": client.CoreBin}))
	}
	return m
}

// SetIgnoreCompat toggles the compatibility gate override flag.
func (m *Model) SetIgnoreCompat(ignore bool) {
	m.Session.IgnoreCompat = ignore
	m.Session.RunCompatAnalysis()
}

// SetASCIIMode switches frames and charts between Unicode/Braille and pure ASCII.
func (m *Model) SetASCIIMode(ascii bool) {
	m.WB.SetASCIIMode(ascii)
}

// SetPipelineOptions applies startup CLI flags to shared session params.
func (m *Model) SetPipelineOptions(pipeline string, compact bool, threshold *float64) {
	m.Session.Params["pipeline"] = pipeline
	if compact {
		m.Session.Params["compact_heads"] = true
	}
	if threshold != nil {
		m.Session.Params["nms_threshold"] = *threshold
	}
}

// SetQuantReport injects a QuantReport directly into the QuantizePlugin.
func (m *Model) SetQuantReport(rep *quantreport.Report) {
	m.quantize.SetReport(rep)
}

func (m Model) Init() tea.Cmd {
	if m.Session.Client != nil && m.Session.ONNXPath != "" {
		return tea.Batch(m.WB.Init(), m.inspect.StartInspect())
	}
	return m.WB.Init()
}

func (m Model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	if ed, ok := msg.(configEditorDoneMsg); ok {
		if ed.err != nil {
			m.WB.Log(m.Session.Loc.T("error.generic", map[string]any{"msg": ed.err.Error()}))
			m.WB.SetError(ed.err.Error())
		}
		return m, m.ReloadPersistentConfig()
	}
	if sv, ok := msg.(autoSaveDoneMsg); ok {
		if sv.gen == m.Session.autoSaveGen {
			if sv.err != nil {
				m.WB.Log(m.Session.Loc.T("error.generic", map[string]any{"msg": sv.err.Error()}))
			} else {
				m.WB.Log(m.Session.Loc.TFallback("log.project_autosaved", "Auto-saved project: {path}", map[string]any{
					"path": sv.path,
				}))
			}
		}
		return m, nil
	}
	_, cmd := m.WB.Update(msg)
	if m.Session.ProjectDir != "" && m.Session.AutoSaveProject && !m.Session.ProjectInMemoryOnly && m.Session.ProjectDirty {
		if saveCmd := m.autoSaveActiveProjectCmd(); saveCmd != nil {
			return m, tea.Batch(cmd, saveCmd)
		}
	}
	return m, cmd
}

func (m Model) View() string {
	return m.WB.View()
}
