package tui

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"

	tea "github.com/charmbracelet/bubbletea"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/config"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/pkg/workbench"
)

type configEditorDoneMsg struct {
	path string
	err  error
}

// CapturePersistentConfig snapshots current workbench, session, and plugin preferences.
func (m *Model) CapturePersistentConfig() *config.CompilerConfig {
	ver := config.ConfigSchemaVersion
	lang := m.Session.Loc.Active()
	themeID := m.WB.ThemeID()
	mouse := m.WB.MouseEnabled()
	ascii := m.WB.ASCIIMode()
	ign := m.Session.IgnoreCompat
	autoSave := m.Session.AutoSaveProject
	threads := m.Session.Threads
	oocPar := m.Session.OOCParallel
	oocMem := m.Session.OOCMemMB
	nav := m.WB.ShowNavigator()
	logMode := workbench.ConsoleModeName(m.WB.ConsoleMode())
	banner := m.home.BannerModeName()
	pol := m.compile.ProfilePolicyName()
	verAfter := m.Session.VerifyAfterCompile

	var targetID *string
	if t := m.Session.CurrentTarget(); t != nil && t.ID != "" {
		tid := t.ID
		targetID = &tid
	}

	return &config.CompilerConfig{
		ConfigSchemaVersion: &ver,
		Settings: config.SettingsConfig{
			Language:         &lang,
			Theme:            &themeID,
			MouseSupport:     &mouse,
			ASCIIFallback:    &ascii,
			IgnoreCompatGate: &ign,
			AutoSaveProject:  &autoSave,
			Threads:          &threads,
			OOCParallel:      &oocPar,
			OOCMemMB:         &oocMem,
		},
		View: config.ViewConfig{
			NavigatorPanel: &nav,
			LogDrawerMode:  &logMode,
			HomeBanner:     &banner,
		},
		Target: config.TargetConfig{
			Backend: targetID,
		},
		Quantize: m.quantize.ExportConfig(),
		Compile: config.CompileConfig{
			ProfilePolicy:      &pol,
			VerifyAfterCompile: &verAfter,
		},
	}
}

// ApplyPersistentConfig overlays non-nil persistent preferences onto the model and logs warnings.
func (m *Model) ApplyPersistentConfig(res config.LoadResult) tea.Cmd {
	var cmds []tea.Cmd
	eff := res.Effective

	if eff.Settings.Language != nil {
		m.WB.SetActiveLocale(*eff.Settings.Language)
	}
	if eff.Settings.Theme != nil {
		m.WB.SetThemeByID(*eff.Settings.Theme)
	}
	if eff.Settings.MouseSupport != nil {
		if cmd := m.WB.SetMouseEnabled(*eff.Settings.MouseSupport); cmd != nil {
			cmds = append(cmds, cmd)
		}
	}
	if eff.Settings.ASCIIFallback != nil {
		m.WB.SetASCIIMode(*eff.Settings.ASCIIFallback)
	}
	if eff.Settings.IgnoreCompatGate != nil {
		m.Session.IgnoreCompat = *eff.Settings.IgnoreCompatGate
		m.Session.RunCompatAnalysis()
	}
	if eff.Settings.AutoSaveProject != nil {
		m.Session.AutoSaveProject = *eff.Settings.AutoSaveProject
	}
	if eff.Settings.Threads != nil {
		m.Session.Threads = *eff.Settings.Threads
		if m.Session.Client != nil {
			m.Session.Client.Threads = *eff.Settings.Threads
			m.Session.Client.ThreadsSet = *eff.Settings.Threads > 0
		}
	}
	if eff.Settings.OOCParallel != nil {
		m.Session.OOCParallel = *eff.Settings.OOCParallel
		if m.Session.Client != nil {
			m.Session.Client.OOCDisabled = !*eff.Settings.OOCParallel
			m.Session.Client.OOCSet = true
		}
	}
	if eff.Settings.OOCMemMB != nil {
		m.Session.OOCMemMB = *eff.Settings.OOCMemMB
		if m.Session.Client != nil {
			m.Session.Client.OOCMemMB = *eff.Settings.OOCMemMB
			m.Session.Client.OOCMemSet = *eff.Settings.OOCMemMB > 0
		}
	}

	if eff.View.NavigatorPanel != nil {
		m.WB.SetShowNavigator(*eff.View.NavigatorPanel)
	}
	if eff.View.LogDrawerMode != nil {
		if cm, ok := workbench.ParseConsoleMode(*eff.View.LogDrawerMode); ok {
			m.WB.SetConsoleMode(cm)
		}
	}
	if eff.View.HomeBanner != nil {
		m.home.SetBannerModeByName(*eff.View.HomeBanner)
	}

	if eff.Target.Backend != nil && m.Session.Schema != nil {
		for i, t := range m.Session.Schema.Targets {
			if t.ID == *eff.Target.Backend {
				m.Session.TargetIdx = i
				m.Session.ResetParamsFromSchema()
				break
			}
		}
	}

	m.quantize.ApplyConfig(eff.Quantize)

	if eff.Compile.ProfilePolicy != nil {
		m.compile.SetProfilePolicyByName(*eff.Compile.ProfilePolicy)
	}
	if eff.Compile.VerifyAfterCompile != nil {
		m.Session.VerifyAfterCompile = *eff.Compile.VerifyAfterCompile
	}

	loc := m.Session.Loc
	if res.GlobalLoaded {
		m.WB.Log(loc.TFallback("log.cfg_loaded", "Config loaded: {path}", map[string]any{"path": res.GlobalPath}))
	}
	if res.WorkspaceLoaded {
		m.WB.Log(loc.TFallback("log.cfg_loaded", "Config loaded: {path}", map[string]any{"path": res.WorkspacePath}))
	}
	for _, w := range res.Warnings {
		m.WB.Log(loc.TFallback("log.cfg_warn", "Config warning: {msg}", map[string]any{"msg": w}))
	}
	if len(res.Warnings) > 0 {
		m.WB.SetError(loc.TFallback("status.cfg_warnings", "{count} config warning(s); check log drawer", map[string]any{"count": len(res.Warnings)}))
	}

	if len(cmds) == 0 {
		return nil
	}
	return tea.Batch(cmds...)
}

func (m *Model) activeWorkDir() string {
	if m.Session.WorkDir != "" {
		return m.Session.WorkDir
	}
	wd, _ := os.Getwd()
	return wd
}

// ReloadPersistentConfig re-reads global + workspace config files and applies them.
func (m *Model) ReloadPersistentConfig() tea.Cmd {
	home, _ := os.UserHomeDir()
	res := config.LoadFromDirs(home, m.activeWorkDir())
	cmd := m.ApplyPersistentConfig(res)
	if !res.GlobalLoaded && !res.WorkspaceLoaded && len(res.Warnings) == 0 {
		m.WB.Log(m.Session.Loc.T("log.cfg_none"))
	} else if len(res.Warnings) == 0 {
		m.WB.SetError("")
		m.WB.SetStatus("status.cfg_reloaded")
	}
	return cmd
}

// SavePersistentConfig writes current preferences to either workspace or global compiler_cfg.json.
func (m *Model) SavePersistentConfig(global bool) error {
	var path string
	if global {
		path = config.GlobalConfigPath()
	} else {
		path = config.WorkspaceConfigPath(m.activeWorkDir())
	}
	if path == "" {
		return fmt.Errorf("cannot resolve config path")
	}
	cfg := m.CapturePersistentConfig()
	if err := config.SaveConfig(path, cfg); err != nil {
		m.WB.SetError(err.Error())
		m.WB.Log(m.Session.Loc.T("error.generic", map[string]any{"msg": err.Error()}))
		return err
	}
	m.WB.SetError("")
	m.WB.SetStatus("status.cfg_saved")
	m.WB.Log(m.Session.Loc.TFallback("log.cfg_saved", "Config saved: {path}", map[string]any{"path": path}))
	return nil
}

// OpenConfigInEditor ensures either the workspace (.anf/compiler_cfg.json) or global
// (~/.anf/compiler_cfg.json) config exists (creating a full null JSONC template on first run)
// and launches $VISUAL / $EDITOR / OS fallback editor via Bubble Tea ExecProcess, then reloads on exit.
func (m *Model) OpenConfigInEditor(global bool) tea.Cmd {
	var cfgPath string
	if global {
		cfgPath = config.GlobalConfigPath()
	} else {
		cfgPath = config.WorkspaceConfigPath(m.activeWorkDir())
	}
	if cfgPath == "" {
		return nil
	}
	created, err := config.EnsureTemplateFile(cfgPath)
	if err != nil {
		m.WB.SetError(err.Error())
		m.WB.Log(m.Session.Loc.T("error.generic", map[string]any{"msg": err.Error()}))
		return nil
	}
	if created {
		m.WB.Log(m.Session.Loc.TFallback("log.cfg_created", "Generated full config template: {path}", map[string]any{"path": cfgPath}))
	}
	absPath, _ := filepath.Abs(cfgPath)
	if absPath != "" {
		cfgPath = absPath
	}

	bin, args := workbench.ResolveEditorCommand()
	if bin == "" {
		msg := m.Session.Loc.TFallback("log.cfg_no_editor", "No editor found ($EDITOR/$VISUAL). Edit manually: {path}", map[string]any{"path": cfgPath})
		m.WB.Log(msg)
		m.WB.SetError(msg)
		return nil
	}
	cmdArgs := append(append([]string{}, args...), cfgPath)
	c := exec.Command(bin, cmdArgs...)
	return tea.ExecProcess(c, func(err error) tea.Msg {
		return configEditorDoneMsg{path: cfgPath, err: err}
	})
}
