package tui

import (
	"fmt"
	"runtime"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/compat"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/tui/widgets"
)

func (m *Model) handleHomeKey(msg tea.KeyMsg) (bool, tea.Cmd) {
	switch msg.String() {
	case "o":
		m.globalModal = ModalPathPicker
		m.picker.Open(m.loc.T("picker.open_onnx"), "onnx", m.onnxPath, widgets.PickerFile, []string{".onnx"})
		return true, nil
	case "b":
		m.globalModal = ModalPathPicker
		m.picker.Open(m.loc.T("picker.open_bundle"), "bundle", m.outDir, widgets.PickerDir, nil)
		return true, nil
	case "q":
		m.globalModal = ModalPathPicker
		m.picker.Open(m.loc.T("picker.open_report"), "quant_report", m.quant.outDir, widgets.PickerFile, []string{".json"})
		return true, nil
	case "r":
		if m.onnxPath != "" {
			m.activePage = PageInspect
			if m.modelInfo == nil && m.client != nil {
				return true, m.startInspect()
			}
			return true, nil
		}
		if len(m.recentPaths) > 0 {
			m.setONNXPath(m.recentPaths[0])
			m.activePage = PageInspect
			if m.client != nil {
				return true, m.startInspect()
			}
		}
		return true, nil
	case "c":
		m.runCompatAnalysis()
		m.modalCursor = 0
		m.modalEdit = false
		m.globalModal = ModalCompat
		return true, nil
	case "n", "enter":
		m.activePage = PageInspect
		return true, nil
	}
	return false, nil
}

func (m Model) renderHomePage(w, h int) string {
	th := m.theme()
	compact := w < 62 || h < 20
	banner := renderCenteredBanner(w, compact, th)

	tgt := "-"
	if t := m.currentTarget(); t != nil {
		tgt = t.ID
	}
	subtitle := fmt.Sprintf("NPU4FPGA Compiler  ·  v%s  ·  %s/%s  ·  Target: %s",
		compat.FrontendVersion, runtime.GOOS, runtime.GOARCH, tgt)
	subPad := maxInt(0, (w-lipgloss.Width(subtitle))/2)
	subLine := strings.Repeat(" ", subPad) + m.st(th.Muted, false).Render(subtitle)

	bannerBlock := banner + "\n" + subLine
	bannerH := len(strings.Split(bannerBlock, "\n"))

	cardsAvailH := h - bannerH - 2
	if cardsAvailH < 7 {
		cardsAvailH = 7
	}

	// Vertical centering padding above banner when tall terminal
	topPad := 0
	if h > bannerH+cardsAvailH+3 {
		topPad = (h - bannerH - cardsAvailH - 2) / 3
		if topPad > 3 {
			topPad = 3
		}
	}
	cardsH := h - bannerH - topPad - 2
	if cardsH < 7 {
		cardsH = 7
	}

	// Build card contents
	quickLines := []string{
		" " + widgets.Mnemonic(m.loc.T("home.open_onnx"), 'o', th, false),
		" " + widgets.Mnemonic(m.loc.T("home.open_bundle"), 'b', th, false),
		" " + widgets.Mnemonic(m.loc.T("home.open_report"), 'q', th, false),
		" " + widgets.Mnemonic(m.loc.T("home.go_inspect"), 'n', th, false),
		"",
		m.st(th.Dim, false).Render(" " + m.loc.T("home.workspace")),
		"  ONNX    : " + m.st(th.Text, false).Render(m.shortBase(m.onnxPath)),
		"  Profile : " + m.st(th.Text, false).Render(m.shortBase(asStr(m.params["quant_profile"]))),
		"  Bundle  : " + m.st(th.Text, false).Render(valueOrDash(m.outDir)),
	}
	if len(m.recentPaths) > 0 {
		quickLines = append(quickLines, "", " "+widgets.Mnemonic(m.loc.T("home.recent"), 'r', th, false)+": "+m.st(th.Muted, false).Render(m.shortBase(m.recentPaths[0])))
	}

	coreVer, schemaStr := "-", "-"
	if m.schema != nil {
		if m.schema.CoreVersion != "" {
			coreVer = "v" + m.schema.CoreVersion
		}
		schemaStr = fmt.Sprintf("core v%d / bundle v%d", m.schema.SchemaVersion, maxInt(1, m.schema.BundleSchemaVersion))
	}
	compatBadge := m.st(th.Muted, false).Render("○ " + m.loc.T("compat.sys_pending"))
	if m.compatReport != nil {
		switch m.compatReport.Overall {
		case compat.StatusPass:
			compatBadge = m.st(th.Green, true).Render("✓ " + m.loc.T("compat.sys_ok"))
		case compat.StatusWarn:
			compatBadge = m.st(th.Amber, true).Render("! " + m.loc.T("compat.sys_warn"))
		case compat.StatusFail:
			compatBadge = m.st(th.Red, true).Render("✗ " + m.loc.T("compat.sys_fail"))
		}
	}
	envLines := []string{
		fmt.Sprintf("  anf       : v%s (git=%s)", compat.FrontendVersion, compat.GitCommit),
		fmt.Sprintf("  anf-cc    : %s", coreVer),
		fmt.Sprintf("  Schema    : %s", schemaStr),
		fmt.Sprintf("  HW ABI    : v%s .. v%s", compat.HWAbiMin, compat.HWAbiMax),
		fmt.Sprintf("  Compat    : %s", compatBadge),
		"",
		fmt.Sprintf("  Theme     : %s", m.theme().Name),
		fmt.Sprintf("  Language  : %s", m.loc.T("app.lang_name")),
		fmt.Sprintf("  Render    : %s · Mouse:%v", func() string {
			if m.asciiMode {
				return "ASCII"
			}
			return "Unicode"
		}(), m.mouseEnabled),
		"",
		" " + widgets.Mnemonic(m.loc.T("home.check_compat"), 'c', th, false),
	}

	var body string
	if w >= 84 {
		leftW := (w - 1) / 2
		rightW := w - leftW - 1
		c1 := widgets.TitledBox(m.loc.T("home.quick_start"), "1–6", strings.Join(quickLines, "\n"), leftW, cardsH, false, th, m.asciiMode)
		c2 := widgets.TitledBox(m.loc.T("home.env_compat"), "V/T", strings.Join(envLines, "\n"), rightW, cardsH, false, th, m.asciiMode)
		body = lipgloss.JoinHorizontal(lipgloss.Top, c1, " ", c2)
	} else {
		topH := cardsH / 2
		botH := cardsH - topH
		c1 := widgets.TitledBox(m.loc.T("home.quick_start"), "1–6", strings.Join(quickLines, "\n"), w, topH, false, th, m.asciiMode)
		c2 := widgets.TitledBox(m.loc.T("home.env_compat"), "V/T", strings.Join(envLines, "\n"), w, botH, false, th, m.asciiMode)
		body = c1 + "\n" + c2
	}

	var out strings.Builder
	for i := 0; i < topPad; i++ {
		out.WriteString("\n")
	}
	out.WriteString(bannerBlock)
	out.WriteString("\n\n")
	out.WriteString(body)
	return out.String()
}
