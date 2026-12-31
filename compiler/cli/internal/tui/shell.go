package tui

import (
	"fmt"
	"runtime"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/compat"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/coreclient"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/quantreport"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/tui/widgets"
)

type menuItem struct {
	key     rune
	label   string
	checked *bool
	detail  string
	action  string
	arg     int
}

var spinnerFrames = []string{"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"}

func (m Model) menuItems(menu MenuID) []menuItem {
	switch menu {
	case MenuFile:
		return []menuItem{
			{key: 'o', label: m.loc.T("menu.item.open_onnx"), action: "open_onnx"},
			{key: 'b', label: m.loc.T("menu.item.open_bundle"), action: "open_bundle"},
			{key: 'q', label: m.loc.T("menu.item.open_report"), action: "open_report"},
			{key: 'e', label: m.loc.T("menu.item.exit"), action: "exit"},
		}
	case MenuView:
		nav := m.showNavigator
		det := m.showDetailPane
		foc := m.focusMode
		mou := m.mouseEnabled
		asc := m.asciiMode
		return []menuItem{
			{key: 'n', label: m.loc.T("menu.item.toggle_nav"), checked: &nav, action: "toggle_nav"},
			{key: 'd', label: m.loc.T("menu.item.toggle_detail"), checked: &det, action: "toggle_detail"},
			{key: 'l', label: m.loc.T("menu.item.cycle_log"), detail: m.consoleModeLabel(), action: "cycle_log"},
			{key: 'f', label: m.loc.T("menu.item.focus_mode"), checked: &foc, action: "toggle_focus"},
			{key: 't', label: m.loc.T("menu.item.theme"), detail: m.theme().Name, action: "open_theme"},
			{key: 'm', label: m.loc.T("menu.item.toggle_mouse"), checked: &mou, action: "toggle_mouse"},
			{key: 'a', label: m.loc.T("menu.item.toggle_ascii"), checked: &asc, action: "toggle_ascii"},
			{key: 'g', label: m.loc.T("menu.item.toggle_lang"), detail: m.loc.T("app.lang_name"), action: "toggle_lang"},
		}
	case MenuTarget:
		var items []menuItem
		if m.schema != nil {
			for i, t := range m.schema.Targets {
				sel := i == m.targetIdx
				items = append(items, menuItem{
					key:     rune('1' + i),
					label:   t.ID,
					checked: &sel,
					detail:  t.DisplayName,
					action:  "set_target",
					arg:     i,
				})
			}
		}
		ign := m.ignoreCompat
		items = append(items,
			menuItem{key: 'c', label: m.loc.T("menu.item.compat"), action: "open_compat"},
			menuItem{key: 'i', label: m.loc.T("menu.item.ignore_compat"), checked: &ign, action: "toggle_ignore_compat"},
		)
		return items
	case MenuHelp:
		return []menuItem{
			{key: 'k', label: m.loc.T("menu.item.shortcuts"), action: "open_shortcuts"},
			{key: 'a', label: m.loc.T("menu.item.about"), action: "open_about"},
		}
	default:
		return nil
	}
}

func (m Model) consoleModeLabel() string {
	switch m.consoleMode {
	case ConsoleHidden:
		return "OFF"
	case ConsoleCollapsed:
		return "1L"
	case ConsoleDocked:
		return "7L"
	case ConsoleExpanded:
		return "MAX"
	default:
		return "1L"
	}
}

func (m Model) topBarMenus() ([]struct {
	id    MenuID
	label string
	key   rune
}, []int) {
	targetID := "-"
	if t := m.currentTarget(); t != nil {
		targetID = t.ID
	}
	defs := []struct {
		id    MenuID
		label string
		key   rune
	}{
		{MenuFile, m.loc.T("menu.file"), 'F'},
		{MenuView, m.loc.T("menu.view"), 'V'},
		{MenuTarget, m.loc.T("menu.target") + ":" + targetID, 'T'},
		{MenuHelp, m.loc.T("menu.help"), 'H'},
	}
	th := m.theme()
	xs := make([]int, len(defs))
	cur := 1
	for i, d := range defs {
		xs[i] = cur
		cur += lipgloss.Width(widgets.Mnemonic(d.label, d.key, th, false)) + 2
	}
	return defs, xs
}

func (m Model) renderTopBar() string {
	th := m.theme()
	defs, _ := m.topBarMenus()
	var leftParts []string
	for _, d := range defs {
		active := m.openMenu == d.id
		txt := widgets.Mnemonic(d.label, d.key, th, active)
		if active {
			txt = lipgloss.NewStyle().Background(th.SelectionBg).Render(" " + txt + " ")
		} else {
			txt = " " + txt + " "
		}
		leftParts = append(leftParts, txt)
	}
	left := strings.Join(leftParts, "")

	var rightParts []string
	if m.navWidth() == 0 {
		pill := lipgloss.NewStyle().Foreground(th.Accent).Bold(true).Render(fmt.Sprintf("%d %s", int(m.activePage)+1, m.pageName(m.activePage)))
		rightParts = append(rightParts, pill)
	}
	if m.onnxPath != "" {
		rightParts = append(rightParts, m.st(th.Muted, false).Render(widgets.Truncate(m.shortBase(m.onnxPath), 24)))
	}
	if m.busy {
		sp := spinnerFrames[m.spinnerFrame%len(spinnerFrames)]
		st := m.loc.T(m.busyStage)
		if m.progress > 0 {
			st = fmt.Sprintf("%s %d%%", st, m.progress)
		}
		rightParts = append(rightParts, m.st(th.Amber, true).Render(sp+" "+st))
	} else if m.lastErr != "" {
		rightParts = append(rightParts, m.st(th.Red, true).Render("● "+m.loc.T("status.failed")))
	} else {
		rightParts = append(rightParts, m.st(th.Green, true).Render("● "+m.loc.T(m.statusKey)))
	}
	sep := m.st(th.Dim, false).Render(" │ ")
	right := strings.Join(rightParts, sep) + " "

	lw := lipgloss.Width(left)
	rw := lipgloss.Width(right)
	gap := m.width - lw - rw
	if gap < 1 {
		maxR := m.width - lw - 2
		if maxR > 8 {
			right = widgets.SliceColumns(right, 0, maxR) + " "
			rw = lipgloss.Width(right)
		} else {
			right = ""
			rw = 0
		}
		gap = m.width - lw - rw
		if gap < 0 {
			gap = 0
		}
	}
	line := left + strings.Repeat(" ", gap) + right
	return lipgloss.NewStyle().Background(th.MenuBg).Width(m.width).Render(line)
}

func (m Model) renderDropdown(menu MenuID) (box string, x int) {
	th := m.theme()
	defs, xs := m.topBarMenus()
	x = 0
	for i, d := range defs {
		if d.id == menu {
			x = xs[i]
			break
		}
	}
	items := m.menuItems(menu)
	if len(items) == 0 {
		return "", x
	}
	maxW := 24
	for _, it := range items {
		lbl := widgets.Mnemonic(it.label, it.key, th, false)
		rowW := 4 + lipgloss.Width(lbl)
		if it.detail != "" {
			rowW += 2 + lipgloss.Width(it.detail)
		}
		if rowW > maxW {
			maxW = rowW
		}
	}
	if maxW > 46 {
		maxW = 46
	}
	innerW := maxW
	var lines []string
	for i, it := range items {
		mark := "  "
		if it.checked != nil {
			if *it.checked {
				mark = m.st(th.Green, true).Render("● ")
			} else {
				mark = m.st(th.Dim, false).Render("○ ")
			}
		}
		lbl := widgets.Mnemonic(it.label, it.key, th, i == m.menuCursor)
		det := ""
		if it.detail != "" {
			det = m.st(th.Muted, false).Render(widgets.Truncate(it.detail, 14))
		}
		lw := 2 + lipgloss.Width(lbl)
		dw := lipgloss.Width(det)
		gap := innerW - lw - dw
		if gap < 1 {
			gap = 1
		}
		row := mark + lbl + strings.Repeat(" ", gap) + det
		if i == m.menuCursor {
			row = lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Render(widgets.PadRight(row, innerW))
		} else {
			row = widgets.PadRight(row, innerW)
		}
		lines = append(lines, row)
	}
	box = widgets.TitledBox("", "", strings.Join(lines, "\n"), innerW+4, len(lines)+2, true, th, m.asciiMode)
	return box, x
}

func (m Model) renderNavigator(height int) string {
	th := m.theme()
	nw := m.navWidth()
	if nw == 0 {
		return ""
	}
	innerW := nw - 4
	divCh := "─"
	if m.asciiMode {
		divCh = "-"
	}
	var lines []string
	for p := PageHome; p < pageCount; p++ {
		ptr := "  "
		active := m.activePage == p
		if active {
			ptr = m.st(th.Accent, true).Render("▸ ")
		}
		num := m.st(th.Dim, false).Render(fmt.Sprintf("%d ", int(p)+1))
		name := m.pageName(p)
		if active {
			name = m.st(th.Accent, true).Render(name)
		} else {
			name = m.st(th.Text, false).Render(name)
		}
		badge := ""
		if p != PageHome {
			badge = m.statusGlyph(m.stepStatus[p], th)
		}
		left := ptr + num + name
		gap := innerW - lipgloss.Width(left) - lipgloss.Width(badge)
		if gap < 1 {
			gap = 1
		}
		row := left + strings.Repeat(" ", gap) + badge
		if active {
			row = lipgloss.NewStyle().Background(th.SelectionBg).Render(widgets.PadRight(row, innerW))
		}
		lines = append(lines, row)
		if p == PageHome {
			lines = append(lines, m.st(th.Dim, false).Render(strings.Repeat(divCh, innerW)))
		}
	}

	// Bottom context hints inside navigator when height permits
	avail := height - 2
	for len(lines) < avail-3 {
		lines = append(lines, "")
	}
	if len(lines) <= avail-3 {
		lines = append(lines, m.st(th.Dim, false).Render(strings.Repeat(divCh, innerW)))
		tgt := "-"
		if t := m.currentTarget(); t != nil {
			tgt = t.ID
		}
		lines = append(lines, m.st(th.Muted, false).Render(widgets.Truncate("tgt: "+tgt, innerW)))
		lines = append(lines, m.st(th.Dim, false).Render(widgets.Truncate(m.theme().Name, innerW)))
	}
	return widgets.TitledBox(m.loc.T("nav.title"), "", strings.Join(lines, "\n"), nw, height, false, th, m.asciiMode)
}

func (m Model) renderConsole(width int) string {
	th := m.theme()
	ch := m.consoleHeight()
	if ch == 0 {
		return ""
	}
	if m.consoleMode == ConsoleCollapsed {
		toggle := m.st(th.Muted, false).Render("▸ ") + widgets.Mnemonic(m.loc.T("console.title"), 'L', th, false)
		summary := m.st(th.Dim, false).Render(m.loc.T("console.ready"))
		if m.busy {
			sp := spinnerFrames[m.spinnerFrame%len(spinnerFrames)]
			summary = m.st(th.Amber, true).Render(fmt.Sprintf("%s [%3d%%] %s", sp, m.progress, m.loc.T(m.busyStage)))
		} else if m.lastErr != "" {
			summary = m.st(th.Red, false).Render(widgets.Truncate(m.lastErr, maxInt(16, width-48)))
		} else if len(m.logs) > 0 {
			summary = m.st(th.Muted, false).Render(widgets.Truncate(m.logs[len(m.logs)-1], maxInt(16, width-48)))
		}
		left := " " + toggle + "  " + summary
		navHint := m.st(th.Dim, false).Render(m.loc.T("console.hint_nav")) + " "
		gap := width - lipgloss.Width(left) - lipgloss.Width(navHint)
		if gap < 1 {
			navHint = ""
			gap = width - lipgloss.Width(left)
			if gap < 0 {
				gap = 0
			}
		}
		line := left + strings.Repeat(" ", gap) + navHint
		return lipgloss.NewStyle().Background(th.MenuBg).Width(width).Render(widgets.SliceColumns(line, 0, width))
	}

	// Docked or Expanded console drawer
	innerW := width - 4
	bodyH := ch - 2
	var wrapped []string
	for _, l := range m.logs {
		wrapped = append(wrapped, widgets.WrapDisplay(l, innerW)...)
	}
	var lines []string
	if m.busy || m.progress > 0 {
		barW := minInt(36, maxInt(12, innerW-22))
		bar := widgets.GradientBar(float64(m.progress)/100.0, barW, true, th, m.asciiMode)
		lines = append(lines, fmt.Sprintf("%s [%s] %3d%%", m.st(th.Muted, false).Render(m.loc.T("label.progress")), bar, m.progress))
		bodyH--
	}
	if bodyH < 1 {
		bodyH = 1
	}
	total := len(wrapped)
	maxScroll := maxInt(0, total-bodyH)
	scroll := m.logScroll
	if scroll > maxScroll {
		scroll = maxScroll
	}
	if scroll < 0 {
		scroll = 0
	}
	end := total - scroll
	start := maxInt(0, end-bodyH)
	if total == 0 {
		lines = append(lines, m.st(th.Dim, false).Render(m.loc.T("console.empty")))
	} else {
		for _, ln := range wrapped[start:end] {
			switch {
			case strings.Contains(ln, "✗") || strings.Contains(ln, "ERROR") || strings.Contains(ln, "Error") || strings.Contains(ln, "failed"):
				lines = append(lines, m.st(th.Red, false).Render(ln))
			case strings.Contains(ln, "WARN") || strings.Contains(ln, "⚠"):
				lines = append(lines, m.st(th.Amber, false).Render(ln))
			default:
				lines = append(lines, m.st(th.Text, false).Render(ln))
			}
		}
	}
	title := "▾ " + widgets.Mnemonic(m.loc.T("console.title"), 'L', th, false)
	meta := fmt.Sprintf("%d lines", total)
	if maxScroll > 0 {
		meta = fmt.Sprintf("%d-%d/%d", start+1, end, total)
	}
	return widgets.TitledBox(title, meta, strings.Join(lines, "\n"), width, ch, m.busy, th, m.asciiMode)
}

func (m *Model) executeMenuAction(action string, arg int) tea.Cmd {
	m.openMenu = MenuNone
	switch action {
	case "open_onnx":
		m.globalModal = ModalPathPicker
		m.picker.Open(m.loc.T("picker.open_onnx"), "onnx", m.onnxPath, widgets.PickerFile, []string{".onnx"})
	case "open_bundle":
		m.globalModal = ModalPathPicker
		m.picker.Open(m.loc.T("picker.open_bundle"), "bundle", m.outDir, widgets.PickerDir, nil)
	case "open_report":
		m.globalModal = ModalPathPicker
		m.picker.Open(m.loc.T("picker.open_report"), "quant_report", m.quant.outDir, widgets.PickerFile, []string{".json"})
	case "exit":
		return tea.Quit
	case "toggle_nav":
		m.showNavigator = !m.showNavigator
		m.focusMode = false
	case "toggle_detail":
		m.showDetailPane = !m.showDetailPane
	case "cycle_log":
		m.consoleMode = (m.consoleMode + 1) % 4
		m.focusMode = false
	case "toggle_focus":
		if !m.focusMode {
			m.savedShowNav = m.showNavigator
			m.savedConsole = m.consoleMode
			m.showNavigator = false
			m.consoleMode = ConsoleHidden
			m.focusMode = true
		} else {
			m.showNavigator = m.savedShowNav
			m.consoleMode = m.savedConsole
			m.focusMode = false
		}
	case "open_theme":
		m.savedThemeIdx = m.themeIdx
		m.modalCursor = m.themeIdx
		m.globalModal = ModalTheme
	case "toggle_mouse":
		m.mouseEnabled = !m.mouseEnabled
		if m.mouseEnabled {
			return tea.EnableMouseCellMotion
		}
		return tea.DisableMouse
	case "toggle_ascii":
		m.asciiMode = !m.asciiMode
	case "toggle_lang":
		m.loc.CycleLocale()
	case "set_target":
		if m.schema != nil && arg >= 0 && arg < len(m.schema.Targets) {
			m.targetIdx = arg
			m.resetParamsFromSchema()
			m.appendLog(fmt.Sprintf("Target switched to %s", m.schema.Targets[arg].ID))
		}
	case "open_compat":
		m.runCompatAnalysis()
		m.modalCursor = 0
		m.modalEdit = false
		m.globalModal = ModalCompat
	case "toggle_ignore_compat":
		m.ignoreCompat = !m.ignoreCompat
		m.runCompatAnalysis()
	case "open_shortcuts":
		m.globalModal = ModalShortcuts
	case "open_about":
		m.globalModal = ModalAbout
	}
	return nil
}

func (m *Model) handleMenuKey(msg tea.KeyMsg) (bool, tea.Cmd) {
	if m.openMenu == MenuNone {
		return false, nil
	}
	items := m.menuItems(m.openMenu)
	switch msg.String() {
	case "esc":
		m.openMenu = MenuNone
		return true, nil
	case "left":
		m.openMenu = MenuID(((int(m.openMenu) - 1 + 3) % 4) + 1)
		m.menuCursor = 0
		return true, nil
	case "right":
		m.openMenu = MenuID((int(m.openMenu) % 4) + 1)
		m.menuCursor = 0
		return true, nil
	case "up", "k":
		if m.menuCursor > 0 {
			m.menuCursor--
		} else {
			m.menuCursor = maxInt(0, len(items)-1)
		}
		return true, nil
	case "down", "j":
		if m.menuCursor+1 < len(items) {
			m.menuCursor++
		} else {
			m.menuCursor = 0
		}
		return true, nil
	case "enter", " ":
		if m.menuCursor >= 0 && m.menuCursor < len(items) {
			it := items[m.menuCursor]
			return true, m.executeMenuAction(it.action, it.arg)
		}
		return true, nil
	default:
		if len(msg.Runes) == 1 {
			r := msg.Runes[0]
			for _, it := range items {
				if it.key == r {
					return true, m.executeMenuAction(it.action, it.arg)
				}
			}
		}
		return true, nil
	}
}

func (m *Model) handleGlobalModalKey(msg tea.KeyMsg) (bool, tea.Cmd) {
	if m.globalModal == ModalNone {
		return false, nil
	}
	key := msg.String()

	if m.globalModal == ModalPathPicker {
		conf, sel, canc := m.picker.HandleKey(msg)
		if canc {
			m.globalModal = ModalNone
			return true, nil
		}
		if conf {
			m.globalModal = ModalNone
			return true, m.applyPickedPath(m.picker.TargetField, sel)
		}
		return true, nil
	}

	if m.globalModal == ModalTheme {
		themes := widgets.Themes()
		switch key {
		case "esc":
			m.themeIdx = m.savedThemeIdx
			m.globalModal = ModalNone
		case "up", "k":
			if m.modalCursor > 0 {
				m.modalCursor--
				m.themeIdx = m.modalCursor
			}
		case "down", "j":
			if m.modalCursor+1 < len(themes) {
				m.modalCursor++
				m.themeIdx = m.modalCursor
			}
		case "enter", " ":
			m.themeIdx = m.modalCursor
			m.globalModal = ModalNone
		}
		return true, nil
	}

	if m.globalModal == ModalCompat {
		if m.modalEdit {
			switch key {
			case "esc":
				m.modalEdit = false
				m.modalBuf = ""
			case "enter":
				val := coreclient.SanitizeInputPath(m.modalBuf)
				if m.modalCursor == 0 {
					m.compatBundleDir = val
				} else if m.modalCursor == 1 {
					m.compatHWManifest = val
				}
				m.modalEdit = false
				m.runCompatAnalysis()
			case "backspace":
				r := []rune(m.modalBuf)
				if len(r) > 0 {
					m.modalBuf = string(r[:len(r)-1])
				}
			default:
				for _, r := range msg.Runes {
					if isPrintableInputRune(r) {
						m.modalBuf += string(r)
					}
				}
			}
			return true, nil
		}
		switch key {
		case "esc", "q":
			m.globalModal = ModalNone
		case "up", "k":
			if m.modalCursor > 0 {
				m.modalCursor--
			}
		case "down", "j":
			if m.modalCursor < 3 {
				m.modalCursor++
			}
		case "i":
			m.ignoreCompat = !m.ignoreCompat
			m.runCompatAnalysis()
		case "r":
			m.runCompatAnalysis()
		case "enter", " ":
			switch m.modalCursor {
			case 0:
				m.modalEdit = true
				m.modalBuf = m.compatBundleDir
			case 1:
				m.modalEdit = true
				m.modalBuf = m.compatHWManifest
			case 2:
				m.ignoreCompat = !m.ignoreCompat
				m.runCompatAnalysis()
			case 3:
				m.runCompatAnalysis()
			}
		}
		return true, nil
	}

	// Shortcuts / About
	if key == "esc" || key == "enter" || key == "q" || key == " " {
		m.globalModal = ModalNone
	}
	return true, nil
}

func (m *Model) applyPickedPath(targetField, sel string) tea.Cmd {
	switch targetField {
	case "onnx":
		m.setONNXPath(sel)
		m.activePage = PageInspect
		if m.client != nil {
			return m.startInspect()
		}
	case "bundle":
		m.setOutDir(sel)
		m.activePage = PageAnalyze
		if m.client != nil {
			return m.startAnalyze()
		}
	case "quant_report":
		rep, err := quantreport.LoadReport(sel)
		if err != nil {
			m.lastErr = err.Error()
			m.appendLog("Load quant report failed: " + err.Error())
			return nil
		}
		m.SetQuantReport(rep)
		m.stepStatus[PageQuantize] = StatusPass
		m.activePage = PageQuantize
		m.appendLog("Loaded quantization report: " + sel)
	case "quant_calib":
		m.quant.calibPath = sel
		m.quant.modal = qModalCalibConfig
	case "quant_out":
		m.quant.outDir = sel
		m.quant.modal = qModalCalibConfig
	case "compile_out":
		m.setOutDir(sel)
	case "compile_profile":
		m.params["quant_profile"] = coreclient.SanitizeInputPath(sel)
		m.appendLog("Bound quant_profile: " + sel)
	case "compile_calib":
		m.params["sample"] = coreclient.SanitizeInputPath(sel)
	}
	return nil
}

func (m Model) renderGlobalModal() string {
	th := m.theme()
	switch m.globalModal {
	case ModalPathPicker:
		return m.picker.View(m.width, m.height, th, m.asciiMode)
	case ModalTheme:
		themes := widgets.Themes()
		mw := minInt(56, maxInt(38, m.width-8))
		innerW := mw - 4
		var lines []string
		lastCat := ""
		for i, t := range themes {
			if t.Category != lastCat {
				lastCat = t.Category
				catLabel := m.loc.T("theme.cat." + lastCat)
				if lines != nil {
					lines = append(lines, "")
				}
				lines = append(lines, m.st(th.Muted, true).Render("— "+catLabel+" —"))
			}
			ptr := "  "
			if i == m.modalCursor {
				ptr = "▸ "
			}
			swatch := lipgloss.NewStyle().Foreground(t.Accent).Render("■") +
				lipgloss.NewStyle().Foreground(t.Secondary).Render("■") +
				lipgloss.NewStyle().Foreground(t.Mnemonic).Render("■") +
				lipgloss.NewStyle().Foreground(t.Green).Render("■")
			row := fmt.Sprintf("%s%-18s %s", ptr, t.Name, swatch)
			if i == m.modalCursor {
				row = lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(widgets.PadRight(row, innerW))
			}
			lines = append(lines, row)
		}
		lines = append(lines, "", m.st(th.Dim, false).Render(m.loc.T("theme.hint")))
		box := widgets.TitledBox(m.loc.T("theme.title"), "Esc", strings.Join(lines, "\n"), mw, len(lines)+2, true, th, m.asciiMode)
		return widgets.CenterOverlay(box, m.width, m.height)

	case ModalCompat:
		mw := minInt(82, maxInt(50, m.width-6))
		mh := minInt(26, maxInt(16, m.height-4))
		innerW := mw - 4
		lines := m.renderCompatDetailLines(innerW, true)
		box := widgets.TitledBox(m.loc.T("compat.title"), "Esc", strings.Join(lines, "\n"), mw, mh, true, th, m.asciiMode)
		return widgets.CenterOverlay(box, m.width, m.height)

	case ModalShortcuts:
		mw := minInt(66, maxInt(44, m.width-8))
		innerW := mw - 4
		lines := []string{
			m.st(th.Accent, true).Render("Global"),
			"  F / V / T / H     Open File / View / Target / Help menu",
			"  1 – 6             Switch Flow Navigator step",
			"  L                 Cycle Log drawer (OFF / 1L / 7L / MAX)",
			"  Tab / Shift+Tab   Cycle focus panes within current page",
			"  ?                 Toggle this shortcuts guide",
			"  Q / Ctrl+C        Quit workbench",
			"",
			m.st(th.Accent, true).Render("Page Actions (lowercase, highlighted inline)"),
			"  Inspect   : p path · r re-inspect · n next",
			"  Quantize  : o options · c calib · r run · s sort · f filter",
			"              / search · g graph · d diff · e export · Enter ovr",
			"  Compile   : p onnx · q profile · o out · v verify · r run",
			"  Analyze   : b bundle · s sort · r refresh",
			"  Verify    : b bundle · r run verify",
			"",
			m.st(th.Dim, false).Render("Esc / Enter close"),
		}
		for i := range lines {
			lines[i] = widgets.SliceColumns(lines[i], 0, innerW)
		}
		box := widgets.TitledBox(m.loc.T("menu.item.shortcuts"), "Esc", strings.Join(lines, "\n"), mw, len(lines)+2, true, th, m.asciiMode)
		return widgets.CenterOverlay(box, m.width, m.height)

	case ModalAbout:
		mw := minInt(64, maxInt(42, m.width-8))
		innerW := mw - 4
		coreVer, coreSchema, bundleSchema, isaName := "-", "-", "-", fmt.Sprintf("ANF-ISA-v%d.%d", compat.ISAMajor, compat.ISAMinorMin)
		if m.schema != nil {
			if m.schema.CoreVersion != "" {
				coreVer = "v" + m.schema.CoreVersion
			}
			coreSchema = fmt.Sprintf("v%d", m.schema.SchemaVersion)
			if m.schema.BundleSchemaVersion > 0 {
				bundleSchema = fmt.Sprintf("v%d", m.schema.BundleSchemaVersion)
			}
			if m.schema.ISA != "" {
				isaName = m.schema.ISA
			}
		}
		coreBin := "-"
		if m.client != nil && m.client.CoreBin != "" {
			coreBin = m.client.CoreBin
		}
		lines := []string{
			m.st(th.Accent, true).Render("NPU4FPGA — ANF Compiler Workbench"),
			m.st(th.Muted, false).Render(m.loc.T("app.subtitle")),
			"",
			fmt.Sprintf("  Frontend : v%s (git=%s)", compat.FrontendVersion, compat.GitCommit),
			fmt.Sprintf("  Core     : %s (%s)", coreVer, widgets.Truncate(coreBin, innerW-18)),
			fmt.Sprintf("  Schema   : Core %s / Bundle %s", coreSchema, bundleSchema),
			fmt.Sprintf("  HW ABI   : v%s .. v%s", compat.HWAbiMin, compat.HWAbiMax),
			fmt.Sprintf("  ISA      : %s", isaName),
			fmt.Sprintf("  Runtime  : %s/%s (%s)", runtime.GOOS, runtime.GOARCH, runtime.Version()),
			"  License  : Apache-2.0 · THIRD_PARTY_NOTICES",
			"",
			m.st(th.Dim, false).Render("Esc / Enter close"),
		}
		box := widgets.TitledBox(m.loc.T("menu.item.about"), "Esc", strings.Join(lines, "\n"), mw, len(lines)+2, true, th, m.asciiMode)
		return widgets.CenterOverlay(box, m.width, m.height)
	}
	return ""
}

func (m Model) renderCompatDetailLines(innerW int, interactive bool) []string {
	th := m.theme()
	var lines []string
	if interactive {
		row := func(idx int, label, val string) string {
			ptr := "  "
			if m.modalCursor == idx {
				ptr = "▸ "
			}
			if m.modalCursor == idx && m.modalEdit {
				val = m.modalBuf + "█"
			}
			txt := ptr + widgets.PadRight(label, 22) + " : " + val
			if m.modalCursor == idx {
				return lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(widgets.PadRight(widgets.Truncate(txt, innerW), innerW))
			}
			return widgets.Truncate(txt, innerW)
		}
		ign := m.loc.T("label.off")
		if m.ignoreCompat {
			ign = m.st(th.Amber, true).Render(m.loc.T("label.on"))
		}
		lines = append(lines,
			row(0, m.loc.T("label.bundle_dir"), valueOrDash(m.compatBundleDir)),
			row(1, m.loc.T("label.hw_manifest"), valueOrDash(m.compatHWManifest)),
			row(2, m.loc.T("label.ignore_compat"), ign),
			row(3, widgets.Mnemonic(m.loc.T("btn.run_compat"), 'r', th, m.modalCursor == 3), "⏎"),
			m.st(th.Dim, false).Render(strings.Repeat("─", innerW)),
		)
	}
	if m.compatReport == nil || len(m.compatReport.Items) == 0 {
		lines = append(lines, m.st(th.Muted, false).Render(m.loc.T("compat.sys_pending")))
		return lines
	}
	for _, it := range m.compatReport.Items {
		var badge string
		switch it.Status {
		case compat.StatusPending:
			badge = m.st(th.Dim, false).Render("[PEND]")
		case compat.StatusFail:
			badge = m.st(th.Red, true).Render("[FAIL]")
		case compat.StatusWarn:
			badge = m.st(th.Amber, true).Render("[WARN]")
		default:
			badge = m.st(th.Green, true).Render("[PASS]")
		}
		if it.Overridden {
			badge = m.st(th.Amber, true).Render("[WARN*]")
		}
		lines = append(lines, widgets.Truncate(fmt.Sprintf(" %s %s  %s → %s", badge, m.loc.T(it.TitleKey), it.Actual, it.Expected), innerW))
		if it.SuggestionKey != "" && it.Status != compat.StatusPass {
			lines = append(lines, m.st(th.Muted, false).Render(widgets.Truncate("        → "+m.loc.T(it.SuggestionKey), innerW)))
		}
	}
	return lines
}

func (m *Model) handleMouse(msg tea.MouseMsg) tea.Cmd {
	if !m.mouseEnabled {
		return nil
	}
	// Mouse wheel scrolling
	if msg.Action == tea.MouseActionPress && (msg.Button == tea.MouseButtonWheelUp || msg.Button == tea.MouseButtonWheelDown) {
		delta := -1
		if msg.Button == tea.MouseButtonWheelDown {
			delta = 1
		}
		if m.consoleMode >= ConsoleDocked && msg.Y >= m.height-m.consoleHeight() {
			m.logScroll = maxInt(0, m.logScroll-delta*2)
			return nil
		}
		switch m.activePage {
		case PageQuantize:
			layers := m.filteredQuantLayers()
			m.quant.cursor = maxInt(0, minInt(maxInt(0, len(layers)-1), m.quant.cursor+delta))
		case PageCompile:
			params := m.visibleParams()
			m.compileCursor = maxInt(0, minInt(maxInt(0, len(params)-1), m.compileCursor+delta))
		case PageInspect:
			m.inspectScroll = maxInt(0, m.inspectScroll+delta)
		}
		return nil
	}

	if msg.Action != tea.MouseActionPress || msg.Button != tea.MouseButtonLeft {
		return nil
	}

	// Click on top bar menus
	if msg.Y == 0 {
		defs, xs := m.topBarMenus()
		th := m.theme()
		for i, d := range defs {
			w := lipgloss.Width(widgets.Mnemonic(d.label, d.key, th, false)) + 2
			if msg.X >= xs[i]-1 && msg.X < xs[i]-1+w {
				if m.openMenu == d.id {
					m.openMenu = MenuNone
				} else {
					m.openMenu = d.id
					m.menuCursor = 0
				}
				return nil
			}
		}
		m.openMenu = MenuNone
		return nil
	}

	// Click inside open dropdown menu
	if m.openMenu != MenuNone {
		box, x := m.renderDropdown(m.openMenu)
		lines := strings.Split(box, "\n")
		boxW := lipgloss.Width(lines[0])
		if msg.X >= x && msg.X < x+boxW && msg.Y >= 1 && msg.Y < 1+len(lines) {
			idx := msg.Y - 2
			items := m.menuItems(m.openMenu)
			if idx >= 0 && idx < len(items) {
				return m.executeMenuAction(items[idx].action, items[idx].arg)
			}
		}
		m.openMenu = MenuNone
		return nil
	}

	// Click on collapsed/expanded console header toggles drawer
	if ch := m.consoleHeight(); ch > 0 && msg.Y == m.height-ch {
		m.consoleMode = (m.consoleMode + 1) % 4
		if m.consoleMode == ConsoleHidden {
			m.consoleMode = ConsoleCollapsed
		}
		return nil
	}

	// Click on Flow Navigator item
	if nw := m.navWidth(); nw > 0 && msg.X < nw && msg.Y >= 2 {
		row := msg.Y - 2
		if row == 0 {
			m.activePage = PageHome
		} else if row >= 2 && row <= 6 {
			m.activePage = PageID(row - 1)
		}
		return nil
	}
	return nil
}
