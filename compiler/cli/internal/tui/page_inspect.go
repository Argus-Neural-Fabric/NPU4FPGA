package tui

import (
	"context"
	"fmt"
	"sort"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/tui/widgets"
)

func (m *Model) startInspect() tea.Cmd {
	if m.onnxPath == "" {
		m.lastErr = m.loc.T("error.missing_onnx")
		return nil
	}
	if m.client == nil {
		m.lastErr = m.loc.T("error.core_not_found")
		return nil
	}
	m.beginTask(PageInspect, "status.inspecting")
	c := m.client
	path := m.onnxPath
	runCmd := func() tea.Msg {
		info, err := c.InspectModel(context.Background(), path)
		return inspectDoneMsg{path: path, info: info, err: err}
	}
	return tea.Batch(runCmd, tickCmd())
}

func (m *Model) handleInspectKey(msg tea.KeyMsg) (bool, tea.Cmd) {
	switch msg.String() {
	case "p":
		m.globalModal = ModalPathPicker
		m.picker.Open(m.loc.T("picker.open_onnx"), "onnx", m.onnxPath, widgets.PickerFile, []string{".onnx"})
		return true, nil
	case "r":
		if !m.busy {
			return true, m.startInspect()
		}
		return true, nil
	case "n":
		m.activePage = PageQuantize
		return true, nil
	case "up", "k":
		if m.inspectScroll > 0 {
			m.inspectScroll--
		}
		return true, nil
	case "down", "j":
		m.inspectScroll++
		return true, nil
	}
	return false, nil
}

func (m *Model) formatIssueLines(issue map[string]any, maxW int) (string, string) {
	idx := int(asNum(issue["node_index"]))
	opType := asStr(issue["op_type"])
	nodeName := asStr(issue["node_name"])
	if nodeName == "" {
		nodeName = asStr(issue["output"])
	}
	reasonKey := asStr(issue["reason_key"])
	hintKey := asStr(issue["hint_key"])
	detail := asStr(issue["detail"])

	reason := m.loc.TFallback(reasonKey, detail)
	hint := m.loc.TFallback(hintKey, "")

	header := fmt.Sprintf("#%d %s", idx, opType)
	if nodeName != "" {
		header += fmt.Sprintf(" (%s)", nodeName)
	}
	line1 := widgets.Truncate(fmt.Sprintf("  ✗ %s — %s", header, reason), maxW)
	line2 := ""
	if hint != "" {
		line2 = widgets.Truncate(fmt.Sprintf("    → %s: %s", m.loc.T("compat.hint_prefix"), hint), maxW)
	}
	return line1, line2
}

func (m *Model) logIssues(issues []map[string]any) {
	for _, it := range issues {
		l1, l2 := m.formatIssueLines(it, 1000)
		m.appendLog(strings.TrimSpace(l1))
		if l2 != "" {
			m.appendLog("  " + strings.TrimSpace(l2))
		}
	}
}

func (m Model) renderInspectPage(w, h int) string {
	th := m.theme()
	actions := strings.Join([]string{
		widgets.Mnemonic(m.loc.T("action.path"), 'p', th, false),
		widgets.Mnemonic(m.loc.T("action.run"), 'r', th, false),
		widgets.Mnemonic(m.loc.T("action.next"), 'n', th, false),
	}, "  ")

	pathVal := m.onnxPath
	if pathVal == "" {
		pathVal = m.st(th.Dim, false).Render(m.loc.T("label.no_model"))
	}
	topLine := fmt.Sprintf("ONNX: %s", widgets.Truncate(pathVal, maxInt(16, w-42)))
	topBar := widgets.TitledBox(m.loc.T("nav.inspect"), actions, topLine, w, 3, true, th, m.asciiMode)

	bodyH := h - 3
	if m.modelInfo == nil && len(m.compatIssues) == 0 {
		msg := strings.Join([]string{
			"",
			m.st(th.Accent, true).Render(m.loc.T("label.no_model")),
			m.st(th.Muted, false).Render(m.loc.T("inspect.empty_hint")),
		}, "\n")
		return topBar + "\n" + widgets.TitledBox(m.loc.T("label.model_info"), "", msg, w, maxInt(5, bodyH), false, th, m.asciiMode)
	}

	// Overview strip (height 5)
	ovH := 5
	nodes := asNum(m.modelInfo["node_count"])
	params := asNum(m.modelInfo["parameter_count"])
	opset := asNum(m.modelInfo["opset_version"])
	pipe := asStr(m.modelInfo["suggested_pipeline"])
	gname := asStr(m.modelInfo["graph_name"])
	if gname == "" {
		gname = "-"
	}
	ioLine := formatIOTensors(m.modelInfo["inputs"], m.modelInfo["outputs"])
	ovBody := strings.Join([]string{
		fmt.Sprintf("%s: %.0f   %s: %.0f   %s: %.0f   %s: %s   Graph: %s",
			m.loc.T("label.nodes"), nodes,
			m.loc.T("label.params_count"), params,
			m.loc.T("label.opset"), opset,
			m.loc.T("label.suggested_pipeline"), m.st(th.Accent, true).Render(valueOrDash(pipe)),
			widgets.Truncate(gname, 20)),
		widgets.Truncate(ioLine, w-4),
		m.renderInspectCompatBadge(),
	}, "\n")
	ovBox := widgets.TitledBox(m.loc.T("label.model_info"), "", ovBody, w, ovH, false, th, m.asciiMode)

	splitH := maxInt(6, bodyH-ovH)
	showRight := m.showDetailPane && w >= 76

	// Operator distribution pane
	opLines := m.renderOpDistLines(func() int {
		if showRight {
			return (w*42)/100 - 4
		}
		return w - 4
	}(), splitH-2)
	// Compatibility issues pane
	issueLines := m.renderCompatIssuesLines(func() int {
		if showRight {
			return w - (w*42)/100 - 5
		}
		return w - 4
	}(), splitH-2)

	if showRight {
		leftW := (w * 42) / 100
		rightW := w - leftW - 1
		left := widgets.TitledBox(m.loc.T("inspect.op_dist"), "", strings.Join(opLines, "\n"), leftW, splitH, false, th, m.asciiMode)
		right := widgets.TitledBox(m.loc.T("label.compat"), fmt.Sprintf("%d issues", len(m.compatIssues)), strings.Join(issueLines, "\n"), rightW, splitH, len(m.compatIssues) > 0, th, m.asciiMode)
		return strings.Join([]string{topBar, ovBox, lipgloss.JoinHorizontal(lipgloss.Top, left, " ", right)}, "\n")
	}

	// Single pane: show issues if present, else op distribution
	if len(m.compatIssues) > 0 {
		pane := widgets.TitledBox(m.loc.T("label.compat"), fmt.Sprintf("%d issues", len(m.compatIssues)), strings.Join(issueLines, "\n"), w, splitH, true, th, m.asciiMode)
		return strings.Join([]string{topBar, ovBox, pane}, "\n")
	}
	pane := widgets.TitledBox(m.loc.T("inspect.op_dist"), "", strings.Join(opLines, "\n"), w, splitH, false, th, m.asciiMode)
	return strings.Join([]string{topBar, ovBox, pane}, "\n")
}

func formatIOTensors(insV, outsV any) string {
	fmtList := func(v any) string {
		arr, ok := v.([]any)
		if !ok || len(arr) == 0 {
			return "-"
		}
		var parts []string
		for _, item := range arr {
			mp := asMap(item)
			name := asStr(mp["name"])
			sh, _ := mp["shape"].([]any)
			var dims []string
			for _, d := range sh {
				dims = append(dims, fmt.Sprintf("%.0f", asNum(d)))
			}
			if len(dims) > 0 {
				parts = append(parts, fmt.Sprintf("%s[%s]", name, strings.Join(dims, "x")))
			} else {
				parts = append(parts, name)
			}
		}
		return strings.Join(parts, ", ")
	}
	return fmt.Sprintf("In: %s  │  Out: %s", fmtList(insV), fmtList(outsV))
}

func (m Model) renderInspectCompatBadge() string {
	th := m.theme()
	if m.modelInfo == nil && len(m.compatIssues) == 0 {
		return m.st(th.Muted, false).Render(m.loc.T("compat.pending"))
	}
	if len(m.compatIssues) > 0 {
		return m.st(th.Red, true).Render("✗ " + m.loc.T("compat.fail_count", map[string]any{"count": len(m.compatIssues)}))
	}
	return m.st(th.Green, true).Render("✓ " + m.loc.T("compat.ok"))
}

func (m Model) renderOpDistLines(innerW, availRows int) []string {
	th := m.theme()
	ops := asMap(m.modelInfo["op_counts"])
	if len(ops) == 0 {
		return []string{m.st(th.Dim, false).Render("-")}
	}
	type opCnt struct {
		name string
		cnt  int
	}
	list := make([]opCnt, 0, len(ops))
	maxCnt := 1
	for k, v := range ops {
		c := int(asNum(v))
		if c > maxCnt {
			maxCnt = c
		}
		list = append(list, opCnt{k, c})
	}
	sort.Slice(list, func(i, j int) bool {
		if list[i].cnt != list[j].cnt {
			return list[i].cnt > list[j].cnt
		}
		return list[i].name < list[j].name
	})
	barW := maxInt(6, minInt(22, innerW-22))
	var lines []string
	for i, it := range list {
		if i >= availRows {
			break
		}
		ratio := float64(it.cnt) / float64(maxCnt)
		bar := widgets.GradientBar(ratio, barW, true, th, m.asciiMode)
		ln := fmt.Sprintf("%-14s %4d %s", widgets.Truncate(it.name, 14), it.cnt, bar)
		lines = append(lines, ln)
	}
	return lines
}

func (m Model) renderCompatIssuesLines(innerW, availRows int) []string {
	th := m.theme()
	if len(m.compatIssues) == 0 {
		return []string{
			m.st(th.Green, true).Render("✓ " + m.loc.T("compat.ok")),
			m.st(th.Muted, false).Render(m.loc.T("inspect.ready_hint")),
		}
	}
	var all []string
	for _, it := range m.compatIssues {
		l1, l2 := m.formatIssueLines(it, 1000)
		for _, wl := range widgets.WrapDisplay(l1, innerW) {
			all = append(all, m.st(th.Red, false).Render(wl))
		}
		if l2 != "" {
			for _, wl := range widgets.WrapDisplay(l2, innerW) {
				all = append(all, m.st(th.Amber, false).Render(wl))
			}
		}
	}
	maxScroll := maxInt(0, len(all)-availRows)
	scroll := minInt(m.inspectScroll, maxScroll)
	end := minInt(len(all), scroll+availRows)
	return all[scroll:end]
}
