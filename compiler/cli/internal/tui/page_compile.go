package tui

import (
	"context"
	"fmt"
	"strconv"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/coreclient"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/tui/widgets"
)

func (m *Model) startCompile() tea.Cmd {
	if m.onnxPath == "" {
		m.lastErr = m.loc.T("error.missing_onnx")
		return nil
	}
	if m.outDir == "" {
		m.lastErr = m.loc.T("error.missing_out")
		return nil
	}
	if m.client == nil {
		m.lastErr = m.loc.T("error.core_not_found")
		return nil
	}
	t := m.currentTarget()
	targetID := ""
	if t != nil {
		targetID = t.ID
	}
	m.beginTask(PageCompile, "status.compiling")
	ch := make(chan coreclient.CoreEvent, 32)
	m.evCh = ch

	req := coreclient.CompileRequest{
		Target:       targetID,
		ONNXPath:     m.onnxPath,
		OutDir:       m.outDir,
		Params:       m.compileParams(),
		IgnoreCompat: m.ignoreCompat,
	}
	c := m.client
	runCmd := func() tea.Msg {
		res, err := c.CompileStream(context.Background(), req, func(ev coreclient.CoreEvent) {
			select {
			case ch <- ev:
			default:
			}
		})
		close(ch)
		return compileDoneMsg{res: res, err: err}
	}
	return tea.Batch(runCmd, waitNextEvent(ch), tickCmd())
}

func (m *Model) handleCompileKey(msg tea.KeyMsg) (bool, tea.Cmd) {
	key := msg.String()
	params := m.visibleParams()

	if m.compileEdit {
		switch key {
		case "esc":
			m.compileEdit = false
			m.compileEditBuf = ""
		case "enter":
			m.commitCompileParamEdit()
			m.compileEdit = false
		case "backspace":
			r := []rune(m.compileEditBuf)
			if len(r) > 0 {
				m.compileEditBuf = string(r[:len(r)-1])
			}
		default:
			for _, r := range msg.Runes {
				if isPrintableInputRune(r) {
					m.compileEditBuf += string(r)
				}
			}
		}
		return true, nil
	}

	switch key {
	case "p":
		m.globalModal = ModalPathPicker
		m.picker.Open(m.loc.T("picker.open_onnx"), "onnx", m.onnxPath, widgets.PickerFile, []string{".onnx"})
		return true, nil
	case "q":
		m.globalModal = ModalPathPicker
		m.picker.Open(m.loc.T("picker.open_profile"), "compile_profile", asStr(m.params["quant_profile"]), widgets.PickerFile, []string{".json"})
		return true, nil
	case "c":
		m.globalModal = ModalPathPicker
		m.picker.Open(m.loc.T("picker.open_calib"), "compile_calib", asStr(m.params["sample"]), widgets.PickerAny, []string{".npy", ".npz", ".txt", ".json"})
		return true, nil
	case "o":
		m.globalModal = ModalPathPicker
		m.picker.Open(m.loc.T("picker.open_out"), "compile_out", m.outDir, widgets.PickerDir, nil)
		return true, nil
	case "v":
		m.verifyAfterCompile = !m.verifyAfterCompile
		return true, nil
	case "x":
		m.resetParamsFromSchema()
		m.compileCursor = 0
		return true, nil
	case "r":
		if !m.busy {
			return true, m.startCompile()
		}
		return true, nil
	case "up", "k":
		if m.compileCursor > 0 {
			m.compileCursor--
		}
		return true, nil
	case "down", "j":
		if m.compileCursor+1 < len(params) {
			m.compileCursor++
		}
		return true, nil
	case "enter", " ":
		if m.compileCursor < len(params) {
			p := params[m.compileCursor]
			switch p.Type {
			case "bool":
				cur, _ := m.params[p.ID].(bool)
				m.params[p.ID] = !cur
			case "enum":
				cur, _ := m.params[p.ID].(string)
				choices := make([]string, len(p.Choices))
				for i, ch := range p.Choices {
					choices[i] = ch.Value
				}
				if len(choices) > 0 {
					m.params[p.ID] = cycleString(cur, choices)
				}
			case "number", "path":
				m.compileEdit = true
				m.compileEditBuf = fmt.Sprint(m.params[p.ID])
				if p.ID == "nms_threshold" && m.compileEditBuf == "<nil>" {
					m.compileEditBuf = ""
				}
			}
		}
		return true, nil
	}
	return false, nil
}

func (m *Model) commitCompileParamEdit() {
	params := m.visibleParams()
	if m.compileCursor >= len(params) {
		return
	}
	p := params[m.compileCursor]
	cleaned := coreclient.SanitizeInputPath(m.compileEditBuf)
	if p.Type == "number" {
		f, err := strconv.ParseFloat(cleaned, 64)
		if p.ID == "nms_threshold" {
			if cleaned == "" {
				return
			}
			if err != nil || !(f > 0 && f < 1) {
				m.lastErr = m.loc.T("error.nms_threshold")
				return
			}
			m.lastErr = ""
		}
		if err == nil {
			if p.Min != nil && f < *p.Min {
				f = *p.Min
			}
			if p.Max != nil && f > *p.Max {
				f = *p.Max
			}
			m.params[p.ID] = f
		}
	} else {
		m.params[p.ID] = cleaned
	}
}

func (m Model) renderCompilePage(w, h int) string {
	showRight := m.showDetailPane && w >= 84
	if showRight {
		leftW := (w * 43) / 100
		rightW := w - leftW - 1
		left := m.renderCompileLeftPane(leftW, h, m.focusPane == 0)
		right := m.renderCompileParamsPane(rightW, h, m.focusPane == 1)
		return lipgloss.JoinHorizontal(lipgloss.Top, left, " ", right)
	}
	if m.focusPane == 1 {
		return m.renderCompileParamsPane(w, h, true)
	}
	return m.renderCompileLeftPane(w, h, true)
}

func (m Model) renderCompileLeftPane(width, height int, focused bool) string {
	th := m.theme()
	innerW := width - 4
	divCh := "─"
	if m.asciiMode {
		divCh = "-"
	}
	tgt := "-"
	if t := m.currentTarget(); t != nil {
		tgt = t.DisplayName
	}
	prof := asStr(m.params["quant_profile"])
	if prof == "" {
		prof = m.st(th.Dim, false).Render("one-shot (no profile)")
	} else {
		prof = m.st(th.Green, false).Render(m.shortBase(prof))
	}
	verState := m.st(th.Dim, false).Render("OFF")
	if m.verifyAfterCompile {
		verState = m.st(th.Green, true).Render("ON")
	}

	lines := []string{
		m.st(th.Muted, false).Render("Target  : ") + widgets.Truncate(tgt, innerW-10),
		widgets.Mnemonic("path", 'p', th, false) + " ONNX   : " + widgets.Truncate(valueOrDash(m.onnxPath), maxInt(8, innerW-17)),
		widgets.Mnemonic("quant", 'q', th, false) + " Prof  : " + widgets.Truncate(prof, maxInt(8, innerW-17)),
		widgets.Mnemonic("calib", 'c', th, false) + " Calib : " + widgets.Truncate(valueOrDash(asStr(m.params["sample"])), maxInt(8, innerW-17)),
		widgets.Mnemonic("out", 'o', th, false) + " Dir     : " + widgets.Truncate(valueOrDash(m.outDir), maxInt(8, innerW-17)),
		"",
		fmt.Sprintf("%s : %s", widgets.Mnemonic("verify after compile", 'v', th, m.verifyAfterCompile), verState),
		m.st(th.Dim, false).Render(strings.Repeat(divCh, innerW)),
	}
	if m.busy {
		barW := maxInt(10, innerW-14)
		bar := widgets.GradientBar(float64(m.progress)/100.0, barW, true, th, m.asciiMode)
		lines = append(lines, fmt.Sprintf("[%s] %3d%%", bar, m.progress))
	}
	if m.compileRes != nil {
		lines = append(lines, m.st(th.Green, true).Render("✓ "+m.loc.T("status.done")))
		if an := asMap(m.compileRes["analysis"]); an != nil {
			comp := asMap(an["compute"])
			lat := asMap(an["latency"])
			lines = append(lines,
				fmt.Sprintf("  Instr  : %.0f", asNum(comp["num_instructions"])),
				fmt.Sprintf("  Overlap: %.3f ms (%.1f FPS)", asNum(lat["overlap_ms"]), asNum(lat["overlap_fps"])),
			)
		}
		if vr := asMap(m.compileRes["verify"]); vr != nil {
			ok, _ := vr["passed"].(bool)
			badge := m.st(th.Green, true).Render("PASS")
			if !ok {
				badge = m.st(th.Red, true).Render("FAIL")
			}
			lines = append(lines, fmt.Sprintf("  Verify : %s (mismatches=%.0f)", badge, asNum(vr["total_mismatches"])))
		}
	} else {
		lines = append(lines, m.st(th.Muted, false).Render(m.loc.T("compile.summary_pending")))
	}
	meta := widgets.Mnemonic(m.loc.T("action.run"), 'r', th, false) + "  " +
		widgets.Mnemonic(m.loc.T("action.reset"), 'x', th, false)
	return widgets.TitledBox(m.loc.T("compile.pane.bindings"), meta, strings.Join(lines, "\n"), width, height, focused, th, m.asciiMode)
}

func (m Model) renderCompileParamsPane(width, height int, focused bool) string {
	th := m.theme()
	innerW := width - 4
	params := m.visibleParams()
	if len(params) == 0 {
		return widgets.TitledBox(m.loc.T("compile.pane.params"), "", m.st(th.Muted, false).Render("-"), width, height, focused, th, m.asciiMode)
	}
	descH := 3
	listH := maxInt(3, height-2-descH)
	if m.compileCursor >= len(params) {
		m.compileCursor = len(params) - 1
	}
	start := 0
	if m.compileCursor >= listH {
		start = m.compileCursor - listH + 1
	}
	end := minInt(len(params), start+listH)

	var lines []string
	for i := start; i < end; i++ {
		p := params[i]
		label := m.loc.TFallback(p.LabelKey, p.DefaultLabel)
		var val string
		if i == m.compileCursor && m.compileEdit {
			val = m.compileEditBuf + "█"
		} else {
			switch p.Type {
			case "bool":
				if v, _ := m.params[p.ID].(bool); v {
					val = m.st(th.Green, true).Render("● " + m.loc.T("label.on"))
				} else {
					val = m.st(th.Dim, false).Render("○ " + m.loc.T("label.off"))
				}
			case "enum":
				cur := fmt.Sprint(m.params[p.ID])
				val = cur
				for _, ch := range p.Choices {
					if ch.Value == cur {
						val = m.loc.TFallback(ch.LabelKey, ch.Value)
						if p.ID == "pipeline" && cur == "auto" && m.effectivePipeline() != "" {
							val += " · " + m.loc.T("choice.pipeline."+m.effectivePipeline())
						}
						break
					}
				}
			default:
				val = valueOrDash(fmt.Sprint(m.params[p.ID]))
			}
		}
		ptr := "  "
		if i == m.compileCursor {
			ptr = "▸ "
		}
		lw := maxInt(16, minInt(28, innerW/2))
		row := ptr + widgets.PadRight(widgets.Truncate(label, lw), lw) + " : " + val
		if i == m.compileCursor {
			row = lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(widgets.PadRight(widgets.SliceColumns(row, 0, innerW), innerW))
		}
		lines = append(lines, row)
	}
	for len(lines) < listH {
		lines = append(lines, "")
	}
	divCh := "─"
	if m.asciiMode {
		divCh = "-"
	}
	lines = append(lines, m.st(th.Dim, false).Render(strings.Repeat(divCh, innerW)))
	sel := params[m.compileCursor]
	descLines := widgets.WrapDisplay(m.loc.TFallback(sel.DescKey, sel.DefaultDesc), innerW)
	for i := 0; i < 2; i++ {
		if i < len(descLines) {
			lines = append(lines, m.st(th.Muted, false).Render(descLines[i]))
		} else {
			lines = append(lines, "")
		}
	}
	meta := fmt.Sprintf("%d/%d", m.compileCursor+1, len(params))
	return widgets.TitledBox(m.loc.T("compile.pane.params"), meta, strings.Join(lines, "\n"), width, height, focused, th, m.asciiMode)
}
