package tui

import (
	"context"
	"fmt"
	"strings"

	tea "github.com/charmbracelet/bubbletea"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/tui/widgets"
)

func (m *Model) startVerify() tea.Cmd {
	if m.outDir == "" {
		m.lastErr = m.loc.T("error.missing_out")
		return nil
	}
	if m.client == nil {
		m.lastErr = m.loc.T("error.core_not_found")
		return nil
	}
	m.beginTask(PageVerify, "status.verifying")
	c := m.client
	bundle := m.outDir
	runCmd := func() tea.Msg {
		res, err := c.VerifyBundle(context.Background(), bundle)
		return verifyDoneMsg{bundleDir: bundle, res: res, err: err}
	}
	return tea.Batch(runCmd, tickCmd())
}

func (m *Model) handleVerifyKey(msg tea.KeyMsg) (bool, tea.Cmd) {
	switch msg.String() {
	case "b":
		m.globalModal = ModalPathPicker
		m.picker.Open(m.loc.T("picker.open_bundle"), "bundle", m.outDir, widgets.PickerDir, nil)
		return true, nil
	case "r":
		if !m.busy {
			return true, m.startVerify()
		}
		return true, nil
	case "up", "k":
		if m.verifyCursor > 0 {
			m.verifyCursor--
		}
		return true, nil
	case "down", "j":
		m.verifyCursor++
		return true, nil
	}
	return false, nil
}

func (m Model) renderVerifyPage(w, h int) string {
	th := m.theme()
	actions := strings.Join([]string{
		widgets.Mnemonic(m.loc.T("action.bundle"), 'b', th, false),
		widgets.Mnemonic(m.loc.T("action.run"), 'r', th, false),
	}, "  ")

	if m.verifyRes == nil {
		msg := strings.Join([]string{
			"",
			m.st(th.Muted, false).Render(m.loc.T("verify.empty_hint")),
			fmt.Sprintf("  Bundle: %s", valueOrDash(m.outDir)),
		}, "\n")
		return widgets.TitledBox(m.loc.T("nav.verify"), actions, msg, w, h, false, th, m.asciiMode)
	}

	passed, _ := m.verifyRes["passed"].(bool)
	ins := asNum(m.verifyRes["num_instructions"])
	bytesChecked := asNum(m.verifyRes["physical_bytes_checked"])
	mismatches := asNum(m.verifyRes["total_mismatches"])

	badge := m.st(th.Green, true).Render("✓ PASS (0 mismatches)")
	if !passed {
		badge = m.st(th.Red, true).Render(fmt.Sprintf("✗ FAIL (%.0f mismatches)", mismatches))
	}
	summary := fmt.Sprintf("%s  │  Instructions: %.0f  │  Physical Bytes: %.0f  │  Bundle: %s",
		badge, ins, bytesChecked, m.shortBase(m.outDir))
	topBox := widgets.TitledBox(m.loc.T("nav.verify"), actions, widgets.SliceColumns(summary, 0, w-4), w, 3, !passed, th, m.asciiMode)

	bodyH := maxInt(6, h-3)
	innerW := w - 4
	divCh := "─"
	if m.asciiMode {
		divCh = "-"
	}
	var lines []string
	hdr := fmt.Sprintf("  %-36s %16s %14s %s", "Output Tensor", "Bytes Checked", "Mismatches", "Status")
	lines = append(lines, m.st(th.Muted, false).Render(widgets.Truncate(hdr, innerW)))
	lines = append(lines, m.st(th.Dim, false).Render(strings.Repeat(divCh, innerW)))

	rawOuts, _ := m.verifyRes["outputs"].([]any)
	for i, item := range rawOuts {
		mp := asMap(item)
		name := asStr(mp["name"])
		bc := asNum(mp["bytes_checked"])
		bad := asNum(mp["mismatches"])
		st := m.st(th.Green, true).Render("PASS")
		if bad > 0 {
			st = m.st(th.Red, true).Render("FAIL")
		}
		ptr := "  "
		if i == m.verifyCursor {
			ptr = "▸ "
		}
		row := fmt.Sprintf("%s%-36s %16.0f %14.0f %s", ptr, widgets.Truncate(name, 36), bc, bad, st)
		lines = append(lines, row)
	}
	if len(rawOuts) == 0 {
		lines = append(lines, m.st(th.Dim, false).Render("  No per-output breakdown returned."))
	}
	return topBox + "\n" + widgets.TitledBox(m.loc.T("verify.outputs"), fmt.Sprintf("%d tensors", len(rawOuts)), strings.Join(lines, "\n"), w, bodyH, false, th, m.asciiMode)
}
