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

func (m *Model) startAnalyze() tea.Cmd {
	if m.outDir == "" {
		m.lastErr = m.loc.T("error.missing_out")
		return nil
	}
	if m.client == nil {
		m.lastErr = m.loc.T("error.core_not_found")
		return nil
	}
	m.beginTask(PageAnalyze, "status.analyzing")
	c := m.client
	bundle := m.outDir
	freq := asNum(m.params["freq_mhz"])
	if freq <= 0 {
		freq = 250.0
	}
	runCmd := func() tea.Msg {
		res, err := c.AnalyzeBundle(context.Background(), bundle, freq)
		return analyzeDoneMsg{bundleDir: bundle, res: res, err: err}
	}
	return tea.Batch(runCmd, tickCmd())
}

func (m *Model) handleAnalyzeKey(msg tea.KeyMsg) (bool, tea.Cmd) {
	switch msg.String() {
	case "b":
		m.globalModal = ModalPathPicker
		m.picker.Open(m.loc.T("picker.open_bundle"), "bundle", m.outDir, widgets.PickerDir, nil)
		return true, nil
	case "r":
		if !m.busy {
			return true, m.startAnalyze()
		}
		return true, nil
	case "s":
		m.analyzeSort = (m.analyzeSort + 1) % 2
		return true, nil
	case "up", "k":
		if m.analyzeCursor > 0 {
			m.analyzeCursor--
		}
		return true, nil
	case "down", "j":
		m.analyzeCursor++
		return true, nil
	}
	return false, nil
}

func (m Model) renderAnalyzePage(w, h int) string {
	th := m.theme()
	actions := strings.Join([]string{
		widgets.Mnemonic(m.loc.T("action.bundle"), 'b', th, false),
		widgets.Mnemonic(m.loc.T("action.run"), 'r', th, false),
	}, "  ")

	if m.analysis == nil {
		msg := strings.Join([]string{
			"",
			m.st(th.Muted, false).Render(m.loc.T("label.no_analysis")),
			fmt.Sprintf("  Bundle: %s", valueOrDash(m.outDir)),
		}, "\n")
		return widgets.TitledBox(m.loc.T("nav.analyze"), actions, msg, w, h, false, th, m.asciiMode)
	}

	comp := asMap(m.analysis["compute"])
	mem := asMap(m.analysis["memory"])
	ddr := asMap(m.analysis["ddr"])
	lat := asMap(m.analysis["latency"])

	// Top KPI strip
	kpi := fmt.Sprintf("OVERLAP %.3f ms (%.1f FPS @ %.0fMHz) │ SERIAL %.3f ms │ Speedup %.2fx │ Instr %.0f │ DDR %.2f/%.2f MiB │ %.1f OPS/B",
		asNum(lat["overlap_ms"]), asNum(lat["overlap_fps"]), asNum(lat["freq_mhz"]),
		asNum(lat["serial_ms"]), asNum(lat["speedup_vs_serial"]),
		asNum(comp["num_instructions"]),
		asNum(ddr["total_rd_bytes"])/(1024*1024),
		asNum(ddr["total_wr_bytes"])/(1024*1024),
		asNum(ddr["ops_per_byte"]))
	top := widgets.TitledBox(m.loc.T("nav.analyze"), actions, widgets.SliceColumns(kpi, 0, w-4), w, 3, false, th, m.asciiMode)

	bodyH := maxInt(8, h-3)
	showRight := m.showDetailPane && w >= 86

	renderMemPane := func(pw, ph int) string {
		innerW := pw - 4
		barW := maxInt(8, minInt(22, innerW-36))
		gauge := func(label string, used, capVal float64) string {
			pct := 0.0
			if capVal > 0 {
				pct = used / capVal
			}
			if pct > 1 {
				pct = 1
			}
			bar := widgets.GradientBar(pct, barW, false, th, m.asciiMode)
			return widgets.SliceColumns(fmt.Sprintf("%-18s [%s] %5.1f%% (%.0f/%.0f KiB)",
				widgets.Truncate(label, 18), bar, pct*100.0, used/1024.0, capVal/1024.0), 0, innerW)
		}
		lines := []string{
			m.st(th.Accent, true).Render(m.loc.T("metric.section.memory")),
			gauge("ACT_BANK0", asNum(mem["act_bank0_peak_bytes"]), asNum(mem["act_bank0_capacity_bytes"])),
			gauge("ACT_BANK1", asNum(mem["act_bank1_peak_bytes"]), asNum(mem["act_bank1_capacity_bytes"])),
			gauge("WGT_PING", asNum(mem["wgt_ping_peak_bytes"]), asNum(mem["wgt_half_capacity_bytes"])),
			gauge("WGT_PONG", asNum(mem["wgt_pong_peak_bytes"]), asNum(mem["wgt_half_capacity_bytes"])),
			fmt.Sprintf("LUT Pages: %.0f/%.0f  (loads=%.0f, unique=%.0f) · URAM288: %.0f/%.0f",
				asNum(mem["lut_pages_used"]), asNum(mem["lut_pages_capacity"]),
				asNum(mem["lut_loads"]), asNum(mem["lut_unique"]),
				asNum(mem["uram288_used"]), asNum(mem["uram288_total"])),
			"",
			m.st(th.Accent, true).Render(m.loc.T("metric.section.compute")),
			fmt.Sprintf("Logical MACs: %.2f M   Physical MACs: %.2f M",
				asNum(comp["logical_macs"])/1e6, asNum(comp["physical_macs"])/1e6),
			fmt.Sprintf("Compute Busy: %.0f cyc  DMA Exposed: %.0f cyc  Idle: %.0f cyc",
				asNum(lat["compute_busy_cycles"]), asNum(lat["dma_exposed_cycles"]), asNum(lat["idle_gap_cycles"])),
		}
		if qc := asMap(lat["queue_finish_cycles"]); len(qc) > 0 {
			lines = append(lines, fmt.Sprintf("Queues (cyc): LD=%.0f ST=%.0f CONV=%.0f VEC=%.0f",
				asNum(qc["LD"]), asNum(qc["ST"]), asNum(qc["CONV"]), asNum(qc["VEC"])))
		}
		return widgets.TitledBox(m.loc.T("metric.section.memory"), fmt.Sprintf("Target: %s", valueOrDash(asStr(m.analysis["target"]))), strings.Join(lines, "\n"), pw, ph, false, th, m.asciiMode)
	}

	renderOpsPane := func(pw, ph int) string {
		innerW := pw - 4
		ops := asMap(comp["op_counts"])
		type kv struct {
			k string
			v float64
		}
		list := make([]kv, 0, len(ops))
		maxV := 1.0
		for k, v := range ops {
			fv := asNum(v)
			if fv > maxV {
				maxV = fv
			}
			list = append(list, kv{k, fv})
		}
		sort.Slice(list, func(i, j int) bool {
			if m.analyzeSort == 0 && list[i].v != list[j].v {
				return list[i].v > list[j].v
			}
			return list[i].k < list[j].k
		})
		barW := maxInt(8, minInt(22, innerW-24))
		lines := make([]string, 0, len(list))
		for _, it := range list {
			bar := widgets.GradientBar(it.v/maxV, barW, true, th, m.asciiMode)
			lines = append(lines, fmt.Sprintf("%-14s %4.0f %s", widgets.Truncate(it.k, 14), it.v, bar))
		}
		if len(lines) == 0 {
			lines = append(lines, m.st(th.Dim, false).Render("-"))
		}
		sortMeta := widgets.Mnemonic("sort", 's', th, false) + ":" + func() string {
			if m.analyzeSort == 0 {
				return "count"
			}
			return "name"
		}()
		return widgets.TitledBox(m.loc.T("metric.op_counts"), sortMeta, strings.Join(lines, "\n"), pw, ph, false, th, m.asciiMode)
	}

	if showRight {
		leftW := (w * 56) / 100
		rightW := w - leftW - 1
		return top + "\n" + lipgloss.JoinHorizontal(lipgloss.Top, renderMemPane(leftW, bodyH), " ", renderOpsPane(rightW, bodyH))
	}
	return top + "\n" + renderMemPane(w, bodyH)
}
