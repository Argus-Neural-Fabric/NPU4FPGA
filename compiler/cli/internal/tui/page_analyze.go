package tui

import (
	"fmt"
	"sort"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/pkg/workbench"
)

// AnalyzePlugin displays performance, URAM/LUT gauges, DDR traffic, and sortable opcode counts.
type AnalyzePlugin struct {
	s            *CompilerSession
	host         workbench.WorkbenchHost
	tree         *workbench.SplitNode
	vis          map[string]bool
	status       workbench.StepStatus
	activeTaskID uint64
	sortBy       int
}

func newAnalyzePlugin(s *CompilerSession) *AnalyzePlugin {
	return &AnalyzePlugin{
		s: s,
		tree: workbench.VFixed("an_root", 3,
			workbench.Leaf("analyze_kpi"),
			workbench.HSplit("an_split", 0.56,
				workbench.Leaf("analyze_mem"),
				workbench.Leaf("analyze_ops"),
			),
		),
		vis: map[string]bool{
			"analyze_kpi": true,
			"analyze_mem": true,
			"analyze_ops": true,
		},
	}
}

func (p *AnalyzePlugin) ID() string                            { return "analyze" }
func (p *AnalyzePlugin) Title(loc workbench.Translator) string { return loc.T("nav.analyze") }
func (p *AnalyzePlugin) Status() workbench.StepStatus          { return p.status }
func (p *AnalyzePlugin) Init(host workbench.WorkbenchHost) {
	p.host = host
	host.Bus().Subscribe("bundle.analyzed", func(v any) {
		if mp, ok := v.(map[string]any); ok {
			p.s.Analysis = mp
			p.status = workbench.StatusPass
		}
	})
}
func (p *AnalyzePlugin) Layout() (*workbench.SplitNode, map[string]bool) {
	return p.tree, p.vis
}
func (p *AnalyzePlugin) ContextMenu() *workbench.ContextMenuSpec { return nil }
func (p *AnalyzePlugin) HasBlockingInput() bool                  { return false }
func (p *AnalyzePlugin) HandleModalMouse(_ tea.MouseMsg, _, _ int) tea.Cmd { return nil }
func (p *AnalyzePlugin) RenderModal(_, _ int) string             { return "" }

func (p *AnalyzePlugin) Actions() []workbench.ActionSpec {
	return []workbench.ActionSpec{
		{ID: "analyze.bundle", Scope: "page:analyze", Key: "b", MenuRune: 'b', LabelKey: "action.bundle", DescKey: "desc.open_bundle", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { p.pickBundle(); return nil }},
		{ID: "analyze.run", Scope: "page:analyze", Key: "r", MenuRune: 'r', LabelKey: "action.run", DescKey: "desc.analyze_run", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { return p.StartAnalyze() }},
		{ID: "analyze.sort", Scope: "page:analyze", Key: "s", MenuRune: 's', LabelKey: "action.sort", DescKey: "desc.analyze_sort", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { p.sortBy = (p.sortBy + 1) % 2; return nil }},
	}
}

func (p *AnalyzePlugin) pickBundle() {
	p.host.OpenPicker(p.host.Loc().T("picker.open_bundle"), p.s.OutDir, workbench.PickerDir, nil, func(sel string) tea.Cmd {
		if sel == "" {
			return nil
		}
		p.s.SetOutDir(sel)
		return p.StartAnalyze()
	})
}

// StartAnalyze runs `anf-cc analyze` with cancellation support.
func (p *AnalyzePlugin) StartAnalyze() tea.Cmd {
	if p.s.OutDir == "" {
		p.host.SetError(p.host.Loc().T("error.missing_out"))
		return nil
	}
	if p.s.Client == nil {
		p.host.SetError(p.host.Loc().T("error.core_not_found"))
		return nil
	}
	ctx, tid := p.host.BeginTask("analyze", "status.analyzing")
	p.activeTaskID = tid
	p.status = workbench.StatusRunning
	clientCopy := *p.s.Client
	bundle := p.s.OutDir
	freq := asNum(p.s.Params["freq_mhz"])
	if freq <= 0 {
		freq = 250.0
	}
	return func() tea.Msg {
		res, err := clientCopy.AnalyzeBundle(ctx, bundle, freq)
		return analyzeDoneMsg{taskID: tid, bundleDir: bundle, res: res, err: err}
	}
}

func (p *AnalyzePlugin) HandleMsg(msg tea.Msg) tea.Cmd {
	m, ok := msg.(analyzeDoneMsg)
	if !ok {
		return nil
	}
	if m.taskID != 0 && m.taskID != p.activeTaskID {
		return nil
	}
	if m.err != nil {
		p.status = workbench.StatusFail
		p.host.SetError(m.err.Error())
		p.host.Log(p.host.Loc().T("error.generic", map[string]any{"msg": m.err.Error()}))
		p.host.FinishTask("analyze", m.taskID, m.err, false)
		return nil
	}
	p.s.Analysis = m.res
	p.status = workbench.StatusPass
	p.host.SetStatus("status.done")
	p.host.Log("Analysis loaded: " + m.bundleDir)
	p.host.FinishTask("analyze", m.taskID, nil, false)
	return nil
}

func (p *AnalyzePlugin) HandleKey(msg tea.KeyMsg, _ string) (bool, tea.Cmd) {
	switch msg.String() {
	case "b":
		p.pickBundle()
		return true, nil
	case "r":
		return true, p.StartAnalyze()
	case "s":
		p.sortBy = (p.sortBy + 1) % 2
		return true, nil
	}
	return false, nil
}

func (p *AnalyzePlugin) HandleMouse(ev workbench.PaneMouseEvent) tea.Cmd {
	if ev.Msg.Action != tea.MouseActionPress || ev.Msg.Button != tea.MouseButtonLeft {
		return nil
	}
	if ev.PaneID == "analyze_ops" && ev.LocalY == 0 {
		p.sortBy = (p.sortBy + 1) % 2
		return nil
	}
	if ev.PaneID == "analyze_kpi" && ev.LocalY == 0 {
		loc := p.host.Loc()
		rx := ev.W - 3 - ev.LocalX
		wRun := lipgloss.Width(loc.T("action.run")) + 3
		wBundle := lipgloss.Width(loc.T("action.bundle")) + 3
		if rx >= 0 && rx < wRun+1 {
			return p.StartAnalyze()
		}
		if rx >= wRun+1 && rx < wRun+1+wBundle+2 {
			p.pickBundle()
		}
	}
	return nil
}

func (p *AnalyzePlugin) RenderPane(paneID string, w, h int, focused bool) string {
	th := p.host.Theme()
	loc := p.host.Loc()
	ascii := p.host.ASCIIMode()
	innerW := maxInt(10, w-4)

	if p.s.Analysis == nil {
		if paneID == "analyze_kpi" {
			actions := workbench.Mnemonic(loc.T("action.bundle"), 'b', th, false) + " " + workbench.Mnemonic(loc.T("action.run"), 'r', th, false)
			return workbench.TitledBox(loc.T("nav.analyze"), actions, fg(th.Muted, false).Render(loc.T("label.no_analysis")), w, h, focused, th, ascii)
		}
		return workbench.TitledBox(loc.T("nav.analyze"), "", fg(th.Dim, false).Render("-"), w, h, focused, th, ascii)
	}

	comp := asMap(p.s.Analysis["compute"])
	mem := asMap(p.s.Analysis["memory"])
	ddr := asMap(p.s.Analysis["ddr"])
	lat := asMap(p.s.Analysis["latency"])

	switch paneID {
	case "analyze_kpi":
		kpi := fmt.Sprintf("OVERLAP %.3f ms (%.1f FPS @ %.0fMHz) │ SERIAL %.3f ms │ %.2fx │ Instr %.0f │ DDR %.2f/%.2f MiB │ %.1f OPS/B",
			asNum(lat["overlap_ms"]), asNum(lat["overlap_fps"]), asNum(lat["freq_mhz"]),
			asNum(lat["serial_ms"]), asNum(lat["speedup_vs_serial"]),
			asNum(comp["num_instructions"]),
			asNum(ddr["total_rd_bytes"])/(1024*1024),
			asNum(ddr["total_wr_bytes"])/(1024*1024),
			asNum(ddr["ops_per_byte"]))
		actions := workbench.Mnemonic(loc.T("action.bundle"), 'b', th, false) + " " + workbench.Mnemonic(loc.T("action.run"), 'r', th, false)
		return workbench.TitledBox(loc.T("nav.analyze"), actions, kpi, w, h, focused, th, ascii)

	case "analyze_mem":
		barW := maxInt(8, minInt(22, innerW-36))
		gauge := func(label string, used, capVal float64) string {
			pct := 0.0
			if capVal > 0 {
				pct = used / capVal
			}
			if pct > 1 {
				pct = 1
			}
			bar := workbench.GradientBar(pct, barW, false, th, ascii)
			return fmt.Sprintf("%-16s %s %5.1f%% (%.0f/%.0f KiB)",
				workbench.Truncate(label, 16), bar, pct*100.0, used/1024.0, capVal/1024.0)
		}
		lines := []string{
			fg(th.Accent, true).Render(loc.T("metric.section.memory")),
			gauge("ACT_BANK0", asNum(mem["act_bank0_peak_bytes"]), asNum(mem["act_bank0_capacity_bytes"])),
			gauge("ACT_BANK1", asNum(mem["act_bank1_peak_bytes"]), asNum(mem["act_bank1_capacity_bytes"])),
			gauge("WGT_PING", asNum(mem["wgt_ping_peak_bytes"]), asNum(mem["wgt_half_capacity_bytes"])),
			gauge("WGT_PONG", asNum(mem["wgt_pong_peak_bytes"]), asNum(mem["wgt_half_capacity_bytes"])),
			fmt.Sprintf("LUT Pages: %.0f/%.0f (loads=%.0f, unique=%.0f) · URAM288: %.0f/%.0f",
				asNum(mem["lut_pages_used"]), asNum(mem["lut_pages_capacity"]),
				asNum(mem["lut_loads"]), asNum(mem["lut_unique"]),
				asNum(mem["uram288_used"]), asNum(mem["uram288_total"])),
			"",
			fg(th.Accent, true).Render(loc.T("metric.section.compute")),
			fmt.Sprintf("Logical MACs: %.2f M   Physical MACs: %.2f M",
				asNum(comp["logical_macs"])/1e6, asNum(comp["physical_macs"])/1e6),
			fmt.Sprintf("Compute Busy: %.0f cyc  DMA Exposed: %.0f cyc  Idle: %.0f cyc",
				asNum(lat["compute_busy_cycles"]), asNum(lat["dma_exposed_cycles"]), asNum(lat["idle_gap_cycles"])),
		}
		if qc := asMap(lat["queue_finish_cycles"]); len(qc) > 0 {
			lines = append(lines, fmt.Sprintf("Queues: LD=%.0f ST=%.0f CONV=%.0f VEC=%.0f",
				asNum(qc["LD"]), asNum(qc["ST"]), asNum(qc["CONV"]), asNum(qc["VEC"])))
		}
		return workbench.TitledBox(loc.T("metric.section.memory"), p.s.FormatTargetLabel(asStr(p.s.Analysis["target"])), strings.Join(lines, "\n"), w, h, focused, th, ascii)

	case "analyze_ops":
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
			if p.sortBy == 0 && list[i].v != list[j].v {
				return list[i].v > list[j].v
			}
			return list[i].k < list[j].k
		})
		barW := maxInt(6, minInt(22, innerW-24))
		var lines []string
		for _, it := range list {
			lines = append(lines, fmt.Sprintf("%-14s %4.0f %s", workbench.Truncate(it.k, 14), it.v, workbench.GradientBar(it.v/maxV, barW, true, th, ascii)))
		}
		if len(lines) == 0 {
			lines = append(lines, fg(th.Dim, false).Render("-"))
		}
		meta := workbench.Mnemonic(loc.T("action.sort"), 's', th, false)
		return workbench.TitledBox(loc.T("metric.op_counts"), meta, strings.Join(lines, "\n"), w, h, focused, th, ascii)
	}
	return ""
}
