package tui

import (
	"fmt"
	"sort"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/pkg/workbench"
)

// InspectPlugin inspects ONNX graph metadata, operator distribution, and compatibility preflight.
type InspectPlugin struct {
	s            *CompilerSession
	host         workbench.WorkbenchHost
	tree         *workbench.SplitNode
	vis          map[string]bool
	status       workbench.StepStatus
	activeTaskID uint64
	scroll       int
}

func newInspectPlugin(s *CompilerSession) *InspectPlugin {
	return &InspectPlugin{
		s: s,
		tree: workbench.VFixed("inspect_root", 6,
			workbench.Leaf("inspect_summary"),
			workbench.HSplit("inspect_split", 0.42,
				workbench.Leaf("inspect_ops"),
				workbench.Leaf("inspect_compat"),
			),
		),
		vis: map[string]bool{
			"inspect_summary": true,
			"inspect_ops":     true,
			"inspect_compat":  true,
		},
	}
}

func (p *InspectPlugin) ID() string                               { return "inspect" }
func (p *InspectPlugin) Title(loc workbench.Translator) string    { return loc.T("nav.inspect") }
func (p *InspectPlugin) Status() workbench.StepStatus             { return p.status }
func (p *InspectPlugin) Init(host workbench.WorkbenchHost)        { p.host = host }
func (p *InspectPlugin) Layout() (*workbench.SplitNode, map[string]bool) {
	return p.tree, p.vis
}
func (p *InspectPlugin) ContextMenu() *workbench.ContextMenuSpec { return nil }
func (p *InspectPlugin) HasBlockingInput() bool                  { return false }
func (p *InspectPlugin) HandleModalMouse(_ tea.MouseMsg, _, _ int) tea.Cmd { return nil }
func (p *InspectPlugin) RenderModal(_, _ int) string             { return "" }

func (p *InspectPlugin) Actions() []workbench.ActionSpec {
	return []workbench.ActionSpec{
		{ID: "inspect.path", Scope: "page:inspect", Key: "p", MenuRune: 'p', LabelKey: "action.path", DescKey: "desc.open_onnx", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { p.openONNXPicker(); return nil }},
		{ID: "inspect.run", Scope: "page:inspect", Key: "r", MenuRune: 'r', LabelKey: "action.run", DescKey: "desc.inspect_run", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { return p.StartInspect() }},
		{ID: "inspect.next", Scope: "page:inspect", Key: "n", MenuRune: 'n', LabelKey: "action.next", DescKey: "desc.next_step", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { p.host.Navigate("quantize"); return nil }},
	}
}

func (p *InspectPlugin) openONNXPicker() {
	loc := p.host.Loc()
	p.host.OpenPicker(loc.T("picker.open_onnx"), p.s.ONNXPath, workbench.PickerFile, []string{".onnx"}, func(sel string) tea.Cmd {
		if sel == "" {
			p.host.CancelActiveTask()
			p.s.ClearONNXPath()
			p.status = workbench.StatusIdle
			p.s.MarkProjectDirty(p.host)
			return nil
		}
		p.s.SetONNXPath(sel)
		p.s.MarkProjectDirty(p.host)
		p.host.Navigate("inspect")
		return p.StartInspect()
	})
}

// StartInspect runs `anf-cc inspect` using a cancellable workbench context.
func (p *InspectPlugin) StartInspect() tea.Cmd {
	if p.s.ONNXPath == "" {
		p.host.SetError(p.host.Loc().T("error.missing_onnx"))
		return nil
	}
	if p.s.Client == nil {
		p.host.SetError(p.host.Loc().T("error.core_not_found"))
		return nil
	}
	ctx, tid := p.host.BeginTask("inspect", "status.inspecting")
	p.activeTaskID = tid
	p.status = workbench.StatusRunning
	clientCopy := *p.s.Client
	path := p.s.ONNXPath
	return func() tea.Msg {
		info, err := clientCopy.InspectModel(ctx, path)
		return inspectDoneMsg{taskID: tid, path: path, info: info, err: err}
	}
}

func (p *InspectPlugin) HandleMsg(msg tea.Msg) tea.Cmd {
	m, ok := msg.(inspectDoneMsg)
	if !ok {
		return nil
	}
	if m.taskID != 0 && m.taskID != p.activeTaskID {
		return nil
	}
	// Never skip FinishTask on stale path mismatch — finish the active task cleanly without applying stale data.
	if m.path != "" && m.path != p.s.ONNXPath {
		p.host.FinishTask("inspect", m.taskID, nil, false)
		return nil
	}
	p.s.ModelInfo, p.s.CompatIssues = nil, nil
	p.scroll = 0
	if m.err != nil {
		p.status = workbench.StatusFail
		p.s.InspectedSHA256 = ""
		p.s.PendingAfterInspect = nil
		p.host.SetError(m.err.Error())
		p.host.Log(p.host.Loc().T("error.generic", map[string]any{"msg": m.err.Error()}))
		p.host.FinishTask("inspect", m.taskID, m.err, false)
		p.host.Navigate("inspect")
		return nil
	}
	p.s.ModelInfo = m.info
	cm := asMap(m.info["compatibility"])
	issues := extractIssues(cm["issues"])
	p.s.CompatIssues = issues
	if len(issues) > 0 {
		p.status = workbench.StatusWarn
		p.s.InspectedSHA256 = ""
		p.s.PendingAfterInspect = nil
		msgStr := p.host.Loc().T("compat.fail_count", map[string]any{"count": len(issues)})
		p.host.SetError(msgStr)
		p.host.Log(msgStr)
		for _, it := range issues {
			l1, l2 := p.formatIssueLines(it)
			p.host.Log(strings.TrimSpace(l1))
			if l2 != "" {
				p.host.Log("  " + strings.TrimSpace(l2))
			}
		}
		p.host.FinishTask("inspect", m.taskID, nil, true)
		p.host.Navigate("inspect")
		return nil
	}
	p.status = workbench.StatusPass
	if h, herr := p.s.CachedFileSHA256(p.s.ONNXPath); herr == nil && h != p.s.InspectedSHA256 {
		p.s.InspectedSHA256 = h
		p.s.MarkProjectDirty(p.host)
	}
	p.host.SetStatus("status.ready")
	p.host.SetError("")
	p.host.Log(fmt.Sprintf("%s: %s (%v)", p.host.Loc().T("label.model_info"), p.s.ONNXPath, m.info["node_count"]))
	p.host.FinishTask("inspect", m.taskID, nil, false)
	if next := p.s.PendingAfterInspect; next != nil {
		p.s.PendingAfterInspect = nil
		return next()
	}
	return nil
}

func (p *InspectPlugin) HandleKey(msg tea.KeyMsg, _ string) (bool, tea.Cmd) {
	switch msg.String() {
	case "p":
		p.openONNXPicker()
		return true, nil
	case "r":
		return true, p.StartInspect()
	case "n":
		p.host.Navigate("quantize")
		return true, nil
	case "up", "k":
		if p.scroll > 0 {
			p.scroll--
		}
		return true, nil
	case "down", "j":
		p.scroll++
		return true, nil
	}
	return false, nil
}

func (p *InspectPlugin) HandleMouse(ev workbench.PaneMouseEvent) tea.Cmd {
	if ev.Msg.Action == tea.MouseActionPress && (ev.Msg.Button == tea.MouseButtonWheelUp || ev.Msg.Button == tea.MouseButtonWheelDown) {
		if ev.Msg.Button == tea.MouseButtonWheelUp {
			p.scroll = maxInt(0, p.scroll-2)
		} else {
			p.scroll += 2
		}
		return nil
	}
	if ev.Msg.Action == tea.MouseActionPress && ev.Msg.Button == tea.MouseButtonLeft {
		if ev.PaneID == "inspect_summary" {
			if ev.LocalY == 0 {
				loc := p.host.Loc()
				rx := ev.W - 3 - ev.LocalX
				wNext := lipgloss.Width(loc.T("action.next")) + 3
				wRun := lipgloss.Width(loc.T("action.run")) + 3
				wPath := lipgloss.Width(loc.T("action.path")) + 3
				switch {
				case rx >= 0 && rx < wNext+2:
					p.host.Navigate("quantize")
				case rx >= wNext+2 && rx < wNext+2+wRun+2:
					return p.StartInspect()
				case rx >= wNext+2+wRun+2 && rx < wNext+2+wRun+2+wPath+2:
					p.openONNXPicker()
				}
				return nil
			}
			if ev.LocalY == 1 {
				p.openONNXPicker()
			}
		}
	}
	return nil
}

func (p *InspectPlugin) formatIssueLines(issue map[string]any) (string, string) {
	loc := p.host.Loc()
	idx := int(asNum(issue["node_index"]))
	opType := asStr(issue["op_type"])
	nodeName := asStr(issue["node_name"])
	if nodeName == "" {
		nodeName = asStr(issue["output"])
	}
	reason := loc.TFallback(asStr(issue["reason_key"]), asStr(issue["detail"]))
	hint := loc.TFallback(asStr(issue["hint_key"]), "")
	header := fmt.Sprintf("#%d %s", idx, opType)
	if nodeName != "" {
		header += fmt.Sprintf(" (%s)", nodeName)
	}
	l1 := fmt.Sprintf("  ✗ %s — %s", header, reason)
	l2 := ""
	if hint != "" {
		l2 = fmt.Sprintf("    → %s: %s", loc.T("compat.hint_prefix"), hint)
	}
	return l1, l2
}

func (p *InspectPlugin) RenderPane(paneID string, w, h int, focused bool) string {
	th := p.host.Theme()
	loc := p.host.Loc()
	ascii := p.host.ASCIIMode()
	innerW := maxInt(8, w-4)

	switch paneID {
	case "inspect_summary":
		actions := strings.Join([]string{
			workbench.Mnemonic(loc.T("action.path"), 'p', th, false),
			workbench.Mnemonic(loc.T("action.run"), 'r', th, false),
			workbench.Mnemonic(loc.T("action.next"), 'n', th, false),
		}, "  ")
		pathVal := p.s.ONNXPath
		if pathVal == "" {
			pathVal = fg(th.Dim, false).Render(loc.T("label.no_model"))
		}
		var lines []string
		lines = append(lines, "ONNX: "+pathVal)
		if p.s.ModelInfo != nil {
			lines = append(lines,
				fmt.Sprintf("%s: %.0f   %s: %.0f   %s: %.0f   %s: %s",
					loc.T("label.nodes"), asNum(p.s.ModelInfo["node_count"]),
					loc.T("label.params_count"), asNum(p.s.ModelInfo["parameter_count"]),
					loc.T("label.opset"), asNum(p.s.ModelInfo["opset_version"]),
					loc.T("label.suggested_pipeline"), fg(th.Accent, true).Render(valueOrDash(asStr(p.s.ModelInfo["suggested_pipeline"])))),
				formatIOTensors(p.s.ModelInfo["inputs"], p.s.ModelInfo["outputs"]),
			)
		} else {
			lines = append(lines, fg(th.Muted, false).Render(loc.T("inspect.empty_hint")))
		}
		badge := fg(th.Muted, false).Render(loc.T("compat.pending"))
		if p.s.ModelInfo != nil || len(p.s.CompatIssues) > 0 {
			if len(p.s.CompatIssues) > 0 {
				badge = fg(th.Red, true).Render("✗ " + loc.T("compat.fail_count", map[string]any{"count": len(p.s.CompatIssues)}))
			} else {
				badge = fg(th.Green, true).Render("✓ " + loc.T("compat.ok"))
			}
		}
		lines = append(lines, badge)
		return workbench.TitledBox(loc.T("label.model_info"), actions, strings.Join(lines, "\n"), w, h, focused, th, ascii)

	case "inspect_ops":
		ops := asMap(p.s.ModelInfo["op_counts"])
		if len(ops) == 0 {
			return workbench.TitledBox(loc.T("inspect.op_dist"), "", fg(th.Dim, false).Render("-"), w, h, focused, th, ascii)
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
			if i >= h-2 {
				break
			}
			bar := workbench.GradientBar(float64(it.cnt)/float64(maxCnt), barW, true, th, ascii)
			lines = append(lines, fmt.Sprintf("%-14s %4d %s", workbench.Truncate(it.name, 14), it.cnt, bar))
		}
		return workbench.TitledBox(loc.T("inspect.op_dist"), fmt.Sprintf("%d ops", len(list)), strings.Join(lines, "\n"), w, h, focused, th, ascii)

	case "inspect_compat":
		avail := maxInt(1, h-2)
		var all []string
		if len(p.s.CompatIssues) == 0 {
			if p.s.ModelInfo == nil {
				all = []string{fg(th.Muted, false).Render(loc.T("compat.pending"))}
			} else {
				all = []string{
					fg(th.Green, true).Render("✓ " + loc.T("compat.ok")),
					fg(th.Muted, false).Render(loc.T("inspect.ready_hint")),
				}
			}
		} else {
			for _, it := range p.s.CompatIssues {
				l1, l2 := p.formatIssueLines(it)
				for _, wl := range workbench.WrapDisplay(l1, innerW) {
					all = append(all, fg(th.Red, false).Render(wl))
				}
				if l2 != "" {
					for _, wl := range workbench.WrapDisplay(l2, innerW) {
						all = append(all, fg(th.Amber, false).Render(wl))
					}
				}
			}
		}
		maxS := maxInt(0, len(all)-avail)
		sc := minInt(p.scroll, maxS)
		end := minInt(len(all), sc+avail)
		return workbench.TitledBox(loc.T("label.compat"), fmt.Sprintf("%d", len(p.s.CompatIssues)), strings.Join(all[sc:end], "\n"), w, h, focused || len(p.s.CompatIssues) > 0, th, ascii)
	}
	return ""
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
