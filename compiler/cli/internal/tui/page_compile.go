package tui

import (
	"errors"
	"fmt"
	"strconv"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/coreclient"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/pkg/workbench"
)

type compileProfilePolicy int

const (
	profilePolicyAutoLatest compileProfilePolicy = iota
	profilePolicyKeepManual
)

// CompilePlugin merges input/profile bindings and schema-driven target parameters in a resizable SplitTree.
type CompilePlugin struct {
	s             *CompilerSession
	host          workbench.WorkbenchHost
	tree          *workbench.SplitNode
	vis           map[string]bool
	status        workbench.StepStatus
	activeTaskID  uint64
	evCh          <-chan coreclient.CoreEvent
	profilePolicy compileProfilePolicy

	cursor  int
	edit    bool
	editBuf string
	scroll  int
}

func (p *CompilePlugin) OnLeave() {
	if p.edit {
		p.commitParamEdit()
		p.edit = false
		p.editBuf = ""
	}
}

func newCompilePlugin(s *CompilerSession) *CompilePlugin {
	return &CompilePlugin{
		s: s,
		tree: workbench.HSplit("compile_root", 0.43,
			workbench.Leaf("compile_bindings"),
			workbench.Leaf("compile_params"),
		),
		vis: map[string]bool{
			"compile_bindings": true,
			"compile_params":   true,
		},
	}
}

func (p *CompilePlugin) ID() string                            { return "compile" }
func (p *CompilePlugin) Title(loc workbench.Translator) string { return loc.T("nav.compile") }
func (p *CompilePlugin) Status() workbench.StepStatus          { return p.status }

// ProfilePolicyName returns the persistent config string for the current profile binding policy.
func (p *CompilePlugin) ProfilePolicyName() string {
	if p.profilePolicy == profilePolicyKeepManual {
		return "keep_manual"
	}
	return "auto_latest"
}

// SetProfilePolicyByName applies a persistent config profile binding policy string.
func (p *CompilePlugin) SetProfilePolicyByName(name string) bool {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "auto_latest":
		p.profilePolicy = profilePolicyAutoLatest
		return true
	case "keep_manual":
		p.profilePolicy = profilePolicyKeepManual
		return true
	default:
		return false
	}
}
func (p *CompilePlugin) Init(host workbench.WorkbenchHost) {
	p.host = host
	host.Bus().Subscribe("quant.profile_bound", func(v any) {
		if path, ok := v.(string); ok {
			p.s.Params["quant_profile"] = path
		}
	})
	host.Bus().Subscribe("quant.completed", func(v any) {
		path, ok := v.(string)
		if !ok || path == "" || p.profilePolicy != profilePolicyAutoLatest {
			return
		}
		p.s.Params["quant_profile"] = path
		p.host.Log(p.host.Loc().TFallback("log.profile_auto_bound",
			"Auto-bound latest quant profile for Compile: {path}",
			map[string]any{"path": path}))
	})
}
func (p *CompilePlugin) Layout() (*workbench.SplitNode, map[string]bool) {
	return p.tree, p.vis
}
func (p *CompilePlugin) ContextMenu() *workbench.ContextMenuSpec {
	loc := p.host.Loc()
	isAuto := p.profilePolicy == profilePolicyAutoLatest
	isManual := p.profilePolicy == profilePolicyKeepManual
	return &workbench.ContextMenuSpec{
		Label: loc.T("menu.context.compile"),
		Key:   'C',
		Items: []workbench.MenuItemSpec{
			{Key: 'a', Label: loc.T("menu.item.profile_auto"), Checked: &isAuto, Run: func() tea.Cmd {
				p.profilePolicy = profilePolicyAutoLatest
				if p.s.LatestQuantProfile != "" {
					p.s.Params["quant_profile"] = p.s.LatestQuantProfile
					p.host.Log(loc.TFallback("log.profile_auto_bound",
						"Auto-bound latest quant profile for Compile: {path}",
						map[string]any{"path": p.s.LatestQuantProfile}))
				}
				p.s.MarkProjectDirty(p.host)
				return nil
			}},
			{Key: 'm', Label: loc.T("menu.item.profile_manual"), Checked: &isManual, Run: func() tea.Cmd {
				p.profilePolicy = profilePolicyKeepManual
				p.s.MarkProjectDirty(p.host)
				return nil
			}},
			{Key: 'q', Label: loc.T("menu.item.profile_pick"), Run: func() tea.Cmd {
				p.pickProfile()
				return nil
			}},
			{Key: 'x', Label: loc.T("menu.item.profile_clear"), Run: func() tea.Cmd {
				p.s.Params["quant_profile"] = ""
				p.s.MarkProjectDirty(p.host)
				return nil
			}},
		},
	}
}
func (p *CompilePlugin) HasBlockingInput() bool                  { return p.edit }
func (p *CompilePlugin) HandleModalMouse(_ tea.MouseMsg, _, _ int) tea.Cmd { return nil }
func (p *CompilePlugin) RenderModal(_, _ int) string             { return "" }

func (p *CompilePlugin) Actions() []workbench.ActionSpec {
	return []workbench.ActionSpec{
		{ID: "compile.run", Scope: "page:compile", Key: "r", MenuRune: 'r', LabelKey: "action.run", DescKey: "desc.compile_run", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { return p.StartCompile() }},
		{ID: "compile.onnx", Scope: "page:compile", Key: "p", MenuRune: 'p', LabelKey: "action.path", DescKey: "desc.open_onnx", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { p.pickONNX(); return nil }},
		{ID: "compile.profile", Scope: "page:compile", Key: "q", MenuRune: 'q', LabelKey: "action.bind_compile", DescKey: "desc.compile_profile", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { p.pickProfile(); return nil }},
		{ID: "compile.out", Scope: "page:compile", Key: "o", MenuRune: 'o', LabelKey: "label.out_dir", DescKey: "desc.compile_out", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { p.pickOut(); return nil }},
		{ID: "compile.verify", Scope: "page:compile", Key: "v", MenuRune: 'v', LabelKey: "param.verify.label", DescKey: "desc.compile_verify", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { p.s.VerifyAfterCompile = !p.s.VerifyAfterCompile; p.s.MarkProjectDirty(p.host); return nil }},
		{ID: "compile.reset", Scope: "page:compile", Key: "x", MenuRune: 'x', LabelKey: "action.reset", DescKey: "desc.compile_reset", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { p.s.ResetParamsFromSchema(); p.cursor = 0; p.s.MarkProjectDirty(p.host); return nil }},
	}
}

func (p *CompilePlugin) pickONNX() {
	p.host.OpenPicker(p.host.Loc().T("picker.open_onnx"), p.s.ONNXPath, workbench.PickerFile, []string{".onnx"}, func(sel string) tea.Cmd {
		if sel == "" {
			p.host.CancelActiveTask()
			p.s.ClearONNXPath()
		} else {
			p.s.SetONNXPath(sel)
		}
		p.s.MarkProjectDirty(p.host)
		return nil
	})
}
func (p *CompilePlugin) pickProfile() {
	p.host.OpenPicker(p.host.Loc().T("picker.open_profile"), asStr(p.s.Params["quant_profile"]), workbench.PickerFile, []string{".json"}, func(sel string) tea.Cmd {
		p.s.Params["quant_profile"] = coreclient.SanitizeInputPath(sel)
		p.s.MarkProjectDirty(p.host)
		return nil
	})
}
func (p *CompilePlugin) pickCalib() {
	p.host.OpenPicker(p.host.Loc().T("picker.open_calib"), asStr(p.s.Params["sample"]), workbench.PickerAny, []string{".npy", ".npz", ".txt", ".json"}, func(sel string) tea.Cmd {
		p.s.Params["sample"] = coreclient.SanitizeInputPath(sel)
		p.s.MarkProjectDirty(p.host)
		return nil
	})
}
func (p *CompilePlugin) pickOut() {
	p.host.OpenPicker(p.host.Loc().T("picker.open_out"), p.s.OutDir, workbench.PickerDir, nil, func(sel string) tea.Cmd {
		if sel == "" {
			p.s.SetOutDir("./bundle_out")
		} else {
			p.s.SetOutDir(sel)
		}
		p.s.MarkProjectDirty(p.host)
		return nil
	})
}

// StartCompile runs `anf-cc compile` into a staging directory and atomically swaps on success.
func (p *CompilePlugin) StartCompile() tea.Cmd {
	if p.s.ONNXPath == "" {
		p.host.SetError(p.host.Loc().T("error.missing_onnx"))
		return nil
	}
	if p.s.OutDir == "" {
		p.host.SetError(p.host.Loc().T("error.missing_out"))
		return nil
	}
	if p.s.Client == nil {
		p.host.SetError(p.host.Loc().T("error.core_not_found"))
		return nil
	}
	if p.s.CheckInMemoryWriteGuard != nil && p.s.CheckInMemoryWriteGuard(p.s.OutDir) {
		return nil
	}
	if p.s.CheckPrereqInspect != nil && p.s.CheckPrereqInspect(func() tea.Cmd { return p.StartCompile() }) {
		return nil
	}
	targetID := ""
	if t := p.s.CurrentTarget(); t != nil {
		targetID = t.ID
	}
	ctx, tid := p.host.BeginTask("compile", "status.compiling")
	p.activeTaskID = tid
	p.status = workbench.StatusRunning
	ch := make(chan coreclient.CoreEvent, 32)
	p.evCh = ch

	clientCopy := *p.s.Client
	targetOut := p.s.OutDir
	req := coreclient.CompileRequest{
		Target:       targetID,
		ONNXPath:     p.s.ONNXPath,
		Params:       p.s.CompileParams(),
		IgnoreCompat: p.s.IgnoreCompat,
	}
	runCmd := func() tea.Msg {
		defer close(ch)
		stageDir, stageCleanup, serr := workbench.MakeStageDir(targetOut)
		if serr != nil {
			return compileDoneMsg{taskID: tid, err: serr}
		}
		defer stageCleanup()

		req.OutDir = stageDir
		res, err := clientCopy.CompileStream(ctx, req, func(ev coreclient.CoreEvent) {
			select {
			case ch <- ev:
			default:
			}
		})
		if err != nil {
			return compileDoneMsg{taskID: tid, err: err}
		}
		if swapErr := workbench.AtomicSwapDir(stageDir, targetOut); swapErr != nil {
			return compileDoneMsg{taskID: tid, err: swapErr}
		}
		return compileDoneMsg{taskID: tid, res: res}
	}
	return tea.Batch(runCmd, waitNextEvent(ch, tid))
}

func (p *CompilePlugin) HandleMsg(msg tea.Msg) tea.Cmd {
	switch m := msg.(type) {
	case compileEventMsg:
		if p.evCh == nil || (m.taskID != 0 && m.taskID != p.activeTaskID) {
			return nil
		}
		ev := m.ev
		if ev.Event == "progress" {
			p.host.UpdateProgress(ev.Percent)
			if ev.I18nKey != "" {
				p.host.Log(fmt.Sprintf("[%3d%%] %s", ev.Percent, p.host.Loc().T(ev.I18nKey)))
			}
		} else if ev.Event == "error" {
			errStr := p.host.Loc().TFallback("diag."+ev.Code, ev.Message)
			p.host.SetError(errStr)
			p.host.Log(errStr)
			if len(ev.Issues) > 0 {
				p.s.CompatIssues = ev.Issues
			}
		}
		return waitNextEvent(p.evCh, p.activeTaskID)

	case compileDoneMsg:
		if m.taskID != 0 && m.taskID != p.activeTaskID {
			return nil
		}
		p.evCh = nil
		if m.err != nil {
			p.status = workbench.StatusFail
			var cerr *coreclient.CoreError
			if errors.As(m.err, &cerr) {
				p.host.SetError(p.host.Loc().TFallback("diag."+cerr.Code, cerr.Message))
			} else {
				p.host.SetError(m.err.Error())
			}
			p.host.Log(p.host.Loc().T("error.generic", map[string]any{"msg": m.err.Error()}))
			p.host.FinishTask("compile", m.taskID, m.err, false)
			return nil
		}
		p.host.UpdateProgress(100)
		p.s.CompatIssues = nil
		p.s.RunCompatAnalysis()
		if m.res != nil {
			p.s.CompileRes = map[string]any{"analysis": m.res.Analysis, "verify": m.res.Verify}
			if m.res.Analysis != nil {
				p.s.Analysis = m.res.Analysis
				p.host.Bus().Publish("bundle.analyzed", m.res.Analysis)
			}
			if m.res.Verify != nil {
				p.s.VerifyRes = m.res.Verify
				p.host.Bus().Publish("bundle.verified", m.res.Verify)
				p.host.Log(p.host.Loc().T("log.verify_summary", map[string]any{
					"ins":   m.res.Verify["num_instructions"],
					"bytes": m.res.Verify["physical_bytes_checked"],
					"bad":   m.res.Verify["total_mismatches"],
				}))
			}
		}
		p.status = workbench.StatusPass
		p.host.SetStatus("status.done")
		p.host.FinishTask("compile", m.taskID, nil, false)
	}
	return nil
}

func (p *CompilePlugin) HandleKey(msg tea.KeyMsg, _ string) (bool, tea.Cmd) {
	key := msg.String()
	params := p.s.VisibleParams()
	if p.edit {
		switch key {
		case "esc":
			p.edit = false
			p.editBuf = ""
		case "enter":
			p.commitParamEdit()
			p.edit = false
		case "backspace":
			r := []rune(p.editBuf)
			if len(r) > 0 {
				p.editBuf = string(r[:len(r)-1])
			}
		default:
			for _, r := range msg.Runes {
				if isPrintableInputRune(r) {
					p.editBuf += string(r)
				}
			}
		}
		return true, nil
	}

	switch key {
	case "p":
		p.pickONNX()
		return true, nil
	case "q":
		p.pickProfile()
		return true, nil
	case "c":
		p.pickCalib()
		return true, nil
	case "o":
		p.pickOut()
		return true, nil
	case "v":
		p.s.VerifyAfterCompile = !p.s.VerifyAfterCompile
		p.s.MarkProjectDirty(p.host)
		return true, nil
	case "x":
		p.s.ResetParamsFromSchema()
		p.cursor = 0
		p.s.MarkProjectDirty(p.host)
		return true, nil
	case "r":
		return true, p.StartCompile()
	case "up", "k":
		if p.cursor > 0 {
			p.cursor--
		}
		return true, nil
	case "down", "j":
		if p.cursor+1 < len(params) {
			p.cursor++
		}
		return true, nil
	case "delete", "backspace":
		if p.cursor >= 0 && p.cursor < len(params) && params[p.cursor].Type == "path" {
			p.s.Params[params[p.cursor].ID] = ""
			p.s.MarkProjectDirty(p.host)
		}
		return true, nil
	case "enter", " ":
		p.activateParam(params)
		return true, nil
	}
	return false, nil
}

func (p *CompilePlugin) activateParam(params []coreclient.ParamSchema) {
	p.edit = false
	p.editBuf = ""
	if p.cursor < 0 || p.cursor >= len(params) {
		return
	}
	pr := params[p.cursor]
	switch pr.Type {
	case "bool":
		cur, _ := p.s.Params[pr.ID].(bool)
		p.s.Params[pr.ID] = !cur
		p.s.MarkProjectDirty(p.host)
	case "enum":
		cur, _ := p.s.Params[pr.ID].(string)
		choices := make([]string, len(pr.Choices))
		for i, ch := range pr.Choices {
			choices[i] = ch.Value
		}
		if len(choices) > 0 {
			p.s.Params[pr.ID] = cycleString(cur, choices)
			p.s.MarkProjectDirty(p.host)
		}
	case "number", "path":
		p.edit = true
		p.editBuf = fmt.Sprint(p.s.Params[pr.ID])
		if pr.ID == "nms_threshold" && p.editBuf == "<nil>" {
			p.editBuf = ""
		}
	}
}

func (p *CompilePlugin) commitParamEdit() {
	params := p.s.VisibleParams()
	if p.cursor < 0 || p.cursor >= len(params) {
		return
	}
	pr := params[p.cursor]
	if pr.Type != "number" && pr.Type != "path" {
		return
	}
	cleaned := coreclient.SanitizeInputPath(p.editBuf)
	if pr.Type == "number" {
		f, err := strconv.ParseFloat(cleaned, 64)
		if pr.ID == "nms_threshold" {
			if cleaned == "" {
				return
			}
			if err != nil || !(f > 0 && f < 1) {
				p.host.SetError(p.host.Loc().T("error.nms_threshold"))
				return
			}
			p.host.SetError("")
		}
		if err == nil {
			if pr.Min != nil && f < *pr.Min {
				f = *pr.Min
			}
			if pr.Max != nil && f > *pr.Max {
				f = *pr.Max
			}
			p.s.Params[pr.ID] = f
			p.s.MarkProjectDirty(p.host)
		}
	} else {
		p.s.Params[pr.ID] = cleaned
		p.s.MarkProjectDirty(p.host)
	}
}

func (p *CompilePlugin) HandleMouse(ev workbench.PaneMouseEvent) tea.Cmd {
	msg := ev.Msg
	if msg.Action == tea.MouseActionPress {
		if p.edit {
			p.commitParamEdit()
		}
		p.edit = false
		p.editBuf = ""
	}
	if ev.PaneID == "compile_bindings" && msg.Action == tea.MouseActionPress && msg.Button == tea.MouseButtonLeft {
		if ev.LocalY == 0 {
			loc := p.host.Loc()
			th := p.host.Theme()
			rx := ev.W - 3 - ev.LocalX
			wReset := lipgloss.Width(workbench.Mnemonic(loc.T("action.reset"), 'x', th, false))
			wRun := lipgloss.Width(workbench.Mnemonic(loc.T("action.run"), 'r', th, false))
			if rx >= 0 && rx < wReset+1 {
				p.s.ResetParamsFromSchema()
				p.cursor = 0
				p.s.MarkProjectDirty(p.host)
			} else if rx >= wReset+1 && rx < wReset+1+wRun+2 {
				return p.StartCompile()
			}
			return nil
		}
		clearHit := ev.LocalX >= ev.W-6
		switch ev.LocalY - 1 {
		case 1:
			if clearHit && p.s.ONNXPath != "" {
				p.host.CancelActiveTask()
				p.s.ClearONNXPath()
				p.s.MarkProjectDirty(p.host)
			} else {
				p.pickONNX()
			}
		case 2:
			if clearHit && asStr(p.s.Params["quant_profile"]) != "" {
				p.s.Params["quant_profile"] = ""
				p.s.MarkProjectDirty(p.host)
			} else {
				p.pickProfile()
			}
		case 3:
			if clearHit && asStr(p.s.Params["sample"]) != "" {
				p.s.Params["sample"] = ""
				p.s.MarkProjectDirty(p.host)
			} else {
				p.pickCalib()
			}
		case 4:
			p.pickOut()
		case 6:
			p.s.VerifyAfterCompile = !p.s.VerifyAfterCompile
			p.s.MarkProjectDirty(p.host)
		}
		return nil
	}
	if ev.PaneID == "compile_params" {
		params := p.s.VisibleParams()
		if msg.Action == tea.MouseActionPress && (msg.Button == tea.MouseButtonWheelUp || msg.Button == tea.MouseButtonWheelDown) {
			if msg.Button == tea.MouseButtonWheelUp {
				p.cursor = maxInt(0, p.cursor-2)
			} else if len(params) > 0 {
				p.cursor = minInt(len(params)-1, p.cursor+2)
			}
			return nil
		}
		if msg.Action == tea.MouseActionPress && msg.Button == tea.MouseButtonLeft {
			idx := p.scroll + (ev.LocalY - 1)
			if idx >= 0 && idx < len(params) {
				p.cursor = idx
				p.activateParam(params)
			}
		}
	}
	return nil
}

func (p *CompilePlugin) RenderPane(paneID string, w, h int, focused bool) string {
	th := p.host.Theme()
	loc := p.host.Loc()
	ascii := p.host.ASCIIMode()
	innerW := maxInt(12, w-4)
	divCh := "─"
	if ascii {
		divCh = "-"
	}

	if paneID == "compile_bindings" {
		tgt := "-"
		if t := p.s.CurrentTarget(); t != nil {
			tgt = t.DisplayName
		}
		bindRow := func(prefix, rawVal, styledVal string, canClear bool) string {
			pw := lipgloss.Width(prefix)
			suffix := ""
			sw := 0
			if canClear {
				suffix = " " + fg(th.Muted, false).Render("[×]")
				sw = 4
			}
			avail := maxInt(6, innerW-pw-sw)
			disp := styledVal
			if disp == "" {
				if rawVal == "" {
					disp = "-"
				} else {
					disp = workbench.TailFit(rawVal, avail)
				}
			} else if rawVal != "" {
				disp = workbench.TailFit(disp, avail)
			}
			left := prefix + disp
			if !canClear {
				return left
			}
			gap := maxInt(1, innerW-lipgloss.Width(left)-sw)
			return left + strings.Repeat(" ", gap) + suffix
		}
		policyTag := "[" + loc.T("compile.policy.auto") + "]"
		policyCol := th.Accent
		if p.profilePolicy == profilePolicyKeepManual {
			policyTag = "[" + loc.T("compile.policy.manual") + "]"
			policyCol = th.Amber
		}
		profRaw := asStr(p.s.Params["quant_profile"])
		profPrefix := workbench.Mnemonic(loc.T("action.bind_compile"), 'q', th, false) + " : "
		profTagStyled := " " + fg(policyCol, false).Render(policyTag)
		clearSW := 0
		if profRaw != "" {
			clearSW = 4
		}
		profAvail := maxInt(6, innerW-lipgloss.Width(profPrefix)-lipgloss.Width(policyTag)-1-clearSW)
		profName := fg(th.Dim, false).Render(loc.T("compile.one_shot"))
		if profRaw != "" {
			profName = fg(th.Green, false).Render(workbench.TailFit(p.s.ShortBase(profRaw), profAvail))
		}
		profLeft := profPrefix + profName + profTagStyled
		profRow := profLeft
		if profRaw != "" {
			gap := maxInt(1, innerW-lipgloss.Width(profLeft)-clearSW)
			profRow = profLeft + strings.Repeat(" ", gap) + " " + fg(th.Muted, false).Render("[×]")
		}
		verState := fg(th.Dim, false).Render(loc.T("label.off"))
		if p.s.VerifyAfterCompile {
			verState = fg(th.Green, true).Render(loc.T("label.on"))
		}
		sampleRaw := asStr(p.s.Params["sample"])
		lines := []string{
			fg(th.Muted, false).Render(loc.T("label.target")+": ") + tgt,
			bindRow(workbench.Mnemonic(loc.T("action.path"), 'p', th, false)+" ONNX : ", p.s.ONNXPath, "", p.s.ONNXPath != ""),
			profRow,
			bindRow(workbench.Mnemonic(loc.T("action.calib"), 'c', th, false)+" : ", sampleRaw, "", sampleRaw != ""),
			bindRow(workbench.Mnemonic(loc.T("label.out_dir"), 'o', th, false)+" : ", p.s.OutDir, "", false),
			"",
			fmt.Sprintf("%s : %s", workbench.Mnemonic(loc.T("param.verify.label"), 'v', th, p.s.VerifyAfterCompile), verState),
			fg(th.Dim, false).Render(strings.Repeat(divCh, innerW)),
		}
		if p.s.CompileRes != nil {
			lines = append(lines, fg(th.Green, true).Render("✓ "+loc.T("status.done")))
			if an := asMap(p.s.CompileRes["analysis"]); an != nil {
				comp := asMap(an["compute"])
				lat := asMap(an["latency"])
				lines = append(lines,
					fmt.Sprintf("  Instr  : %.0f", asNum(comp["num_instructions"])),
					fmt.Sprintf("  Overlap: %.3f ms (%.1f FPS)", asNum(lat["overlap_ms"]), asNum(lat["overlap_fps"])),
				)
			}
			if vr := asMap(p.s.CompileRes["verify"]); vr != nil {
				ok, _ := vr["passed"].(bool)
				badge := fg(th.Green, true).Render("PASS")
				if !ok {
					badge = fg(th.Red, true).Render("FAIL")
				}
				lines = append(lines, fmt.Sprintf("  Verify : %s (mismatches=%.0f)", badge, asNum(vr["total_mismatches"])))
			}
		} else {
			lines = append(lines, fg(th.Muted, false).Render(loc.T("compile.summary_pending")))
		}
		meta := workbench.Mnemonic(loc.T("action.run"), 'r', th, false) + " " + workbench.Mnemonic(loc.T("action.reset"), 'x', th, false)
		return workbench.TitledBox(loc.T("compile.pane.bindings"), meta, strings.Join(lines, "\n"), w, h, focused, th, ascii)
	}

	// compile_params
	params := p.s.VisibleParams()
	if len(params) == 0 {
		return workbench.TitledBox(loc.T("compile.pane.params"), "", fg(th.Muted, false).Render("-"), w, h, focused, th, ascii)
	}
	listH := maxInt(3, h-5)
	if p.cursor >= len(params) {
		p.cursor = len(params) - 1
	}
	if p.cursor < p.scroll {
		p.scroll = p.cursor
	}
	if p.cursor >= p.scroll+listH {
		p.scroll = p.cursor - listH + 1
	}
	lw := maxInt(14, minInt(26, innerW/2))
	valAvail := maxInt(6, innerW-(2+lw+3))
	end := minInt(len(params), p.scroll+listH)
	var lines []string
	for i := p.scroll; i < end; i++ {
		pr := params[i]
		label := loc.TFallback(pr.LabelKey, pr.DefaultLabel)
		var val string
		if i == p.cursor && p.edit && (pr.Type == "number" || pr.Type == "path") {
			val = workbench.InlineEditValue(p.editBuf, valAvail, loc.T("input.enter_confirm"))
		} else {
			switch pr.Type {
			case "bool":
				if v, _ := p.s.Params[pr.ID].(bool); v {
					val = fg(th.Green, true).Render("● " + loc.T("label.on"))
				} else {
					val = fg(th.Dim, false).Render("○ " + loc.T("label.off"))
				}
			case "enum":
				cur := fmt.Sprint(p.s.Params[pr.ID])
				val = cur
				for _, ch := range pr.Choices {
					if ch.Value == cur {
						val = loc.TFallback(ch.LabelKey, ch.Value)
						if pr.ID == "pipeline" && cur == "auto" && p.s.EffectivePipeline() != "" {
							val += " · " + loc.T("choice.pipeline."+p.s.EffectivePipeline())
						}
						break
					}
				}
			case "path":
				val = workbench.TailFit(valueOrDash(asStr(p.s.Params[pr.ID])), valAvail)
			default:
				val = valueOrDash(fmt.Sprint(p.s.Params[pr.ID]))
			}
		}
		ptr := "  "
		if i == p.cursor {
			ptr = "▸ "
		}
		dispLabel := workbench.PadRight(workbench.Truncate(label, lw), lw)
		if i == p.cursor && lipgloss.Width(label) > lw {
			dispLabel = workbench.Marquee(label, lw, p.host.UITick())
		}
		row := ptr + dispLabel + " : " + val
		if i == p.cursor {
			row = lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(workbench.PadRight(workbench.SliceColumns(row, 0, innerW), innerW))
		}
		lines = append(lines, row)
	}
	for len(lines) < listH {
		lines = append(lines, "")
	}
	sel := params[p.cursor]
	desc := workbench.WrapDisplay(loc.TFallback(sel.DescKey, sel.DefaultDesc), innerW)
	lines = append(lines, fg(th.Dim, false).Render(strings.Repeat(divCh, innerW)))
	if p.edit {
		lines = append(lines, fg(th.Accent, false).Render(loc.T("input.enter_confirm")+" · Esc"))
		if len(desc) > 0 {
			lines = append(lines, fg(th.Muted, false).Render(desc[0]))
		} else {
			lines = append(lines, "")
		}
	} else {
		for i := 0; i < 2; i++ {
			if i < len(desc) {
				lines = append(lines, fg(th.Muted, false).Render(desc[i]))
			} else {
				lines = append(lines, "")
			}
		}
	}
	return workbench.TitledBox(loc.T("compile.pane.params"), fmt.Sprintf("%d/%d", p.cursor+1, len(params)), strings.Join(lines, "\n"), w, h, focused, th, ascii)
}
