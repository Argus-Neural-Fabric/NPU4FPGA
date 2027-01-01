package tui

import (
	"fmt"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/pkg/workbench"
)

// VerifyPlugin executes built-in VM verification and displays per-output mismatch checks.
type VerifyPlugin struct {
	s            *CompilerSession
	host         workbench.WorkbenchHost
	tree         *workbench.SplitNode
	vis          map[string]bool
	status       workbench.StepStatus
	activeTaskID uint64
	cursor       int
}

func newVerifyPlugin(s *CompilerSession) *VerifyPlugin {
	return &VerifyPlugin{
		s: s,
		tree: workbench.VFixed("ver_root", 3,
			workbench.Leaf("verify_summary"),
			workbench.Leaf("verify_outputs"),
		),
		vis: map[string]bool{
			"verify_summary": true,
			"verify_outputs": true,
		},
	}
}

func (p *VerifyPlugin) ID() string                            { return "verify" }
func (p *VerifyPlugin) Title(loc workbench.Translator) string { return loc.T("nav.verify") }
func (p *VerifyPlugin) Status() workbench.StepStatus          { return p.status }
func (p *VerifyPlugin) Init(host workbench.WorkbenchHost) {
	p.host = host
	host.Bus().Subscribe("bundle.verified", func(v any) {
		if mp, ok := v.(map[string]any); ok {
			p.s.VerifyRes = mp
			if okB, _ := mp["passed"].(bool); okB {
				p.status = workbench.StatusPass
			} else {
				p.status = workbench.StatusFail
			}
		}
	})
}
func (p *VerifyPlugin) Layout() (*workbench.SplitNode, map[string]bool) {
	return p.tree, p.vis
}
func (p *VerifyPlugin) ContextMenu() *workbench.ContextMenuSpec { return nil }
func (p *VerifyPlugin) HasBlockingInput() bool                  { return false }
func (p *VerifyPlugin) HandleModalMouse(_ tea.MouseMsg, _, _ int) tea.Cmd { return nil }
func (p *VerifyPlugin) RenderModal(_, _ int) string             { return "" }

func (p *VerifyPlugin) Actions() []workbench.ActionSpec {
	return []workbench.ActionSpec{
		{ID: "verify.bundle", Scope: "page:verify", Key: "b", MenuRune: 'b', LabelKey: "action.bundle", DescKey: "desc.open_bundle", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { p.pickBundle(); return nil }},
		{ID: "verify.run", Scope: "page:verify", Key: "r", MenuRune: 'r', LabelKey: "action.run", DescKey: "desc.verify_run", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { return p.StartVerify() }},
	}
}

func (p *VerifyPlugin) pickBundle() {
	p.host.OpenPicker(p.host.Loc().T("picker.open_bundle"), p.s.OutDir, workbench.PickerDir, nil, func(sel string) tea.Cmd {
		if sel == "" {
			return nil
		}
		p.s.SetOutDir(sel)
		return p.StartVerify()
	})
}

// StartVerify runs `anf-cc verify` with cancellation support.
func (p *VerifyPlugin) StartVerify() tea.Cmd {
	if p.s.OutDir == "" {
		p.host.SetError(p.host.Loc().T("error.missing_out"))
		return nil
	}
	if p.s.Client == nil {
		p.host.SetError(p.host.Loc().T("error.core_not_found"))
		return nil
	}
	ctx, tid := p.host.BeginTask("verify", "status.verifying")
	p.activeTaskID = tid
	p.status = workbench.StatusRunning
	clientCopy := *p.s.Client
	bundle := p.s.OutDir
	return func() tea.Msg {
		res, err := clientCopy.VerifyBundle(ctx, bundle)
		return verifyDoneMsg{taskID: tid, bundleDir: bundle, res: res, err: err}
	}
}

func (p *VerifyPlugin) HandleMsg(msg tea.Msg) tea.Cmd {
	m, ok := msg.(verifyDoneMsg)
	if !ok {
		return nil
	}
	if m.taskID != 0 && m.taskID != p.activeTaskID {
		return nil
	}
	if m.res != nil {
		p.s.VerifyRes = m.res
	}
	if m.err != nil {
		p.status = workbench.StatusFail
		p.host.SetError(m.err.Error())
		p.host.Log(p.host.Loc().T("error.generic", map[string]any{"msg": m.err.Error()}))
		p.host.FinishTask("verify", m.taskID, m.err, false)
		return nil
	}
	passed, _ := m.res["passed"].(bool)
	if passed {
		p.status = workbench.StatusPass
		p.host.SetStatus("status.verify_pass")
		p.host.FinishTask("verify", m.taskID, nil, false)
	} else {
		p.status = workbench.StatusFail
		p.host.SetStatus("status.verify_fail")
		p.host.FinishTask("verify", m.taskID, nil, true)
	}
	return nil
}

func (p *VerifyPlugin) HandleKey(msg tea.KeyMsg, _ string) (bool, tea.Cmd) {
	switch msg.String() {
	case "b":
		p.pickBundle()
		return true, nil
	case "r":
		return true, p.StartVerify()
	case "up", "k":
		if p.cursor > 0 {
			p.cursor--
		}
		return true, nil
	case "down", "j":
		if rawOuts, ok := p.s.VerifyRes["outputs"].([]any); ok && len(rawOuts) > 0 && p.cursor+1 < len(rawOuts) {
			p.cursor++
		}
		return true, nil
	}
	return false, nil
}

func (p *VerifyPlugin) HandleMouse(ev workbench.PaneMouseEvent) tea.Cmd {
	if ev.Msg.Action != tea.MouseActionPress || ev.Msg.Button != tea.MouseButtonLeft {
		return nil
	}
	if ev.PaneID == "verify_summary" && ev.LocalY == 0 {
		loc := p.host.Loc()
		rx := ev.W - 3 - ev.LocalX
		wRun := lipgloss.Width(loc.T("action.run")) + 3
		wBundle := lipgloss.Width(loc.T("action.bundle")) + 3
		if rx >= 0 && rx < wRun+1 {
			return p.StartVerify()
		}
		if rx >= wRun+1 && rx < wRun+1+wBundle+2 {
			p.pickBundle()
		}
		return nil
	}
	if ev.PaneID == "verify_outputs" {
		idx := ev.LocalY - 3
		if idx >= 0 {
			p.cursor = idx
		}
	}
	return nil
}

func (p *VerifyPlugin) RenderPane(paneID string, w, h int, focused bool) string {
	th := p.host.Theme()
	loc := p.host.Loc()
	ascii := p.host.ASCIIMode()
	innerW := maxInt(10, w-4)
	actions := workbench.Mnemonic(loc.T("action.bundle"), 'b', th, false) + " " + workbench.Mnemonic(loc.T("action.run"), 'r', th, false)

	if p.s.VerifyRes == nil {
		if paneID == "verify_summary" {
			return workbench.TitledBox(loc.T("nav.verify"), actions, fg(th.Muted, false).Render(loc.T("verify.empty_hint")), w, h, focused, th, ascii)
		}
		return workbench.TitledBox(loc.T("verify.outputs"), "", fg(th.Dim, false).Render("Bundle: "+valueOrDash(p.s.OutDir)), w, h, focused, th, ascii)
	}

	passed, _ := p.s.VerifyRes["passed"].(bool)
	ins := asNum(p.s.VerifyRes["num_instructions"])
	bc := asNum(p.s.VerifyRes["physical_bytes_checked"])
	bad := asNum(p.s.VerifyRes["total_mismatches"])

	if paneID == "verify_summary" {
		badge := fg(th.Green, true).Render("✓ PASS (0 mismatches)")
		if !passed {
			badge = fg(th.Red, true).Render(fmt.Sprintf("✗ FAIL (%.0f mismatches)", bad))
		}
		summary := fmt.Sprintf("%s │ Instr %.0f │ Bytes %.0f │ %s", badge, ins, bc, p.s.ShortBase(p.s.OutDir))
		return workbench.TitledBox(loc.T("nav.verify"), actions, summary, w, h, focused || !passed, th, ascii)
	}

	divCh := "─"
	if ascii {
		divCh = "-"
	}
	hdr := "  " + workbench.PadRight(loc.T("verify.col.tensor"), 36) + " " +
		workbench.PadLeft(loc.T("verify.col.bytes"), 16) + " " +
		workbench.PadLeft(loc.T("verify.col.mismatch"), 14) + " " +
		loc.T("verify.col.status")
	lines := []string{
		fg(th.Muted, false).Render(hdr),
		fg(th.Dim, false).Render(strings.Repeat(divCh, innerW)),
	}
	rawOuts, _ := p.s.VerifyRes["outputs"].([]any)
	for i, item := range rawOuts {
		mp := asMap(item)
		name := asStr(mp["name"])
		b := asNum(mp["bytes_checked"])
		m := asNum(mp["mismatches"])
		st := fg(th.Green, true).Render("PASS")
		if m > 0 {
			st = fg(th.Red, true).Render("FAIL")
		}
		ptr := "  "
		if i == p.cursor {
			ptr = "▸ "
		}
		lines = append(lines, fmt.Sprintf("%s%-36s %16.0f %14.0f %s", ptr, workbench.Truncate(name, 36), b, m, st))
	}
	return workbench.TitledBox(loc.T("verify.outputs"), fmt.Sprintf("%d", len(rawOuts)), strings.Join(lines, "\n"), w, h, focused, th, ascii)
}
