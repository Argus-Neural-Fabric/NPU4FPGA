package tui

import (
	"fmt"
	"runtime"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/compat"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/pkg/workbench"
)

// HomePlugin renders the landing page with the centered ASCII banner (the only page displaying it).
type HomePlugin struct {
	s          *CompilerSession
	host       workbench.WorkbenchHost
	tree       *workbench.SplitNode
	onOpen     func(kind string) tea.Cmd
	bannerMode HomeBannerMode
}

func newHomePlugin(s *CompilerSession, onOpen func(kind string) tea.Cmd) *HomePlugin {
	return &HomePlugin{
		s:      s,
		tree:   workbench.Leaf("home_canvas"),
		onOpen: onOpen,
	}
}

func (p *HomePlugin) ID() string                               { return "home" }
func (p *HomePlugin) Title(loc workbench.Translator) string    { return loc.T("nav.home") }
func (p *HomePlugin) Status() workbench.StepStatus             { return workbench.StatusIdle }
func (p *HomePlugin) Init(host workbench.WorkbenchHost)        { p.host = host }

// BannerModeName returns the persistent config string for the current Home banner mode.
func (p *HomePlugin) BannerModeName() string {
	switch p.bannerMode {
	case HomeBannerTextOnly:
		return "text_only"
	case HomeBannerOff:
		return "off"
	default:
		return "icon_and_text"
	}
}

// SetBannerModeByName applies a persistent config Home banner mode name.
func (p *HomePlugin) SetBannerModeByName(name string) bool {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "icon_and_text":
		p.bannerMode = HomeBannerIconAndText
		return true
	case "text_only":
		p.bannerMode = HomeBannerTextOnly
		return true
	case "off":
		p.bannerMode = HomeBannerOff
		return true
	default:
		return false
	}
}
func (p *HomePlugin) Layout() (*workbench.SplitNode, map[string]bool) {
	return p.tree, map[string]bool{"home_canvas": true}
}
func (p *HomePlugin) ContextMenu() *workbench.ContextMenuSpec {
	loc := p.host.Loc()
	mIcon := p.bannerMode == HomeBannerIconAndText
	mText := p.bannerMode == HomeBannerTextOnly
	mOff := p.bannerMode == HomeBannerOff
	return &workbench.ContextMenuSpec{
		Label: loc.T("menu.context.home_banner"),
		Key:   'B',
		Items: []workbench.MenuItemSpec{
			{Key: 'i', Label: loc.T("menu.item.banner_icon_text"), Checked: &mIcon, Run: func() tea.Cmd { p.bannerMode = HomeBannerIconAndText; return nil }},
			{Key: 't', Label: loc.T("menu.item.banner_text_only"), Checked: &mText, Run: func() tea.Cmd { p.bannerMode = HomeBannerTextOnly; return nil }},
			{Key: 'h', Label: loc.T("menu.item.banner_off"), Checked: &mOff, Run: func() tea.Cmd { p.bannerMode = HomeBannerOff; return nil }},
		},
	}
}
func (p *HomePlugin) HasBlockingInput() bool                  { return false }
func (p *HomePlugin) HandleMsg(_ tea.Msg) tea.Cmd             { return nil }
func (p *HomePlugin) HandleModalMouse(_ tea.MouseMsg, _, _ int) tea.Cmd { return nil }
func (p *HomePlugin) RenderModal(_, _ int) string             { return "" }

func (p *HomePlugin) Actions() []workbench.ActionSpec {
	return []workbench.ActionSpec{
		{ID: "home.new_project", Scope: "page:home", Key: "w", MenuRune: 'w', LabelKey: "home.new_project", DescKey: "desc.new_project", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { return p.onOpen("new_project") }},
		{ID: "home.open_project", Scope: "page:home", Key: "p", MenuRune: 'p', LabelKey: "home.open_project", DescKey: "desc.open_project", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { return p.onOpen("open_project") }},
		{ID: "home.open_onnx", Scope: "page:home", Key: "o", MenuRune: 'o', LabelKey: "home.open_onnx", DescKey: "desc.open_onnx", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { return p.onOpen("onnx") }},
		{ID: "home.open_bundle", Scope: "page:home", Key: "b", MenuRune: 'b', LabelKey: "home.open_bundle", DescKey: "desc.open_bundle", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { return p.onOpen("bundle") }},
		{ID: "home.open_report", Scope: "page:home", Key: "q", MenuRune: 'q', LabelKey: "home.open_report", DescKey: "desc.open_report", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { return p.onOpen("report") }},
		{ID: "home.next_inspect", Scope: "page:home", Key: "n", MenuRune: 'n', LabelKey: "home.go_inspect", DescKey: "desc.next_step", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { p.host.Navigate("inspect"); return nil }},
		{ID: "home.compat", Scope: "page:home", Key: "c", MenuRune: 'c', LabelKey: "home.check_compat", DescKey: "desc.compat", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { p.s.RunCompatAnalysis(); p.host.OpenCustomModal("compat"); return nil }},
		{ID: "home.cycle_banner", Scope: "page:home", Key: "g", MenuRune: 'g', LabelKey: "action.cycle_banner", DescKey: "desc.cycle_banner", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { p.bannerMode = (p.bannerMode + 1) % 3; return nil }},
	}
}

func (p *HomePlugin) HandleKey(msg tea.KeyMsg, _ string) (bool, tea.Cmd) {
	switch msg.String() {
	case "w":
		return true, p.onOpen("new_project")
	case "p":
		return true, p.onOpen("open_project")
	case "o":
		return true, p.onOpen("onnx")
	case "b":
		return true, p.onOpen("bundle")
	case "q":
		return true, p.onOpen("report")
	case "n", "enter":
		p.host.Navigate("inspect")
		return true, nil
	case "c":
		p.s.RunCompatAnalysis()
		p.host.OpenCustomModal("compat")
		return true, nil
	case "g":
		p.bannerMode = (p.bannerMode + 1) % 3
		return true, nil
	}
	return false, nil
}

func (p *HomePlugin) bannerAndLayout(w, h int) (bannerBlock string, topPad, cardsTop, cardsH int) {
	th := p.host.Theme()
	loc := p.host.Loc()
	ascii := p.host.ASCIIMode()

	tgt := "-"
	if t := p.s.CurrentTarget(); t != nil {
		tgt = p.s.FormatTargetLabel(t.ID)
	}
	subtitle := fmt.Sprintf("NPU4FPGA Compiler  ·  v%s  ·  %s/%s  ·  %s: %s",
		compat.FrontendVersion, runtime.GOOS, runtime.GOARCH, loc.T("label.hero_target"), tgt)
	bannerBlock = renderHomeBannerBlock(w, h, p.bannerMode, ascii, subtitle, th)
	bannerH := len(strings.Split(bannerBlock, "\n"))

	topPad = 0
	if p.bannerMode != HomeBannerOff && h > bannerH+10 {
		topPad = minInt(3, (h-bannerH-9)/3)
	}
	gapAfter := 1
	cardsTop = topPad + bannerH + gapAfter
	cardsH = maxInt(7, h-bannerH-topPad-gapAfter)
	return
}

func (p *HomePlugin) HandleMouse(ev workbench.PaneMouseEvent) tea.Cmd {
	if ev.Msg.Action != tea.MouseActionPress || ev.Msg.Button != tea.MouseButtonLeft {
		return nil
	}
	_, _, cardsTop, _ := p.bannerAndLayout(ev.W, ev.H)
	row := ev.LocalY - cardsTop - 1 // inside top border of card
	if row < 0 {
		return nil
	}
	if ev.W >= 84 && ev.LocalX >= (ev.W-1)/2 {
		// Right card: compat trigger near bottom
		if row >= 9 && row <= 11 {
			p.s.RunCompatAnalysis()
			p.host.OpenCustomModal("compat")
		}
		return nil
	}
	// Narrow vertical layout: Quick Start card rows 0..5, compat card below.
	if ev.W < 84 && row >= 10 {
		p.s.RunCompatAnalysis()
		p.host.OpenCustomModal("compat")
		return nil
	}
	// Left card Quick Start rows
	switch row {
	case 0:
		return p.onOpen("new_project")
	case 1:
		return p.onOpen("open_project")
	case 2:
		return p.onOpen("onnx")
	case 3:
		return p.onOpen("bundle")
	case 4:
		return p.onOpen("report")
	case 5:
		p.host.Navigate("inspect")
	}
	return nil
}

func (p *HomePlugin) RenderPane(_ string, w, h int, _ bool) string {
	th := p.host.Theme()
	loc := p.host.Loc()
	ascii := p.host.ASCIIMode()

	bannerBlock, topPad, _, cardsH := p.bannerAndLayout(w, h)

	quickLines := []string{
		" " + workbench.Mnemonic(loc.T("home.new_project"), 'w', th, false),
		" " + workbench.Mnemonic(loc.T("home.open_project"), 'p', th, false),
		" " + workbench.Mnemonic(loc.T("home.open_onnx"), 'o', th, false),
		" " + workbench.Mnemonic(loc.T("home.open_bundle"), 'b', th, false),
		" " + workbench.Mnemonic(loc.T("home.open_report"), 'q', th, false),
		" " + workbench.Mnemonic(loc.T("home.go_inspect"), 'n', th, false),
		"",
		fg(th.Dim, false).Render(" " + loc.T("home.workspace")),
		"  Project : " + fg(th.Text, false).Render(valueOrDash(p.s.ProjectName)),
		"  ONNX    : " + fg(th.Text, false).Render(p.s.ShortBase(p.s.ONNXPath)),
		"  Profile : " + fg(th.Text, false).Render(p.s.ShortBase(asStr(p.s.Params["quant_profile"]))),
		"  Bundle  : " + fg(th.Text, false).Render(valueOrDash(p.s.OutDir)),
	}
	if len(p.s.RecentPaths) > 0 {
		quickLines = append(quickLines, "", "  "+loc.T("home.recent")+": "+fg(th.Muted, false).Render(p.s.ShortBase(p.s.RecentPaths[0])))
	}

	coreVer, schemaStr := "-", "-"
	if p.s.Schema != nil {
		if p.s.Schema.CoreVersion != "" {
			coreVer = "v" + p.s.Schema.CoreVersion
		}
		schemaStr = fmt.Sprintf("core v%d / bundle v%d", p.s.Schema.SchemaVersion, maxInt(1, p.s.Schema.BundleSchemaVersion))
	}
	compatBadge := fg(th.Muted, false).Render("○ " + loc.T("compat.sys_pending"))
	if p.s.CompatReport != nil {
		switch p.s.CompatReport.Overall {
		case compat.StatusPass:
			compatBadge = fg(th.Green, true).Render("✓ " + loc.T("compat.sys_ok"))
		case compat.StatusWarn:
			compatBadge = fg(th.Amber, true).Render("! " + loc.T("compat.sys_warn"))
		case compat.StatusFail:
			compatBadge = fg(th.Red, true).Render("✗ " + loc.T("compat.sys_fail"))
		}
	}
	envLines := []string{
		fmt.Sprintf("  anf       : v%s (git=%s)", compat.FrontendVersion, compat.GitCommit),
		fmt.Sprintf("  anf-cc    : %s", coreVer),
		fmt.Sprintf("  Schema    : %s", schemaStr),
		fmt.Sprintf("  HW ABI    : v%s .. v%s", compat.HWAbiMin, compat.HWAbiMax),
		fmt.Sprintf("  Compat    : %s", compatBadge),
		"",
		fmt.Sprintf("  Theme     : %s", th.Name),
		fmt.Sprintf("  Language  : %s", loc.T("app.lang_name")),
		fmt.Sprintf("  Render    : %s", func() string {
			if ascii {
				return "ASCII"
			}
			return "Unicode"
		}()),
		"",
		" " + workbench.Mnemonic(loc.T("home.check_compat"), 'c', th, false),
	}

	var body string
	if w >= 84 {
		leftW := (w - 1) / 2
		rightW := w - leftW - 1
		c1 := workbench.TitledBox(loc.T("home.quick_start"), "1–6", strings.Join(quickLines, "\n"), leftW, cardsH, false, th, ascii)
		c2 := workbench.TitledBox(loc.T("home.env_compat"), "S/T/?", strings.Join(envLines, "\n"), rightW, cardsH, false, th, ascii)
		body = lipgloss.JoinHorizontal(lipgloss.Top, c1, " ", c2)
	} else {
		topH := cardsH / 2
		botH := cardsH - topH
		c1 := workbench.TitledBox(loc.T("home.quick_start"), "1–6", strings.Join(quickLines, "\n"), w, topH, false, th, ascii)
		c2 := workbench.TitledBox(loc.T("home.env_compat"), "S/T/?", strings.Join(envLines, "\n"), w, botH, false, th, ascii)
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
