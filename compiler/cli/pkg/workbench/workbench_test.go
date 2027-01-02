package workbench

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
)

type fakeLoc map[string]string

func (f fakeLoc) T(key string, _ ...map[string]any) string {
	if v, ok := f[key]; ok {
		return v
	}
	return key
}
func (f fakeLoc) TFallback(key, def string, vars ...map[string]any) string {
	text := def
	if v, ok := f[key]; ok {
		text = v
	}
	if len(vars) > 0 && vars[0] != nil {
		for k, v := range vars[0] {
			text = strings.ReplaceAll(text, "{"+k+"}", fmt.Sprint(v))
		}
	}
	return text
}
func (f fakeLoc) Active() string           { return "en-US" }
func (f fakeLoc) SetLocale(_ string) bool  { return true }
func (f fakeLoc) CycleLocale() string      { return "en-US" }

type dummyPage struct {
	id   string
	name string
	tree *SplitNode
	vis  map[string]bool
	ctx  *ContextMenuSpec
	ran  bool
}

func (d *dummyPage) ID() string                      { return d.id }
func (d *dummyPage) Title(_ Translator) string       { return d.name }
func (d *dummyPage) Status() StepStatus              { return StatusPass }
func (d *dummyPage) Init(_ WorkbenchHost)            {}
func (d *dummyPage) Layout() (*SplitNode, map[string]bool) {
	return d.tree, d.vis
}
func (d *dummyPage) RenderPane(paneID string, w, h int, focused bool) string {
	return TitledBox(paneID, "", "content", w, h, focused, ThemeByID("slate_cyan"), false)
}
func (d *dummyPage) Actions() []ActionSpec {
	return []ActionSpec{
		{ID: d.id + ".act", Scope: "page:" + d.id, Key: "r", MenuRune: 'r', LabelKey: "Run " + d.id, Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { d.ran = true; return nil }},
	}
}
func (d *dummyPage) ContextMenu() *ContextMenuSpec { return d.ctx }
func (d *dummyPage) HasBlockingInput() bool        { return false }
func (d *dummyPage) HandleKey(_ tea.KeyMsg, _ string) (bool, tea.Cmd) {
	return false, nil
}
func (d *dummyPage) HandleMouse(_ PaneMouseEvent) tea.Cmd { return nil }
func (d *dummyPage) HandleModalMouse(_ tea.MouseMsg, _, _ int) tea.Cmd { return nil }
func (d *dummyPage) HandleMsg(_ tea.Msg) tea.Cmd          { return nil }
func (d *dummyPage) RenderModal(_, _ int) string          { return "" }

func TestThemesGradientAndTitledBoxNoWrap(t *testing.T) {
	th := ThemeByID("slate_cyan")
	bar := GradientBar(1.0, 18, true, th, false)
	if lipgloss.Width(bar) != 18 {
		t.Fatalf("expected bar width 18, got %d", lipgloss.Width(bar))
	}
	if strings.Count(StripANSI(bar), "█") != 18 {
		t.Fatalf("expected 18 filled blocks, got %q", StripANSI(bar))
	}

	// RightMeta containing ANSI Mnemonics & CJK must NEVER wrap top border past width
	meta := Mnemonic("运行", 'r', th, false) + " " + Mnemonic("选项", 'o', th, false) + " " + Mnemonic("校准集", 'c', th, false) + " " + Mnemonic("导出报告", 'e', th, false)
	box := TitledBox("量化摘要", meta, "line1", 46, 4, true, th, false)
	lines := strings.Split(box, "\n")
	if len(lines) != 4 {
		t.Fatalf("expected exact height 4 (no wrapped top border), got %d:\n%s", len(lines), box)
	}
	for i, ln := range lines {
		if w := lipgloss.Width(ln); w != 46 {
			t.Fatalf("line %d expected width 46, got %d: %q", i, w, StripANSI(ln))
		}
	}
}

func TestSplitTreeComputeResizeAndCollapse(t *testing.T) {
	tree := HSplit("root", 0.5, Leaf("left"), VSplit("right", 0.5, Leaf("top"), Leaf("bot")))
	vis := map[string]bool{"left": true, "top": true, "bot": true}
	bounds := Rect{X: 0, Y: 0, W: 101, H: 31}

	panes, divs := tree.Compute(bounds, vis)
	if len(panes) != 3 || len(divs) != 2 {
		t.Fatalf("expected 3 panes & 2 dividers, got %d panes %d divs", len(panes), len(divs))
	}
	// Resize via keyboard
	oldW := panes["left"].W
	if !tree.ResizeFocused("left", SplitHorizontal, 0.1) {
		t.Fatal("expected ResizeFocused to succeed")
	}
	panes2, _ := tree.Compute(bounds, vis)
	if panes2["left"].W <= oldW {
		t.Fatalf("expected left pane wider after +0.1, %d -> %d", oldW, panes2["left"].W)
	}
	// Reset restores default
	tree.ResetNode("root")
	panes3, _ := tree.Compute(bounds, vis)
	if panes3["left"].W != oldW {
		t.Fatalf("expected left pane restored to %d, got %d", oldW, panes3["left"].W)
	}
	// Hiding "bot" collapses VSplit and gives full height to "top"
	vis["bot"] = false
	panes4, divs4 := tree.Compute(bounds, vis)
	if len(panes4) != 2 || len(divs4) != 1 || panes4["top"].H != bounds.H {
		t.Fatalf("expected collapsed VSplit with full-height top, got panes=%v divs=%v", panes4, divs4)
	}
}

func TestRegistryRejectsJKAndPaletteExecutes(t *testing.T) {
	reg := NewRegistry()
	reg.Add(ActionSpec{ID: "bad", Scope: "page:x", MenuRune: 'k', InEditMenu: true, InHelp: true})
	if errs := reg.Validate(); len(errs) == 0 {
		t.Fatal("expected Validate to catch forbidden menu rune 'k'")
	}

	loc := fakeLoc{"menu.file": "File", "menu.edit": "Edit", "menu.view": "View", "menu.settings": "Settings", "menu.help": "Help", "nav.title": "Flow", "console.title": "Log", "console.ready": "Ready", "status.ready": "Ready"}
	wb := New(Config{AppName: "Test", Loc: loc})
	p1 := &dummyPage{id: "home", name: "Home", tree: Leaf("h")}
	p2 := &dummyPage{
		id: "quant", name: "Quant", tree: HSplit("q", 0.5, Leaf("a"), Leaf("b")),
		ctx: &ContextMenuSpec{Label: "Tools", Key: 'X', Items: []MenuItemSpec{{Key: 'r', Label: "Reset"}}},
	}
	wb.RegisterPage(p1)
	wb.RegisterPage(p2)

	// Toggle File menu open & closed with F -> F!
	wb.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'F'}})
	if wb.openMenu != MenuFile {
		t.Fatalf("expected MenuFile open")
	}
	wb.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'F'}})
	if wb.openMenu != MenuNone {
		t.Fatalf("expected second F to close MenuFile")
	}

	// Context menu absent on home, present on quant
	defsHome, _ := wb.topMenus()
	for _, d := range defsHome {
		if d.context {
			t.Fatal("expected no context menu on home")
		}
	}
	wb.Navigate("quant")
	defsQ, _ := wb.topMenus()
	foundCtx := false
	for _, d := range defsQ {
		if d.context && d.key == 'X' {
			foundCtx = true
		}
	}
	if !foundCtx {
		t.Fatal("expected contextual accent menu X on quant")
	}

	// Command Palette search & Enter executes action
	wb.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'?'}})
	if !wb.palette.Active {
		t.Fatal("expected Command Palette open")
	}
	for _, r := range "Run quant" {
		wb.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{r}})
	}
	wb.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if !p2.ran || wb.palette.Active {
		t.Fatalf("expected Command Palette Enter to run action and close, ran=%v active=%v", p2.ran, wb.palette.Active)
	}
}

func TestAtomicSwapDirPreservesAndReplaces(t *testing.T) {
	root := t.TempDir()
	target := filepath.Join(root, "out")
	if err := os.MkdirAll(target, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(target, "data.txt"), []byte("old"), 0o644); err != nil {
		t.Fatal(err)
	}
	stage, cleanup, err := MakeStageDir(target)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(stage, "data.txt"), []byte("partial"), 0o644); err != nil {
		t.Fatal(err)
	}
	// Abort without swapping -> original preserved
	cleanup()
	got, _ := os.ReadFile(filepath.Join(target, "data.txt"))
	if string(got) != "old" {
		t.Fatalf("expected original preserved after abort, got %q", got)
	}

	// Successful swap -> replaced atomically
	stage2, cleanup2, err := MakeStageDir(target)
	if err != nil {
		t.Fatal(err)
	}
	defer cleanup2()
	if err := os.WriteFile(filepath.Join(stage2, "data.txt"), []byte("new"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := AtomicSwapDir(stage2, target); err != nil {
		t.Fatal(err)
	}
	got2, _ := os.ReadFile(filepath.Join(target, "data.txt"))
	if string(got2) != "new" {
		t.Fatalf("expected replaced content 'new', got %q", got2)
	}
}

func TestPathPickerMouseSupport(t *testing.T) {
	root := t.TempDir()
	f := filepath.Join(root, "a.onnx")
	_ = os.WriteFile(f, []byte("x"), 0o644)
	var p PathPicker
	p.Open("Pick", root, PickerFile, []string{".onnx"}, nil)
	mx, my, _, _, _ := p.geometry(100, 30)
	// First click on row 0 selects it; second click activates/confirms it
	idx := 0
	for i, e := range p.Entries {
		if e.Name == "a.onnx" {
			idx = i
			break
		}
	}
	y := my + 3 + idx
	p.HandleMouse(tea.MouseMsg{X: mx + 5, Y: y, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft}, 100, 30)
	conf, sel, _ := p.HandleMouse(tea.MouseMsg{X: mx + 5, Y: y, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft}, 100, 30)
	if !conf || sel != f {
		t.Fatalf("expected double-click confirm %q, got conf=%v sel=%q", f, conf, sel)
	}
	// Click outside cancels
	_, _, canc := p.HandleMouse(tea.MouseMsg{X: 0, Y: 0, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft}, 100, 30)
	if !canc {
		t.Fatal("expected outside click to cancel")
	}
}

func TestSpinnerTickOverflowIndicatorsMarqueeAndThemeMouse(t *testing.T) {
	// Horizontal … and vertical ▼ +N overflow indicators
	box := TitledBox("Title", "", "superlongline_abcdefghijklmnopqrstuvwxyz\nline2\nline3\nline4", 24, 4, false, ThemeByID("slate_cyan"), false)
	stripped := StripANSI(box)
	if !strings.Contains(stripped, "…") {
		t.Fatalf("expected horizontal ellipsis indicator in:\n%s", stripped)
	}
	if !strings.Contains(stripped, "▼ +2") {
		t.Fatalf("expected vertical overflow badge '▼ +2' in:\n%s", stripped)
	}

	// Marquee scrolls overflowing text across ticks
	txt := "校准数据集 (.npy/.npz/目录)"
	m0 := Marquee(txt, 14, 0)
	mLater := Marquee(txt, 14, 12)
	if m0 == mLater {
		t.Fatalf("expected marquee to shift text between tick 0 (%q) and tick 12 (%q)", m0, mLater)
	}

	// Spinner auto-ticks on BeginTask without manual command wiring
	loc := fakeLoc{"menu.file": "File", "menu.edit": "Edit", "menu.view": "View", "menu.settings": "Settings", "menu.help": "Help", "nav.title": "Flow", "console.title": "Log", "console.ready": "Ready", "status.ready": "Ready", "theme.title": "Theme", "theme.cat.aesthetic": "Style", "theme.cat.functional": "Func", "theme.hint": "hint"}
	wb := New(Config{AppName: "Test", Loc: loc})
	wb.BeginTask("x", "status.ready")
	before := wb.spinnerFrame
	wb.Update(tickMsg{})
	if wb.spinnerFrame != before+1 {
		t.Fatalf("expected spinnerFrame increment on tickMsg when busy")
	}

	// ThemeModal mouse wheel preview + top-right Esc click reverts
	wb.themeModalOpen = true
	wb.savedThemeIdx = 0
	wb.themeCursor = 0
	wb.Update(tea.MouseMsg{Action: tea.MouseActionPress, Button: tea.MouseButtonWheelDown})
	if wb.themeCursor != 1 || wb.themeIdx != 1 {
		t.Fatalf("expected wheel down to preview theme 1, got cursor=%d idx=%d", wb.themeCursor, wb.themeIdx)
	}
	mx, my, mw, _, _ := wb.themeModalLayout()
	wb.Update(tea.MouseMsg{X: mx + mw - 3, Y: my, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft})
	if wb.themeModalOpen || wb.themeIdx != 0 {
		t.Fatalf("expected clicking Esc to close and revert theme, open=%v idx=%d", wb.themeModalOpen, wb.themeIdx)
	}
}

func TestTailFitPickerClearAndTaskElapsedLog(t *testing.T) {
	// TailFit preserves rightmost columns with leading ellipsis (ASCII & CJK)
	longASCII := `D:\workspace\very\deep\folder\models\yolov5s_det_640.onnx`
	gotASCII := TailFit(longASCII, 22)
	if lipgloss.Width(gotASCII) != 22 || !strings.HasPrefix(gotASCII, "…") || !strings.HasSuffix(gotASCII, "yolov5s_det_640.onnx") {
		t.Fatalf("unexpected ASCII TailFit result %q (width=%d)", gotASCII, lipgloss.Width(gotASCII))
	}
	longCJK := "校准数据集/实验一/深度学习模型/最终版本.npy"
	gotCJK := TailFit(longCJK, 16)
	if lipgloss.Width(gotCJK) > 16 || !strings.HasPrefix(gotCJK, "…") || !strings.HasSuffix(gotCJK, ".npy") {
		t.Fatalf("unexpected CJK TailFit result %q (width=%d)", gotCJK, lipgloss.Width(gotCJK))
	}
	if TailFit("short.onnx", 20) != "short.onnx" {
		t.Fatalf("TailFit should not trim strings within maxW")
	}

	// PathPicker Ctrl+D, empty Enter in input mode, and clicking Ctrl+D:clear confirm ""
	root := t.TempDir()
	var p PathPicker
	p.Open("Pick", root, PickerFile, []string{".onnx"}, nil)
	conf, sel, canc := p.HandleKey(tea.KeyMsg{Type: tea.KeyCtrlD})
	if !conf || sel != "" || canc {
		t.Fatalf("expected Ctrl+D to clear path, got conf=%v sel=%q canc=%v", conf, sel, canc)
	}
	p.EditingInput = true
	p.Input = "   "
	conf, sel, canc = p.HandleKey(tea.KeyMsg{Type: tea.KeyEnter})
	if !conf || sel != "" || canc {
		t.Fatalf("expected empty input Enter to clear path, got conf=%v sel=%q canc=%v", conf, sel, canc)
	}
	p.EditingInput = false
	mx, my, _, mh, _ := p.geometry(100, 30)
	pos := 0
	clearX := -1
	for i, seg := range p.bottomSegments(ThemeByID("slate_cyan")) {
		if i > 0 {
			pos += 2
		}
		if seg.id == "clear" {
			clearX = mx + 2 + pos + 1
			break
		}
		pos += lipgloss.Width(seg.text)
	}
	if clearX < 0 {
		t.Fatal("clear segment not found")
	}
	conf, sel, canc = p.HandleMouse(tea.MouseMsg{X: clearX, Y: my + mh - 2, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft}, 100, 30)
	if !conf || sel != "" || canc {
		t.Fatalf("expected clicking Ctrl+D:clear to clear path, got conf=%v sel=%q canc=%v", conf, sel, canc)
	}

	// BeginTask -> FinishTask logs elapsed duration for both success and error
	loc := fakeLoc{"log.task_elapsed_ok": "{task} completed (elapsed {elapsed})", "log.task_elapsed_fail": "{task} failed (elapsed {elapsed})"}
	wb := New(Config{AppName: "Test", Loc: loc})
	wb.RegisterPage(&dummyPage{id: "quantize", name: "Quantize", tree: Leaf("q")})
	_, id1 := wb.BeginTask("quantize", "status.quantizing")
	time.Sleep(15 * time.Millisecond)
	wb.FinishTask("quantize", id1, nil, false)
	if len(wb.logs) == 0 || !strings.Contains(wb.logs[len(wb.logs)-1], "Quantize completed (elapsed ") || !strings.Contains(wb.logs[len(wb.logs)-1], "ms)") {
		t.Fatalf("expected elapsed ms log on success, got %v", wb.logs)
	}
	_, id2 := wb.BeginTask("quantize", "status.quantizing")
	wb.FinishTask("quantize", id2, os.ErrNotExist, false)
	if !strings.Contains(wb.logs[len(wb.logs)-1], "Quantize failed (elapsed ") {
		t.Fatalf("expected elapsed log on failure, got %v", wb.logs)
	}
}

func TestGlobalTitledBoxAutoMarquee(t *testing.T) {
	defer SetRenderTick(0)
	kvLine := "  Core     : /very/long/installation/path/to/toolchain/anf-cc"
	SetRenderTick(0)
	box0 := StripANSI(TitledBox("About", "", kvLine, 34, 3, false, ThemeByID("slate_cyan"), false))
	lines0 := strings.Split(box0, "\n")
	if len(lines0) != 3 || lipgloss.Width(lines0[1]) != 34 {
		t.Fatalf("unexpected box0 dimensions: %q", box0)
	}
	if !strings.Contains(lines0[1], "  Core     : /very") || !strings.Contains(lines0[1], "…") {
		t.Fatalf("expected pinned KV prefix + trailing ellipsis at tick 0, got %q", lines0[1])
	}

	// KV line keeps "  Core     : " pinned while value scrolls to tail (overflow=31, tail pause=[37,43))
	SetRenderTick(39)
	boxEnd := StripANSI(TitledBox("About", "", kvLine, 34, 3, false, ThemeByID("slate_cyan"), false))
	linesEnd := strings.Split(boxEnd, "\n")
	if lipgloss.Width(linesEnd[1]) != 34 || !strings.Contains(linesEnd[1], "  Core     : …") || !strings.Contains(linesEnd[1], "anf-cc") {
		t.Fatalf("expected pinned KV prefix with scrolled tail at tick 39, got %q", linesEnd[1])
	}

	// Non-KV line scrolls as a whole (overflow=19, tail pause=[25,31))
	plainLong := "abcdefghijklmnopqrstuvwxyz0123456789_tail"
	SetRenderTick(27)
	boxPlain := StripANSI(TitledBox("Note", "", plainLong, 26, 3, false, ThemeByID("slate_cyan"), false))
	linesPlain := strings.Split(boxPlain, "\n")
	if lipgloss.Width(linesPlain[1]) != 26 || !strings.Contains(linesPlain[1], "…") || !strings.Contains(linesPlain[1], "_tail") {
		t.Fatalf("expected non-KV line to scroll whole line to tail, got %q", linesPlain[1])
	}

	// Active cursor lines containing █ stay static (no marquee scroll)
	cursorLine := "Path: /very/long/path/being/edited/right_now█"
	SetRenderTick(45)
	boxCur := StripANSI(TitledBox("Edit", "", cursorLine, 28, 3, false, ThemeByID("slate_cyan"), false))
	if !strings.Contains(boxCur, "Path:") {
		t.Fatalf("expected active cursor line to stay un-scrolled, got %q", boxCur)
	}
}

func TestHistogramModesAndLocalizedFolderPicker(t *testing.T) {
	th := ThemeByID("slate_cyan")
	fp32 := make([]float64, 32)
	int8h := make([]float64, 32)
	fp32[0] = 0.90
	int8h[0] = 0.88
	fp32[20] = 0.005 // tiny clipping tail hidden in linear, exposed in log!
	int8h[31] = 0.025 // clipping pile-up

	lin := StripANSI(DualHistogramChartMode(fp32, int8h, 32, 6, HistLinear, th, false))
	lg := StripANSI(DualHistogramChartMode(fp32, int8h, 32, 6, HistLog, th, false))
	df := StripANSI(DualHistogramChartMode(fp32, int8h, 32, 6, HistDiff, th, false))
	if len(strings.Split(lin, "\n")) != 6 || len(strings.Split(lg, "\n")) != 6 || len(strings.Split(df, "\n")) != 6 {
		t.Fatalf("expected exact 6 rows for all histogram modes")
	}
	if lin == lg {
		t.Fatalf("expected Log mode to reveal small tails differently from Linear mode")
	}
	if !strings.Contains(df, "─") {
		t.Fatalf("expected zero baseline axis in Diff mode:\n%s", df)
	}

	// Localized PathPicker + one-click folder pick on row [选择] tag and bottom [✓ 选择当前目录] button
	root := t.TempDir()
	sub := filepath.Join(root, "calib_imgs")
	_ = os.MkdirAll(sub, 0o755)
	loc := fakeLoc{
		"picker.path_label":     "路径: ",
		"picker.items_count":    "{count} 项",
		"picker.btn_pick_dir":   "[✓ 选择当前目录(.)]",
		"picker.btn_input":      "输入",
		"picker.btn_clear":      "[× 清除]",
		"picker.btn_complete":   "Tab:补全",
		"picker.btn_cancel":     "Esc:取消",
		"picker.tag_pick":       "[选择]",
		"picker.tag_pick_focus": "[Space:选择]",
		"picker.hint_space_dir": "当前项不可用 Space 选择：请按 . 选择当前目录，或高亮子目录按 Space",
	}
	sub2 := filepath.Join(root, "other_dir")
	_ = os.MkdirAll(sub2, 0o755)
	var p PathPicker
	p.Loc = loc
	p.Open("选择目录", root, PickerDir, nil, nil)
	subIdx := -1
	parentIdx := -1
	for i, e := range p.Entries {
		if e.Name == "calib_imgs" {
			subIdx = i
		} else if e.IsParent {
			parentIdx = i
		}
	}
	if subIdx < 0 {
		t.Fatalf("expected calib_imgs entry in %+v", p.Entries)
	}
	mx, my, mw, _, _ := p.geometry(100, 30)
	// Highlight calib_imgs so rendered view shows both [Space:选择] and [选择]
	p.Cursor = subIdx
	view := StripANSI(p.View(100, 30, th, false))
	for _, want := range []string{"路径: ", "3 项", "[✓ 选择当前目录(.)]", "[Space:选择]", "[选择]", "Esc:取消"} {
		if !strings.Contains(view, want) {
			t.Fatalf("expected localized %q in PathPicker view:\n%s", want, view)
		}
	}
	// Space on highlighted subdirectory confirms sub (NOT root)
	confSp, selSp, cancSp := p.HandleKey(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{' '}})
	if !confSp || selSp != sub || cancSp {
		t.Fatalf("expected Space on highlighted folder to confirm %q, got conf=%v sel=%q canc=%v", sub, confSp, selSp, cancSp)
	}
	// '.' confirms current directory (root) regardless of cursor position
	confDot, selDot, cancDot := p.HandleKey(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'.'}})
	if !confDot || selDot != root || cancDot {
		t.Fatalf("expected '.' to confirm current dir %q, got conf=%v sel=%q canc=%v", root, confDot, selDot, cancDot)
	}
	// Space on [..] must NOT silently pick root or parent and must show hint
	if parentIdx >= 0 {
		p.Cursor = parentIdx
		confPar, selPar, cancPar := p.HandleKey(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{' '}})
		if confPar || selPar != "" || cancPar || p.ErrMsg == "" {
			t.Fatalf("expected Space on [..] to stay open with hint, got conf=%v sel=%q canc=%v err=%q", confPar, selPar, cancPar, p.ErrMsg)
		}
		p.HandleKey(tea.KeyMsg{Type: tea.KeyDown})
		if p.ErrMsg != "" {
			t.Fatalf("expected navigation key to clear ErrMsg hint, got %q", p.ErrMsg)
		}
	}
	// Mouse wheel and list row click must also clear ErrMsg hint
	p.ErrMsg = "stale hint"
	p.HandleMouse(tea.MouseMsg{Action: tea.MouseActionPress, Button: tea.MouseButtonWheelDown}, 100, 30)
	if p.ErrMsg != "" {
		t.Fatalf("expected mouse wheel to clear ErrMsg hint, got %q", p.ErrMsg)
	}
	p.ErrMsg = "stale hint"
	p.Cursor = 0
	p.HandleMouse(tea.MouseMsg{X: mx + 4, Y: my + 3 + subIdx, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft}, 100, 30)
	if p.ErrMsg != "" {
		t.Fatalf("expected mouse list click to clear ErrMsg hint, got %q", p.ErrMsg)
	}
	p.Cursor = subIdx
	// Click right-aligned [Space:选择] tag on highlighted calib_imgs row -> confirms sub in ONE click!
	conf, sel, _ := p.HandleMouse(tea.MouseMsg{X: mx + mw - 4, Y: my + 3 + subIdx, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft}, 100, 30)
	if !conf || sel != sub {
		t.Fatalf("expected 1-click [Space:选择] on directory row to confirm %q, got conf=%v sel=%q", sub, conf, sel)
	}
	// Click bottom [✓ 选择当前目录(.)] button at the EXACT rendered row across even (30) and odd (31) heights!
	for _, vh := range []int{30, 31} {
		v := StripANSI(p.View(100, vh, th, false))
		btnRow := -1
		for ri, ln := range strings.Split(v, "\n") {
			if strings.Contains(ln, "[✓ 选择当前目录(.)]") {
				btnRow = ri
				break
			}
		}
		if btnRow < 0 {
			t.Fatalf("H=%d: could not find rendered [✓ 选择当前目录(.)] row:\n%s", vh, v)
		}
		conf2, sel2, _ := p.HandleMouse(tea.MouseMsg{X: mx + 4, Y: btnRow, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft}, 100, vh)
		if !conf2 || sel2 != root {
			t.Fatalf("H=%d: clicking exact rendered [✓ 选择当前目录(.)] row (%d) expected %q, got conf=%v sel=%q", vh, btnRow, root, conf2, sel2)
		}
	}
}

func TestInlineEditValueHintFallbacks(t *testing.T) {
	wide := InlineEditValue("abc", 40, "Enter 确认")
	if !strings.Contains(wide, "abc█  (Enter 确认)") {
		t.Fatalf("expected full inline hint on wide width, got %q", wide)
	}
	mid := InlineEditValue("abc", 14, "Enter to confirm")
	if !strings.Contains(mid, "abc█ (Enter)") {
		t.Fatalf("expected compact (Enter) fallback on medium width, got %q", mid)
	}
	narrow := InlineEditValue("abcdef", 6, "Enter to confirm")
	if !strings.HasSuffix(narrow, "█") || strings.Contains(narrow, "Enter") {
		t.Fatalf("expected cursor-only fallback on narrow width, got %q", narrow)
	}
	// Content-aware: long path in 27-col field preserves tail; short value in 27-col field shows full hint
	longPath := InlineEditValue(`D:\workspace\very\deep\nested\datasets\calibration\tail_target_file.npy`, 27, "Enter 确认")
	if !strings.Contains(longPath, "tail_target_file.npy█") {
		t.Fatalf("expected long path in 27-col field to preserve filename tail, got %q", longPath)
	}
	shortVal := InlineEditValue("abc", 27, "Enter 确认")
	if !strings.Contains(shortVal, "abc█  (Enter 确认)") {
		t.Fatalf("expected short value in 27-col field to show full inline hint, got %q", shortVal)
	}
	// Active cursor line with ▏ must not marquee-scroll
	SetRenderTick(45)
	box := StripANSI(TitledBox("Threads", "", "Custom: 12▏  (Enter 确认)", 24, 3, false, ThemeByID("slate_cyan"), false))
	if !strings.Contains(box, "Custom:") {
		t.Fatalf("expected ▏ cursor line to stay un-scrolled, got %q", box)
	}
}

func TestWorkbenchTaskGenerationAndZoomedPane(t *testing.T) {
	loc := fakeLoc{}
	wb := New(Config{AppName: "Test", Loc: loc})
	pg := &dummyPage{id: "quantize", name: "Quantize", tree: HSplit("s", 0.5, Leaf("a"), Leaf("b")), vis: map[string]bool{"a": true, "b": true}}
	wb.RegisterPage(pg)

	// Overlapping task: stale FinishTask(idA) MUST NOT cancel task B or clear busy
	ctxA, idA := wb.BeginTask("quantize", "status.a")
	ctxB, idB := wb.BeginTask("quantize", "status.b")
	if ctxA.Err() == nil {
		t.Fatal("expected task A cancelled when task B started")
	}
	wb.FinishTask("quantize", idA, os.ErrNotExist, false)
	if ctxB.Err() != nil || !wb.busy {
		t.Fatalf("stale FinishTask(idA) killed task B! ctxB.Err=%v busy=%v", ctxB.Err(), wb.busy)
	}
	wb.FinishTask("quantize", idB, nil, false)
	if wb.busy {
		t.Fatal("expected busy=false after active task B finished")
	}

	// Zoomed pane cleared when hidden on RefreshLayout / View
	wb.focusedPane = "b"
	wb.zoomedPane = "b"
	pg.vis["b"] = false
	wb.RefreshLayout()
	if wb.zoomedPane != "" {
		t.Fatalf("expected zoomedPane cleared when hidden, got %q", wb.zoomedPane)
	}

	// Tiny terminal (16x8) View() must not panic
	wb.width = 16
	wb.height = 8
	wb.consoleMode = ConsoleExpanded
	_ = wb.View()
}

func TestBrailleChartAndPathPickerUTF8(t *testing.T) {
	th := ThemeByID("slate_cyan")
	// OOB startIdx and NaN/Inf values must not panic
	_ = BrailleLineChartWindow([]float64{1, math.NaN(), math.Inf(1), 5}, 0, 10, 20, 4, 2, 10, 20, th, false)
	_ = BrailleLineChartWindow([]float64{1, 2}, 0, 10, 20, 4, 0, 0, 0, th, false)
	_ = BrailleLineChartWindow([]float64{1, 2}, 0, 10, 20, 4, 0, 5, 10, th, true)

	// CJK PathPicker Tab completion must preserve valid UTF-8
	tmp := t.TempDir()
	_ = os.WriteFile(filepath.Join(tmp, "模型甲.onnx"), []byte("x"), 0o644)
	_ = os.WriteFile(filepath.Join(tmp, "模型乙.onnx"), []byte("x"), 0o644)
	var pk PathPicker
	pk.Open("pick", tmp, PickerFile, []string{".onnx"}, nil)
	pk.EditingInput = true
	pk.Input = filepath.Join(tmp, "模")
	pk.HandleKey(tea.KeyMsg{Type: tea.KeyTab})
	if !utf8.ValidString(pk.Input) {
		t.Fatalf("CJK Tab completion produced invalid UTF-8: %q", pk.Input)
	}
	if !strings.HasSuffix(pk.Input, "模型") {
		t.Fatalf("expected common rune prefix '模型', got %q", pk.Input)
	}

	// Delete while EditingInput MUST NOT clear & close picker
	conf, _, canc := pk.HandleKey(tea.KeyMsg{Type: tea.KeyDelete})
	if conf || canc {
		t.Fatalf("Delete during EditingInput must not close/clear picker: conf=%v canc=%v", conf, canc)
	}
}
