package workbench

import (
	"context"
	"fmt"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
)

type tickMsg struct{}

// MenuID identifies top-bar menus.
type MenuID string

const (
	MenuNone     MenuID = ""
	MenuFile     MenuID = "file"
	MenuEdit     MenuID = "edit"
	MenuView     MenuID = "view"
	MenuTarget   MenuID = "target"
	MenuSettings MenuID = "settings"
	MenuHelp     MenuID = "help"
	MenuContext  MenuID = "context"
)

// Config configures a Workbench shell instance.
type Config struct {
	AppName        string
	Loc            Translator
	FileItems      func() []MenuItemSpec
	TargetLabel    func() string
	TargetItems    func() []MenuItemSpec
	SettingsItems  func() []MenuItemSpec
	AboutModalID   string
	CustomModals   []CustomModal
	ContextSummary func() string
	ContextBadge   func(th Theme, maxW int) string
	OnSave         func() tea.Cmd
}

type topMenuDef struct {
	id      MenuID
	label   string
	key     rune
	context bool
}

var spinnerFrames = []string{"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"}

// Workbench is the reusable, pluggable EDA-style TUI shell implementing tea.Model.
type Workbench struct {
	cfg     Config
	bus     *EventBus
	plugins []PagePlugin
	reg     *Registry

	width          int
	height         int
	activeIdx      int
	focusedPane    string
	zoomedPane     string
	showNavigator  bool
	focusMode      bool
	savedShowNav   bool
	savedConsole   ConsoleMode
	consoleMode    ConsoleMode
	themeIdx       int
	savedThemeIdx  int
	asciiMode      bool
	mouseEnabled   bool
	openMenu       MenuID
	menuCursor     int
	themeModalOpen bool
	themeCursor    int
	customModalID  string
	customModals   map[string]CustomModal
	picker         PathPicker
	palette        CommandPalette
	spinnerFrame   int
	uiTick         int
	tickRunning    bool
	lastThemeClick int
	lastThemeAt    time.Time

	// Dragging split dividers
	draggingDivID  string
	lastDivClickID string
	lastDivClickAt time.Time

	// Task / log lifecycle with cancellable context and generation ID
	busy         bool
	busyStage    string
	taskStart    time.Time
	progress     int
	statusKey    string
	lastErr      string
	logs         []string
	logScroll    int
	nextTaskID   uint64
	activeTaskID uint64
	activeCancel context.CancelFunc
}

// New constructs a Workbench shell.
func New(cfg Config) *Workbench {
	cm := make(map[string]CustomModal, len(cfg.CustomModals))
	for _, m := range cfg.CustomModals {
		cm[m.ID] = m
	}
	w := &Workbench{
		cfg:           cfg,
		bus:           NewEventBus(),
		reg:           NewRegistry(),
		width:         120,
		height:        36,
		showNavigator: true,
		consoleMode:   ConsoleCollapsed,
		mouseEnabled:  true,
		statusKey:     "status.ready",
		customModals:  cm,
	}
	return w
}

// RegisterModal registers or replaces a custom modal overlay by ID.
func (w *Workbench) RegisterModal(cm CustomModal) {
	if w.customModals == nil {
		w.customModals = make(map[string]CustomModal)
	}
	w.customModals[cm.ID] = cm
}

// RegisterPage adds a PagePlugin to the Flow Navigator and injects the WorkbenchHost.
func (w *Workbench) RegisterPage(p PagePlugin) {
	p.Init(w)
	w.plugins = append(w.plugins, p)
	if len(w.plugins) == 1 {
		w.ensureFocusedPane()
	}
	w.rebuildRegistry()
}

// Registry returns the live SSOT ActionRegistry (for validation tests / inspection).
func (w *Workbench) Registry() *Registry {
	w.rebuildRegistry()
	return w.reg
}

// MenuItemsSnapshot returns the current dropdown items for id (read-only contract inspection).
func (w *Workbench) MenuItemsSnapshot(id MenuID) []MenuItemSpec {
	return w.menuItems(id)
}

// TopMenuKeys returns all currently visible top-bar menu hotkey runes on the active page.
func (w *Workbench) TopMenuKeys() []rune {
	defs, _ := w.topMenus()
	keys := make([]rune, len(defs))
	for i, d := range defs {
		keys[i] = d.key
	}
	return keys
}

func (w *Workbench) rebuildRegistry() {
	w.reg.Clear()
	w.reg.Add(
		ActionSpec{ID: "wb.menu.file", Scope: "global", Key: "F", LabelKey: "menu.file", DescKey: "desc.menu.file", Category: "file", InHelp: true, Run: func() tea.Cmd { w.openMenu = MenuFile; w.menuCursor = 0; return nil }},
		ActionSpec{ID: "wb.menu.edit", Scope: "global", Key: "E", LabelKey: "menu.edit", DescKey: "desc.menu.edit", Category: "edit", InHelp: true, Run: func() tea.Cmd { w.openMenu = MenuEdit; w.menuCursor = 0; return nil }},
		ActionSpec{ID: "wb.menu.view", Scope: "global", Key: "V", LabelKey: "menu.view", DescKey: "desc.menu.view", Category: "view", InHelp: true, Run: func() tea.Cmd { w.openMenu = MenuView; w.menuCursor = 0; return nil }},
		ActionSpec{ID: "wb.menu.settings", Scope: "global", Key: "S", LabelKey: "menu.settings", DescKey: "desc.menu.settings", Category: "settings", InHelp: true, Run: func() tea.Cmd { w.openMenu = MenuSettings; w.menuCursor = 0; return nil }},
		ActionSpec{ID: "wb.toggle.nav", Scope: "global", Key: "V->n", LabelKey: "menu.item.toggle_nav", DescKey: "desc.toggle_nav", Category: "layout", InHelp: true, Run: func() tea.Cmd { w.showNavigator = !w.showNavigator; w.focusMode = false; return nil }},
		ActionSpec{ID: "wb.zoom.pane", Scope: "global", Key: "z", LabelKey: "menu.item.zoom_pane", DescKey: "desc.zoom_pane", Category: "layout", InHelp: true, Run: func() tea.Cmd { w.toggleZoom(); return nil }},
		ActionSpec{ID: "wb.resize.narrow", Scope: "global", Key: "[", LabelKey: "action.pane_shrink", DescKey: "desc.pane_resize", Category: "layout", InHelp: true, Run: func() tea.Cmd { w.resizeFocused(SplitHorizontal, -0.05); return nil }},
		ActionSpec{ID: "wb.resize.widen", Scope: "global", Key: "]", LabelKey: "action.pane_expand", DescKey: "desc.pane_resize", Category: "layout", InHelp: true, Run: func() tea.Cmd { w.resizeFocused(SplitHorizontal, 0.05); return nil }},
		ActionSpec{ID: "wb.reset.layout", Scope: "global", Key: "V->r", LabelKey: "menu.item.reset_layout", DescKey: "desc.reset_layout", Category: "layout", InHelp: true, Run: func() tea.Cmd { w.resetCurrentLayout(); return nil }},
		ActionSpec{ID: "wb.focus.mode", Scope: "global", Key: "V->f", LabelKey: "menu.item.focus_mode", DescKey: "desc.focus_mode", Category: "layout", InHelp: true, Run: func() tea.Cmd { w.toggleFocusMode(); return nil }},
		ActionSpec{ID: "wb.console.cycle", Scope: "global", Key: "L", LabelKey: "menu.item.cycle_log", DescKey: "desc.cycle_log", Category: "view", InHelp: true, Run: func() tea.Cmd { w.consoleMode = (w.consoleMode + 1) % 4; w.focusMode = false; return nil }},
		ActionSpec{ID: "wb.theme.picker", Scope: "global", Key: "S->t", LabelKey: "menu.item.theme", DescKey: "desc.theme", Category: "settings", InHelp: true, Run: func() tea.Cmd { w.savedThemeIdx = w.themeIdx; w.themeCursor = w.themeIdx; w.themeModalOpen = true; return nil }},
		ActionSpec{ID: "wb.toggle.lang", Scope: "global", Key: "S->g", LabelKey: "menu.item.toggle_lang", DescKey: "desc.toggle_lang", Category: "settings", InHelp: true, Run: func() tea.Cmd { w.cfg.Loc.CycleLocale(); return nil }},
		ActionSpec{ID: "wb.toggle.mouse", Scope: "global", Key: "S->m", LabelKey: "menu.item.toggle_mouse", DescKey: "desc.toggle_mouse", Category: "settings", InHelp: true, Run: func() tea.Cmd { return w.toggleMouse() }},
		ActionSpec{ID: "wb.toggle.ascii", Scope: "global", Key: "S->a", LabelKey: "menu.item.toggle_ascii", DescKey: "desc.toggle_ascii", Category: "settings", InHelp: true, Run: func() tea.Cmd { w.asciiMode = !w.asciiMode; return nil }},
		ActionSpec{ID: "wb.quit", Scope: "global", Key: "Q", LabelKey: "menu.item.exit", DescKey: "desc.quit", Category: "file", InHelp: true, Run: func() tea.Cmd { w.cancelActiveTask(); return tea.Quit }},
	)
	if w.cfg.OnSave != nil {
		w.reg.Add(ActionSpec{ID: "wb.save", Scope: "global", Key: "ctrl+s", LabelKey: "menu.item.save_project", DescKey: "desc.save_project", Category: "file", InHelp: true, Run: func() tea.Cmd { return w.cfg.OnSave() }})
	}
	for _, p := range w.plugins {
		w.reg.Add(p.Actions()...)
	}
}

// WorkbenchHost implementation
func (w *Workbench) Theme() Theme {
	themes := Themes()
	if w.themeIdx < 0 || w.themeIdx >= len(themes) {
		return themes[0]
	}
	return themes[w.themeIdx]
}

func (w *Workbench) ASCIIMode() bool     { return w.asciiMode }
func (w *Workbench) SetASCIIMode(a bool) { w.asciiMode = a }

// ThemeID returns the ID of the currently active color theme.
func (w *Workbench) ThemeID() string { return w.Theme().ID }

// SetThemeByID activates the built-in theme with the matching ID. Returns false if unknown.
func (w *Workbench) SetThemeByID(id string) bool {
	for i, th := range Themes() {
		if th.ID == id {
			w.themeIdx = i
			w.savedThemeIdx = i
			w.themeCursor = i
			return true
		}
	}
	return false
}

// ShowNavigator reports whether the left Flow Navigator panel is visible.
func (w *Workbench) ShowNavigator() bool { return w.showNavigator }

// SetShowNavigator shows or hides the left Flow Navigator panel.
func (w *Workbench) SetShowNavigator(v bool) {
	w.showNavigator = v
	w.focusMode = false
}

// ConsoleMode returns the current bottom log drawer mode.
func (w *Workbench) ConsoleMode() ConsoleMode { return w.consoleMode }

// SetConsoleMode sets the bottom log drawer mode.
func (w *Workbench) SetConsoleMode(m ConsoleMode) {
	if m < ConsoleHidden || m > ConsoleExpanded {
		return
	}
	w.consoleMode = m
	w.focusMode = false
}

// ConsoleModeName formats a ConsoleMode as its persistent config string.
func ConsoleModeName(m ConsoleMode) string {
	switch m {
	case ConsoleHidden:
		return "hidden"
	case ConsoleDocked:
		return "docked"
	case ConsoleExpanded:
		return "expanded"
	default:
		return "collapsed"
	}
}

// ParseConsoleMode parses a persistent config string into a ConsoleMode.
func ParseConsoleMode(s string) (ConsoleMode, bool) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "hidden", "off":
		return ConsoleHidden, true
	case "collapsed", "1l":
		return ConsoleCollapsed, true
	case "docked", "7l":
		return ConsoleDocked, true
	case "expanded", "max":
		return ConsoleExpanded, true
	default:
		return ConsoleCollapsed, false
	}
}

// MouseEnabled reports whether mouse capture is currently enabled.
func (w *Workbench) MouseEnabled() bool { return w.mouseEnabled }

// SetMouseEnabled updates mouse capture state and returns the Bubble Tea command when changed.
func (w *Workbench) SetMouseEnabled(v bool) tea.Cmd {
	if w.mouseEnabled == v {
		return nil
	}
	w.mouseEnabled = v
	if w.mouseEnabled {
		return tea.EnableMouseCellMotion
	}
	return tea.DisableMouse
}

// SetActiveLocale switches the active UI locale via the configured Translator.
func (w *Workbench) SetActiveLocale(code string) bool {
	if w.cfg.Loc == nil {
		return false
	}
	return w.cfg.Loc.SetLocale(code)
}
func (w *Workbench) Loc() Translator       { return w.cfg.Loc }
func (w *Workbench) Bus() *EventBus        { return w.bus }
func (w *Workbench) Width() int            { return w.width }
func (w *Workbench) Height() int           { return w.height }
func (w *Workbench) UITick() int           { return w.uiTick }
func (w *Workbench) SetError(msg string)   { w.lastErr = msg }
func (w *Workbench) SetStatus(key string)  { w.statusKey = key }
func (w *Workbench) UpdateProgress(p int)  { w.progress = p }
func (w *Workbench) RefreshLayout()        { w.ensureFocusedPane() }
func (w *Workbench) OpenCustomModal(id string) {
	if _, ok := w.customModals[id]; ok {
		w.customModalID = id
	}
}
func (w *Workbench) CloseModal() { w.customModalID = "" }

func (w *Workbench) Log(line string) {
	ts := time.Now().Format("15:04:05")
	w.logs = append(w.logs, fmt.Sprintf("[%s] %s", ts, line))
	if len(w.logs) > 300 {
		w.logs = w.logs[len(w.logs)-300:]
	}
}

func (w *Workbench) Navigate(pageID string) {
	for i, p := range w.plugins {
		if p.ID() == pageID {
			if i != w.activeIdx {
				if cur := w.activePage(); cur != nil {
					if ol, ok := cur.(interface{ OnLeave() }); ok {
						ol.OnLeave()
					}
				}
			}
			w.activeIdx = i
			w.zoomedPane = ""
			w.openMenu = MenuNone
			w.ensureFocusedPane()
			return
		}
	}
}

// ActivePageID returns the ID of the currently active PagePlugin.
func (w *Workbench) ActivePageID() string {
	if w.activeIdx >= 0 && w.activeIdx < len(w.plugins) {
		return w.plugins[w.activeIdx].ID()
	}
	return ""
}

func (w *Workbench) activePage() PagePlugin {
	if w.activeIdx >= 0 && w.activeIdx < len(w.plugins) {
		return w.plugins[w.activeIdx]
	}
	return nil
}

func (w *Workbench) OpenPicker(title, initialPath string, mode PickerMode, exts []string, onPick func(string) tea.Cmd) {
	w.picker.Loc = w.cfg.Loc
	w.picker.Open(title, initialPath, mode, exts, onPick)
}

func (w *Workbench) BeginTask(pageID, stageKey string) (context.Context, uint64) {
	w.CancelActiveTask()
	ctx, cancel := context.WithCancel(context.Background())
	w.nextTaskID++
	id := w.nextTaskID
	w.activeTaskID = id
	w.activeCancel = cancel
	w.busy = true
	w.busyStage = stageKey
	w.taskStart = time.Now()
	w.statusKey = stageKey
	w.lastErr = ""
	w.progress = 0
	if w.consoleMode != ConsoleExpanded {
		w.consoleMode = ConsoleDocked
	}
	return ctx, id
}

func (w *Workbench) pageTitle(pageID string) string {
	for _, p := range w.plugins {
		if p.ID() == pageID {
			return p.Title(w.cfg.Loc)
		}
	}
	return pageID
}

func formatElapsed(d time.Duration) string {
	if d < 0 {
		d = 0
	}
	if d < time.Second {
		return fmt.Sprintf("%dms", d.Milliseconds())
	}
	if d < time.Minute {
		return fmt.Sprintf("%.2fs", d.Seconds())
	}
	mins := int(d / time.Minute)
	rem := d.Seconds() - float64(mins*60)
	return fmt.Sprintf("%dm %.1fs", mins, rem)
}

func (w *Workbench) FinishTask(pageID string, taskID uint64, err error, warn bool) {
	// Ignore completions from cancelled/superseded tasks so stale tasks never kill active ones.
	if taskID != w.activeTaskID {
		return
	}
	if w.activeCancel != nil {
		w.activeCancel()
		w.activeCancel = nil
	}
	w.busy = false
	w.busyStage = ""
	if !w.taskStart.IsZero() {
		elapsed := formatElapsed(time.Since(w.taskStart))
		w.taskStart = time.Time{}
		task := w.pageTitle(pageID)
		if err != nil {
			w.Log(w.cfg.Loc.TFallback("log.task_elapsed_fail", "{task} failed (elapsed {elapsed})", map[string]any{"task": task, "elapsed": elapsed}))
		} else {
			w.Log(w.cfg.Loc.TFallback("log.task_elapsed_ok", "{task} completed (elapsed {elapsed})", map[string]any{"task": task, "elapsed": elapsed}))
		}
	}
	if err != nil {
		w.statusKey = "status.failed"
		if w.consoleMode == ConsoleCollapsed || w.consoleMode == ConsoleHidden {
			w.consoleMode = ConsoleDocked
		}
		return
	}
	if w.consoleMode == ConsoleDocked {
		w.consoleMode = ConsoleCollapsed
	}
	if warn {
		w.statusKey = "status.done_warn"
		return
	}
	w.statusKey = "status.done"
}

// CancelActiveTask cancels any in-flight background task and advances the generation ID.
func (w *Workbench) CancelActiveTask() {
	w.nextTaskID++
	w.activeTaskID = w.nextTaskID
	if w.activeCancel != nil {
		w.activeCancel()
		w.activeCancel = nil
	}
	w.busy = false
	w.busyStage = ""
	w.taskStart = time.Time{}
}

func (w *Workbench) cancelActiveTask() {
	w.CancelActiveTask()
}

func (w *Workbench) toggleMouse() tea.Cmd {
	w.mouseEnabled = !w.mouseEnabled
	if w.mouseEnabled {
		return tea.EnableMouseCellMotion
	}
	return tea.DisableMouse
}

func (w *Workbench) toggleFocusMode() {
	if !w.focusMode {
		w.savedShowNav = w.showNavigator
		w.savedConsole = w.consoleMode
		w.showNavigator = false
		w.consoleMode = ConsoleHidden
		w.focusMode = true
	} else {
		w.showNavigator = w.savedShowNav
		w.consoleMode = w.savedConsole
		w.focusMode = false
	}
}

func (w *Workbench) toggleZoom() {
	p := w.activePage()
	if p == nil {
		return
	}
	tree, vis := p.Layout()
	leaves := tree.LeafOrder(vis)
	if len(leaves) <= 1 {
		w.zoomedPane = ""
		return
	}
	if w.zoomedPane != "" {
		w.zoomedPane = ""
		return
	}
	w.ensureFocusedPane()
	w.zoomedPane = w.focusedPane
}

func (w *Workbench) resetCurrentLayout() {
	w.zoomedPane = ""
	if p := w.activePage(); p != nil {
		tree, _ := p.Layout()
		if tree != nil {
			tree.ResetRatios()
		}
	}
}

func (w *Workbench) resizeFocused(axis SplitAxis, delta float64) {
	if p := w.activePage(); p != nil && w.zoomedPane == "" {
		tree, _ := p.Layout()
		if tree != nil {
			w.ensureFocusedPane()
			tree.ResizeFocused(w.focusedPane, axis, delta)
		}
	}
}

func (w *Workbench) ensureFocusedPane() {
	p := w.activePage()
	if p == nil {
		w.focusedPane = ""
		w.zoomedPane = ""
		return
	}
	tree, vis := p.Layout()
	leaves := tree.LeafOrder(vis)
	if len(leaves) == 0 {
		w.focusedPane = ""
		w.zoomedPane = ""
		return
	}
	if w.zoomedPane != "" {
		foundZoom := false
		for _, id := range leaves {
			if id == w.zoomedPane {
				foundZoom = true
				break
			}
		}
		if !foundZoom {
			w.zoomedPane = ""
		}
	}
	for _, id := range leaves {
		if id == w.focusedPane {
			return
		}
	}
	w.focusedPane = leaves[0]
}

func (w *Workbench) cyclePaneFocus(delta int) {
	p := w.activePage()
	if p == nil {
		return
	}
	tree, vis := p.Layout()
	leaves := tree.LeafOrder(vis)
	if len(leaves) <= 1 {
		return
	}
	idx := 0
	for i, id := range leaves {
		if id == w.focusedPane {
			idx = i
			break
		}
	}
	idx = (idx + delta + len(leaves)) % len(leaves)
	w.focusedPane = leaves[idx]
	if w.zoomedPane != "" {
		w.zoomedPane = w.focusedPane
	}
}

func (w *Workbench) navWidth() int {
	if !w.showNavigator || w.width < 72 {
		return 0
	}
	if w.width < 94 {
		return 17
	}
	return 19
}

func (w *Workbench) consoleHeight() int {
	switch w.consoleMode {
	case ConsoleHidden:
		return 0
	case ConsoleCollapsed:
		return 1
	case ConsoleDocked:
		if w.height < 20 {
			return 5
		}
		return 7
	case ConsoleExpanded:
		h := (w.height * 45) / 100
		if h < 10 {
			h = 10
		}
		if h > w.height-8 {
			h = w.height - 8
		}
		if h < 0 {
			h = 0
		}
		return h
	default:
		return 1
	}
}

func (w *Workbench) mainBounds() Rect {
	nw := w.navWidth()
	ch := w.consoleHeight()
	mw := max(24, w.width-nw)
	mh := max(8, w.height-1-ch)
	return Rect{X: nw, Y: 1, W: mw, H: mh}
}

func (w *Workbench) topMenus() ([]topMenuDef, []int) {
	loc := w.cfg.Loc
	defs := []topMenuDef{
		{id: MenuFile, label: loc.T("menu.file"), key: 'F'},
		{id: MenuEdit, label: loc.T("menu.edit"), key: 'E'},
		{id: MenuView, label: loc.T("menu.view"), key: 'V'},
	}
	if w.cfg.TargetItems != nil {
		tl := loc.T("menu.target")
		if w.cfg.TargetLabel != nil {
			tl += ":" + w.cfg.TargetLabel()
		}
		defs = append(defs, topMenuDef{id: MenuTarget, label: tl, key: 'T'})
	}
	defs = append(defs,
		topMenuDef{id: MenuSettings, label: loc.T("menu.settings"), key: 'S'},
		topMenuDef{id: MenuHelp, label: loc.T("menu.help"), key: 'H'},
	)
	if p := w.activePage(); p != nil {
		if cm := p.ContextMenu(); cm != nil {
			defs = append(defs, topMenuDef{id: MenuContext, label: cm.Label, key: cm.Key, context: true})
		}
	}
	th := w.Theme()
	xs := make([]int, len(defs))
	cur := 0
	for i, d := range defs {
		xs[i] = cur
		cur += lipgloss.Width(Mnemonic(d.label, d.key, th, false)) + 2
	}
	return defs, xs
}

func (w *Workbench) menuItems(id MenuID) []MenuItemSpec {
	loc := w.cfg.Loc
	switch id {
	case MenuFile:
		var items []MenuItemSpec
		if w.cfg.FileItems != nil {
			items = append(items, w.cfg.FileItems()...)
		}
		items = append(items, MenuItemSpec{Key: 'e', Label: loc.T("menu.item.exit"), Run: func() tea.Cmd {
			w.cancelActiveTask()
			return tea.Quit
		}})
		return items
	case MenuEdit:
		w.rebuildRegistry()
		specs := w.reg.EditActions(w.ActivePageID())
		items := make([]MenuItemSpec, 0, len(specs))
		for _, sp := range specs {
			sc := sp
			r := sc.MenuRune
			if r == 0 && len(sc.Key) == 1 {
				r = rune(sc.Key[0])
			}
			items = append(items, MenuItemSpec{
				Key:    r,
				Label:  loc.TFallback(sc.LabelKey, sc.LabelKey),
				Detail: sc.Key,
				Run:    sc.Run,
			})
		}
		return items
	case MenuView:
		nav := w.showNavigator
		foc := w.focusMode
		zm := w.zoomedPane != ""
		return []MenuItemSpec{
			{Key: 'n', Label: loc.T("menu.item.toggle_nav"), Checked: &nav, Run: func() tea.Cmd { w.showNavigator = !w.showNavigator; w.focusMode = false; return nil }},
			{Key: 'l', Label: loc.T("menu.item.cycle_log"), Detail: w.consoleLabel(), Run: func() tea.Cmd { w.consoleMode = (w.consoleMode + 1) % 4; w.focusMode = false; return nil }},
			{Key: 'z', Label: loc.T("menu.item.zoom_pane"), Checked: &zm, Run: func() tea.Cmd { w.toggleZoom(); return nil }},
			{Key: 'f', Label: loc.T("menu.item.focus_mode"), Checked: &foc, Run: func() tea.Cmd { w.toggleFocusMode(); return nil }},
			{Key: 'r', Label: loc.T("menu.item.reset_layout"), Run: func() tea.Cmd { w.resetCurrentLayout(); return nil }},
		}
	case MenuTarget:
		if w.cfg.TargetItems != nil {
			return w.cfg.TargetItems()
		}
		return nil
	case MenuSettings:
		mou := w.mouseEnabled
		asc := w.asciiMode
		items := []MenuItemSpec{
			{Key: 't', Label: loc.T("menu.item.theme"), Detail: w.Theme().Name, Run: func() tea.Cmd {
				w.savedThemeIdx = w.themeIdx
				w.themeCursor = w.themeIdx
				w.themeModalOpen = true
				return nil
			}},
			{Key: 'g', Label: loc.T("menu.item.toggle_lang"), Detail: loc.T("app.lang_name"), Run: func() tea.Cmd {
				loc.CycleLocale()
				return nil
			}},
			{Key: 'm', Label: loc.T("menu.item.toggle_mouse"), Checked: &mou, Run: func() tea.Cmd { return w.toggleMouse() }},
			{Key: 'a', Label: loc.T("menu.item.toggle_ascii"), Checked: &asc, Run: func() tea.Cmd { w.asciiMode = !w.asciiMode; return nil }},
		}
		if w.cfg.SettingsItems != nil {
			items = append(items, w.cfg.SettingsItems()...)
		}
		return items
	case MenuHelp:
		items := []MenuItemSpec{
			{Key: 's', Label: loc.T("menu.item.shortcuts"), Detail: "? / Ctrl+P", Run: func() tea.Cmd {
				w.palette.Open()
				return nil
			}},
		}
		if w.cfg.AboutModalID != "" {
			items = append(items, MenuItemSpec{Key: 'a', Label: loc.T("menu.item.about"), Run: func() tea.Cmd {
				w.OpenCustomModal(w.cfg.AboutModalID)
				return nil
			}})
		}
		return items
	case MenuContext:
		if p := w.activePage(); p != nil {
			if cm := p.ContextMenu(); cm != nil {
				return cm.Items
			}
		}
	}
	return nil
}

func (w *Workbench) consoleLabel() string {
	switch w.consoleMode {
	case ConsoleHidden:
		return "OFF"
	case ConsoleCollapsed:
		return "1L"
	case ConsoleDocked:
		return "7L"
	case ConsoleExpanded:
		return "MAX"
	default:
		return "1L"
	}
}

// Init implements tea.Model.
func (w *Workbench) Init() tea.Cmd {
	w.tickRunning = true
	return tea.Tick(200*time.Millisecond, func(time.Time) tea.Msg { return tickMsg{} })
}

func (w *Workbench) ensureTickCmd() tea.Cmd {
	if w.tickRunning {
		return nil
	}
	w.tickRunning = true
	d := 260 * time.Millisecond
	if w.busy {
		d = 120 * time.Millisecond
	}
	return tea.Tick(d, func(time.Time) tea.Msg { return tickMsg{} })
}

// Update implements tea.Model.
func (w *Workbench) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		w.width = msg.Width
		w.height = msg.Height
		return w, w.ensureTickCmd()

	case tickMsg:
		w.uiTick++
		if w.busy {
			w.spinnerFrame++
		}
		d := 260 * time.Millisecond
		if w.busy {
			d = 120 * time.Millisecond
		}
		w.tickRunning = true
		return w, tea.Tick(d, func(time.Time) tea.Msg { return tickMsg{} })

	case tea.MouseMsg:
		cmd := w.handleMouse(msg)
		if tc := w.ensureTickCmd(); tc != nil {
			return w, tea.Batch(cmd, tc)
		}
		return w, cmd

	case tea.KeyMsg:
		cmd := w.handleKey(msg)
		if tc := w.ensureTickCmd(); tc != nil {
			return w, tea.Batch(cmd, tc)
		}
		return w, cmd
	}

	// Route custom backend messages to ALL plugins so background tasks complete even if user navigated away.
	var cmds []tea.Cmd
	for _, p := range w.plugins {
		if cmd := p.HandleMsg(msg); cmd != nil {
			cmds = append(cmds, cmd)
		}
	}
	if tc := w.ensureTickCmd(); tc != nil {
		cmds = append(cmds, tc)
	}
	return w, tea.Batch(cmds...)
}

func (w *Workbench) handleKey(msg tea.KeyMsg) tea.Cmd {
	key := msg.String()

	// 1. Active global overlays capture input exclusively
	if w.picker.Active {
		conf, sel, canc := w.picker.HandleKey(msg)
		if canc {
			w.picker.Close()
			return nil
		}
		if conf {
			cb := w.picker.OnPick
			w.picker.Close()
			if cb != nil {
				return cb(sel)
			}
		}
		return nil
	}
	if w.palette.Active {
		w.rebuildRegistry()
		items := w.reg.Filter(w.ActivePageID(), w.palette.Query, w.cfg.Loc)
		execSpec, _ := w.palette.HandleKey(msg, items)
		if execSpec != nil && execSpec.Run != nil {
			return execSpec.Run()
		}
		return nil
	}
	if w.themeModalOpen {
		themes := Themes()
		switch key {
		case "esc":
			w.themeIdx = w.savedThemeIdx
			w.themeModalOpen = false
		case "up", "k":
			if w.themeCursor > 0 {
				w.themeCursor--
				w.themeIdx = w.themeCursor
			}
		case "down", "j":
			if w.themeCursor+1 < len(themes) {
				w.themeCursor++
				w.themeIdx = w.themeCursor
			}
		case "enter", " ":
			w.themeIdx = w.themeCursor
			w.themeModalOpen = false
		}
		return nil
	}
	if w.customModalID != "" {
		if cm, ok := w.customModals[w.customModalID]; ok && cm.HandleKey != nil {
			_, cmd := cm.HandleKey(msg)
			return cmd
		}
		if key == "esc" {
			w.customModalID = ""
		}
		return nil
	}

	// 2. Active page blocking modal / inline editor / search box
	if p := w.activePage(); p != nil && p.HasBlockingInput() {
		_, cmd := p.HandleKey(msg, w.focusedPane)
		return cmd
	}

	// 3. Open top-bar dropdown menu (same uppercase key toggles CLOSED, another switches directly!)
	if w.openMenu != MenuNone {
		return w.handleDropdownKey(msg)
	}

	// 4. Case-sensitive global keys
	if key == "ctrl+c" || key == "Q" {
		w.cancelActiveTask()
		return tea.Quit
	}
	if key == "ctrl+p" || key == "?" {
		w.palette.Open()
		return nil
	}
	if key == "ctrl+s" && w.cfg.OnSave != nil {
		return w.cfg.OnSave()
	}
	// Check all visible top-bar menu uppercase mnemonics (including dynamic ContextMenu!)
	if len(msg.Runes) == 1 {
		r := msg.Runes[0]
		defs, _ := w.topMenus()
		for _, d := range defs {
			if d.key == r {
				w.openMenu = d.id
				w.menuCursor = 0
				return nil
			}
		}
	}

	switch key {
	case "L":
		w.consoleMode = (w.consoleMode + 1) % 4
		w.focusMode = false
		return nil
	case "z":
		w.toggleZoom()
		return nil
	case "[":
		w.resizeFocused(SplitHorizontal, -0.05)
		return nil
	case "]":
		w.resizeFocused(SplitHorizontal, 0.05)
		return nil
	case "alt+left":
		w.resizeFocused(SplitHorizontal, -0.05)
		return nil
	case "alt+right":
		w.resizeFocused(SplitHorizontal, 0.05)
		return nil
	case "alt+up":
		w.resizeFocused(SplitVertical, -0.05)
		return nil
	case "alt+down":
		w.resizeFocused(SplitVertical, 0.05)
		return nil
	case "tab":
		w.cyclePaneFocus(1)
		return nil
	case "shift+tab":
		w.cyclePaneFocus(-1)
		return nil
	case "pgup":
		if w.consoleMode >= ConsoleDocked {
			w.logScroll += 6
			return nil
		}
	case "pgdown":
		if w.consoleMode >= ConsoleDocked {
			w.logScroll = max(0, w.logScroll-6)
			return nil
		}
	}

	// Digits 1..N navigate Flow Navigator
	if len(key) == 1 && key[0] >= '1' && key[0] <= '9' {
		idx := int(key[0] - '1')
		if idx < len(w.plugins) {
			w.activeIdx = idx
			w.zoomedPane = ""
			w.ensureFocusedPane()
			return nil
		}
	}

	// 5. Delegate to active PagePlugin
	if p := w.activePage(); p != nil {
		_, cmd := p.HandleKey(msg, w.focusedPane)
		return cmd
	}
	return nil
}

func (w *Workbench) handleDropdownKey(msg tea.KeyMsg) tea.Cmd {
	defs, _ := w.topMenus()
	key := msg.String()
	// Pressing same topbar uppercase rune closes dropdown; pressing another switches directly!
	if len(msg.Runes) == 1 {
		r := msg.Runes[0]
		for _, d := range defs {
			if d.key == r {
				if d.id == w.openMenu {
					w.openMenu = MenuNone
				} else {
					w.openMenu = d.id
					w.menuCursor = 0
				}
				return nil
			}
		}
	}
	items := w.menuItems(w.openMenu)
	switch key {
	case "esc":
		w.openMenu = MenuNone
	case "left":
		cur := 0
		for i, d := range defs {
			if d.id == w.openMenu {
				cur = i
				break
			}
		}
		w.openMenu = defs[(cur-1+len(defs))%len(defs)].id
		w.menuCursor = 0
	case "right":
		cur := 0
		for i, d := range defs {
			if d.id == w.openMenu {
				cur = i
				break
			}
		}
		w.openMenu = defs[(cur+1)%len(defs)].id
		w.menuCursor = 0
	case "up", "k":
		if w.menuCursor > 0 {
			w.menuCursor--
		} else {
			w.menuCursor = max(0, len(items)-1)
		}
	case "down", "j":
		if w.menuCursor+1 < len(items) {
			w.menuCursor++
		} else {
			w.menuCursor = 0
		}
	case "enter", " ":
		if w.menuCursor >= 0 && w.menuCursor < len(items) {
			it := items[w.menuCursor]
			w.openMenu = MenuNone
			if it.Run != nil {
				return it.Run()
			}
		}
	default:
		if len(msg.Runes) == 1 {
			r := msg.Runes[0]
			for _, it := range items {
				if it.Key != 0 && it.Key == r {
					w.openMenu = MenuNone
					if it.Run != nil {
						return it.Run()
					}
					return nil
				}
			}
		}
	}
	return nil
}

func (w *Workbench) handleMouse(msg tea.MouseMsg) tea.Cmd {
	if !w.mouseEnabled {
		return nil
	}
	// Global overlays intercept mouse completely
	if w.picker.Active {
		conf, sel, canc := w.picker.HandleMouse(msg, w.width, w.height)
		if canc {
			w.picker.Close()
			return nil
		}
		if conf {
			cb := w.picker.OnPick
			w.picker.Close()
			if cb != nil {
				return cb(sel)
			}
		}
		return nil
	}
	if w.palette.Active {
		w.rebuildRegistry()
		items := w.reg.Filter(w.ActivePageID(), w.palette.Query, w.cfg.Loc)
		execSpec, _ := w.palette.HandleMouse(msg, w.width, w.height, items)
		if execSpec != nil && execSpec.Run != nil {
			return execSpec.Run()
		}
		return nil
	}
	if w.themeModalOpen {
		return w.handleThemeModalMouse(msg)
	}
	if w.customModalID != "" {
		if cm, ok := w.customModals[w.customModalID]; ok && cm.HandleMouse != nil {
			return cm.HandleMouse(msg, w.width, w.height)
		}
		if msg.Action == tea.MouseActionPress && msg.Button == tea.MouseButtonLeft {
			w.customModalID = ""
		}
		return nil
	}
	// Block background panes completely when active page shows a floating modal!
	if p := w.activePage(); p != nil {
		mb := w.mainBounds()
		hasModal := false
		if hm, ok := p.(interface{ HasModal() bool }); ok {
			hasModal = hm.HasModal()
		} else {
			hasModal = p.RenderModal(mb.W, mb.H) != ""
		}
		if hasModal {
			tmsg := msg
			tmsg.X = msg.X - mb.X
			tmsg.Y = msg.Y - mb.Y
			return p.HandleModalMouse(tmsg, mb.W, mb.H)
		}
	}

	// Ongoing divider drag
	if w.draggingDivID != "" {
		if msg.Action == tea.MouseActionRelease {
			w.draggingDivID = ""
			return nil
		}
		if msg.Action == tea.MouseActionMotion {
			if p := w.activePage(); p != nil {
				tree, vis := p.Layout()
				if nd := tree.FindNode(w.draggingDivID); nd != nil {
					coord := msg.X
					if nd.Axis == SplitVertical {
						coord = msg.Y
					}
					tree.SetRatioFromCoord(w.draggingDivID, coord, w.mainBounds(), vis)
				}
			}
			return nil
		}
	}

	// Top bar click
	if msg.Action == tea.MouseActionPress && msg.Button == tea.MouseButtonLeft && msg.Y == 0 {
		defs, xs := w.topMenus()
		th := w.Theme()
		for i, d := range defs {
			dw := lipgloss.Width(Mnemonic(d.label, d.key, th, false)) + 2
			if msg.X >= xs[i] && msg.X < xs[i]+dw {
				if w.openMenu == d.id {
					w.openMenu = MenuNone
				} else {
					if cur := w.activePage(); cur != nil {
						if ol, ok := cur.(interface{ OnLeave() }); ok {
							ol.OnLeave()
						}
					}
					w.openMenu = d.id
					w.menuCursor = 0
				}
				return nil
			}
		}
		w.openMenu = MenuNone
		return nil
	}

	// Open dropdown click
	if w.openMenu != MenuNone && msg.Action == tea.MouseActionPress && msg.Button == tea.MouseButtonLeft {
		box, x := w.renderDropdown(w.openMenu)
		lines := strings.Split(box, "\n")
		boxW := lipgloss.Width(lines[0])
		if msg.X >= x && msg.X < x+boxW && msg.Y >= 1 && msg.Y < 1+len(lines) {
			idx := msg.Y - 2
			items := w.menuItems(w.openMenu)
			if idx >= 0 && idx < len(items) {
				it := items[idx]
				w.openMenu = MenuNone
				if it.Run != nil {
					return it.Run()
				}
			}
			return nil
		}
		w.openMenu = MenuNone
		return nil
	}

	// Console drawer wheel / header click
	ch := w.consoleHeight()
	if ch > 0 && msg.Y >= w.height-ch {
		if msg.Action == tea.MouseActionPress && (msg.Button == tea.MouseButtonWheelUp || msg.Button == tea.MouseButtonWheelDown) {
			if msg.Button == tea.MouseButtonWheelUp {
				w.logScroll += 2
			} else {
				w.logScroll = max(0, w.logScroll-2)
			}
			return nil
		}
		if msg.Action == tea.MouseActionPress && msg.Button == tea.MouseButtonLeft && msg.Y == w.height-ch {
			w.consoleMode = (w.consoleMode + 1) % 4
			if w.consoleMode == ConsoleHidden {
				w.consoleMode = ConsoleCollapsed
			}
			return nil
		}
		return nil
	}

	// Flow Navigator click
	nw := w.navWidth()
	if nw > 0 && msg.X < nw && msg.Y >= 2 && msg.Action == tea.MouseActionPress && msg.Button == tea.MouseButtonLeft {
		row := msg.Y - 2
		targetIdx := -1
		if row == 0 && len(w.plugins) > 0 {
			targetIdx = 0
		} else if row >= 2 && row-1 < len(w.plugins) {
			targetIdx = row - 1
		}
		if targetIdx >= 0 {
			if targetIdx != w.activeIdx {
				if cur := w.activePage(); cur != nil {
					if ol, ok := cur.(interface{ OnLeave() }); ok {
						ol.OnLeave()
					}
				}
			}
			w.activeIdx = targetIdx
			w.zoomedPane = ""
			w.ensureFocusedPane()
			return nil
		}
		return nil
	}

	// Main SplitTree: divider drag/double-click reset + pane-local dispatch
	p := w.activePage()
	if p == nil {
		return nil
	}
	mb := w.mainBounds()
	if !mb.Contains(msg.X, msg.Y) {
		return nil
	}
	tree, vis := p.Layout()
	if w.zoomedPane != "" {
		return p.HandleMouse(PaneMouseEvent{
			PaneID: w.zoomedPane,
			LocalX: msg.X - mb.X,
			LocalY: msg.Y - mb.Y,
			W:      mb.W,
			H:      mb.H,
			Msg:    msg,
		})
	}
	panes, divs := tree.Compute(mb, vis)
	if msg.Action == tea.MouseActionPress && msg.Button == tea.MouseButtonLeft {
		for _, d := range divs {
			if d.Contains(msg.X, msg.Y) {
				now := time.Now()
				if w.lastDivClickID == d.NodeID && now.Sub(w.lastDivClickAt) < 480*time.Millisecond {
					tree.ResetNode(d.NodeID)
					w.lastDivClickID = ""
					return nil
				}
				w.lastDivClickID = d.NodeID
				w.lastDivClickAt = now
				w.draggingDivID = d.NodeID
				return nil
			}
		}
	}
	for paneID, r := range panes {
		if r.Contains(msg.X, msg.Y) {
			if msg.Action == tea.MouseActionPress && msg.Button == tea.MouseButtonLeft {
				w.focusedPane = paneID
			}
			return p.HandleMouse(PaneMouseEvent{
				PaneID: paneID,
				LocalX: msg.X - r.X,
				LocalY: msg.Y - r.Y,
				W:      r.W,
				H:      r.H,
				Msg:    msg,
			})
		}
	}
	return nil
}

// View implements tea.Model.
func (w *Workbench) View() string {
	SetRenderTick(w.uiTick)
	if w.width <= 0 {
		w.width = 120
	}
	if w.height <= 0 {
		w.height = 36
	}
	th := w.Theme()

	if w.picker.Active {
		return lipgloss.NewStyle().MaxWidth(w.width).Height(w.height).Render(w.picker.View(w.width, w.height, th, w.asciiMode))
	}
	if w.palette.Active {
		w.rebuildRegistry()
		items := w.reg.Filter(w.ActivePageID(), w.palette.Query, w.cfg.Loc)
		return lipgloss.NewStyle().MaxWidth(w.width).Height(w.height).Render(w.palette.View(w.width, w.height, items, w.cfg.Loc, th, w.asciiMode))
	}
	if w.themeModalOpen {
		return lipgloss.NewStyle().MaxWidth(w.width).Height(w.height).Render(w.renderThemeModal())
	}
	if w.customModalID != "" {
		if cm, ok := w.customModals[w.customModalID]; ok && cm.Render != nil {
			return lipgloss.NewStyle().MaxWidth(w.width).Height(w.height).Render(cm.Render(w.width, w.height, th, w.asciiMode))
		}
	}

	topBar := w.renderTopBar()
	mb := w.mainBounds()
	var mainContent string
	if p := w.activePage(); p != nil {
		w.ensureFocusedPane()
		if w.zoomedPane != "" {
			mainContent = p.RenderPane(w.zoomedPane, mb.W, mb.H, true)
		} else {
			tree, vis := p.Layout()
			mainContent = tree.Compose(mb, vis, w.draggingDivID, func(paneID string, r Rect) string {
				return p.RenderPane(paneID, r.W, r.H, paneID == w.focusedPane)
			}, th, w.asciiMode)
		}
		if modal := p.RenderModal(mb.W, mb.H); modal != "" {
			mlines := strings.Split(modal, "\n")
			mw := lipgloss.Width(mlines[0])
			mainContent = PlaceOverlay(mainContent, modal, (mb.W-mw)/2, max(0, (mb.H-len(mlines))/2), mb.W, mb.H)
		}
	}

	var midRow string
	if nw := w.navWidth(); nw > 0 {
		nav := w.renderNavigator(mb.H)
		midRow = lipgloss.JoinHorizontal(lipgloss.Top, nav, mainContent)
	} else {
		midRow = mainContent
	}

	parts := []string{topBar, midRow}
	if w.consoleHeight() > 0 {
		parts = append(parts, w.renderConsole(w.width))
	}
	frame := strings.Join(parts, "\n")

	if w.openMenu != MenuNone {
		dd, x := w.renderDropdown(w.openMenu)
		if dd != "" {
			frame = PlaceOverlay(frame, dd, x, 1, w.width, w.height)
		}
	}
	return lipgloss.NewStyle().MaxWidth(w.width).Height(w.height).Render(frame)
}

func (w *Workbench) renderTopBar() string {
	th := w.Theme()
	defs, _ := w.topMenus()
	var leftParts []string
	for _, d := range defs {
		active := w.openMenu == d.id
		var seg string
		if d.context {
			txt := MnemonicWithColors(d.label, d.key, th.ContextMenuFg, th.Mnemonic, th.ContextMenuFg, th.ContextMenuFg, true)
			seg = lipgloss.NewStyle().Background(th.ContextMenuBg).Foreground(th.ContextMenuFg).Bold(true).Render(" " + txt + " ")
		} else {
			txt := Mnemonic(d.label, d.key, th, active)
			if active {
				seg = lipgloss.NewStyle().Background(th.SelectionBg).Render(" " + txt + " ")
			} else {
				seg = " " + txt + " "
			}
		}
		leftParts = append(leftParts, seg)
	}
	left := strings.Join(leftParts, "")

	var rightParts []string
	if w.navWidth() == 0 && w.activePage() != nil {
		rightParts = append(rightParts, lipgloss.NewStyle().Foreground(th.Accent).Bold(true).Render(
			fmt.Sprintf("%d %s", w.activeIdx+1, w.activePage().Title(w.cfg.Loc))))
	}
	if w.cfg.ContextBadge != nil {
		if badge := strings.TrimSpace(w.cfg.ContextBadge(th, 38)); badge != "" {
			rightParts = append(rightParts, badge)
		}
	} else if w.cfg.ContextSummary != nil {
		if cs := strings.TrimSpace(w.cfg.ContextSummary()); cs != "" {
			rightParts = append(rightParts, lipgloss.NewStyle().Foreground(th.Muted).Render(Truncate(cs, 24)))
		}
	}
	if w.busy {
		sp := spinnerFrames[w.spinnerFrame%len(spinnerFrames)]
		st := w.cfg.Loc.T(w.busyStage)
		if w.progress > 0 {
			st = fmt.Sprintf("%s %d%%", st, w.progress)
		}
		rightParts = append(rightParts, lipgloss.NewStyle().Foreground(th.Amber).Bold(true).Render(sp+" "+st))
	} else if w.lastErr != "" {
		rightParts = append(rightParts, lipgloss.NewStyle().Foreground(th.Red).Bold(true).Render("● "+w.cfg.Loc.T("status.failed")))
	} else {
		rightParts = append(rightParts, lipgloss.NewStyle().Foreground(th.Green).Bold(true).Render("● "+w.cfg.Loc.T(w.statusKey)))
	}
	sep := lipgloss.NewStyle().Foreground(th.Dim).Render(" │ ")
	right := strings.Join(rightParts, sep) + " "

	lw := lipgloss.Width(left)
	rw := lipgloss.Width(right)
	gap := w.width - lw - rw
	if gap < 1 {
		maxR := w.width - lw - 2
		if maxR > 8 {
			right = SliceColumns(right, 0, maxR) + " "
			rw = lipgloss.Width(right)
		} else {
			right = ""
			rw = 0
		}
		gap = max(0, w.width-lw-rw)
	}
	line := left + strings.Repeat(" ", gap) + right
	return lipgloss.NewStyle().Background(th.MenuBg).Width(w.width).Render(line)
}

func (w *Workbench) renderDropdown(menu MenuID) (string, int) {
	th := w.Theme()
	defs, xs := w.topMenus()
	x := 0
	for i, d := range defs {
		if d.id == menu {
			x = xs[i]
			break
		}
	}
	items := w.menuItems(menu)
	if len(items) == 0 {
		return "", x
	}
	maxW := 30
	maxCap := min(74, max(44, w.width-4))
	for _, it := range items {
		lbl := it.Label
		if it.Key != 0 {
			lbl = Mnemonic(it.Label, it.Key, th, false)
		}
		rw := 4 + lipgloss.Width(lbl)
		if it.Detail != "" {
			rw += 2 + min(34, lipgloss.Width(it.Detail))
		}
		if rw > maxW {
			maxW = rw
		}
	}
	if maxW > maxCap {
		maxW = maxCap
	}
	innerW := maxW
	var lines []string
	for i, it := range items {
		mark := "  "
		if it.Checked != nil {
			if *it.Checked {
				mark = lipgloss.NewStyle().Foreground(th.Green).Bold(true).Render("● ")
			} else {
				mark = lipgloss.NewStyle().Foreground(th.Dim).Render("○ ")
			}
		}
		lbl := it.Label
		if it.Key != 0 {
			lbl = Mnemonic(it.Label, it.Key, th, i == w.menuCursor)
		}
		det := ""
		if it.Detail != "" {
			detBudget := max(8, innerW-(2+lipgloss.Width(lbl))-2)
			if detBudget > 36 {
				detBudget = 36
			}
			dTxt := it.Detail
			if lipgloss.Width(dTxt) > detBudget {
				if i == w.menuCursor {
					dTxt = Marquee(dTxt, detBudget, w.uiTick)
				} else {
					dTxt = Truncate(dTxt, detBudget)
				}
			}
			det = lipgloss.NewStyle().Foreground(th.Muted).Render(dTxt)
		}
		gap := innerW - (2 + lipgloss.Width(lbl)) - lipgloss.Width(det)
		if gap < 1 {
			gap = 1
		}
		row := mark + lbl + strings.Repeat(" ", gap) + det
		if i == w.menuCursor {
			row = lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Render(PadRight(SliceColumns(row, 0, innerW), innerW))
		} else {
			row = PadRight(SliceColumns(row, 0, innerW), innerW)
		}
		lines = append(lines, row)
	}
	boxW := innerW + 4
	if x+boxW > w.width {
		x = max(0, w.width-boxW)
	}
	return TitledBox("", "", strings.Join(lines, "\n"), boxW, len(lines)+2, true, th, w.asciiMode), x
}

func (w *Workbench) renderNavigator(height int) string {
	th := w.Theme()
	nw := w.navWidth()
	if nw == 0 {
		return ""
	}
	innerW := nw - 4
	divCh := "─"
	if w.asciiMode {
		divCh = "-"
	}
	var lines []string
	for i, p := range w.plugins {
		active := i == w.activeIdx
		ptr := "  "
		if active {
			ptr = lipgloss.NewStyle().Foreground(th.Accent).Bold(true).Render("▸ ")
		}
		num := lipgloss.NewStyle().Foreground(th.Dim).Render(fmt.Sprintf("%d ", i+1))
		name := p.Title(w.cfg.Loc)
		if active {
			name = lipgloss.NewStyle().Foreground(th.Accent).Bold(true).Render(name)
		} else {
			name = lipgloss.NewStyle().Foreground(th.Text).Render(name)
		}
		badge := ""
		if i > 0 {
			badge = statusGlyph(p.Status(), th)
		}
		left := ptr + num + name
		gap := max(1, innerW-lipgloss.Width(left)-lipgloss.Width(badge))
		row := left + strings.Repeat(" ", gap) + badge
		if active {
			row = lipgloss.NewStyle().Background(th.SelectionBg).Render(PadRight(SliceColumns(row, 0, innerW), innerW))
		}
		lines = append(lines, row)
		if i == 0 {
			lines = append(lines, lipgloss.NewStyle().Foreground(th.Dim).Render(strings.Repeat(divCh, innerW)))
		}
	}

	avail := height - 2
	for len(lines) < avail-3 {
		lines = append(lines, "")
	}
	if len(lines) <= avail-3 {
		lines = append(lines, lipgloss.NewStyle().Foreground(th.Dim).Render(strings.Repeat(divCh, innerW)))
		if w.cfg.TargetLabel != nil {
			lines = append(lines, lipgloss.NewStyle().Foreground(th.Muted).Render(Truncate("tgt: "+w.cfg.TargetLabel(), innerW)))
		}
		lines = append(lines, lipgloss.NewStyle().Foreground(th.Dim).Render(Truncate(w.Theme().Name, innerW)))
	}
	return TitledBox(w.cfg.Loc.T("nav.title"), "", strings.Join(lines, "\n"), nw, height, false, th, w.asciiMode)
}

func (w *Workbench) renderConsole(width int) string {
	th := w.Theme()
	ch := w.consoleHeight()
	if ch == 0 {
		return ""
	}
	if w.consoleMode == ConsoleCollapsed {
		toggle := lipgloss.NewStyle().Foreground(th.Muted).Render("▸ ") + Mnemonic(w.cfg.Loc.T("console.title"), 'L', th, false)
		summary := lipgloss.NewStyle().Foreground(th.Dim).Render(w.cfg.Loc.T("console.ready"))
		if w.busy {
			sp := spinnerFrames[w.spinnerFrame%len(spinnerFrames)]
			summary = lipgloss.NewStyle().Foreground(th.Amber).Bold(true).Render(fmt.Sprintf("%s [%3d%%] %s", sp, w.progress, w.cfg.Loc.T(w.busyStage)))
		} else if w.lastErr != "" {
			summary = lipgloss.NewStyle().Foreground(th.Red).Render(Truncate(w.lastErr, max(16, width-50)))
		} else if len(w.logs) > 0 {
			summary = lipgloss.NewStyle().Foreground(th.Muted).Render(Truncate(w.logs[len(w.logs)-1], max(16, width-50)))
		}
		left := " " + toggle + "  " + summary
		hint := lipgloss.NewStyle().Foreground(th.Dim).Render(w.cfg.Loc.TFallback("console.hint_nav", "↑↓/jk  Tab  z  ? Help")) + " "
		gap := width - lipgloss.Width(left) - lipgloss.Width(hint)
		if gap < 1 {
			hint = ""
			gap = max(0, width-lipgloss.Width(left))
		}
		line := left + strings.Repeat(" ", gap) + hint
		return lipgloss.NewStyle().Background(th.MenuBg).Width(width).Render(SliceColumns(line, 0, width))
	}

	innerW := width - 4
	bodyH := ch - 2
	var wrapped []string
	for _, l := range w.logs {
		wrapped = append(wrapped, WrapDisplay(l, innerW)...)
	}
	var lines []string
	if w.busy || w.progress > 0 {
		barW := min(36, max(12, innerW-22))
		bar := GradientBar(float64(w.progress)/100.0, barW, true, th, w.asciiMode)
		lines = append(lines, fmt.Sprintf("%s [%s] %3d%%", lipgloss.NewStyle().Foreground(th.Muted).Render(w.cfg.Loc.T("label.progress")), bar, w.progress))
		bodyH--
	}
	if bodyH < 1 {
		bodyH = 1
	}
	total := len(wrapped)
	maxScroll := max(0, total-bodyH)
	scroll := min(max(0, w.logScroll), maxScroll)
	end := total - scroll
	start := max(0, end-bodyH)
	if total == 0 {
		lines = append(lines, lipgloss.NewStyle().Foreground(th.Dim).Render(w.cfg.Loc.T("console.empty")))
	} else {
		for _, ln := range wrapped[start:end] {
			switch {
			case strings.Contains(ln, "✗") || strings.Contains(ln, "ERROR") || strings.Contains(ln, "Error") || strings.Contains(ln, "failed"):
				lines = append(lines, lipgloss.NewStyle().Foreground(th.Red).Render(ln))
			case strings.Contains(ln, "WARN") || strings.Contains(ln, "⚠"):
				lines = append(lines, lipgloss.NewStyle().Foreground(th.Amber).Render(ln))
			default:
				lines = append(lines, lipgloss.NewStyle().Foreground(th.Text).Render(ln))
			}
		}
	}
	title := "▾ " + Mnemonic(w.cfg.Loc.T("console.title"), 'L', th, false)
	meta := fmt.Sprintf("%d lines", total)
	if maxScroll > 0 {
		meta = fmt.Sprintf("%d-%d/%d", start+1, end, total)
	}
	return TitledBox(title, meta, strings.Join(lines, "\n"), width, ch, w.busy, th, w.asciiMode)
}

func (w *Workbench) themeModalLayout() (mx, my, mw, mh int, rowToTheme []int) {
	themes := Themes()
	mw = min(56, max(38, w.width-8))
	lastCat := ""
	row := 0
	for i, t := range themes {
		if t.Category != lastCat {
			lastCat = t.Category
			if row > 0 {
				rowToTheme = append(rowToTheme, -1)
				row++
			}
			rowToTheme = append(rowToTheme, -1)
			row++
		}
		rowToTheme = append(rowToTheme, i)
		row++
	}
	rowToTheme = append(rowToTheme, -1, -1) // blank + hint
	mh = len(rowToTheme) + 2
	mx = max(0, (w.width-mw)/2)
	my = max(0, (w.height-mh)/2)
	return
}

func (w *Workbench) handleThemeModalMouse(msg tea.MouseMsg) tea.Cmd {
	themes := Themes()
	mx, my, mw, mh, rowMap := w.themeModalLayout()
	if msg.Action == tea.MouseActionPress && (msg.Button == tea.MouseButtonWheelUp || msg.Button == tea.MouseButtonWheelDown) {
		if msg.Button == tea.MouseButtonWheelUp && w.themeCursor > 0 {
			w.themeCursor--
			w.themeIdx = w.themeCursor
		} else if msg.Button == tea.MouseButtonWheelDown && w.themeCursor+1 < len(themes) {
			w.themeCursor++
			w.themeIdx = w.themeCursor
		}
		return nil
	}
	if msg.Action != tea.MouseActionPress || msg.Button != tea.MouseButtonLeft {
		return nil
	}
	// Click outside or on top-right Esc closes & reverts
	if msg.X < mx || msg.X >= mx+mw || msg.Y < my || msg.Y >= my+mh {
		w.themeIdx = w.savedThemeIdx
		w.themeModalOpen = false
		return nil
	}
	localY := msg.Y - my
	localX := msg.X - mx
	if localY == 0 && localX >= mw-9 {
		w.themeIdx = w.savedThemeIdx
		w.themeModalOpen = false
		return nil
	}
	rowIdx := localY - 1
	if rowIdx >= 0 && rowIdx < len(rowMap) && rowMap[rowIdx] >= 0 {
		ti := rowMap[rowIdx]
		now := time.Now()
		isDouble := (ti == w.lastThemeClick && now.Sub(w.lastThemeAt) < 480*time.Millisecond)
		already := (ti == w.themeCursor)
		w.themeCursor = ti
		w.themeIdx = ti
		w.lastThemeClick = ti
		w.lastThemeAt = now
		if isDouble || already {
			w.themeModalOpen = false
		}
	}
	return nil
}

func (w *Workbench) renderThemeModal() string {
	th := w.Theme()
	themes := Themes()
	_, _, mw, mh, _ := w.themeModalLayout()
	innerW := mw - 4
	var lines []string
	lastCat := ""
	for i, t := range themes {
		if t.Category != lastCat {
			lastCat = t.Category
			if lines != nil {
				lines = append(lines, "")
			}
			lines = append(lines, lipgloss.NewStyle().Foreground(th.Muted).Bold(true).Render("— "+w.cfg.Loc.T("theme.cat."+lastCat)+" —"))
		}
		ptr := "  "
		if i == w.themeCursor {
			ptr = "▸ "
		}
		swatch := lipgloss.NewStyle().Foreground(t.Accent).Render("■") +
			lipgloss.NewStyle().Foreground(t.Secondary).Render("■") +
			lipgloss.NewStyle().Foreground(t.Mnemonic).Render("■") +
			lipgloss.NewStyle().Foreground(t.Green).Render("■")
		row := fmt.Sprintf("%s%-18s %s", ptr, t.Name, swatch)
		if i == w.themeCursor {
			row = lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(PadRight(row, innerW))
		}
		lines = append(lines, row)
	}
	lines = append(lines, "", lipgloss.NewStyle().Foreground(th.Dim).Render(w.cfg.Loc.T("theme.hint")))
	box := TitledBox(w.cfg.Loc.T("theme.title"), "Esc", strings.Join(lines, "\n"), mw, mh, true, th, w.asciiMode)
	return CenterOverlay(box, w.width, w.height)
}

func statusGlyph(st StepStatus, th Theme) string {
	switch st {
	case StatusRunning:
		return lipgloss.NewStyle().Foreground(th.Amber).Bold(true).Render("◐")
	case StatusPass:
		return lipgloss.NewStyle().Foreground(th.Green).Bold(true).Render("✓")
	case StatusWarn:
		return lipgloss.NewStyle().Foreground(th.Amber).Bold(true).Render("!")
	case StatusFail:
		return lipgloss.NewStyle().Foreground(th.Red).Bold(true).Render("✗")
	default:
		return lipgloss.NewStyle().Foreground(th.Dim).Render("○")
	}
}
