package tui

import (
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"github.com/charmbracelet/lipgloss"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/compat"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/coreclient"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/i18n"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/quantreport"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/tui/widgets"
)

// PageID identifies each step in the left Flow Navigator.
type PageID int

const (
	PageHome PageID = iota
	PageInspect
	PageQuantize
	PageCompile
	PageAnalyze
	PageVerify
	pageCount
)

// StepStatus reflects live pipeline progress in the Flow Navigator.
type StepStatus int

const (
	StatusIdle StepStatus = iota
	StatusRunning
	StatusPass
	StatusWarn
	StatusFail
)

// ConsoleMode controls the height of the bottom collapsible log drawer.
type ConsoleMode int

const (
	ConsoleHidden ConsoleMode = iota
	ConsoleCollapsed
	ConsoleDocked
	ConsoleExpanded
)

// MenuID identifies the active top-bar dropdown menu.
type MenuID int

const (
	MenuNone MenuID = iota
	MenuFile
	MenuView
	MenuTarget
	MenuHelp
)

// GlobalModal identifies full-viewport shell modals.
type GlobalModal int

const (
	ModalNone GlobalModal = iota
	ModalPathPicker
	ModalTheme
	ModalCompat
	ModalShortcuts
	ModalAbout
)

// HitRect tracks clickable regions computed deterministically during layout.
type HitRect struct {
	X, Y, W, H int
	Action     string
	Arg        int
}

func (r HitRect) contains(x, y int) bool {
	return x >= r.X && x < r.X+r.W && y >= r.Y && y < r.Y+r.H
}

// Async messages
type inspectDoneMsg struct {
	path string
	info map[string]any
	err  error
}

type compileEventMsg struct {
	ev coreclient.CoreEvent
}

type compileDoneMsg struct {
	res *coreclient.CoreEvent
	err error
}

type quantDoneMsg struct {
	res      *coreclient.CoreEvent
	report   *quantreport.Report
	profPath string
	htmlPath string
	err      error
}

type analyzeDoneMsg struct {
	bundleDir string
	res       map[string]any
	err       error
}

type verifyDoneMsg struct {
	bundleDir string
	res       map[string]any
	err       error
}

type tickMsg struct{}

// Model holds the complete state for the ANF Compiler Workbench TUI.
type Model struct {
	// Backend & localization
	client           *coreclient.Client
	schema           *coreclient.SchemaDocument
	targetIdx        int
	loc              *i18n.Bundle
	ignoreCompat     bool
	compatBundleDir  string
	compatHWManifest string
	compatReport     *compat.Report

	// Shell layout & view toggles
	width          int
	height         int
	activePage     PageID
	focusPane      int // 0 = left/primary, 1 = right/detail
	showNavigator  bool
	showDetailPane bool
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
	globalModal    GlobalModal
	modalCursor    int
	modalEdit      bool
	modalBuf       string
	picker         widgets.PathPicker
	spinnerFrame   int

	// Shared workflow context (flows automatically across Inspect -> Quantize -> Compile -> Analyze -> Verify)
	onnxPath           string
	recentPaths        []string
	outDir             string
	params             map[string]any
	stepStatus         [pageCount]StepStatus
	modelInfo          map[string]any
	compatIssues       []map[string]any
	inspectScroll      int
	quant              quantState
	compileCursor      int
	compileEdit        bool
	compileEditBuf     string
	verifyAfterCompile bool
	compileRes         map[string]any
	analysis           map[string]any
	analyzeSort        int
	analyzeCursor      int
	verifyRes          map[string]any
	verifyCursor       int

	// Task progress & console log
	busy       bool
	busyStage  string
	progress   int
	statusKey  string
	statusText string
	lastErr    string
	logs       []string
	logScroll  int
	evCh       <-chan coreclient.CoreEvent
}

func (m Model) theme() widgets.Theme {
	themes := widgets.Themes()
	if m.themeIdx < 0 || m.themeIdx >= len(themes) {
		return themes[0]
	}
	return themes[m.themeIdx]
}

func (m Model) navWidth() int {
	if !m.showNavigator || m.width < 72 {
		return 0
	}
	if m.width < 94 {
		return 17
	}
	return 19
}

func (m Model) consoleHeight() int {
	switch m.consoleMode {
	case ConsoleHidden:
		return 0
	case ConsoleCollapsed:
		return 1
	case ConsoleDocked:
		if m.height < 20 {
			return 5
		}
		return 7
	case ConsoleExpanded:
		h := (m.height * 45) / 100
		if h < 10 {
			h = 10
		}
		if h > m.height-8 {
			h = m.height - 8
		}
		return h
	default:
		return 1
	}
}

func (m Model) mainSize() (w, h int) {
	nw := m.navWidth()
	ch := m.consoleHeight()
	w = m.width - nw
	if w < 30 {
		w = 30
	}
	h = m.height - 1 - ch // 1 row top bar
	if h < 8 {
		h = 8
	}
	return w, h
}

func (m *Model) appendLog(msg string) {
	ts := time.Now().Format("15:04:05")
	m.logs = append(m.logs, fmt.Sprintf("[%s] %s", ts, msg))
	if len(m.logs) > 300 {
		m.logs = m.logs[len(m.logs)-300:]
	}
}

func (m *Model) addRecent(path string) {
	path = strings.TrimSpace(path)
	if path == "" {
		return
	}
	out := []string{path}
	for _, p := range m.recentPaths {
		if p != path && len(out) < 5 {
			out = append(out, p)
		}
	}
	m.recentPaths = out
}

func (m *Model) beginTask(page PageID, stageKey string) {
	m.busy = true
	m.busyStage = stageKey
	m.statusKey = stageKey
	m.lastErr = ""
	m.progress = 0
	m.stepStatus[page] = StatusRunning
	if m.consoleMode != ConsoleExpanded {
		m.consoleMode = ConsoleDocked
	}
}

func (m *Model) finishTask(page PageID, err error, warn bool) {
	m.busy = false
	m.busyStage = ""
	m.evCh = nil
	if err != nil {
		m.stepStatus[page] = StatusFail
		m.statusKey = "status.failed"
		// Keep Console docked on failure for immediate diagnostics
		if m.consoleMode == ConsoleCollapsed || m.consoleMode == ConsoleHidden {
			m.consoleMode = ConsoleDocked
		}
		return
	}
	if warn {
		m.stepStatus[page] = StatusWarn
	} else {
		m.stepStatus[page] = StatusPass
	}
	// Auto-collapse on clean success
	if m.consoleMode == ConsoleDocked {
		m.consoleMode = ConsoleCollapsed
	}
}

func (m *Model) setONNXPath(p string) {
	cleaned := coreclient.SanitizeInputPath(p)
	if cleaned == "" {
		return
	}
	if cleaned != m.onnxPath {
		m.onnxPath = cleaned
		m.modelInfo = nil
		m.compatIssues = nil
		m.stepStatus[PageInspect] = StatusIdle
	}
	m.addRecent(cleaned)
}

func (m *Model) setOutDir(p string) {
	cleaned := coreclient.SanitizeInputPath(p)
	if cleaned == "" {
		return
	}
	follow := m.compatBundleDir == "" || m.compatBundleDir == m.outDir
	m.outDir = cleaned
	if follow {
		m.compatBundleDir = cleaned
		m.runCompatAnalysis()
	}
}

func (m *Model) currentTarget() *coreclient.TargetSchema {
	if m.schema == nil || len(m.schema.Targets) == 0 {
		return nil
	}
	if m.targetIdx < 0 || m.targetIdx >= len(m.schema.Targets) {
		m.targetIdx = 0
	}
	return &m.schema.Targets[m.targetIdx]
}

func (m *Model) resetParamsFromSchema() {
	m.params = make(map[string]any)
	t := m.currentTarget()
	if t == nil {
		return
	}
	for _, p := range t.Params {
		m.params[p.ID] = p.Default
	}
}

func (m Model) effectivePipeline() string {
	pipeline, _ := m.params["pipeline"].(string)
	if pipeline == "auto" {
		pipeline, _ = m.modelInfo["suggested_pipeline"].(string)
	}
	return pipeline
}

func (m Model) visibleParams() []coreclient.ParamSchema {
	t := m.currentTarget()
	if t == nil {
		return nil
	}
	detection := m.effectivePipeline() == "detection"
	visible := make([]coreclient.ParamSchema, 0, len(t.Params))
	for _, p := range t.Params {
		detectionOnly := p.GroupKey == "group.detection" || p.ID == "compact_heads" ||
			p.ID == "opt_concat_fuse" || p.ID == "nms_threshold"
		if detectionOnly && !detection {
			continue
		}
		if p.ID == "nms_threshold" && m.params["compact_heads"] != true {
			continue
		}
		visible = append(visible, p)
	}
	return visible
}

func (m Model) compileParams() map[string]any {
	params := make(map[string]any)
	for _, p := range m.visibleParams() {
		params[p.ID] = m.params[p.ID]
	}
	if m.verifyAfterCompile {
		params["verify"] = true
	}
	return params
}

func (m *Model) runCompatAnalysis() {
	corePath := ""
	if m.client != nil {
		corePath = m.client.CoreBin
	}
	rep := compat.Analyze(compat.AnalyzeInput{
		CoreBin:            corePath,
		Schema:             m.schema,
		BundleDir:          m.compatBundleDir,
		AllowPendingBundle: true,
		HWManifestPath:     m.compatHWManifest,
		IgnoreCompat:       m.ignoreCompat,
	})
	m.compatReport = &rep
}

func (m Model) statusGlyph(st StepStatus, th widgets.Theme) string {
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

func (m Model) pageName(p PageID) string {
	switch p {
	case PageHome:
		return m.loc.T("nav.home")
	case PageInspect:
		return m.loc.T("nav.inspect")
	case PageQuantize:
		return m.loc.T("nav.quantize")
	case PageCompile:
		return m.loc.T("nav.compile")
	case PageAnalyze:
		return m.loc.T("nav.analyze")
	case PageVerify:
		return m.loc.T("nav.verify")
	default:
		return ""
	}
}

func (m Model) shortBase(p string) string {
	p = strings.TrimSpace(p)
	if p == "" {
		return "-"
	}
	return filepath.Base(p)
}

func (m Model) st(fg lipgloss.Color, bold bool) lipgloss.Style {
	s := lipgloss.NewStyle().Foreground(fg)
	if bold {
		s = s.Bold(true)
	}
	return s
}

func isPrintableInputRune(r rune) bool {
	if r < 0x20 || r == 0x7f {
		return false
	}
	if r == '\ufeff' || r == '\u200e' || r == '\u200f' ||
		(r >= '\u202a' && r <= '\u202e') || (r >= '\u2066' && r <= '\u2069') {
		return false
	}
	return true
}

func asMap(v any) map[string]any {
	if mp, ok := v.(map[string]any); ok {
		return mp
	}
	return nil
}

func asNum(v any) float64 {
	if f, ok := v.(float64); ok {
		return f
	}
	if i, ok := v.(int); ok {
		return float64(i)
	}
	if i64, ok := v.(int64); ok {
		return float64(i64)
	}
	return 0
}

func asStr(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	if v == nil {
		return ""
	}
	return fmt.Sprint(v)
}

func extractIssues(v any) []map[string]any {
	if arr, ok := v.([]map[string]any); ok {
		return arr
	}
	raw, ok := v.([]any)
	if !ok {
		return nil
	}
	out := make([]map[string]any, 0, len(raw))
	for _, item := range raw {
		if mp, ok := item.(map[string]any); ok {
			out = append(out, mp)
		}
	}
	return out
}

func valueOrDash(s string) string {
	if strings.TrimSpace(s) == "" {
		return "-"
	}
	return s
}

func cycleString(cur string, choices []string) string {
	for i, c := range choices {
		if c == cur {
			return choices[(i+1)%len(choices)]
		}
	}
	return choices[0]
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
