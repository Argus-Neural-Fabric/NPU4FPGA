package tui

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/compat"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/coreclient"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/i18n"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/tui/btop"
)

type tabID int

const (
	tabCompile tabID = iota
	tabParams
	tabLogs
	tabAnalysis
	tabCompat
	tabQuant
)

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

// Model implements the BubbleTea SSH-friendly compiler workbench TUI.
type Model struct {
	client           *coreclient.Client
	schema           *coreclient.SchemaDocument
	targetIdx        int
	loc              *i18n.Bundle
	activeTab        tabID
	width            int
	height           int
	onnxPath         string
	outDir           string
	params           map[string]any
	cursor           int
	editing          bool
	editBuf          string
	statusKey        string
	statusText       string
	busy             bool
	progress         int
	logs             []string
	logScroll        int
	modelInfo        map[string]any
	compatIssues     []map[string]any
	analysis         map[string]any
	verifyRes        map[string]any
	lastErr          string
	evCh             <-chan coreclient.CoreEvent
	ignoreCompat     bool
	compatBundleDir  string
	compatHWManifest string
	compatReport     *compat.Report
	quant            quantState
	asciiMode        bool
}

var (
	accentColor  = lipgloss.Color("#38bdf8")
	greenColor   = lipgloss.Color("#34d399")
	amberColor   = lipgloss.Color("#fbbf24")
	redColor     = lipgloss.Color("#f87171")
	mutedColor   = lipgloss.Color("#94a3b8")
	dimColor     = lipgloss.Color("#64748b")
	borderColor  = lipgloss.Color("#334155")
	surfaceColor = lipgloss.Color("#1e293b")
	textColor    = lipgloss.Color("#e2e8f0")

	borderStyle = lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(borderColor).
			Padding(0, 1)
	heroCardStyle = lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(borderColor).
			Padding(0, 2)
	headerStyle = lipgloss.NewStyle().Bold(true).Foreground(accentColor)
	mutedStyle  = lipgloss.NewStyle().Foreground(mutedColor)
	dimStyle    = lipgloss.NewStyle().Foreground(dimColor)
	okStyle     = lipgloss.NewStyle().Foreground(greenColor).Bold(true)
	errStyle    = lipgloss.NewStyle().Foreground(redColor).Bold(true)
	warnStyle   = lipgloss.NewStyle().Foreground(amberColor).Bold(true)
	tabActive   = lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("#0f172a")).Background(accentColor).Padding(0, 2)
	tabInactive = lipgloss.NewStyle().Foreground(mutedColor).Background(surfaceColor).Padding(0, 2)
	selectedRow = lipgloss.NewStyle().Bold(true).Foreground(accentColor)
	keyCapStyle = lipgloss.NewStyle().Bold(true).Foreground(textColor).Background(surfaceColor).Padding(0, 1)
	pillBase    = lipgloss.NewStyle().Padding(0, 1).Bold(true)
)

// padDisplay pads s on the right with ASCII spaces to reach target display width (CJK-safe).
func padDisplay(s string, targetWidth int) string {
	w := lipgloss.Width(s)
	if w >= targetWidth {
		return s
	}
	return s + strings.Repeat(" ", targetWidth-w)
}

// truncateDisplay trims s to fit within maxWidth terminal cells without splitting UTF-8 runes.
func truncateDisplay(s string, maxWidth int) string {
	if maxWidth <= 0 {
		return ""
	}
	if lipgloss.Width(s) <= maxWidth {
		return s
	}
	ell := "…"
	ellW := lipgloss.Width(ell)
	if maxWidth <= ellW {
		return strings.Repeat(".", maxWidth)
	}
	var out strings.Builder
	cur := 0
	for _, r := range s {
		rw := lipgloss.Width(string(r))
		if cur+rw+ellW > maxWidth {
			break
		}
		out.WriteRune(r)
		cur += rw
	}
	out.WriteString(ell)
	return out.String()
}

// wrapDisplay wraps s into lines whose visual display width does not exceed maxWidth (CJK-safe, lossless).
func wrapDisplay(s string, maxWidth int) []string {
	if maxWidth <= 0 {
		return []string{s}
	}
	var result []string
	for _, hardLine := range strings.Split(s, "\n") {
		if lipgloss.Width(hardLine) <= maxWidth {
			result = append(result, hardLine)
			continue
		}
		var cur strings.Builder
		curW := 0
		for _, r := range hardLine {
			rw := lipgloss.Width(string(r))
			if curW > 0 && curW+rw > maxWidth {
				result = append(result, cur.String())
				cur.Reset()
				curW = 0
			}
			cur.WriteRune(r)
			curW += rw
		}
		if cur.Len() > 0 {
			result = append(result, cur.String())
		}
	}
	if len(result) == 0 {
		return []string{""}
	}
	return result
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

// NewModel creates a new TUI state initialized from the core backend schema.
func NewModel(client *coreclient.Client, schema *coreclient.SchemaDocument, loc *i18n.Bundle, initialONNX, initialOut string) Model {
	if initialOut == "" {
		initialOut = "./bundle_out"
	}
	m := Model{
		client:          client,
		schema:          schema,
		loc:             loc,
		activeTab:       tabCompile,
		width:           108,
		height:          32,
		onnxPath:        initialONNX,
		outDir:          initialOut,
		params:          make(map[string]any),
		statusKey:       "status.ready",
		logs:            []string{},
		compatBundleDir: initialOut,
		quant:           newQuantState(),
	}
	m.resetParamsFromSchema()
	if client != nil {
		if initialONNX != "" {
			m.busy = true
			m.statusKey = "status.inspecting"
		}
		m.appendLog(loc.T("log.core_found", map[string]any{"path": client.CoreBin}))
	}
	m.runCompatAnalysis()
	return m
}

// SetIgnoreCompat toggles the compatibility gate override flag and refreshes the report.
func (m *Model) SetIgnoreCompat(ignore bool) {
	m.ignoreCompat = ignore
	m.runCompatAnalysis()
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

// SetPipelineOptions applies explicit TUI startup flags to the same parameters
// that are edited interactively.
func (m *Model) SetPipelineOptions(pipeline string, compact bool, threshold *float64) {
	m.params["pipeline"] = pipeline
	if compact {
		m.params["compact_heads"] = true
	}
	if threshold != nil {
		m.params["nms_threshold"] = *threshold
	}
}

func (m Model) effectivePipeline() string {
	pipeline, _ := m.params["pipeline"].(string)
	if pipeline == "auto" {
		pipeline, _ = m.modelInfo["suggested_pipeline"].(string)
	}
	return pipeline
}

// Rendering, keyboard navigation and compile requests share the same filter.
// Keep hidden values in the editor so switching back restores prior choices.
func (m Model) visibleParams() []coreclient.ParamSchema {
	t := m.currentTarget()
	if t == nil {
		return nil
	}
	detection := m.effectivePipeline() == "detection"
	visible := make([]coreclient.ParamSchema, 0, len(t.Params))
	for _, p := range t.Params {
		// Older schemas placed the two head options in the general optimization group.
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
	return params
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

func (m *Model) appendLog(msg string) {
	ts := time.Now().Format("15:04:05")
	m.logs = append(m.logs, fmt.Sprintf("[%s] %s", ts, msg))
	if len(m.logs) > 200 {
		m.logs = m.logs[len(m.logs)-200:]
	}
}

func (m Model) Init() tea.Cmd {
	if m.client != nil && m.onnxPath != "" {
		return m.startInspect()
	}
	return nil
}

func waitNextEvent(ch <-chan coreclient.CoreEvent) tea.Cmd {
	return func() tea.Msg {
		ev, ok := <-ch
		if !ok {
			return nil
		}
		return compileEventMsg{ev: ev}
	}
}

func (m *Model) startInspect() tea.Cmd {
	if m.onnxPath == "" {
		m.lastErr = m.loc.T("error.missing_onnx")
		return nil
	}
	m.busy = true
	m.lastErr = ""
	m.statusKey = "status.inspecting"
	c := m.client
	path := m.onnxPath
	return func() tea.Msg {
		info, err := c.InspectModel(context.Background(), path)
		return inspectDoneMsg{path: path, info: info, err: err}
	}
}

func (m *Model) startCompile() tea.Cmd {
	if m.onnxPath == "" {
		m.lastErr = m.loc.T("error.missing_onnx")
		return nil
	}
	if m.outDir == "" {
		m.lastErr = m.loc.T("error.missing_out")
		return nil
	}
	t := m.currentTarget()
	targetID := ""
	if t != nil {
		targetID = t.ID
	}
	m.busy = true
	m.lastErr = ""
	m.progress = 0
	m.logScroll = 0
	m.statusKey = "status.compiling"
	m.activeTab = tabLogs
	ch := make(chan coreclient.CoreEvent, 32)
	m.evCh = ch

	req := coreclient.CompileRequest{
		Target:   targetID,
		ONNXPath: m.onnxPath,
		OutDir:   m.outDir,
		Params:   m.compileParams(),
	}
	c := m.client
	runCmd := func() tea.Msg {
		res, err := c.CompileStream(context.Background(), req, func(ev coreclient.CoreEvent) {
			select {
			case ch <- ev:
			default:
			}
		})
		close(ch)
		return compileDoneMsg{res: res, err: err}
	}
	return tea.Batch(runCmd, waitNextEvent(ch))
}

func (m Model) listLenForTab() int {
	switch m.activeTab {
	case tabCompile:
		return 3 // target, onnxPath, outDir
	case tabParams:
		return len(m.visibleParams())
	case tabCompat:
		return 4 // bundleDir, hwManifest, ignoreCompat, run button
	default:
		return 0
	}
}

func (m *Model) formatIssueLines(issue map[string]any, maxW int) (string, string) {
	idx := int(asNum(issue["node_index"]))
	opType := asStr(issue["op_type"])
	nodeName := asStr(issue["node_name"])
	if nodeName == "" {
		nodeName = asStr(issue["output"])
	}
	reasonKey := asStr(issue["reason_key"])
	hintKey := asStr(issue["hint_key"])
	detail := asStr(issue["detail"])

	reason := m.loc.TFallback(reasonKey, detail)
	hint := m.loc.TFallback(hintKey, "")

	header := fmt.Sprintf("#%d %s", idx, opType)
	if nodeName != "" {
		header += fmt.Sprintf(" (%s)", nodeName)
	}
	line1 := truncateDisplay(fmt.Sprintf("  ✗ %s — %s", header, reason), maxW)
	line2 := ""
	if hint != "" {
		line2 = truncateDisplay(fmt.Sprintf("    → %s: %s", m.loc.T("compat.hint_prefix"), hint), maxW)
	}
	return line1, line2
}

func (m *Model) logIssues(issues []map[string]any) {
	for _, it := range issues {
		l1, l2 := m.formatIssueLines(it, 1000)
		m.appendLog(strings.TrimSpace(l1))
		if l2 != "" {
			m.appendLog("  " + strings.TrimSpace(l2))
		}
	}
}

func (m Model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width = msg.Width
		m.height = msg.Height
		return m, nil

	case inspectDoneMsg:
		if msg.path != "" && msg.path != m.onnxPath {
			return m, nil
		}
		previousPipeline := m.effectivePipeline()
		m.busy = false
		m.modelInfo, m.compatIssues = nil, nil
		if msg.err != nil {
			m.statusKey = "status.failed"
			m.lastErr = msg.err.Error()
			m.appendLog(m.loc.T("error.generic", map[string]any{"msg": msg.err.Error()}))
		} else {
			m.modelInfo = msg.info
			compat := asMap(msg.info["compatibility"])
			issues := extractIssues(compat["issues"])
			m.compatIssues = issues
			if len(issues) > 0 {
				m.statusKey = "status.failed"
				m.lastErr = m.loc.T("compat.fail_count", map[string]any{"count": len(issues)})
				m.appendLog(m.lastErr)
				m.logIssues(issues)
			} else {
				m.statusKey = "status.ready"
				m.lastErr = ""
				m.appendLog(fmt.Sprintf("%s: %s (%v)", m.loc.T("label.model_info"), m.onnxPath, msg.info["node_count"]))
			}
		}
		if m.activeTab == tabParams && previousPipeline != m.effectivePipeline() {
			m.cursor = 0
			m.editing = false
		}
		return m, nil

	case compileEventMsg:
		ev := msg.ev
		if ev.Event == "progress" {
			m.progress = ev.Percent
			if ev.I18nKey != "" {
				m.appendLog(fmt.Sprintf("[%3d%%] %s", ev.Percent, m.loc.T(ev.I18nKey)))
			}
		} else if ev.Event == "error" {
			m.lastErr = m.loc.TFallback("diag."+ev.Code, ev.Message)
			m.appendLog(m.lastErr)
			if len(ev.Issues) > 0 {
				m.compatIssues = ev.Issues
				m.logIssues(ev.Issues)
			}
		}
		if m.evCh != nil {
			return m, waitNextEvent(m.evCh)
		}
		return m, nil

	case quantDoneMsg:
		m.handleQuantDone(msg)
		return m, nil

	case compileDoneMsg:
		m.busy = false
		m.evCh = nil
		if msg.err != nil {
			m.statusKey = "status.failed"
			var cerr *coreclient.CoreError
			if errors.As(msg.err, &cerr) {
				m.lastErr = m.loc.TFallback("diag."+cerr.Code, cerr.Message)
				if len(cerr.Issues) > 0 {
					m.compatIssues = cerr.Issues
					// Avoid double-logging if compileEventMsg already logged them.
					if len(m.logs) == 0 || !strings.Contains(m.logs[len(m.logs)-1], "→") {
						m.appendLog(m.lastErr)
						m.logIssues(cerr.Issues)
					}
				} else {
					m.appendLog(m.loc.T("error.generic", map[string]any{"msg": msg.err.Error()}))
				}
			} else {
				m.lastErr = msg.err.Error()
				m.appendLog(m.loc.T("error.generic", map[string]any{"msg": msg.err.Error()}))
			}
			return m, nil
		}
		m.progress = 100
		if m.compatBundleDir == "" {
			m.compatBundleDir = m.outDir
		}
		m.runCompatAnalysis()
		m.compatIssues = nil
		m.statusKey = "status.done"
		if msg.res != nil {
			m.analysis = msg.res.Analysis
			m.verifyRes = msg.res.Verify
			if msg.res.Verify != nil {
				m.appendLog(m.loc.T("log.verify_summary", map[string]any{
					"ins":   msg.res.Verify["num_instructions"],
					"bytes": msg.res.Verify["physical_bytes_checked"],
					"bad":   msg.res.Verify["total_mismatches"],
				}))
			}
		}
		m.activeTab = tabAnalysis
		return m, nil

	case tea.KeyMsg:
		key := msg.String()
		if m.editing {
			switch key {
			case "esc":
				m.editing = false
				m.editBuf = ""
			case "enter":
				oldPath := m.onnxPath
				m.commitEdit()
				m.editing = false
				if oldPath != m.onnxPath {
					m.modelInfo, m.compatIssues = nil, nil
					if m.client != nil && m.onnxPath != "" {
						cmd := m.startInspect()
						return m, cmd
					}
				}
			case "backspace":
				if len(m.editBuf) > 0 {
					r := []rune(m.editBuf)
					m.editBuf = string(r[:len(r)-1])
				}
			default:
				for _, r := range msg.Runes {
					if isPrintableInputRune(r) {
						m.editBuf += string(r)
					}
				}
			}
			return m, nil
		}

		if m.activeTab == tabQuant {
			if handled, cmd := m.handleQuantKey(msg); handled {
				return m, cmd
			}
		}

		switch key {
		case "ctrl+c", "q":
			return m, tea.Quit
		case "L", "l":
			m.loc.CycleLocale()
			return m, nil
		case "A":
			m.asciiMode = !m.asciiMode
			return m, nil
		case "tab":
			m.activeTab = (m.activeTab + 1) % 6
			m.cursor = 0
			return m, nil
		case "shift+tab":
			m.activeTab = (m.activeTab + 5) % 6
			m.cursor = 0
			return m, nil
		case "1":
			m.activeTab = tabCompile
			m.cursor = 0
		case "2":
			m.activeTab = tabParams
			m.cursor = 0
		case "3":
			m.activeTab = tabLogs
		case "4":
			m.activeTab = tabAnalysis
		case "5":
			m.activeTab = tabCompat
			m.cursor = 0
		case "6", "Q":
			m.activeTab = tabQuant
			return m, nil
		case "a":
			m.runCompatAnalysis()
			m.activeTab = tabCompat
			return m, nil
		case "up", "k":
			if m.activeTab == tabLogs {
				m.logScroll++
			} else if m.cursor > 0 {
				m.cursor--
			}
		case "down", "j":
			if m.activeTab == tabLogs {
				if m.logScroll > 0 {
					m.logScroll--
				}
			} else {
				n := m.listLenForTab()
				if m.cursor+1 < n {
					m.cursor++
				}
			}
		case "pgup":
			if m.activeTab == tabLogs {
				m.logScroll += 8
			}
		case "pgdown":
			if m.activeTab == tabLogs {
				m.logScroll -= 8
				if m.logScroll < 0 {
					m.logScroll = 0
				}
			}
		case "home":
			if m.activeTab == tabLogs {
				m.logScroll = 1 << 20 // clamped to maxScroll during render
			}
		case "end":
			if m.activeTab == tabLogs {
				m.logScroll = 0
			}
		case "enter", " ":
			m.activateSelected()
		case "i":
			if !m.busy {
				return m, m.startInspect()
			}
		case "c":
			if !m.busy {
				return m, m.startCompile()
			}
		}
	}
	return m, nil
}

func (m *Model) activateSelected() {
	if m.busy && m.activeTab == tabCompile {
		return
	}
	if m.activeTab == tabCompile {
		switch m.cursor {
		case 0:
			if m.schema != nil && len(m.schema.Targets) > 1 {
				m.targetIdx = (m.targetIdx + 1) % len(m.schema.Targets)
				m.resetParamsFromSchema()
			}
		case 1:
			m.editing = true
			m.editBuf = m.onnxPath
		case 2:
			m.editing = true
			m.editBuf = m.outDir
		}
		return
	}
	if m.activeTab == tabCompat {
		switch m.cursor {
		case 0:
			m.editing = true
			m.editBuf = m.compatBundleDir
		case 1:
			m.editing = true
			m.editBuf = m.compatHWManifest
		case 2:
			m.ignoreCompat = !m.ignoreCompat
			m.runCompatAnalysis()
		case 3:
			m.runCompatAnalysis()
		}
		return
	}
	if m.activeTab == tabParams {
		params := m.visibleParams()
		if m.cursor >= len(params) {
			return
		}
		p := params[m.cursor]
		switch p.Type {
		case "bool":
			cur, _ := m.params[p.ID].(bool)
			m.params[p.ID] = !cur
		case "enum":
			cur, _ := m.params[p.ID].(string)
			for i, ch := range p.Choices {
				if ch.Value == cur {
					m.params[p.ID] = p.Choices[(i+1)%len(p.Choices)].Value
					return
				}
			}
			if len(p.Choices) > 0 {
				m.params[p.ID] = p.Choices[0].Value
			}
		case "number", "path":
			m.editing = true
			m.editBuf = fmt.Sprint(m.params[p.ID])
			if p.ID == "nms_threshold" {
				m.editBuf = ""
			}
		}
	}
}

func (m *Model) commitEdit() {
	if m.activeTab == tabCompile {
		if m.cursor == 1 {
			m.onnxPath = coreclient.SanitizeInputPath(m.editBuf)
		} else if m.cursor == 2 {
			followOutput := m.compatBundleDir == "" || m.compatBundleDir == m.outDir
			m.outDir = coreclient.SanitizeInputPath(m.editBuf)
			if followOutput {
				m.compatBundleDir = m.outDir
				m.runCompatAnalysis()
			}
		}
		return
	}
	if m.activeTab == tabCompat {
		if m.cursor == 0 {
			m.compatBundleDir = coreclient.SanitizeInputPath(m.editBuf)
		} else if m.cursor == 1 {
			m.compatHWManifest = coreclient.SanitizeInputPath(m.editBuf)
		}
		m.runCompatAnalysis()
		return
	}
	if m.activeTab == tabParams {
		params := m.visibleParams()
		if m.cursor >= len(params) {
			return
		}
		p := params[m.cursor]
		cleaned := coreclient.SanitizeInputPath(m.editBuf)
		if p.Type == "number" {
			f, err := strconv.ParseFloat(cleaned, 64)
			if p.ID == "nms_threshold" {
				if cleaned == "" {
					return
				}
				if err != nil || !(f > 0 && f < 1) {
					m.lastErr = m.loc.T("error.nms_threshold")
					return
				}
				m.lastErr = ""
			}
			if err == nil {
				if p.Min != nil && f < *p.Min {
					f = *p.Min
				}
				if p.Max != nil && f > *p.Max {
					f = *p.Max
				}
				m.params[p.ID] = f
			}
		} else {
			m.params[p.ID] = cleaned
		}
	}
}

func (m Model) boxWidths() (outerW, innerW int) {
	w := m.width
	if w <= 0 {
		w = 108
	}
	outerW = w - 2
	if outerW < 60 {
		outerW = 60
	}
	// RoundedBorder adds 2 chars (left/right) and Padding(0,1) adds 2 chars.
	innerW = outerW - 4
	if innerW < 56 {
		innerW = 56
	}
	return outerW, innerW
}

func (m Model) compatBadgeText() (string, lipgloss.Style) {
	if m.modelInfo == nil && len(m.compatIssues) == 0 {
		return m.loc.T("compat.pending"), mutedStyle
	}
	if len(m.compatIssues) > 0 {
		return "✗ " + m.loc.T("compat.fail_count", map[string]any{"count": len(m.compatIssues)}), errStyle
	}
	return "✓ " + m.loc.T("compat.ok"), okStyle
}

func (m Model) sysCompatBadge() (string, lipgloss.Style) {
	if m.compatReport == nil || m.compatReport.Overall == compat.StatusPending {
		return "○ " + m.loc.T("compat.sys_pending"), mutedStyle
	}
	switch m.compatReport.Overall {
	case compat.StatusFail:
		return "✗ " + m.loc.T("compat.sys_fail"), errStyle
	case compat.StatusWarn:
		return "⚠ " + m.loc.T("compat.sys_warn"), warnStyle
	default:
		return "✓ " + m.loc.T("compat.sys_ok"), okStyle
	}
}

func (m Model) renderHero(outerW int) string {
	targetName := "-"
	if t := m.currentTarget(); t != nil {
		targetName = t.DisplayName
	}
	coreVer := "-"
	schemaVer := compat.CoreSchemaMin
	if m.schema != nil {
		if m.schema.CoreVersion != "" {
			coreVer = "v" + m.schema.CoreVersion
		}
		if m.schema.SchemaVersion > 0 {
			schemaVer = m.schema.SchemaVersion
		}
	}
	cliVer := "v" + compat.FrontendVersion
	langPill := pillBase.Foreground(accentColor).Background(surfaceColor).Render(
		fmt.Sprintf("L  %s", m.loc.T("app.lang_name")),
	)
	compatTxt, compatSty := m.compatBadgeText()
	sysTxt, sysSty := m.sysCompatBadge()

	// Compact single-line header for narrow or short terminals.
	if m.width < 92 || m.height < 28 || (m.activeTab == tabParams && m.height < 20+m.listLenForTab()) {
		left := headerStyle.Render(m.loc.T("app.title")) + "  " + dimStyle.Render(cliVer+" / "+coreVer) + "  " + sysSty.Render(sysTxt)
		gap := outerW - lipgloss.Width(left) - lipgloss.Width(langPill)
		if gap < 1 {
			gap = 1
		}
		return left + strings.Repeat(" ", gap) + langPill + "\n" +
			mutedStyle.Render(truncateDisplay(m.loc.T("app.subtitle"), outerW))
	}

	banner := renderASCIIBanner()
	// Right card fills remaining horizontal space cleanly alongside the 44-col ASCII banner.
	rightOuterW := outerW - bannerWidth - 3
	if rightOuterW < 40 {
		rightOuterW = 40
	}
	rightInnerW := rightOuterW - 6 // RoundedBorder (2) + Padding(0,2) (4)
	if rightInnerW < 34 {
		rightInnerW = 34
	}

	titleRow := headerStyle.Render(m.loc.T("app.title"))
	subRow := mutedStyle.Render(truncateDisplay(m.loc.T("app.subtitle"), rightInnerW))
	divider := dimStyle.Render(strings.Repeat("─", rightInnerW))
	meta1 := padDisplay(mutedStyle.Render(m.loc.T("label.hero_target")), 10) + truncateDisplay(targetName, rightInnerW-10)
	meta2 := padDisplay(mutedStyle.Render(m.loc.T("label.hero_frontend")), 10) + cliVer + " · " + mutedStyle.Render(m.loc.T("label.hero_core")) + " " + coreVer + "  " + langPill
	meta3 := padDisplay(mutedStyle.Render(m.loc.T("label.sys_compat")), 10) + sysSty.Render(truncateDisplay(sysTxt, rightInnerW-10))
	meta4 := padDisplay(mutedStyle.Render(m.loc.T("label.compat")), 10) + compatSty.Render(truncateDisplay(compatTxt, rightInnerW-10))

	cardBody := strings.Join([]string{
		titleRow,
		subRow,
		divider,
		meta1,
		meta2,
		meta3,
		meta4,
		dimStyle.Render(truncateDisplay(fmt.Sprintf("%s v%d · HW ABI %s..%s", m.loc.T("app.schema_version"), schemaVer, compat.HWAbiMin, compat.HWAbiMax), rightInnerW)),
	}, "\n")

	rightCard := heroCardStyle.Width(rightOuterW - 2).Height(11).Render(cardBody)
	return lipgloss.JoinHorizontal(lipgloss.Center, banner, "   ", rightCard)
}

func (m Model) renderFooter(outerW int) string {
	status := m.loc.T(m.statusKey)
	if m.lastErr != "" {
		budget := outerW - 12
		if budget < 20 {
			budget = 20
		}
		errMsg := m.lastErr
		if lipgloss.Width(errMsg) > budget {
			suffix := fmt.Sprintf(" (%s)", m.loc.T("label.see_logs_hint"))
			keep := budget - lipgloss.Width(suffix)
			if keep < 8 {
				status = errStyle.Render(truncateDisplay(errMsg, budget))
			} else {
				status = errStyle.Render(truncateDisplay(errMsg, keep)) + mutedStyle.Render(suffix)
			}
		} else {
			status = errStyle.Render(errMsg)
		}
	} else if m.statusKey == "status.done" {
		status = okStyle.Render(status)
	} else if m.busy {
		status = warnStyle.Render(status)
	}
	statusLine := fmt.Sprintf(" %s: %s", mutedStyle.Render(m.loc.T("label.status")), status)

	var hints []struct{ k, v string }
	if m.activeTab == tabQuant {
		hints = []struct{ k, v string }{
			{"↑/↓", m.loc.T("key.move")},
			{"Enter", "ovr"},
			{"o", "cfg"},
			{"r", "run"},
			{"s", "sort"},
			{"f", "flt"},
			{"/", "find"},
			{"d", "diff"},
			{"e", "exp"},
			{"A", "ascii"},
			{"L", m.loc.T("key.lang")},
			{"q", m.loc.T("key.quit")},
		}
	} else {
		hints = []struct{ k, v string }{
			{"Tab", m.loc.T("key.tabs")},
			{"↑/↓", m.loc.T("key.move")},
			{"Enter", m.loc.T("key.edit")},
			{"i", m.loc.T("key.inspect")},
			{"c", m.loc.T("key.compile")},
			{"6", m.loc.T("key.quant")},
			{"a", m.loc.T("key.compat")},
			{"L", m.loc.T("key.lang")},
			{"q", m.loc.T("key.quit")},
		}
	}
	var parts []string
	for _, h := range hints {
		parts = append(parts, keyCapStyle.Render(h.k)+" "+mutedStyle.Render(h.v))
	}
	bar := " " + strings.Join(parts, "  ")
	return statusLine + "\n" + truncateDisplay(bar, outerW)
}

func (m Model) View() string {
	outerW, innerW := m.boxWidths()

	tabs := []struct {
		id  tabID
		key string
	}{
		{tabCompile, "tab.compile"},
		{tabParams, "tab.params"},
		{tabLogs, "tab.logs"},
		{tabAnalysis, "tab.analysis"},
		{tabCompat, "tab.compat"},
		{tabQuant, "tab.quant"},
	}
	var tabLine []string
	for i, tb := range tabs {
		label := fmt.Sprintf("%d  %s", i+1, m.loc.T(tb.key))
		if m.activeTab == tb.id {
			tabLine = append(tabLine, tabActive.Render(label))
		} else {
			tabLine = append(tabLine, tabInactive.Render(label))
		}
	}
	tabBar := strings.Join(tabLine, " ")
	footer := m.renderFooter(outerW)

	// Quantize tab uses full-height btop Bento dashboard directly below compact tab bar
	if m.activeTab == tabQuant {
		availH := m.height - 4
		if availH < 14 {
			availH = 14
		}
		qBody := m.renderQuantTab(outerW, availH)
		frame := strings.Join([]string{tabBar, qBody, footer}, "\n")
		if m.height > 0 {
			return lipgloss.NewStyle().MaxWidth(m.width).Height(m.height).Render(frame)
		}
		return frame
	}

	hero := m.renderHero(outerW)

	var body string
	tabTitle := ""
	switch m.activeTab {
	case tabCompile:
		body = m.renderCompileTab(innerW)
		tabTitle = m.loc.T("tab.compile")
	case tabParams:
		body = m.renderParamsTab(innerW)
		tabTitle = m.loc.T("tab.params")
	case tabLogs:
		body = m.renderLogsTab(innerW)
		tabTitle = m.loc.T("tab.logs")
	case tabAnalysis:
		body = m.renderAnalysisTab(innerW)
		tabTitle = m.loc.T("tab.analysis")
	case tabCompat:
		body = m.renderCompatTab(innerW)
		tabTitle = m.loc.T("tab.compat")
	}

	// Unified btop-style titled rounded frame across all workbench tabs.
	box := btop.TitledBox(tabTitle, m.loc.T("app.lang_name"), body, outerW, 0, btop.ColBorder, btop.ColAccent, m.asciiMode)

	frame := strings.Join([]string{
		hero,
		"",
		tabBar,
		box,
		footer,
	}, "\n")

	// Clamp/pad frame cleanly to viewport height to prevent ConPTY ghosting on Windows Terminal.
	if m.height > 0 {
		return lipgloss.NewStyle().MaxWidth(m.width).Height(m.height).Render(frame)
	}
	return frame
}

func (m Model) renderRow(idx int, label, val string, innerW int) string {
	const labelW = 24
	prefix := "  "
	if m.cursor == idx {
		prefix = "▸ "
	}
	paddedLabel := padDisplay(label, labelW)
	valBudget := innerW - lipgloss.Width(prefix) - labelW - 3
	if valBudget < 10 {
		valBudget = 10
	}
	displayVal := val
	if m.cursor == idx && m.editing {
		displayVal = truncateDisplay(m.editBuf, valBudget-1) + "█"
	} else {
		displayVal = truncateDisplay(displayVal, valBudget)
	}
	if m.cursor == idx {
		return selectedRow.Render(prefix+paddedLabel) + dimStyle.Render(" : ") + displayVal
	}
	return prefix + mutedStyle.Render(paddedLabel) + dimStyle.Render(" : ") + displayVal
}

func (m Model) renderCompileTab(innerW int) string {
	var lines []string
	targetName := "-"
	if t := m.currentTarget(); t != nil {
		targetName = t.DisplayName
	}
	onnxVal := m.onnxPath
	if onnxVal == "" && !(m.cursor == 1 && m.editing) {
		onnxVal = dimStyle.Render(m.loc.T("label.placeholder_path"))
	}

	lines = append(lines, m.renderRow(0, m.loc.T("label.target"), targetName, innerW))
	lines = append(lines, m.renderRow(1, m.loc.T("label.onnx_path"), onnxVal, innerW))
	lines = append(lines, m.renderRow(2, m.loc.T("label.out_dir"), m.outDir, innerW))
	lines = append(lines, dimStyle.Render(strings.Repeat("─", innerW)))

	lines = append(lines, headerStyle.Render(m.loc.T("label.model_info")))
	if m.modelInfo == nil {
		lines = append(lines, "  "+mutedStyle.Render(m.loc.T("label.no_model")))
	} else {
		col1 := padDisplay(fmt.Sprintf("%s: %v", m.loc.T("label.nodes"), m.modelInfo["node_count"]), 22)
		col2 := padDisplay(fmt.Sprintf("%s: %v", m.loc.T("label.params_count"), m.modelInfo["parameter_count"]), 28)
		lines = append(lines, "  "+col1+col2)
		col3 := padDisplay(fmt.Sprintf("%s: %v", m.loc.T("label.opset"), m.modelInfo["opset_version"]), 22)
		col4 := fmt.Sprintf("%s: %v", m.loc.T("label.suggested_pipeline"), m.modelInfo["suggested_pipeline"])
		lines = append(lines, "  "+col3+col4)
	}

	if m.modelInfo != nil || len(m.compatIssues) > 0 {
		lines = append(lines, "")
		compatTxt, compatSty := m.compatBadgeText()
		lines = append(lines, headerStyle.Render(m.loc.T("label.compat"))+"   "+compatSty.Render(compatTxt))
		const maxShown = 6
		limit := len(m.compatIssues)
		if limit > maxShown {
			limit = maxShown
		}
		for i := 0; i < limit; i++ {
			l1, l2 := m.formatIssueLines(m.compatIssues[i], innerW)
			lines = append(lines, errStyle.Render(l1))
			if l2 != "" {
				lines = append(lines, warnStyle.Render(l2))
			}
		}
		if len(m.compatIssues) > maxShown {
			lines = append(lines, "  "+mutedStyle.Render(m.loc.T("compat.more_issues", map[string]any{
				"count": len(m.compatIssues) - maxShown,
			})))
		}
	}
	return strings.Join(lines, "\n")
}

func (m Model) renderParamsTab(innerW int) string {
	t := m.currentTarget()
	if t == nil {
		return mutedStyle.Render(m.loc.T("error.core_not_found"))
	}
	var lines []string
	for i, p := range m.visibleParams() {
		label := m.loc.TFallback(p.LabelKey, p.DefaultLabel)
		var val string
		switch p.Type {
		case "bool":
			if v, _ := m.params[p.ID].(bool); v {
				val = okStyle.Render("● " + m.loc.T("label.on"))
			} else {
				val = dimStyle.Render("○ " + m.loc.T("label.off"))
			}
		case "enum":
			cur := fmt.Sprint(m.params[p.ID])
			val = cur
			for _, ch := range p.Choices {
				if ch.Value == cur {
					val = m.loc.TFallback(ch.LabelKey, ch.Value)
					if p.ID == "pipeline" && cur == "auto" && m.effectivePipeline() != "" {
						val += " · " + m.loc.T("choice.pipeline."+m.effectivePipeline())
					}
					break
				}
			}
		default:
			val = fmt.Sprint(m.params[p.ID])
		}
		lines = append(lines, m.renderRow(i, label, val, innerW))
		if i == m.cursor {
			lines = append(lines, "    "+dimStyle.Render(truncateDisplay(m.loc.TFallback(p.DescKey, p.DefaultDesc), innerW-4)))
		}
	}
	return strings.Join(lines, "\n")
}

func (m Model) renderLogsTab(innerW int) string {
	var lines []string
	barW := innerW - 24
	if barW > 42 {
		barW = 42
	}
	if barW < 16 {
		barW = 16
	}
	filled := (m.progress * barW) / 100
	if filled > barW {
		filled = barW
	}
	bar := okStyle.Render(strings.Repeat("█", filled)) + dimStyle.Render(strings.Repeat("░", barW-filled))

	var wrapped []string
	for _, l := range m.logs {
		wrapped = append(wrapped, wrapDisplay(l, innerW)...)
	}

	maxLines := m.height - 18
	if m.width < 92 || m.height < 28 || (m.activeTab == tabParams && m.height < 20+m.listLenForTab()) {
		maxLines = m.height - 11
	}
	if maxLines < 8 {
		maxLines = 8
	}

	total := len(wrapped)
	maxScroll := total - maxLines
	if maxScroll < 0 {
		maxScroll = 0
	}
	scroll := m.logScroll
	if scroll > maxScroll {
		scroll = maxScroll
	}
	if scroll < 0 {
		scroll = 0
	}
	end := total - scroll
	start := end - maxLines
	if start < 0 {
		start = 0
	}

	header := fmt.Sprintf("%s  [%s] %3d%%", headerStyle.Render(m.loc.T("label.progress")), bar, m.progress)
	if maxScroll > 0 {
		header += "   " + dimStyle.Render(fmt.Sprintf("[%d-%d/%d · %s]", start+1, end, total, m.loc.T("label.log_scroll")))
	}
	lines = append(lines, header)
	lines = append(lines, dimStyle.Render(strings.Repeat("─", innerW)))

	if len(m.logs) == 0 {
		lines = append(lines, mutedStyle.Render(m.loc.T("log.empty")))
	} else {
		lines = append(lines, wrapped[start:end]...)
	}
	return strings.Join(lines, "\n")
}

func renderGauge(label string, used, capVal float64, innerW int) string {
	pct := 0.0
	if capVal > 0 {
		pct = used / capVal * 100.0
	}
	if pct > 100 {
		pct = 100
	}
	bar := btop.GradientBar(pct/100.0, 22, false, false)
	row := fmt.Sprintf("  %s [%s] %5.1f%% (%.1f / %.1f KiB)",
		padDisplay(label, 24), bar, pct, used/1024.0, capVal/1024.0)
	return truncateDisplay(row, innerW)
}

func (m Model) renderAnalysisTab(innerW int) string {
	if m.analysis == nil {
		return mutedStyle.Render(m.loc.T("label.no_analysis"))
	}
	var lines []string
	comp := asMap(m.analysis["compute"])
	mem := asMap(m.analysis["memory"])
	ddr := asMap(m.analysis["ddr"])
	lat := asMap(m.analysis["latency"])

	lines = append(lines, headerStyle.Render(m.loc.T("metric.section.compute")))
	lines = append(lines, truncateDisplay(fmt.Sprintf("  %s: %.2f M   %s: %.2f M   %s: %.0f",
		m.loc.T("metric.logical_macs"), asNum(comp["logical_macs"])/1e6,
		m.loc.T("metric.physical_macs"), asNum(comp["physical_macs"])/1e6,
		m.loc.T("metric.num_instructions"), asNum(comp["num_instructions"])), innerW))

	lines = append(lines, "")
	lines = append(lines, headerStyle.Render(m.loc.T("metric.section.memory")))
	lines = append(lines, renderGauge(m.loc.T("mem.act_bank0"), asNum(mem["act_bank0_peak_bytes"]), asNum(mem["act_bank0_capacity_bytes"]), innerW))
	lines = append(lines, renderGauge(m.loc.T("mem.act_bank1"), asNum(mem["act_bank1_peak_bytes"]), asNum(mem["act_bank1_capacity_bytes"]), innerW))
	lines = append(lines, renderGauge(m.loc.T("mem.wgt_ping"), asNum(mem["wgt_ping_peak_bytes"]), asNum(mem["wgt_half_capacity_bytes"]), innerW))
	lines = append(lines, renderGauge(m.loc.T("mem.wgt_pong"), asNum(mem["wgt_pong_peak_bytes"]), asNum(mem["wgt_half_capacity_bytes"]), innerW))
	lutDetail := fmt.Sprintf("%.0f / %.0f", asNum(mem["lut_pages_used"]), asNum(mem["lut_pages_capacity"]))
	if loads := asNum(mem["lut_loads"]); loads > 0 {
		lutDetail += " " + m.loc.T("metric.lut_loads_detail", map[string]any{
			"loads":  fmt.Sprintf("%.0f", loads),
			"unique": fmt.Sprintf("%.0f", asNum(mem["lut_unique"])),
		})
	}
	lines = append(lines, truncateDisplay(fmt.Sprintf("  %s: %s   %s: %.0f / %.0f",
		m.loc.T("metric.lut_pages"), lutDetail,
		m.loc.T("metric.uram_used"), asNum(mem["uram288_used"]), asNum(mem["uram288_total"])), innerW))

	lines = append(lines, "")
	lines = append(lines, headerStyle.Render(m.loc.T("metric.section.ddr")))
	lines = append(lines, truncateDisplay(fmt.Sprintf("  %s: %.2f MiB   %s: %.2f MiB   %s: %.1f",
		m.loc.T("metric.total_rd"), asNum(ddr["total_rd_bytes"])/(1024*1024),
		m.loc.T("metric.total_wr"), asNum(ddr["total_wr_bytes"])/(1024*1024),
		m.loc.T("metric.ops_per_byte"), asNum(ddr["ops_per_byte"])), innerW))

	lines = append(lines, "")
	lines = append(lines, headerStyle.Render(m.loc.T("metric.section.latency")))
	lines = append(lines, truncateDisplay(fmt.Sprintf("  %s: %.3f ms (%.1f FPS)   %s: %.3f ms (%.1f FPS)   %s: %.2fx",
		m.loc.T("metric.serial_latency"), asNum(lat["serial_ms"]), asNum(lat["serial_fps"]),
		m.loc.T("metric.overlap_latency"), asNum(lat["overlap_ms"]), asNum(lat["overlap_fps"]),
		m.loc.T("metric.speedup"), asNum(lat["speedup_vs_serial"])), innerW))

	if ops := asMap(comp["op_counts"]); len(ops) > 0 {
		keys := make([]string, 0, len(ops))
		for k := range ops {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		parts := make([]string, 0, len(keys))
		for _, k := range keys {
			parts = append(parts, fmt.Sprintf("%s=%.0f", k, asNum(ops[k])))
		}
		lines = append(lines, "  "+mutedStyle.Render(truncateDisplay(strings.Join(parts, " "), innerW-2)))
	}
	return strings.Join(lines, "\n")
}

func (m Model) renderCompatTab(innerW int) string {
	var lines []string
	lines = append(lines, headerStyle.Render(m.loc.T("about.section")))

	coreVer := "-"
	coreSchema := "-"
	bundleSchema := "-"
	isaName := fmt.Sprintf("ANF-ISA-v%d.%d", compat.ISAMajor, compat.ISAMinorMin)
	if m.schema != nil {
		if m.schema.CoreVersion != "" {
			coreVer = "v" + m.schema.CoreVersion
		}
		coreSchema = fmt.Sprintf("v%d", m.schema.SchemaVersion)
		if m.schema.BundleSchemaVersion > 0 {
			bundleSchema = fmt.Sprintf("v%d", m.schema.BundleSchemaVersion)
		} else {
			bundleSchema = "v1"
		}
		if m.schema.ISA != "" {
			isaName = m.schema.ISA
		}
	}
	coreBin := "-"
	if m.client != nil && m.client.CoreBin != "" {
		coreBin = m.client.CoreBin
	}

	kvLine := func(label, val string) string {
		const lw = 24
		return truncateDisplay("  "+mutedStyle.Render(padDisplay(label, lw))+dimStyle.Render(" : ")+val, innerW)
	}
	lines = append(lines, kvLine(m.loc.T("about.frontend"), fmt.Sprintf("v%s (git=%s, built=%s)", compat.FrontendVersion, compat.GitCommit, compat.BuildDate)))
	lines = append(lines, kvLine(m.loc.T("about.core"), coreVer))
	lines = append(lines, kvLine(m.loc.T("about.core_path"), coreBin))
	lines = append(lines, kvLine(m.loc.T("about.schema"), fmt.Sprintf("Core %s / Bundle %s", coreSchema, bundleSchema)))
	lines = append(lines, kvLine(m.loc.T("about.hw_abi"), fmt.Sprintf("v%s .. v%s", compat.HWAbiMin, compat.HWAbiMax)))
	lines = append(lines, kvLine(m.loc.T("about.isa"), isaName))
	lines = append(lines, kvLine(m.loc.T("about.platform"), fmt.Sprintf("%s/%s (%s)", runtime.GOOS, runtime.GOARCH, runtime.Version())))
	lines = append(lines, kvLine(m.loc.T("about.license"), "Apache-2.0 · THIRD_PARTY_NOTICES"))

	lines = append(lines, "")
	lines = append(lines, headerStyle.Render(m.loc.T("compat.section.manual")))
	bundleVal := m.compatBundleDir
	if bundleVal == "" && !(m.cursor == 0 && m.editing) {
		bundleVal = dimStyle.Render(m.loc.T("label.bundle_dir"))
	}
	hwVal := m.compatHWManifest
	if hwVal == "" && !(m.cursor == 1 && m.editing) {
		hwVal = dimStyle.Render(m.loc.T("label.placeholder_hw_manifest"))
	}
	ignVal := m.loc.T("label.off")
	if m.ignoreCompat {
		ignVal = warnStyle.Render(m.loc.T("label.on"))
	}
	lines = append(lines, m.renderRow(0, m.loc.T("label.bundle_dir"), bundleVal, innerW))
	lines = append(lines, m.renderRow(1, m.loc.T("label.hw_manifest"), hwVal, innerW))
	lines = append(lines, m.renderRow(2, m.loc.T("label.ignore_compat"), ignVal, innerW))
	lines = append(lines, m.renderRow(3, m.loc.T("btn.run_compat"), "⏎", innerW))

	lines = append(lines, "")
	lines = append(lines, headerStyle.Render(m.loc.T("compat.section.results")))
	if m.compatReport == nil || len(m.compatReport.Items) == 0 {
		lines = append(lines, "  "+mutedStyle.Render(m.loc.T("compat.sys_pending")))
		return strings.Join(lines, "\n")
	}
	for _, it := range m.compatReport.Items {
		var badge string
		switch it.Status {
		case compat.StatusPending:
			row := fmt.Sprintf("  [%s] %s", m.loc.T("compat.sys_pending"), m.loc.T(it.TitleKey))
			lines = append(lines, mutedStyle.Render(truncateDisplay(row, innerW)))
			continue
		case compat.StatusFail:
			badge = errStyle.Render("[FAIL]")
		case compat.StatusWarn:
			badge = warnStyle.Render("[WARN]")
		default:
			badge = okStyle.Render("[PASS]")
		}
		if it.Overridden {
			badge = warnStyle.Render("[WARN*]")
		}
		row := fmt.Sprintf("  %s %s  %s → %s", badge, m.loc.T(it.TitleKey), it.Actual, it.Expected)
		lines = append(lines, truncateDisplay(row, innerW))
		if it.SuggestionKey != "" && it.Status != compat.StatusPass {
			sug := fmt.Sprintf("         → %s: %s", m.loc.T("compat.hint_prefix"), m.loc.T(it.SuggestionKey))
			lines = append(lines, mutedStyle.Render(truncateDisplay(sug, innerW)))
		}
	}
	return strings.Join(lines, "\n")
}
