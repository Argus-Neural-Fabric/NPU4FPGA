package tui

import (
	"errors"
	"fmt"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/coreclient"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/i18n"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/tui/widgets"
)

// NewModel creates a new workbench TUI state initialized from the core backend schema.
func NewModel(client *coreclient.Client, schema *coreclient.SchemaDocument, loc *i18n.Bundle, initialONNX, initialOut string) Model {
	if initialOut == "" {
		initialOut = "./bundle_out"
	}
	m := Model{
		client:          client,
		schema:          schema,
		loc:             loc,
		activePage:      PageHome,
		showNavigator:   true,
		showDetailPane:  true,
		consoleMode:     ConsoleCollapsed,
		mouseEnabled:    true,
		width:           120,
		height:          36,
		onnxPath:        initialONNX,
		outDir:          initialOut,
		params:          make(map[string]any),
		statusKey:       "status.ready",
		logs:            []string{},
		compatBundleDir: initialOut,
		quant:           newQuantState(),
	}
	if initialONNX != "" {
		m.addRecent(initialONNX)
	}
	m.resetParamsFromSchema()
	if client != nil {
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

// SetASCIIMode switches frames and charts between Unicode/Braille and pure ASCII.
func (m *Model) SetASCIIMode(ascii bool) {
	m.asciiMode = ascii
}

// SetPipelineOptions applies explicit TUI startup flags to the same parameters edited interactively.
func (m *Model) SetPipelineOptions(pipeline string, compact bool, threshold *float64) {
	m.params["pipeline"] = pipeline
	if compact {
		m.params["compact_heads"] = true
	}
	if threshold != nil {
		m.params["nms_threshold"] = *threshold
	}
}

func tickCmd() tea.Cmd {
	return tea.Tick(120*time.Millisecond, func(time.Time) tea.Msg {
		return tickMsg{}
	})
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

// Init kicks off initial model inspection when launched with --onnx.
func (m Model) Init() tea.Cmd {
	if m.client != nil && m.onnxPath != "" {
		return m.startInspect()
	}
	return nil
}

// Update handles terminal events, async backend messages, mouse, menus, modals, and page actions.
func (m Model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width = msg.Width
		m.height = msg.Height
		return m, nil

	case tickMsg:
		if m.busy {
			m.spinnerFrame++
			return m, tickCmd()
		}
		return m, nil

	case tea.MouseMsg:
		return m, m.handleMouse(msg)

	case inspectDoneMsg:
		if msg.path != "" && msg.path != m.onnxPath {
			return m, nil
		}
		m.modelInfo, m.compatIssues = nil, nil
		if msg.err != nil {
			m.lastErr = msg.err.Error()
			m.appendLog(m.loc.T("error.generic", map[string]any{"msg": msg.err.Error()}))
			m.finishTask(PageInspect, msg.err, false)
		} else {
			m.modelInfo = msg.info
			compatMap := asMap(msg.info["compatibility"])
			issues := extractIssues(compatMap["issues"])
			m.compatIssues = issues
			if len(issues) > 0 {
				m.lastErr = m.loc.T("compat.fail_count", map[string]any{"count": len(issues)})
				m.appendLog(m.lastErr)
				m.logIssues(issues)
				m.finishTask(PageInspect, nil, true)
			} else {
				m.statusKey = "status.ready"
				m.lastErr = ""
				m.appendLog(fmt.Sprintf("%s: %s (%v)", m.loc.T("label.model_info"), m.onnxPath, msg.info["node_count"]))
				m.finishTask(PageInspect, nil, false)
			}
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
		if msg.err != nil {
			var cerr *coreclient.CoreError
			if errors.As(msg.err, &cerr) {
				m.lastErr = m.loc.TFallback("diag."+cerr.Code, cerr.Message)
				if len(cerr.Issues) > 0 {
					m.compatIssues = cerr.Issues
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
			m.finishTask(PageCompile, msg.err, false)
			return m, nil
		}
		m.progress = 100
		m.statusKey = "status.done"
		m.lastErr = ""
		m.compatIssues = nil
		if m.compatBundleDir == "" {
			m.compatBundleDir = m.outDir
		}
		m.runCompatAnalysis()
		if msg.res != nil {
			m.compileRes = map[string]any{
				"analysis": msg.res.Analysis,
				"verify":   msg.res.Verify,
			}
			if msg.res.Analysis != nil {
				m.analysis = msg.res.Analysis
				m.stepStatus[PageAnalyze] = StatusPass
			}
			if msg.res.Verify != nil {
				m.verifyRes = msg.res.Verify
				if passed, _ := msg.res.Verify["passed"].(bool); passed {
					m.stepStatus[PageVerify] = StatusPass
				} else {
					m.stepStatus[PageVerify] = StatusFail
				}
				m.appendLog(m.loc.T("log.verify_summary", map[string]any{
					"ins":   msg.res.Verify["num_instructions"],
					"bytes": msg.res.Verify["physical_bytes_checked"],
					"bad":   msg.res.Verify["total_mismatches"],
				}))
			}
		}
		m.finishTask(PageCompile, nil, false)
		return m, nil

	case analyzeDoneMsg:
		if msg.err != nil {
			m.lastErr = msg.err.Error()
			m.appendLog(m.loc.T("error.generic", map[string]any{"msg": msg.err.Error()}))
			m.finishTask(PageAnalyze, msg.err, false)
			return m, nil
		}
		m.analysis = msg.res
		m.statusKey = "status.done"
		m.lastErr = ""
		m.appendLog(fmt.Sprintf("Analysis loaded: %s", msg.bundleDir))
		m.finishTask(PageAnalyze, nil, false)
		return m, nil

	case verifyDoneMsg:
		if msg.res != nil {
			m.verifyRes = msg.res
		}
		if msg.err != nil {
			m.lastErr = msg.err.Error()
			m.appendLog(m.loc.T("error.generic", map[string]any{"msg": msg.err.Error()}))
			m.finishTask(PageVerify, msg.err, false)
			return m, nil
		}
		passed, _ := msg.res["passed"].(bool)
		m.lastErr = ""
		if passed {
			m.statusKey = "status.verify_pass"
			m.finishTask(PageVerify, nil, false)
		} else {
			m.statusKey = "status.verify_fail"
			m.finishTask(PageVerify, nil, true)
		}
		return m, nil

	case tea.KeyMsg:
		// 1. Global modals block everything beneath them
		if handled, cmd := m.handleGlobalModalKey(msg); handled {
			return m, cmd
		}
		// 2. Active page modals / inline editors block global single-letter keys
		if (m.activePage == PageQuantize && m.hasQuantBlockingInput()) ||
			(m.activePage == PageCompile && m.compileEdit) {
			if m.activePage == PageQuantize {
				_, cmd := m.handleQuantizeKey(msg)
				return m, cmd
			}
			_, cmd := m.handleCompileKey(msg)
			return m, cmd
		}
		// 3. Open top-bar dropdown menu
		if handled, cmd := m.handleMenuKey(msg); handled {
			return m, cmd
		}

		// 4. Case-sensitive global keys (UPPERCASE menus, digits 1-6, L drawer, Q/Ctrl+C quit)
		switch msg.String() {
		case "ctrl+c", "Q":
			return m, tea.Quit
		case "F":
			m.openMenu = MenuFile
			m.menuCursor = 0
			return m, nil
		case "V":
			m.openMenu = MenuView
			m.menuCursor = 0
			return m, nil
		case "T":
			m.openMenu = MenuTarget
			m.menuCursor = 0
			return m, nil
		case "H":
			m.openMenu = MenuHelp
			m.menuCursor = 0
			return m, nil
		case "?":
			m.globalModal = ModalShortcuts
			return m, nil
		case "L":
			m.consoleMode = (m.consoleMode + 1) % 4
			m.focusMode = false
			return m, nil
		case "1":
			m.activePage = PageHome
			return m, nil
		case "2":
			m.activePage = PageInspect
			return m, nil
		case "3":
			m.activePage = PageQuantize
			return m, nil
		case "4":
			m.activePage = PageCompile
			return m, nil
		case "5":
			m.activePage = PageAnalyze
			return m, nil
		case "6":
			m.activePage = PageVerify
			return m, nil
		case "tab":
			m.focusPane = (m.focusPane + 1) % 2
			return m, nil
		case "shift+tab":
			m.focusPane = (m.focusPane + 1) % 2
			return m, nil
		case "pgup":
			if m.consoleMode >= ConsoleDocked {
				m.logScroll += 6
				return m, nil
			}
		case "pgdown":
			if m.consoleMode >= ConsoleDocked {
				m.logScroll = maxInt(0, m.logScroll-6)
				return m, nil
			}
		}

		// 5. Active page lowercase handlers
		switch m.activePage {
		case PageHome:
			_, cmd := m.handleHomeKey(msg)
			return m, cmd
		case PageInspect:
			_, cmd := m.handleInspectKey(msg)
			return m, cmd
		case PageQuantize:
			_, cmd := m.handleQuantizeKey(msg)
			return m, cmd
		case PageCompile:
			_, cmd := m.handleCompileKey(msg)
			return m, cmd
		case PageAnalyze:
			_, cmd := m.handleAnalyzeKey(msg)
			return m, cmd
		case PageVerify:
			_, cmd := m.handleVerifyKey(msg)
			return m, cmd
		}
	}
	return m, nil
}

// View renders the full-viewport EDA workbench frame (top bar + navigator + active page + console + overlays).
func (m Model) View() string {
	if m.width <= 0 {
		m.width = 120
	}
	if m.height <= 0 {
		m.height = 36
	}

	topBar := m.renderTopBar()
	mainW, mainH := m.mainSize()
	var mainContent string
	switch m.activePage {
	case PageHome:
		mainContent = m.renderHomePage(mainW, mainH)
	case PageInspect:
		mainContent = m.renderInspectPage(mainW, mainH)
	case PageQuantize:
		mainContent = m.renderQuantizePage(mainW, mainH)
	case PageCompile:
		mainContent = m.renderCompilePage(mainW, mainH)
	case PageAnalyze:
		mainContent = m.renderAnalyzePage(mainW, mainH)
	case PageVerify:
		mainContent = m.renderVerifyPage(mainW, mainH)
	}

	// Ensure main pane occupies exact (mainW x mainH)
	mainBox := lipgloss.NewStyle().Width(mainW).Height(mainH).Render(mainContent)
	var midRow string
	if m.navWidth() > 0 {
		nav := m.renderNavigator(mainH)
		midRow = lipgloss.JoinHorizontal(lipgloss.Top, nav, mainBox)
	} else {
		midRow = mainBox
	}

	parts := []string{topBar, midRow}
	if m.consoleHeight() > 0 {
		parts = append(parts, m.renderConsole(m.width))
	}
	frame := strings.Join(parts, "\n")

	if m.openMenu != MenuNone {
		dd, x := m.renderDropdown(m.openMenu)
		if dd != "" {
			frame = widgets.PlaceOverlay(frame, dd, x, 1, m.width, m.height)
		}
	}
	if m.globalModal != ModalNone {
		return lipgloss.NewStyle().MaxWidth(m.width).Height(m.height).Render(m.renderGlobalModal())
	}

	return lipgloss.NewStyle().MaxWidth(m.width).Height(m.height).Render(frame)
}
