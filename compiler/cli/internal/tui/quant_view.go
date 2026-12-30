package tui

import (
	"context"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/calibprep"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/coreclient"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/quantreport"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/tui/btop"
)

type quantSortMode int

const (
	qSortIndex quantSortMode = iota
	qSortSQNRAsc
	qSortClipDesc
	qSortErrDesc
)

type quantFilterMode int

const (
	qFilterAll quantFilterMode = iota
	qFilterRisk
	qFilterHigh
	qFilterOverridden
	qFilterConv
)

type quantModalKind int

const (
	qModalNone quantModalKind = iota
	qModalLayerOverride
	qModalCalibConfig
)

type layerOverrideDraft struct {
	LayerName     string
	OutName       string
	ActMethod     string // "", minmax, percentile, entropy, mse
	Percentile    string
	WeightMethod  string // "", per_channel_minmax, per_channel_mse
	FixedScale    string
	BiasCorrect   string // "", on, off
}

func (d layerOverrideDraft) isEmpty() bool {
	return d.ActMethod == "" && d.Percentile == "" && d.WeightMethod == "" && d.FixedScale == "" && d.BiasCorrect == ""
}

func (d layerOverrideDraft) toCLISpec() string {
	var kv []string
	if d.ActMethod != "" {
		kv = append(kv, "method="+d.ActMethod)
	}
	if d.Percentile != "" {
		kv = append(kv, "percentile="+d.Percentile)
	}
	if d.WeightMethod != "" {
		kv = append(kv, "weight="+d.WeightMethod)
	}
	if d.FixedScale != "" {
		kv = append(kv, "scale="+d.FixedScale)
	}
	if d.BiasCorrect != "" {
		kv = append(kv, "bias_correction="+d.BiasCorrect)
	}
	if len(kv) == 0 {
		return ""
	}
	return d.LayerName + ":" + strings.Join(kv, ",")
}

type quantDoneMsg struct {
	res      *coreclient.CoreEvent
	report   *quantreport.Report
	profPath string
	htmlPath string
	err      error
}

type quantState struct {
	outDir         string
	calibPath      string
	preset         string
	actMethod      string
	percentile     float64
	weightMethod   string
	maxSamples     int
	biasCorrection bool
	cle            bool
	sensitivity    bool
	dumpOutputs    string

	overrides  map[string]layerOverrideDraft
	report     *quantreport.Report
	prevReport *quantreport.Report
	profPath   string
	htmlPath   string

	sortMode    quantSortMode
	filterMode  quantFilterMode
	searchMode  bool
	searchQuery string
	diffMode    bool
	chartZoom   bool // narrow-terminal toggle to inspect full-width charts
	cursor      int
	scroll      int

	modal       quantModalKind
	modalCursor int
	modalEdit   bool
	modalBuf    string
	draft       layerOverrideDraft
}

func newQuantState() quantState {
	return quantState{
		outDir:       "./quant_out",
		preset:       "auto",
		actMethod:    "minmax",
		percentile:   99.99,
		weightMethod: "per_channel_minmax",
		overrides:    make(map[string]layerOverrideDraft),
	}
}

// SetQuantReport injects a QuantReport directly (used by tests or --quant-report preload).
func (m *Model) SetQuantReport(rep *quantreport.Report) {
	if m.quant.report != nil {
		m.quant.prevReport = m.quant.report
	}
	m.quant.report = rep
	m.quant.cursor = 0
	m.quant.scroll = 0
}

// SetASCIIMode switches btop charts and frames between Unicode/Braille and pure ASCII.
func (m *Model) SetASCIIMode(ascii bool) {
	m.asciiMode = ascii
}

func (m *Model) startQuantize() tea.Cmd {
	if m.onnxPath == "" {
		m.lastErr = m.loc.T("error.missing_onnx")
		return nil
	}
	if m.quant.outDir == "" {
		m.quant.outDir = "./quant_out"
	}
	if m.client == nil {
		m.lastErr = m.loc.T("error.core_not_found")
		return nil
	}
	m.busy = true
	m.lastErr = ""
	m.progress = 0
	m.statusKey = "status.quantizing"

	ch := make(chan coreclient.CoreEvent, 32)
	m.evCh = ch

	c := m.client
	onnxPath := m.onnxPath
	pipe := m.effectivePipeline()
	if pipe == "" {
		pipe = "auto"
	}
	qst := m.quant
	var ovSpecs []string
	keys := make([]string, 0, len(qst.overrides))
	for k := range qst.overrides {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		if sp := qst.overrides[k].toCLISpec(); sp != "" {
			ovSpecs = append(ovSpecs, sp)
		}
	}

	runCmd := func() tea.Msg {
		defer close(ch)
		calibArg := qst.calibPath
		cleanup := func() {}
		if calibArg != "" {
			info, ierr := c.InspectModel(context.Background(), onnxPath)
			var inShape []int64
			sugg := pipe
			if ierr == nil {
				if sp, ok := info["suggested_pipeline"].(string); ok && (sugg == "" || sugg == "auto") {
					sugg = sp
				}
				if ins, ok := info["inputs"].([]any); ok && len(ins) > 0 {
					if in0, ok := ins[0].(map[string]any); ok {
						if sh, ok := in0["shape"].([]any); ok {
							for _, d := range sh {
								if f, ok := d.(float64); ok {
									inShape = append(inShape, int64(f))
								}
							}
						}
					}
				}
			}
			pcfg, perr := calibprep.ResolvePreset(qst.preset, sugg)
			if perr != nil {
				return quantDoneMsg{err: perr}
			}
			prep, perr := calibprep.Prepare(calibArg, inShape, pcfg, qst.maxSamples)
			if perr != nil {
				return quantDoneMsg{err: perr}
			}
			cleanup = prep.Cleanup
			calibArg = prep.Path
		}
		defer cleanup()

		req := coreclient.QuantizeRequest{
			ONNXPath:        onnxPath,
			OutDir:          qst.outDir,
			Pipeline:        pipe,
			CalibPath:       calibArg,
			Method:          qst.actMethod,
			Percentile:      qst.percentile,
			WeightMethod:    qst.weightMethod,
			MaxSamples:      qst.maxSamples,
			BiasCorrection:  qst.biasCorrection,
			CLE:             qst.cle,
			Sensitivity:     qst.sensitivity,
			DumpOutputsPath: qst.dumpOutputs,
			LayerOverrides:  ovSpecs,
		}
		res, err := c.QuantizeStream(context.Background(), req, func(ev coreclient.CoreEvent) {
			select {
			case ch <- ev:
			default:
			}
		})
		if err != nil {
			return quantDoneMsg{err: err}
		}
		repPath := filepath.Join(qst.outDir, "quant_report.json")
		rep, rerr := quantreport.LoadReport(repPath)
		if rerr != nil {
			return quantDoneMsg{res: res, err: rerr}
		}
		htmlPath := filepath.Join(qst.outDir, "quant_report.html")
		_ = quantreport.WriteHTML(rep, htmlPath)
		return quantDoneMsg{
			res:      res,
			report:   rep,
			profPath: filepath.Join(qst.outDir, "quant_profile.json"),
			htmlPath: htmlPath,
		}
	}
	return tea.Batch(runCmd, waitNextEvent(ch))
}

func (m *Model) filteredQuantLayers() []quantreport.LayerMetrics {
	if m.quant.report == nil {
		return nil
	}
	q := strings.ToLower(strings.TrimSpace(m.quant.searchQuery))
	out := make([]quantreport.LayerMetrics, 0, len(m.quant.report.Layers))
	for _, l := range m.quant.report.Layers {
		if q != "" {
			if !strings.Contains(strings.ToLower(l.Name), q) &&
				!strings.Contains(strings.ToLower(l.OpType), q) &&
				!strings.Contains(strings.ToLower(l.OutName), q) {
				continue
			}
		}
		_, hasLocalOv := m.quant.overrides[l.Name]
		switch m.quant.filterMode {
		case qFilterRisk:
			if l.RiskLevel != "WARN" && l.RiskLevel != "HIGH_RISK" {
				continue
			}
		case qFilterHigh:
			if l.RiskLevel != "HIGH_RISK" {
				continue
			}
		case qFilterOverridden:
			if !l.Overridden && !hasLocalOv {
				continue
			}
		case qFilterConv:
			if l.OpType != "Conv" && l.OpType != "ConvTranspose" && l.OpType != "Gemm" {
				continue
			}
		}
		out = append(out, l)
	}
	switch m.quant.sortMode {
	case qSortSQNRAsc:
		sort.SliceStable(out, func(i, j int) bool { return out[i].SQNRdB < out[j].SQNRdB })
	case qSortClipDesc:
		sort.SliceStable(out, func(i, j int) bool { return out[i].ClipRate > out[j].ClipRate })
	case qSortErrDesc:
		sort.SliceStable(out, func(i, j int) bool { return out[i].MaxAbsErr > out[j].MaxAbsErr })
	default:
		sort.SliceStable(out, func(i, j int) bool { return out[i].OpIdx < out[j].OpIdx })
	}
	return out
}

func (m *Model) handleQuantDone(msg quantDoneMsg) {
	m.busy = false
	m.evCh = nil
	if msg.err != nil {
		m.statusKey = "status.failed"
		var cerr *coreclient.CoreError
		if errors.As(msg.err, &cerr) {
			m.lastErr = m.loc.TFallback("diag."+cerr.Code, cerr.Message)
		} else {
			m.lastErr = msg.err.Error()
		}
		m.appendLog(m.loc.T("error.generic", map[string]any{"msg": msg.err.Error()}))
		return
	}
	m.progress = 100
	if m.quant.report != nil {
		m.quant.prevReport = m.quant.report
	}
	m.quant.report = msg.report
	m.quant.profPath = msg.profPath
	m.quant.htmlPath = msg.htmlPath
	m.quant.cursor = 0
	m.quant.scroll = 0
	m.statusKey = "status.quant_done"
	m.lastErr = ""
	if msg.report != nil {
		s := msg.report.Summary
		m.appendLog(fmt.Sprintf("Quantize done (%s, %d samples): Out SQNR=%.2f dB, Cos=%.5f, Risk=%dP/%dW/%dH",
			s.ActMethod, s.CalibSamples, s.OutputSQNRdB, s.OutputCosineSim, s.PassCount, s.WarnCount, s.HighRiskCount))
	}
}

// handleQuantKey returns (handled, cmd).
func (m *Model) handleQuantKey(msg tea.KeyMsg) (bool, tea.Cmd) {
	key := msg.String()

	// 1. Floating modal key loop (blocks background navigation just like btop menus)
	if m.quant.modal != qModalNone {
		return true, m.handleQuantModalKey(msg)
	}

	// 2. Live layer search mode
	if m.quant.searchMode {
		switch key {
		case "esc":
			m.quant.searchMode = false
			m.quant.searchQuery = ""
			m.quant.cursor = 0
		case "enter":
			m.quant.searchMode = false
			m.quant.cursor = 0
		case "backspace":
			r := []rune(m.quant.searchQuery)
			if len(r) > 0 {
				m.quant.searchQuery = string(r[:len(r)-1])
				m.quant.cursor = 0
			}
		default:
			for _, r := range msg.Runes {
				if isPrintableInputRune(r) {
					m.quant.searchQuery += string(r)
					m.quant.cursor = 0
				}
			}
		}
		return true, nil
	}

	layers := m.filteredQuantLayers()
	switch key {
	case "up", "k":
		if m.quant.cursor > 0 {
			m.quant.cursor--
		}
		return true, nil
	case "down", "j":
		if m.quant.cursor+1 < len(layers) {
			m.quant.cursor++
		}
		return true, nil
	case "pgup":
		m.quant.cursor -= 8
		if m.quant.cursor < 0 {
			m.quant.cursor = 0
		}
		return true, nil
	case "pgdown":
		m.quant.cursor += 8
		if len(layers) > 0 && m.quant.cursor >= len(layers) {
			m.quant.cursor = len(layers) - 1
		}
		return true, nil
	case "s":
		m.quant.sortMode = (m.quant.sortMode + 1) % 4
		m.quant.cursor = 0
		return true, nil
	case "f":
		m.quant.filterMode = (m.quant.filterMode + 1) % 5
		m.quant.cursor = 0
		return true, nil
	case "/":
		m.quant.searchMode = true
		return true, nil
	case "d":
		m.quant.diffMode = !m.quant.diffMode
		return true, nil
	case "v":
		m.quant.chartZoom = !m.quant.chartZoom
		return true, nil
	case "o":
		m.quant.modal = qModalCalibConfig
		m.quant.modalCursor = 0
		m.quant.modalEdit = false
		return true, nil
	case "enter", " ":
		if len(layers) > 0 && m.quant.cursor < len(layers) {
			sel := layers[m.quant.cursor]
			draft, ok := m.quant.overrides[sel.Name]
			if !ok {
				draft = layerOverrideDraft{LayerName: sel.Name, OutName: sel.OutName}
			}
			m.quant.draft = draft
			m.quant.modal = qModalLayerOverride
			m.quant.modalCursor = 0
			m.quant.modalEdit = false
		}
		return true, nil
	case "r":
		if !m.busy {
			return true, m.startQuantize()
		}
		return true, nil
	case "e":
		if m.quant.report != nil {
			if m.quant.htmlPath == "" {
				m.quant.htmlPath = filepath.Join(m.quant.outDir, "quant_report.html")
			}
			_ = quantreport.WriteHTML(m.quant.report, m.quant.htmlPath)
			if m.quant.profPath == "" {
				m.quant.profPath = filepath.Join(m.quant.outDir, "quant_profile.json")
			}
			m.params["quant_profile"] = m.quant.profPath
			m.statusKey = "status.quant_exported"
			m.appendLog(fmt.Sprintf("Exported HTML -> %s & bound quant_profile -> %s", m.quant.htmlPath, m.quant.profPath))
		}
		return true, nil
	}
	return false, nil
}

func (m *Model) handleQuantModalKey(msg tea.KeyMsg) tea.Cmd {
	key := msg.String()
	if m.quant.modalEdit {
		switch key {
		case "esc":
			m.quant.modalEdit = false
			m.quant.modalBuf = ""
		case "enter":
			m.commitQuantModalEdit()
			m.quant.modalEdit = false
		case "backspace":
			r := []rune(m.quant.modalBuf)
			if len(r) > 0 {
				m.quant.modalBuf = string(r[:len(r)-1])
			}
		default:
			for _, r := range msg.Runes {
				if isPrintableInputRune(r) {
					m.quant.modalBuf += string(r)
				}
			}
		}
		return nil
	}

	maxRows := 7 // layer override modal rows
	if m.quant.modal == qModalCalibConfig {
		maxRows = 11
	}

	switch key {
	case "esc", "q":
		m.quant.modal = qModalNone
	case "up", "k":
		if m.quant.modalCursor > 0 {
			m.quant.modalCursor--
		}
	case "down", "j":
		if m.quant.modalCursor+1 < maxRows {
			m.quant.modalCursor++
		}
	case "enter", " ":
		return m.activateQuantModalRow()
	}
	return nil
}

func cycleString(cur string, choices []string) string {
	for i, c := range choices {
		if c == cur {
			return choices[(i+1)%len(choices)]
		}
	}
	return choices[0]
}

func (m *Model) activateQuantModalRow() tea.Cmd {
	if m.quant.modal == qModalLayerOverride {
		switch m.quant.modalCursor {
		case 0:
			m.quant.draft.ActMethod = cycleString(m.quant.draft.ActMethod, []string{"", "minmax", "percentile", "entropy", "mse"})
		case 1:
			m.quant.modalEdit = true
			m.quant.modalBuf = m.quant.draft.Percentile
		case 2:
			m.quant.draft.WeightMethod = cycleString(m.quant.draft.WeightMethod, []string{"", "per_channel_minmax", "per_channel_mse"})
		case 3:
			m.quant.modalEdit = true
			m.quant.modalBuf = m.quant.draft.FixedScale
		case 4:
			m.quant.draft.BiasCorrect = cycleString(m.quant.draft.BiasCorrect, []string{"", "on", "off"})
		case 5: // Save override
			if m.quant.draft.isEmpty() {
				delete(m.quant.overrides, m.quant.draft.LayerName)
			} else {
				m.quant.overrides[m.quant.draft.LayerName] = m.quant.draft
			}
			m.quant.modal = qModalNone
		case 6: // Clear override
			delete(m.quant.overrides, m.quant.draft.LayerName)
			m.quant.modal = qModalNone
		}
		return nil
	}

	// qModalCalibConfig
	switch m.quant.modalCursor {
	case 0:
		m.quant.modalEdit = true
		m.quant.modalBuf = m.quant.calibPath
	case 1:
		m.quant.preset = cycleString(m.quant.preset, []string{"auto", "yolo", "imagenet", "raw-01", "custom"})
	case 2:
		m.quant.actMethod = cycleString(m.quant.actMethod, []string{"minmax", "percentile", "entropy", "mse"})
	case 3:
		m.quant.modalEdit = true
		m.quant.modalBuf = strconv.FormatFloat(m.quant.percentile, 'f', -1, 64)
	case 4:
		m.quant.weightMethod = cycleString(m.quant.weightMethod, []string{"per_channel_minmax", "per_channel_mse"})
	case 5:
		m.quant.modalEdit = true
		m.quant.modalBuf = strconv.Itoa(m.quant.maxSamples)
	case 6:
		m.quant.biasCorrection = !m.quant.biasCorrection
	case 7:
		m.quant.cle = !m.quant.cle
	case 8:
		m.quant.sensitivity = !m.quant.sensitivity
	case 9:
		m.quant.modalEdit = true
		m.quant.modalBuf = m.quant.outDir
	case 10: // Save & Run immediately
		m.quant.modal = qModalNone
		if !m.busy && m.client != nil {
			return m.startQuantize()
		}
	}
	return nil
}

func (m *Model) commitQuantModalEdit() {
	val := coreclient.SanitizeInputPath(m.quant.modalBuf)
	if m.quant.modal == qModalLayerOverride {
		switch m.quant.modalCursor {
		case 1:
			m.quant.draft.Percentile = strings.TrimSpace(val)
		case 3:
			m.quant.draft.FixedScale = strings.TrimSpace(val)
		}
		return
	}
	switch m.quant.modalCursor {
	case 0:
		m.quant.calibPath = val
	case 3:
		if f, err := strconv.ParseFloat(strings.TrimSpace(val), 64); err == nil && f > 50 && f <= 100 {
			m.quant.percentile = f
		}
	case 5:
		if n, err := strconv.Atoi(strings.TrimSpace(val)); err == nil && n >= 0 {
			m.quant.maxSamples = n
		}
	case 9:
		if val != "" {
			m.quant.outDir = val
		}
	}
}

func sortLabel(s quantSortMode) string {
	switch s {
	case qSortSQNRAsc:
		return "SQNR↑"
	case qSortClipDesc:
		return "Clip%↓"
	case qSortErrDesc:
		return "Err↓"
	default:
		return "Idx"
	}
}

func filterLabel(f quantFilterMode) string {
	switch f {
	case qFilterRisk:
		return "WARN+HIGH"
	case qFilterHigh:
		return "HIGH"
	case qFilterOverridden:
		return "OVR"
	case qFilterConv:
		return "CONV"
	default:
		return "ALL"
	}
}

func riskBadge(risk string) string {
	switch risk {
	case "HIGH_RISK":
		return errStyle.Render("HIGH")
	case "WARN":
		return warnStyle.Render("WARN")
	default:
		return okStyle.Render("PASS")
	}
}

func (m Model) renderQuantTab(outerW, availH int) string {
	if availH < 12 {
		availH = 12
	}
	// If a floating modal is open, render centered btop modal overlay
	if m.quant.modal != qModalNone {
		modalBox := m.renderQuantModal(outerW)
		return btop.CenterOverlay(modalBox, outerW, availH)
	}

	// 1. Top single-line btop telemetry strip
	strip := m.renderQuantTelemetryStrip(outerW)
	bodyH := availH - 3 // 3 rows for top strip box
	if bodyH < 8 {
		bodyH = 8
	}

	if m.quant.report == nil {
		emptyMsg := strings.Join([]string{
			"",
			headerStyle.Render(m.loc.T("quant.empty.title")),
			mutedStyle.Render(m.loc.T("quant.empty.hint")),
			"",
			fmt.Sprintf("  ONNX:   %s", valueOrDash(m.onnxPath)),
			fmt.Sprintf("  Calib:  %s (preset=%s, max=%d)", valueOrDash(m.quant.calibPath), m.quant.preset, m.quant.maxSamples),
			fmt.Sprintf("  Method: %s / %s (p=%.2f%%) · BC=%v · CLE=%v · Sens=%v",
				m.quant.actMethod, m.quant.weightMethod, m.quant.percentile,
				m.quant.biasCorrection, m.quant.cle, m.quant.sensitivity),
			fmt.Sprintf("  OutDir: %s", m.quant.outDir),
		}, "\n")
		emptyBox := btop.TitledBox(m.loc.T("quant.pane.workbench"), "[o] Config  [r] Run", emptyMsg, outerW, bodyH, btop.ColBorder, btop.ColAccent, m.asciiMode)
		return strip + "\n" + emptyBox
	}

	layers := m.filteredQuantLayers()
	if m.quant.cursor >= len(layers) && len(layers) > 0 {
		m.quant.cursor = len(layers) - 1
	}

	// 2. Responsive Bento Split: Wide (>=112) = 3-pane (Left Table + Right Upper Curve + Right Lower Hist/Inspector)
	// Narrow (<112) = Stacked or zoomed chart view (`v`)
	if outerW >= 112 {
		leftW := (outerW * 58) / 100
		rightW := outerW - leftW - 1
		tablePane := m.renderQuantLayerTable(layers, leftW, bodyH)

		topRightH := bodyH / 2
		if topRightH < 7 {
			topRightH = 7
		}
		botRightH := bodyH - topRightH
		if botRightH < 7 {
			botRightH = 7
		}
		curvePane := m.renderQuantSQNRPane(layers, rightW, topRightH)
		histPane := m.renderQuantInspectorPane(layers, rightW, botRightH)
		rightCol := lipgloss.JoinVertical(lipgloss.Left, curvePane, histPane)
		return strip + "\n" + lipgloss.JoinHorizontal(lipgloss.Top, tablePane, " ", rightCol)
	}

	// Narrow terminal (80x24+): toggle between table+mini-inspector or zoomed charts
	if m.quant.chartZoom {
		topH := bodyH / 2
		botH := bodyH - topH
		return strip + "\n" + m.renderQuantSQNRPane(layers, outerW, topH) + "\n" + m.renderQuantInspectorPane(layers, outerW, botH)
	}
	inspH := 8
	if bodyH < 15 {
		inspH = 6
	}
	tblH := bodyH - inspH
	return strip + "\n" + m.renderQuantLayerTable(layers, outerW, tblH) + "\n" + m.renderQuantInspectorPane(layers, outerW, inspH)
}

func valueOrDash(s string) string {
	if strings.TrimSpace(s) == "" {
		return "<synthetic>"
	}
	return s
}

func (m Model) renderQuantTelemetryStrip(outerW int) string {
	innerW := outerW - 4
	modelBase := filepath.Base(m.onnxPath)
	if modelBase == "" || modelBase == "." {
		modelBase = "-"
	}
	var line string
	if m.quant.report == nil {
		line = fmt.Sprintf("%s %s │ %s %s │ %s %s │ %s %d ovr",
			mutedStyle.Render("MDL"), headerStyle.Render(modelBase),
			mutedStyle.Render("METH"), m.quant.actMethod,
			mutedStyle.Render("CALIB"), valueOrDash(filepath.Base(m.quant.calibPath)),
			mutedStyle.Render("OVR"), len(m.quant.overrides))
	} else {
		s := m.quant.report.Summary
		sqnrCol := btop.GradientColor(math.Min(1.0, math.Max(0.0, s.OutputSQNRdB/35.0)), true)
		sqnrTxt := lipgloss.NewStyle().Foreground(sqnrCol).Bold(true).Render(fmt.Sprintf("%.2fdB", s.OutputSQNRdB))
		riskTxt := fmt.Sprintf("%s/%s/%s",
			okStyle.Render(fmt.Sprintf("%dP", s.PassCount)),
			warnStyle.Render(fmt.Sprintf("%dW", s.WarnCount)),
			errStyle.Render(fmt.Sprintf("%dH", s.HighRiskCount)))
		bar := btop.GradientBar(math.Min(1.0, math.Max(0.0, s.OutputSQNRdB/40.0)), 10, true, m.asciiMode)
		line = fmt.Sprintf("%s %s │ %s %d(%s) │ %s %s │ OUT %s %s Cos %.4f │ %s",
			mutedStyle.Render("MDL"), headerStyle.Render(modelBase),
			mutedStyle.Render("CAL"), s.CalibSamples, s.ActMethod,
			mutedStyle.Render("PIPE"), s.Pipeline,
			sqnrTxt, bar, s.OutputCosineSim, riskTxt)
		if m.quant.diffMode && m.quant.prevReport != nil {
			d := s.OutputSQNRdB - m.quant.prevReport.Summary.OutputSQNRdB
			dSty := okStyle
			if d < 0 {
				dSty = errStyle
			}
			line += " │ DIFF " + dSty.Render(fmt.Sprintf("%+.2fdB", d))
		}
	}
	rightMeta := fmt.Sprintf("%s · %s", m.loc.T("quant.mode.btop"), func() string {
		if m.asciiMode {
			return "ASCII"
		}
		return "BRAILLE"
	}())
	return btop.TitledBox(m.loc.T("quant.pane.telemetry"), rightMeta, btop.Truncate(line, innerW), outerW, 3, btop.ColBorder, btop.ColCyan, m.asciiMode)
}

func (m Model) renderQuantLayerTable(layers []quantreport.LayerMetrics, width, height int) string {
	innerW := width - 4
	rowsAvail := height - 4 // border(2) + header(1) + divider(1)
	if m.quant.searchMode || m.quant.searchQuery != "" {
		rowsAvail--
	}
	if rowsAvail < 2 {
		rowsAvail = 2
	}

	// Compute scroll window keeping cursor visible
	scroll := m.quant.scroll
	if m.quant.cursor < scroll {
		scroll = m.quant.cursor
	}
	if m.quant.cursor >= scroll+rowsAvail {
		scroll = m.quant.cursor - rowsAvail + 1
	}
	if scroll < 0 {
		scroll = 0
	}

	var diffMap map[string]quantreport.LayerDiff
	if m.quant.diffMode && m.quant.prevReport != nil && m.quant.report != nil {
		dr := quantreport.CompareReports(m.quant.prevReport, m.quant.report, "prev", "cur")
		diffMap = make(map[string]quantreport.LayerDiff, len(dr.Layers))
		for _, dl := range dr.Layers {
			diffMap[dl.Name] = dl
		}
	}

	var lines []string
	if m.quant.searchMode || m.quant.searchQuery != "" {
		cur := ""
		if m.quant.searchMode {
			cur = "█"
		}
		lines = append(lines, headerStyle.Render("/")+" "+m.quant.searchQuery+cur)
	}

	nameW := innerW - 44
	if nameW < 12 {
		nameW = 12
	}
	if m.quant.diffMode && diffMap != nil {
		hdr := fmt.Sprintf("  %-3s %-*s %7s %7s %7s %-4s", "#", nameW, "Layer", "Base", "Cur", "ΔSQNR", "Risk")
		lines = append(lines, mutedStyle.Render(btop.Truncate(hdr, innerW)))
	} else {
		hdr := fmt.Sprintf("  %-3s %-*s %-6s %6s %6s %6s %-4s", "#", nameW, "Layer", "Op", "SQNR", "Cos", "Clip%", "Risk")
		lines = append(lines, mutedStyle.Render(btop.Truncate(hdr, innerW)))
	}
	divChar := "─"
	if m.asciiMode {
		divChar = "-"
	}
	lines = append(lines, dimStyle.Render(strings.Repeat(divChar, innerW)))

	end := scroll + rowsAvail
	if end > len(layers) {
		end = len(layers)
	}
	for i := scroll; i < end; i++ {
		l := layers[i]
		_, hasLocalOv := m.quant.overrides[l.Name]
		tag := ""
		if l.Overridden || hasLocalOv {
			tag = "*"
		}
		prefix := "  "
		if i == m.quant.cursor {
			prefix = "▸ "
		}
		dispName := btop.Truncate(l.Name+tag, nameW)
		var row string
		if m.quant.diffMode && diffMap != nil {
			dl := diffMap[l.Name]
			dSty := okStyle
			if dl.DeltaSQNRdB < -0.05 {
				dSty = errStyle
			} else if math.Abs(dl.DeltaSQNRdB) <= 0.05 {
				dSty = mutedStyle
			}
			row = fmt.Sprintf("%s%-3d %s %7.2f %7.2f %s %s",
				prefix, l.OpIdx, btop.PadRight(dispName, nameW),
				dl.BaseSQNRdB, dl.CurSQNRdB, dSty.Render(fmt.Sprintf("%+7.2f", dl.DeltaSQNRdB)),
				riskBadge(l.RiskLevel))
		} else {
			sqCol := btop.GradientColor(math.Min(1.0, math.Max(0.0, l.SQNRdB/35.0)), true)
			sqTxt := lipgloss.NewStyle().Foreground(sqCol).Render(fmt.Sprintf("%6.2f", l.SQNRdB))
			row = fmt.Sprintf("%s%-3d %s %-6s %s %6.4f %5.1f%% %s",
				prefix, l.OpIdx, btop.PadRight(dispName, nameW), btop.Truncate(l.OpType, 6),
				sqTxt, l.CosineSim, l.ClipRate*100.0, riskBadge(l.RiskLevel))
		}
		if i == m.quant.cursor {
			row = lipgloss.NewStyle().Background(btop.ColSurface).Bold(true).Render(btop.PadRight(row, innerW))
		}
		lines = append(lines, row)
	}

	meta := fmt.Sprintf("s:%s f:%s (%d/%d)", sortLabel(m.quant.sortMode), filterLabel(m.quant.filterMode), len(layers), len(m.quant.report.Layers))
	title := m.loc.T("quant.pane.layers")
	if m.quant.diffMode {
		title += " [DIFF]"
	}
	return btop.TitledBox(title, meta, strings.Join(lines, "\n"), width, height, btop.ColBorder, btop.ColAccent, m.asciiMode)
}

func (m Model) renderQuantSQNRPane(filtered []quantreport.LayerMetrics, width, height int) string {
	innerW := width - 4
	chartH := height - 4 // border(2) + legend(1) + axis(1)
	if chartH < 2 {
		chartH = 2
	}
	all := m.quant.report.Layers
	vals := make([]float64, len(all))
	maxV := 40.0
	for i, l := range all {
		v := math.Max(0, math.Min(60, l.SQNRdB))
		vals[i] = v
		if v > maxV {
			maxV = math.Ceil(v/5.0) * 5.0
		}
	}
	hlIdx := -1
	if len(filtered) > 0 && m.quant.cursor < len(filtered) {
		hlIdx = filtered[m.quant.cursor].OpIdx
	}
	chart := btop.BrailleLineChart(vals, 0, maxV, innerW, chartH, hlIdx, m.asciiMode)
	axis := dimStyle.Render(fmt.Sprintf("0..%.0fdB │ mean %.1fdB │ min %.1fdB (%s)",
		maxV, m.quant.report.Summary.MeanSQNRdB, m.quant.report.Summary.MinSQNRdB,
		btop.Truncate(m.quant.report.Summary.WorstSQNRLayer, 16)))
	body := chart + "\n" + btop.Truncate(axis, innerW)
	return btop.TitledBox(m.loc.T("quant.pane.sqnr_curve"), fmt.Sprintf("L0..L%d", max(0, len(all)-1)), body, width, height, btop.ColBorder, btop.ColGreen, m.asciiMode)
}

func (m Model) renderQuantInspectorPane(filtered []quantreport.LayerMetrics, width, height int) string {
	innerW := width - 4
	if len(filtered) == 0 || m.quant.cursor >= len(filtered) {
		return btop.TitledBox(m.loc.T("quant.pane.inspector"), "", mutedStyle.Render("No layer selected"), width, height, btop.ColBorder, btop.ColAmber, m.asciiMode)
	}
	l := filtered[m.quant.cursor]
	histH := height - 6
	if histH < 2 {
		histH = 2
	}
	hist := btop.DualHistogramChart(l.FP32Hist, l.INT8Hist, innerW, histH, m.asciiMode)
	ovBadge := dimStyle.Render("default")
	if ov, ok := m.quant.overrides[l.Name]; ok && !ov.isEmpty() {
		ovBadge = warnStyle.Render("OVR:" + ov.toCLISpec())
	} else if l.Overridden {
		ovBadge = warnStyle.Render("OVERRIDDEN")
	}

	line1 := fmt.Sprintf("#%d %s (%s)  %s  %s",
		l.OpIdx, headerStyle.Render(btop.Truncate(l.Name, 22)), l.OpType, riskBadge(l.RiskLevel), ovBadge)
	line2 := fmt.Sprintf("Scale %.2e · Sh %d · MSE %.2e · MaxErr %.4f · Util %.0f%%",
		l.OutScale, l.Shift, l.MSE, l.MaxAbsErr, l.DynamicRangeUtil*100.0)
	line3 := fmt.Sprintf("%s FP32  %s INT8  %s Overlap │ Range [%.2f, %.2f] │ WP486:%d",
		lipgloss.NewStyle().Foreground(btop.ColAccent).Render("■"),
		lipgloss.NewStyle().Foreground(btop.ColAmber).Render("■"),
		lipgloss.NewStyle().Foreground(btop.ColGreen).Render("■"),
		l.HistLo, l.HistHi, l.WP486ClampedCount)
	if l.SensitivitySQNRdB != nil {
		line3 += fmt.Sprintf(" │ Sens:%.1fdB", *l.SensitivitySQNRdB)
	}

	body := strings.Join([]string{
		btop.Truncate(line1, innerW),
		btop.Truncate(line2, innerW),
		hist,
		btop.Truncate(line3, innerW),
	}, "\n")
	return btop.TitledBox(m.loc.T("quant.pane.inspector"), "[Enter] Override", body, width, height, btop.ColBorder, btop.ColAmber, m.asciiMode)
}

func (m Model) renderQuantModal(outerW int) string {
	mw := 68
	if outerW-6 < mw {
		mw = outerW - 6
	}
	if mw < 46 {
		mw = 46
	}
	innerW := mw - 4

	row := func(idx int, label, val string) string {
		prefix := "  "
		if m.quant.modalCursor == idx {
			prefix = "▸ "
		}
		if m.quant.modalCursor == idx && m.quant.modalEdit {
			val = m.quant.modalBuf + "█"
		}
		ln := prefix + btop.PadRight(label, 22) + " : " + val
		if m.quant.modalCursor == idx {
			return selectedRow.Render(btop.Truncate(ln, innerW))
		}
		return btop.Truncate(ln, innerW)
	}

	if m.quant.modal == qModalLayerOverride {
		d := m.quant.draft
		inh := func(s string) string {
			if s == "" {
				return dimStyle.Render("<inherit>")
			}
			return s
		}
		lines := []string{
			mutedStyle.Render(fmt.Sprintf("Target: %s (out=%s)", d.LayerName, d.OutName)),
			dimStyle.Render(strings.Repeat("─", innerW)),
			row(0, "Act Method", inh(d.ActMethod)),
			row(1, "Percentile (%)", inh(d.Percentile)),
			row(2, "Weight Method", inh(d.WeightMethod)),
			row(3, "Fixed Out Scale", inh(d.FixedScale)),
			row(4, "Bias Correction", inh(d.BiasCorrect)),
			dimStyle.Render(strings.Repeat("─", innerW)),
			row(5, "[Save Override]", "⏎"),
			row(6, "[Clear Override]", "⏎"),
			"",
			dimStyle.Render("↑/↓ select · Enter edit/cycle · Esc cancel · press [r] after save to re-run"),
		}
		return btop.TitledBox(m.loc.T("quant.modal.override_title"), "Esc close", strings.Join(lines, "\n"), mw, len(lines)+2, btop.ColAccent, btop.ColAccent, m.asciiMode)
	}

	// qModalCalibConfig
	boolStr := func(v bool) string {
		if v {
			return okStyle.Render("ON")
		}
		return dimStyle.Render("OFF")
	}
	lines := []string{
		row(0, "Calibration Path", valueOrDash(m.quant.calibPath)),
		row(1, "Image Preset", m.quant.preset),
		row(2, "Act Method", m.quant.actMethod),
		row(3, "Percentile (%)", strconv.FormatFloat(m.quant.percentile, 'f', -1, 64)),
		row(4, "Weight Method", m.quant.weightMethod),
		row(5, "Max Samples (0=all)", strconv.Itoa(m.quant.maxSamples)),
		row(6, "Bias Correction", boolStr(m.quant.biasCorrection)),
		row(7, "Cross-Layer Eq (CLE)", boolStr(m.quant.cle)),
		row(8, "Sensitivity Scan", boolStr(m.quant.sensitivity)),
		row(9, "Output Directory", m.quant.outDir),
		dimStyle.Render(strings.Repeat("─", innerW)),
		row(10, "[Save & Run Quantize]", "⏎"),
		"",
		dimStyle.Render("↑/↓ select · Enter edit/toggle · Esc close"),
	}
	return btop.TitledBox(m.loc.T("quant.modal.config_title"), "Esc close", strings.Join(lines, "\n"), mw, len(lines)+2, btop.ColCyan, btop.ColCyan, m.asciiMode)
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}
