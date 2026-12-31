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
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/tui/widgets"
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
	LayerName    string
	OutName      string
	ActMethod    string
	Percentile   string
	WeightMethod string
	FixedScale   string
	BiasCorrect  string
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
	showHist    bool // false = SQNR curve, true = dual histogram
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

// SetQuantReport injects a QuantReport directly (used by tests or preload).
func (m *Model) SetQuantReport(rep *quantreport.Report) {
	if m.quant.report != nil {
		m.quant.prevReport = m.quant.report
	}
	m.quant.report = rep
	m.quant.cursor = 0
	m.quant.scroll = 0
	if rep != nil {
		if rep.Summary.HighRiskCount > 0 {
			m.stepStatus[PageQuantize] = StatusWarn
		} else {
			m.stepStatus[PageQuantize] = StatusPass
		}
	}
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
	m.beginTask(PageQuantize, "status.quantizing")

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
	return tea.Batch(runCmd, waitNextEvent(ch), tickCmd())
}

func (m *Model) handleQuantDone(msg quantDoneMsg) {
	if msg.err != nil {
		var cerr *coreclient.CoreError
		if errors.As(msg.err, &cerr) {
			m.lastErr = m.loc.TFallback("diag."+cerr.Code, cerr.Message)
		} else {
			m.lastErr = msg.err.Error()
		}
		m.appendLog(m.loc.T("error.generic", map[string]any{"msg": msg.err.Error()}))
		m.finishTask(PageQuantize, msg.err, false)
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
	warn := false
	if msg.report != nil {
		s := msg.report.Summary
		warn = s.HighRiskCount > 0
		m.appendLog(fmt.Sprintf("Quantize done (%s, %d samples): Out SQNR=%.2f dB, Cos=%.5f, Risk=%dP/%dW/%dH",
			s.ActMethod, s.CalibSamples, s.OutputSQNRdB, s.OutputCosineSim, s.PassCount, s.WarnCount, s.HighRiskCount))
	}
	m.finishTask(PageQuantize, nil, warn)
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

func (m *Model) hasQuantBlockingInput() bool {
	return m.quant.modal != qModalNone || m.quant.searchMode
}

func (m *Model) handleQuantizeKey(msg tea.KeyMsg) (bool, tea.Cmd) {
	key := msg.String()
	if m.quant.modal != qModalNone {
		return true, m.handleQuantModalKey(msg)
	}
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
		m.quant.cursor = maxInt(0, m.quant.cursor-8)
		return true, nil
	case "pgdown":
		if len(layers) > 0 {
			m.quant.cursor = minInt(len(layers)-1, m.quant.cursor+8)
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
	case "g":
		m.quant.showHist = !m.quant.showHist
		return true, nil
	case "o":
		m.quant.modal = qModalCalibConfig
		m.quant.modalCursor = 0
		m.quant.modalEdit = false
		return true, nil
	case "c":
		m.globalModal = ModalPathPicker
		m.picker.Open(m.loc.T("picker.open_calib"), "quant_calib", m.quant.calibPath, widgets.PickerAny, []string{".npy", ".npz", ".txt", ".json", ".jpg", ".png"})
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

	maxRows := 7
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
	case "p":
		if m.quant.modal == qModalCalibConfig {
			if m.quant.modalCursor == 0 {
				m.globalModal = ModalPathPicker
				m.picker.Open(m.loc.T("picker.open_calib"), "quant_calib", m.quant.calibPath, widgets.PickerAny, []string{".npy", ".npz", ".txt", ".json", ".jpg", ".png"})
			} else if m.quant.modalCursor == 9 {
				m.globalModal = ModalPathPicker
				m.picker.Open(m.loc.T("picker.open_out"), "quant_out", m.quant.outDir, widgets.PickerDir, nil)
			}
		}
	case "enter", " ":
		return m.activateQuantModalRow()
	}
	return nil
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
		case 5:
			if m.quant.draft.isEmpty() {
				delete(m.quant.overrides, m.quant.draft.LayerName)
			} else {
				m.quant.overrides[m.quant.draft.LayerName] = m.quant.draft
			}
			m.quant.modal = qModalNone
		case 6:
			delete(m.quant.overrides, m.quant.draft.LayerName)
			m.quant.modal = qModalNone
		}
		return nil
	}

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
	case 10:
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

func (m Model) riskBadge(risk string) string {
	th := m.theme()
	switch risk {
	case "HIGH_RISK":
		return m.st(th.Red, true).Render("HIGH")
	case "WARN":
		return m.st(th.Amber, true).Render("WARN")
	default:
		return m.st(th.Green, true).Render("PASS")
	}
}

func (m Model) renderQuantizePage(w, h int) string {
	th := m.theme()
	if h < 12 {
		h = 12
	}

	strip := m.renderQuantTelemetryStrip(w)
	bodyH := maxInt(8, h-3)

	var base string
	if m.quant.report == nil {
		emptyMsg := strings.Join([]string{
			"",
			m.st(th.Accent, true).Render(m.loc.T("quant.empty.title")),
			m.st(th.Muted, false).Render(m.loc.T("quant.empty.hint")),
			"",
			fmt.Sprintf("  ONNX   : %s", valueOrDash(m.onnxPath)),
			fmt.Sprintf("  Calib  : %s (preset=%s, max=%d)", func() string {
				if m.quant.calibPath == "" {
					return "<synthetic>"
				}
				return m.quant.calibPath
			}(), m.quant.preset, m.quant.maxSamples),
			fmt.Sprintf("  Method : %s / %s (p=%.2f%%) · BC=%v · CLE=%v · Sens=%v",
				m.quant.actMethod, m.quant.weightMethod, m.quant.percentile,
				m.quant.biasCorrection, m.quant.cle, m.quant.sensitivity),
			fmt.Sprintf("  OutDir : %s", m.quant.outDir),
		}, "\n")
		meta := widgets.Mnemonic(m.loc.T("action.options"), 'o', th, false) + "  " +
			widgets.Mnemonic(m.loc.T("action.calib"), 'c', th, false) + "  " +
			widgets.Mnemonic(m.loc.T("action.run"), 'r', th, false)
		base = strip + "\n" + widgets.TitledBox(m.loc.T("quant.pane.workbench"), meta, emptyMsg, w, bodyH, true, th, m.asciiMode)
	} else {
		layers := m.filteredQuantLayers()
		if m.quant.cursor >= len(layers) && len(layers) > 0 {
			m.quant.cursor = len(layers) - 1
		}
		showRight := m.showDetailPane && w >= 88
		if showRight {
			leftW := (w * 56) / 100
			rightW := w - leftW - 1
			tablePane := m.renderQuantLayerTable(layers, leftW, bodyH, m.focusPane == 0)

			topRightH := maxInt(6, minInt(9, bodyH/2))
			botRightH := maxInt(6, bodyH-topRightH)
			detailPane := m.renderQuantDetailCard(layers, rightW, topRightH, m.focusPane == 1)
			chartPane := m.renderQuantChartPane(layers, rightW, botRightH, m.focusPane == 1)
			rightCol := lipgloss.JoinVertical(lipgloss.Left, detailPane, chartPane)
			base = strip + "\n" + lipgloss.JoinHorizontal(lipgloss.Top, tablePane, " ", rightCol)
		} else {
			base = strip + "\n" + m.renderQuantLayerTable(layers, w, bodyH, true)
		}
	}

	if m.quant.modal != qModalNone {
		modal := m.renderQuantModal(w)
		return widgets.PlaceOverlay(base, modal, (w-lipgloss.Width(strings.Split(modal, "\n")[0]))/2, maxInt(1, (h-len(strings.Split(modal, "\n")))/2), w, h)
	}
	return base
}

func (m Model) renderQuantTelemetryStrip(w int) string {
	th := m.theme()
	innerW := w - 4
	actions := strings.Join([]string{
		widgets.Mnemonic(m.loc.T("action.run"), 'r', th, false),
		widgets.Mnemonic(m.loc.T("action.options"), 'o', th, false),
		widgets.Mnemonic(m.loc.T("action.calib"), 'c', th, false),
		widgets.Mnemonic(m.loc.T("action.diff"), 'd', th, m.quant.diffMode),
		widgets.Mnemonic(m.loc.T("action.export"), 'e', th, false),
	}, "  ")

	var line string
	if m.quant.report == nil {
		line = fmt.Sprintf("%s %s │ %s %s │ %s %d",
			m.st(th.Muted, false).Render("METH"), m.quant.actMethod,
			m.st(th.Muted, false).Render("CALIB"), m.shortBase(m.quant.calibPath),
			m.st(th.Muted, false).Render("OVR"), len(m.quant.overrides))
	} else {
		s := m.quant.report.Summary
		sqnrCol := widgets.GradientColor(math.Min(1.0, math.Max(0.0, s.OutputSQNRdB/35.0)), true)
		sqnrTxt := lipgloss.NewStyle().Foreground(sqnrCol).Bold(true).Render(fmt.Sprintf("%.2fdB", s.OutputSQNRdB))
		riskTxt := fmt.Sprintf("%s/%s/%s",
			m.st(th.Green, true).Render(fmt.Sprintf("%dP", s.PassCount)),
			m.st(th.Amber, true).Render(fmt.Sprintf("%dW", s.WarnCount)),
			m.st(th.Red, true).Render(fmt.Sprintf("%dH", s.HighRiskCount)))
		bar := widgets.GradientBar(math.Min(1.0, math.Max(0.0, s.OutputSQNRdB/40.0)), 8, true, th, m.asciiMode)
		line = fmt.Sprintf("CAL %d(%s) │ OUT %s %s Cos %.4f │ %s",
			s.CalibSamples, s.ActMethod, sqnrTxt, bar, s.OutputCosineSim, riskTxt)
		if m.quant.diffMode && m.quant.prevReport != nil {
			d := s.OutputSQNRdB - m.quant.prevReport.Summary.OutputSQNRdB
			dCol := th.Green
			if d < 0 {
				dCol = th.Red
			}
			line += " │ Δ " + m.st(dCol, true).Render(fmt.Sprintf("%+.2fdB", d))
		}
	}
	return widgets.TitledBox(m.loc.T("quant.pane.telemetry"), actions, widgets.SliceColumns(line, 0, innerW), w, 3, false, th, m.asciiMode)
}

func (m Model) renderQuantLayerTable(layers []quantreport.LayerMetrics, width, height int, focused bool) string {
	th := m.theme()
	innerW := width - 4
	rowsAvail := height - 4
	if m.quant.searchMode || m.quant.searchQuery != "" {
		rowsAvail--
	}
	if rowsAvail < 2 {
		rowsAvail = 2
	}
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
		lines = append(lines, m.st(th.Accent, true).Render("/")+" "+m.quant.searchQuery+cur)
	}

	nameW := maxInt(10, innerW-42)
	if m.quant.diffMode && diffMap != nil {
		hdr := fmt.Sprintf("  %-3s %-*s %7s %7s %7s %-4s", "#", nameW, "Layer", "Base", "Cur", "ΔSQNR", "Risk")
		lines = append(lines, m.st(th.Muted, false).Render(widgets.Truncate(hdr, innerW)))
	} else {
		hdr := fmt.Sprintf("  %-3s %-*s %-6s %6s %6s %6s %-4s", "#", nameW, "Layer", "Op", "SQNR", "Cos", "Clip%", "Risk")
		lines = append(lines, m.st(th.Muted, false).Render(widgets.Truncate(hdr, innerW)))
	}
	divChar := "─"
	if m.asciiMode {
		divChar = "-"
	}
	lines = append(lines, m.st(th.Dim, false).Render(strings.Repeat(divChar, innerW)))

	end := minInt(len(layers), scroll+rowsAvail)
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
		dispName := widgets.Truncate(l.Name+tag, nameW)
		var row string
		if m.quant.diffMode && diffMap != nil {
			dl := diffMap[l.Name]
			dCol := th.Green
			if dl.DeltaSQNRdB < -0.05 {
				dCol = th.Red
			} else if math.Abs(dl.DeltaSQNRdB) <= 0.05 {
				dCol = th.Muted
			}
			row = fmt.Sprintf("%s%-3d %s %7.2f %7.2f %s %s",
				prefix, l.OpIdx, widgets.PadRight(dispName, nameW),
				dl.BaseSQNRdB, dl.CurSQNRdB, m.st(dCol, false).Render(fmt.Sprintf("%+7.2f", dl.DeltaSQNRdB)),
				m.riskBadge(l.RiskLevel))
		} else {
			sqCol := widgets.GradientColor(math.Min(1.0, math.Max(0.0, l.SQNRdB/35.0)), true)
			sqTxt := lipgloss.NewStyle().Foreground(sqCol).Render(fmt.Sprintf("%6.2f", l.SQNRdB))
			row = fmt.Sprintf("%s%-3d %s %-6s %s %6.4f %5.1f%% %s",
				prefix, l.OpIdx, widgets.PadRight(dispName, nameW), widgets.Truncate(l.OpType, 6),
				sqTxt, l.CosineSim, l.ClipRate*100.0, m.riskBadge(l.RiskLevel))
		}
		if i == m.quant.cursor {
			row = lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(widgets.PadRight(widgets.SliceColumns(row, 0, innerW), innerW))
		}
		lines = append(lines, row)
	}

	meta := fmt.Sprintf("%s:%s  %s:%s  %d/%d",
		widgets.Mnemonic("sort", 's', th, false), sortLabel(m.quant.sortMode),
		widgets.Mnemonic("filter", 'f', th, false), filterLabel(m.quant.filterMode),
		len(layers), len(m.quant.report.Layers))
	title := m.loc.T("quant.pane.layers")
	if m.quant.diffMode {
		title += " [DIFF]"
	}
	return widgets.TitledBox(title, meta, strings.Join(lines, "\n"), width, height, focused, th, m.asciiMode)
}

func (m Model) renderQuantDetailCard(filtered []quantreport.LayerMetrics, width, height int, focused bool) string {
	th := m.theme()
	innerW := width - 4
	if len(filtered) == 0 || m.quant.cursor >= len(filtered) {
		return widgets.TitledBox(m.loc.T("quant.pane.detail"), "", m.st(th.Muted, false).Render("-"), width, height, focused, th, m.asciiMode)
	}
	l := filtered[m.quant.cursor]
	ovTxt := m.st(th.Dim, false).Render("default")
	if ov, ok := m.quant.overrides[l.Name]; ok && !ov.isEmpty() {
		ovTxt = m.st(th.Amber, true).Render("OVR:" + ov.toCLISpec())
	} else if l.Overridden {
		ovTxt = m.st(th.Amber, true).Render("OVERRIDDEN")
	}
	barW := maxInt(8, minInt(18, innerW-22))
	utilBar := widgets.GradientBar(math.Min(1.0, math.Max(0.0, l.DynamicRangeUtil)), barW, true, th, m.asciiMode)
	lines := []string{
		fmt.Sprintf("#%d %s (%s)  %s", l.OpIdx, m.st(th.Accent, true).Render(widgets.Truncate(l.Name, maxInt(10, innerW-20))), l.OpType, m.riskBadge(l.RiskLevel)),
		fmt.Sprintf("Scale %.2e · Sh %d · MSE %.2e · MaxErr %.4f", l.OutScale, l.Shift, l.MSE, l.MaxAbsErr),
		fmt.Sprintf("Util  [%s] %3.0f%%  Clip %.2f%%  Sat %.2f%%", utilBar, l.DynamicRangeUtil*100.0, l.ClipRate*100.0, l.SaturationRate*100.0),
		fmt.Sprintf("WP486 %d · Override: %s", l.WP486ClampedCount, widgets.Truncate(ovTxt, maxInt(8, innerW-22))),
	}
	if l.SensitivitySQNRdB != nil {
		lines = append(lines, fmt.Sprintf("Sens  %.2f dB · %s", *l.SensitivitySQNRdB, widgets.Truncate(l.Suggestion, maxInt(8, innerW-20))))
	}
	return widgets.TitledBox(m.loc.T("quant.pane.detail"), "Enter ovr", strings.Join(lines, "\n"), width, height, focused, th, m.asciiMode)
}

func (m Model) renderQuantChartPane(filtered []quantreport.LayerMetrics, width, height int, focused bool) string {
	th := m.theme()
	innerW := width - 4
	chartH := maxInt(2, height-4)
	toggleMeta := widgets.Mnemonic("graph", 'g', th, m.quant.showHist)

	if m.quant.showHist && len(filtered) > 0 && m.quant.cursor < len(filtered) {
		l := filtered[m.quant.cursor]
		hist := widgets.DualHistogramChart(l.FP32Hist, l.INT8Hist, innerW, chartH, th, m.asciiMode)
		legend := fmt.Sprintf("%s FP32  %s INT8  %s Overlap │ [%.2f, %.2f]",
			m.st(th.Accent, false).Render("■"),
			m.st(th.Amber, false).Render("■"),
			m.st(th.Green, false).Render("■"),
			l.HistLo, l.HistHi)
		body := hist + "\n" + widgets.SliceColumns(legend, 0, innerW)
		return widgets.TitledBox(m.loc.T("quant.pane.hist"), toggleMeta, body, width, height, focused, th, m.asciiMode)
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
	chart := widgets.BrailleLineChart(vals, 0, maxV, innerW, chartH, hlIdx, th, m.asciiMode)
	axis := m.st(th.Dim, false).Render(fmt.Sprintf("0..%.0fdB │ mean %.1fdB │ min %.1fdB (%s)",
		maxV, m.quant.report.Summary.MeanSQNRdB, m.quant.report.Summary.MinSQNRdB,
		widgets.Truncate(m.quant.report.Summary.WorstSQNRLayer, 14)))
	body := chart + "\n" + widgets.Truncate(axis, innerW)
	return widgets.TitledBox(m.loc.T("quant.pane.sqnr_curve"), toggleMeta, body, width, height, focused, th, m.asciiMode)
}

func (m Model) renderQuantModal(outerW int) string {
	th := m.theme()
	mw := minInt(70, maxInt(46, outerW-6))
	innerW := mw - 4
	divCh := "─"
	if m.asciiMode {
		divCh = "-"
	}
	row := func(idx int, label, val string) string {
		prefix := "  "
		if m.quant.modalCursor == idx {
			prefix = "▸ "
		}
		if m.quant.modalCursor == idx && m.quant.modalEdit {
			val = m.quant.modalBuf + "█"
		}
		ln := prefix + widgets.PadRight(label, 22) + " : " + val
		if m.quant.modalCursor == idx {
			return lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(widgets.PadRight(widgets.Truncate(ln, innerW), innerW))
		}
		return widgets.Truncate(ln, innerW)
	}

	if m.quant.modal == qModalLayerOverride {
		d := m.quant.draft
		inh := func(s string) string {
			if s == "" {
				return m.st(th.Dim, false).Render("<inherit>")
			}
			return s
		}
		lines := []string{
			m.st(th.Muted, false).Render(widgets.Truncate(fmt.Sprintf("Target: %s (out=%s)", d.LayerName, d.OutName), innerW)),
			m.st(th.Dim, false).Render(strings.Repeat(divCh, innerW)),
			row(0, "Act Method", inh(d.ActMethod)),
			row(1, "Percentile (%)", inh(d.Percentile)),
			row(2, "Weight Method", inh(d.WeightMethod)),
			row(3, "Fixed Out Scale", inh(d.FixedScale)),
			row(4, "Bias Correction", inh(d.BiasCorrect)),
			m.st(th.Dim, false).Render(strings.Repeat(divCh, innerW)),
			row(5, "Save Override", "⏎"),
			row(6, "Clear Override", "⏎"),
			"",
			m.st(th.Dim, false).Render("↑/↓ select · Enter edit/cycle · Esc close"),
		}
		return widgets.TitledBox(m.loc.T("quant.modal.override_title"), "Esc", strings.Join(lines, "\n"), mw, len(lines)+2, true, th, m.asciiMode)
	}

	boolStr := func(v bool) string {
		if v {
			return m.st(th.Green, true).Render("ON")
		}
		return m.st(th.Dim, false).Render("OFF")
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
		m.st(th.Dim, false).Render(strings.Repeat(divCh, innerW)),
		row(10, "Save & Run Quantize", "⏎"),
		"",
		m.st(th.Dim, false).Render("↑/↓ select · Enter edit/toggle · p browse · Esc close"),
	}
	return widgets.TitledBox(m.loc.T("quant.modal.config_title"), "Esc", strings.Join(lines, "\n"), mw, len(lines)+2, true, th, m.asciiMode)
}
