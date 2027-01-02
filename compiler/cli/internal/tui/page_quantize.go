package tui

import (
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/calibprep"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/config"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/coreclient"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/project"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/quantreport"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/pkg/workbench"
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

type quantLayoutPreset int

const (
	qLayout4Pane quantLayoutPreset = iota
	qLayout3Pane
	qLayout2Pane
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

type quantDoneMsg struct {
	taskID   uint64
	res      *coreclient.CoreEvent
	report   *quantreport.Report
	profPath string
	htmlPath string
	err      error
}

// QuantizePlugin provides flattened calibration setup, 4/3/2-pane SplitTree diagnostics,
// simultaneous zoomable SQNR curve + histogram, per-layer overrides, and atomic staging.
type QuantizePlugin struct {
	s            *CompilerSession
	host         workbench.WorkbenchHost
	status       workbench.StepStatus
	activeTaskID uint64
	evCh         <-chan coreclient.CoreEvent

	// Config / Setup state
	showConfig     bool
	cfgCursor      int
	cfgEdit        bool
	cfgBuf         string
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
	useCache       bool
	dumpOutputs    string

	// Reports & overrides
	overrides            map[string]layerOverrideDraft
	report               *quantreport.Report
	prevReport           *quantreport.Report
	profPath             string
	htmlPath             string
	crossVersionBaseline bool

	// Layout & pane visibility
	presetLayout quantLayoutPreset
	setupTree    *workbench.SplitNode
	diagTree     *workbench.SplitNode
	showDetail   bool
	showSQNR     bool
	showHist     bool

	// Table & search state
	sortMode      quantSortMode
	filterMode    quantFilterMode
	searchMode    bool
	searchQuery   string
	diffMode      bool
	cursor        int
	scroll        int
	lastClickRow  int
	lastClickTime time.Time

	// Chart zoom & pan state
	chartZoom      int // 1, 2, 4, 8
	chartPan       int // start layer index
	chartDragging  bool
	chartDragStart int
	chartPanStart  int

	// Per-layer override modal
	ovrOpen      bool
	ovrCursor    int
	ovrEdit      bool
	ovrBuf       string
	draft        layerOverrideDraft
	detailScroll int

	// Histogram scale mode (default Log so clipping tails stand out)
	histMode workbench.HistMode

	// Configurable risk grading thresholds modal
	riskThresh riskThresholds
	riskDraft  riskThresholds
	riskOpen   bool
	riskCursor int
	riskEdit   bool
	riskBuf    string

	// Lightweight .history/ Diff baseline picker modal
	histOpen    bool
	histCursor  int
	histEntries []project.HistoryEntry

	// Cached sample count label for calibPath directory
	calibCountFor  string
	calibCountHint string

	// 1-step A<->B ping-pong strategy undo/redo snapshots
	pendingStrategy   quantStrategySnapshot
	committedStrategy quantStrategySnapshot
	prevStrategy      quantStrategySnapshot
	undoIsRedo        bool
	pendingUndoToggle bool
}

type quantStrategySnapshot struct {
	valid          bool
	calibPath      string
	preset         string
	actMethod      string
	percentile     float64
	weightMethod   string
	maxSamples     int
	biasCorrection bool
	cle            bool
	sensitivity    bool
	overrides      map[string]layerOverrideDraft
}

func cloneOverrides(src map[string]layerOverrideDraft) map[string]layerOverrideDraft {
	dst := make(map[string]layerOverrideDraft, len(src))
	for k, v := range src {
		dst[k] = v
	}
	return dst
}

func (p *QuantizePlugin) captureStrategy() quantStrategySnapshot {
	return quantStrategySnapshot{
		valid:          true,
		calibPath:      p.calibPath,
		preset:         p.preset,
		actMethod:      p.actMethod,
		percentile:     p.percentile,
		weightMethod:   p.weightMethod,
		maxSamples:     p.maxSamples,
		biasCorrection: p.biasCorrection,
		cle:            p.cle,
		sensitivity:    p.sensitivity,
		overrides:      cloneOverrides(p.overrides),
	}
}

func (p *QuantizePlugin) applyStrategy(snap quantStrategySnapshot) {
	p.calibPath = snap.calibPath
	p.preset = snap.preset
	p.actMethod = snap.actMethod
	p.percentile = snap.percentile
	p.weightMethod = snap.weightMethod
	p.maxSamples = snap.maxSamples
	p.biasCorrection = snap.biasCorrection
	p.cle = snap.cle
	p.sensitivity = snap.sensitivity
	p.overrides = cloneOverrides(snap.overrides)
}

func strategyEqual(a, b quantStrategySnapshot) bool {
	if a.valid != b.valid ||
		a.calibPath != b.calibPath ||
		a.preset != b.preset ||
		a.actMethod != b.actMethod ||
		a.percentile != b.percentile ||
		a.weightMethod != b.weightMethod ||
		a.maxSamples != b.maxSamples ||
		a.biasCorrection != b.biasCorrection ||
		a.cle != b.cle ||
		a.sensitivity != b.sensitivity ||
		len(a.overrides) != len(b.overrides) {
		return false
	}
	for k, va := range a.overrides {
		vb, ok := b.overrides[k]
		if !ok || va != vb {
			return false
		}
	}
	return true
}

func (p *QuantizePlugin) canUndoOrRedo() bool {
	if p.committedStrategy.valid && !strategyEqual(p.captureStrategy(), p.committedStrategy) {
		return true
	}
	return p.prevStrategy.valid
}

func (p *QuantizePlugin) undoPillLabel() string {
	loc := p.host.Loc()
	if p.committedStrategy.valid && !strategyEqual(p.captureStrategy(), p.committedStrategy) {
		return loc.T("action.undo_short")
	}
	if p.undoIsRedo && p.prevStrategy.valid {
		return loc.T("action.redo_short")
	}
	return loc.T("action.undo_short")
}

// UndoLastStrategy performs A<->B ping-pong undo/redo of the most recent quantization strategy change
// (or reverts unrun local edits), immediately running an incremental re-quantize so disk quant_profile.json
// and Compile stay 100% consistent.
func (p *QuantizePlugin) UndoLastStrategy() tea.Cmd {
	loc := p.host.Loc()
	// Case A: unrun local edits relative to the last completed run
	if p.committedStrategy.valid && !strategyEqual(p.captureStrategy(), p.committedStrategy) {
		p.applyStrategy(p.committedStrategy)
		p.s.MarkProjectDirty(p.host)
		p.host.SetStatus("status.quant_undo_reverted")
		p.host.Log(loc.T("log.quant_undo_reverted"))
		return nil
	}
	// Case B: A<->B ping-pong undo/redo of the last completed strategy change
	if p.prevStrategy.valid {
		wasRedo := p.undoIsRedo
		oldCommitted := p.committedStrategy
		target := p.prevStrategy
		p.applyStrategy(target)
		p.s.MarkProjectDirty(p.host)
		if wasRedo {
			p.host.SetStatus("status.quant_redo_running")
			p.host.Log(loc.T("log.quant_redo_running"))
		} else {
			p.host.SetStatus("status.quant_undo_running")
			p.host.Log(loc.T("log.quant_undo_running"))
		}
		if p.s != nil && p.s.Client != nil && p.s.ONNXPath != "" {
			p.pendingUndoToggle = true
			return p.startQuantizeInternal(false, true)
		}
		// Headless/test mode: swap A<->B immediately so repeated 'u' ping-pongs cleanly
		p.prevStrategy = oldCommitted
		p.committedStrategy = target
		p.undoIsRedo = !wasRedo
		if wasRedo {
			p.host.SetStatus("status.quant_redo_done")
		} else {
			p.host.SetStatus("status.quant_undo_done")
		}
		return nil
	}
	p.host.SetStatus("status.quant_undo_none")
	p.host.Log(loc.T("log.quant_undo_none"))
	return nil
}

type riskThresholds struct {
	PassSQNR    float64
	WarnSQNR    float64
	PassCos     float64
	WarnCos     float64
	WarnClipPct float64
	HighClipPct float64
}

func defaultRiskThresholds() riskThresholds {
	return riskThresholds{
		PassSQNR:    22.0,
		WarnSQNR:    15.0,
		PassCos:     0.995,
		WarnCos:     0.980,
		WarnClipPct: 1.0,
		HighClipPct: 5.0,
	}
}

func detectionRiskThresholds() riskThresholds {
	return riskThresholds{
		PassSQNR:    16.0,
		WarnSQNR:    10.0,
		PassCos:     0.985,
		WarnCos:     0.950,
		WarnClipPct: 2.0,
		HighClipPct: 8.0,
	}
}

func relaxedRiskThresholds() riskThresholds {
	return riskThresholds{
		PassSQNR:    12.0,
		WarnSQNR:    7.0,
		PassCos:     0.970,
		WarnCos:     0.920,
		WarnClipPct: 5.0,
		HighClipPct: 12.0,
	}
}

func (p *QuantizePlugin) evalLayerRisk(l quantreport.LayerMetrics) string {
	t := p.riskThresh
	clipPct := l.ClipRate * 100.0
	if l.SQNRdB < t.WarnSQNR || l.CosineSim < t.WarnCos || clipPct > t.HighClipPct {
		return "HIGH_RISK"
	}
	if l.SQNRdB < t.PassSQNR || l.CosineSim < t.PassCos || clipPct > t.WarnClipPct {
		return "WARN"
	}
	return "PASS"
}

func (p *QuantizePlugin) riskCounts() (pass, warn, high int) {
	if p.report == nil {
		return 0, 0, 0
	}
	for _, l := range p.report.Layers {
		switch p.evalLayerRisk(l) {
		case "HIGH_RISK":
			high++
		case "WARN":
			warn++
		default:
			pass++
		}
	}
	return pass, warn, high
}

func (p *QuantizePlugin) syncStatusFromReport() {
	if p.report == nil {
		return
	}
	_, _, high := p.riskCounts()
	if high > 0 {
		p.status = workbench.StatusWarn
	} else {
		p.status = workbench.StatusPass
	}
}

func (p *QuantizePlugin) openRiskModal() {
	p.riskDraft = p.riskThresh
	p.riskOpen = true
	p.riskCursor = 0
	p.riskEdit = false
	p.riskBuf = ""
}

func (p *QuantizePlugin) cycleHistMode() {
	p.histMode = (p.histMode + 1) % 3
}

func (p *QuantizePlugin) histModeLabel() string {
	loc := p.host.Loc()
	switch p.histMode {
	case workbench.HistLog:
		return loc.T("quant.hist.mode_log")
	case workbench.HistDiff:
		return loc.T("quant.hist.mode_diff")
	default:
		return loc.T("quant.hist.mode_linear")
	}
}

func (p *QuantizePlugin) historyBaseDir() string {
	if p.s != nil && p.s.ProjectDir != "" {
		return p.s.ProjectDir
	}
	return p.outDir
}

func (p *QuantizePlugin) historyWriteBaseDir() string {
	if p.s != nil && p.s.ProjectInMemoryOnly {
		if p.outDir != "" {
			return filepath.Dir(p.outDir)
		}
		return p.outDir
	}
	return p.historyBaseDir()
}

func (p *QuantizePlugin) pickDiffBaseline() {
	p.histEntries = project.ListHistory(p.historyBaseDir())
	p.histCursor = 0
	p.histOpen = true
}

func (p *QuantizePlugin) browseExternalBaseline() {
	p.host.OpenPicker(p.host.Loc().T("picker.open_baseline"), p.outDir, workbench.PickerFile, []string{".json"}, func(sel string) tea.Cmd {
		if sel == "" {
			return nil
		}
		rep, err := quantreport.LoadReport(sel)
		if err != nil {
			p.host.SetError(err.Error())
			p.host.Log("Load baseline report failed: " + err.Error())
			return nil
		}
		p.prevReport = rep
		p.diffMode = true
		p.host.Log("Diff baseline loaded: " + sel)
		return nil
	})
}

func (p *QuantizePlugin) calibDirHint() string {
	if p.calibPath == "" {
		p.calibCountFor = ""
		p.calibCountHint = ""
		return ""
	}
	if p.calibCountFor == p.calibPath {
		return p.calibCountHint
	}
	p.calibCountFor = p.calibPath
	p.calibCountHint = ""
	info, err := os.Stat(p.calibPath)
	if err != nil || !info.IsDir() {
		return ""
	}
	entries, err := os.ReadDir(p.calibPath)
	if err != nil {
		return ""
	}
	cnt := 0
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		low := strings.ToLower(e.Name())
		if strings.HasSuffix(low, ".jpg") || strings.HasSuffix(low, ".jpeg") ||
			strings.HasSuffix(low, ".png") || strings.HasSuffix(low, ".bmp") ||
			strings.HasSuffix(low, ".npy") || strings.HasSuffix(low, ".npz") {
			cnt++
		}
	}
	if cnt > 0 {
		p.calibCountHint = fmt.Sprintf(" (%d)", cnt)
	}
	return p.calibCountHint
}

func newQuantizePlugin(s *CompilerSession) *QuantizePlugin {
	p := &QuantizePlugin{
		s:            s,
		showConfig:   true,
		outDir:       "./quant_out",
		preset:       "auto",
		actMethod:    "minmax",
		percentile:   99.99,
		weightMethod: "per_channel_minmax",
		useCache:     true,
		overrides:    make(map[string]layerOverrideDraft),
		presetLayout: qLayout4Pane,
		showDetail:   true,
		showSQNR:     true,
		showHist:     true,
		histMode:     workbench.HistLog,
		riskThresh:   defaultRiskThresholds(),
		riskDraft:    defaultRiskThresholds(),
		chartZoom:    1,
		lastClickRow: -1,
		setupTree:    workbench.Leaf("quant_setup"),
	}
	p.diagTree = p.buildDiagTree()
	return p
}

func (p *QuantizePlugin) buildDiagTree() *workbench.SplitNode {
	switch p.presetLayout {
	case qLayout2Pane:
		return workbench.VFixed("q_root", 3,
			workbench.Leaf("quant_summary"),
			workbench.HSplit("q_main", 0.54,
				workbench.Leaf("quant_table"),
				workbench.Leaf("quant_sqnr"),
			),
		)
	case qLayout3Pane:
		return workbench.VFixed("q_root", 3,
			workbench.Leaf("quant_summary"),
			workbench.HSplit("q_main", 0.54,
				workbench.Leaf("quant_table"),
				workbench.VSplit("q_right", 0.36,
					workbench.Leaf("quant_detail"),
					workbench.Leaf("quant_sqnr"),
				),
			),
		)
	default: // 4-pane simultaneous (Table + Detail + SQNR + Histogram side-by-side/stacked!)
		return workbench.VFixed("q_root", 3,
			workbench.Leaf("quant_summary"),
			workbench.HSplit("q_main", 0.52,
				workbench.Leaf("quant_table"),
				workbench.VSplit("q_right", 0.30,
					workbench.Leaf("quant_detail"),
					workbench.VSplit("q_charts", 0.52,
						workbench.Leaf("quant_sqnr"),
						workbench.Leaf("quant_hist"),
					),
				),
			),
		)
	}
}

func (p *QuantizePlugin) ID() string                            { return "quantize" }
func (p *QuantizePlugin) Title(loc workbench.Translator) string { return loc.T("nav.quantize") }
func (p *QuantizePlugin) Status() workbench.StepStatus          { return p.status }
func (p *QuantizePlugin) Init(host workbench.WorkbenchHost)     { p.host = host }

// ExportConfig snapshots persistable Quantize preferences.
func (p *QuantizePlugin) ExportConfig() config.QuantizeConfig {
	layout := "4pane"
	switch p.presetLayout {
	case qLayout3Pane:
		layout = "3pane"
	case qLayout2Pane:
		layout = "2pane"
	}
	hm := "log"
	switch p.histMode {
	case workbench.HistDiff:
		hm = "diff"
	case workbench.HistLinear:
		hm = "linear"
	}
	useCache := p.useCache
	preset := p.preset
	actMethod := p.actMethod
	pct := p.percentile
	wMethod := p.weightMethod
	maxS := p.maxSamples
	bc := p.biasCorrection
	cle := p.cle
	sens := p.sensitivity
	rt := p.riskThresh
	return config.QuantizeConfig{
		LayoutPreset:     &layout,
		HistogramMode:    &hm,
		IncrementalCache: &useCache,
		ImagePreset:      &preset,
		ActivationMethod: &actMethod,
		Percentile:       &pct,
		WeightMethod:     &wMethod,
		MaxSamples:       &maxS,
		BiasCorrection:   &bc,
		CLE:              &cle,
		Sensitivity:      &sens,
		RiskThresholds: config.RiskThresholdsConfig{
			PassSQNRdB:  &rt.PassSQNR,
			WarnSQNRdB:  &rt.WarnSQNR,
			PassCosine:  &rt.PassCos,
			WarnCosine:  &rt.WarnCos,
			WarnClipPct: &rt.WarnClipPct,
			HighClipPct: &rt.HighClipPct,
		},
	}
}

// ApplyConfig overlays non-nil persistent Quantize preferences.
func (p *QuantizePlugin) ApplyConfig(cfg config.QuantizeConfig) {
	if cfg.LayoutPreset != nil {
		switch *cfg.LayoutPreset {
		case "2pane":
			p.setLayoutPreset(qLayout2Pane)
		case "3pane":
			p.setLayoutPreset(qLayout3Pane)
		case "4pane":
			p.setLayoutPreset(qLayout4Pane)
		}
	}
	if cfg.HistogramMode != nil {
		switch *cfg.HistogramMode {
		case "linear":
			p.histMode = workbench.HistLinear
		case "diff":
			p.histMode = workbench.HistDiff
		case "log":
			p.histMode = workbench.HistLog
		}
	}
	if cfg.IncrementalCache != nil {
		p.useCache = *cfg.IncrementalCache
	}
	if cfg.ImagePreset != nil {
		p.preset = *cfg.ImagePreset
	}
	if cfg.ActivationMethod != nil {
		p.actMethod = *cfg.ActivationMethod
	}
	if cfg.Percentile != nil {
		p.percentile = *cfg.Percentile
	}
	if cfg.WeightMethod != nil {
		p.weightMethod = *cfg.WeightMethod
	}
	if cfg.MaxSamples != nil {
		p.maxSamples = *cfg.MaxSamples
	}
	if cfg.BiasCorrection != nil {
		p.biasCorrection = *cfg.BiasCorrection
	}
	if cfg.CLE != nil {
		p.cle = *cfg.CLE
	}
	if cfg.Sensitivity != nil {
		p.sensitivity = *cfg.Sensitivity
	}
	if cfg.RiskThresholds.PassSQNRdB != nil {
		p.riskThresh.PassSQNR = *cfg.RiskThresholds.PassSQNRdB
	}
	if cfg.RiskThresholds.WarnSQNRdB != nil {
		p.riskThresh.WarnSQNR = *cfg.RiskThresholds.WarnSQNRdB
	}
	if cfg.RiskThresholds.PassCosine != nil {
		p.riskThresh.PassCos = *cfg.RiskThresholds.PassCosine
	}
	if cfg.RiskThresholds.WarnCosine != nil {
		p.riskThresh.WarnCos = *cfg.RiskThresholds.WarnCosine
	}
	if cfg.RiskThresholds.WarnClipPct != nil {
		p.riskThresh.WarnClipPct = *cfg.RiskThresholds.WarnClipPct
	}
	if cfg.RiskThresholds.HighClipPct != nil {
		p.riskThresh.HighClipPct = *cfg.RiskThresholds.HighClipPct
	}
	p.riskDraft = p.riskThresh
	p.syncStatusFromReport()
}

// ExportProjectSpec converts current quantization configuration, overrides, thresholds, and snapshot paths
// into a portable project.QuantizeSpec relative to projectDir when possible.
func (p *QuantizePlugin) ExportProjectSpec(projectDir string) project.QuantizeSpec {
	ovs := make(map[string]project.LayerOverrideSpec, len(p.overrides))
	for k, d := range p.overrides {
		ovs[k] = project.LayerOverrideSpec{
			LayerName:    d.LayerName,
			OutName:      d.OutName,
			ActMethod:    d.ActMethod,
			Percentile:   d.Percentile,
			WeightMethod: d.WeightMethod,
			FixedScale:   d.FixedScale,
			BiasCorrect:  d.BiasCorrect,
		}
	}
	var snap project.QuantSnapshotRef
	if p.profPath != "" {
		snap.ProfilePath = project.RelOrClean(projectDir, p.profPath)
		if h, err := project.FileSHA256(p.profPath); err == nil {
			snap.ProfileSHA256 = h
		}
	}
	if p.outDir != "" && p.report != nil {
		repPath := filepath.Join(p.outDir, "quant_report.json")
		snap.ReportPath = project.RelOrClean(projectDir, repPath)
		if h, err := project.FileSHA256(repPath); err == nil {
			snap.ReportSHA256 = h
		}
	}
	if p.htmlPath != "" {
		snap.HTMLPath = project.RelOrClean(projectDir, p.htmlPath)
	}
	if p.s != nil && p.s.Schema != nil {
		snap.GeneratedByCoreVersion = p.s.Schema.CoreVersion
	}
	return project.QuantizeSpec{
		OutDir:         project.RelOrClean(projectDir, p.outDir),
		CalibPath:      project.RelOrClean(projectDir, p.calibPath),
		Preset:         p.preset,
		ActMethod:      p.actMethod,
		Percentile:     p.percentile,
		WeightMethod:   p.weightMethod,
		MaxSamples:     p.maxSamples,
		BiasCorrection: p.biasCorrection,
		CLE:            p.cle,
		Sensitivity:    p.sensitivity,
		UseCache:       p.useCache,
		DumpOutputs:    project.RelOrClean(projectDir, p.dumpOutputs),
		Overrides:      ovs,
		RiskThresholds: project.RiskThresholdsSpec{
			PassSQNR:    p.riskThresh.PassSQNR,
			WarnSQNR:    p.riskThresh.WarnSQNR,
			PassCos:     p.riskThresh.PassCos,
			WarnCos:     p.riskThresh.WarnCos,
			WarnClipPct: p.riskThresh.WarnClipPct,
			HighClipPct: p.riskThresh.HighClipPct,
		},
		Snapshot: snap,
	}
}

// ApplyProjectSpec restores quantization settings, overrides, and frozen snapshots from a project.
func (p *QuantizePlugin) ApplyProjectSpec(projectDir string, spec project.QuantizeSpec, markCrossVersion bool) {
	if spec.OutDir != "" {
		p.outDir = project.ResolvePath(projectDir, spec.OutDir)
	}
	if spec.CalibPath != "" {
		p.calibPath = project.ResolvePath(projectDir, spec.CalibPath)
	} else {
		p.calibPath = ""
	}
	if spec.Preset != "" {
		p.preset = spec.Preset
	}
	if spec.ActMethod != "" {
		p.actMethod = spec.ActMethod
	}
	if spec.Percentile > 50 && spec.Percentile <= 100 {
		p.percentile = spec.Percentile
	}
	if spec.WeightMethod != "" {
		p.weightMethod = spec.WeightMethod
	}
	p.maxSamples = spec.MaxSamples
	p.biasCorrection = spec.BiasCorrection
	p.cle = spec.CLE
	p.sensitivity = spec.Sensitivity
	p.useCache = spec.UseCache
	if spec.DumpOutputs != "" {
		p.dumpOutputs = project.ResolvePath(projectDir, spec.DumpOutputs)
	} else {
		p.dumpOutputs = ""
	}
	p.overrides = make(map[string]layerOverrideDraft, len(spec.Overrides))
	for k, ov := range spec.Overrides {
		p.overrides[k] = layerOverrideDraft{
			LayerName:    ov.LayerName,
			OutName:      ov.OutName,
			ActMethod:    ov.ActMethod,
			Percentile:   ov.Percentile,
			WeightMethod: ov.WeightMethod,
			FixedScale:   ov.FixedScale,
			BiasCorrect:  ov.BiasCorrect,
		}
	}
	if spec.RiskThresholds.PassSQNR > 0 {
		p.riskThresh = riskThresholds{
			PassSQNR:    spec.RiskThresholds.PassSQNR,
			WarnSQNR:    spec.RiskThresholds.WarnSQNR,
			PassCos:     spec.RiskThresholds.PassCos,
			WarnCos:     spec.RiskThresholds.WarnCos,
			WarnClipPct: spec.RiskThresholds.WarnClipPct,
			HighClipPct: spec.RiskThresholds.HighClipPct,
		}
		p.riskDraft = p.riskThresh
	}
	if spec.Snapshot.ProfilePath != "" {
		p.profPath = project.ResolvePath(projectDir, spec.Snapshot.ProfilePath)
	} else {
		p.profPath = ""
	}
	if spec.Snapshot.HTMLPath != "" {
		p.htmlPath = project.ResolvePath(projectDir, spec.Snapshot.HTMLPath)
	} else {
		p.htmlPath = ""
	}
	p.report = nil
	p.prevReport = nil
	if spec.Snapshot.ReportPath != "" {
		if rep, err := quantreport.LoadReport(project.ResolvePath(projectDir, spec.Snapshot.ReportPath)); err == nil {
			p.SetReport(rep)
		}
	}
	p.crossVersionBaseline = markCrossVersion && p.report != nil
	if p.crossVersionBaseline {
		p.prevReport = p.report
	}
	if p.report != nil {
		p.committedStrategy = p.captureStrategy()
	} else {
		p.committedStrategy = quantStrategySnapshot{}
	}
	p.prevStrategy = quantStrategySnapshot{}
}
func (p *QuantizePlugin) HasBlockingInput() bool {
	return p.ovrOpen || p.riskOpen || p.histOpen || p.searchMode || p.cfgEdit
}

func (p *QuantizePlugin) HasModal() bool {
	return p.ovrOpen || p.riskOpen || p.histOpen
}

func (p *QuantizePlugin) OnLeave() {
	if p.cfgEdit {
		p.commitSetupEdit()
		p.cfgEdit = false
		p.cfgBuf = ""
	}
	p.searchMode = false
}

// Reset clears project-scoped reports, overrides, and strategy history on project switch.
func (p *QuantizePlugin) Reset() {
	p.status = workbench.StatusIdle
	p.evCh = nil
	p.activeTaskID = 0
	p.report = nil
	p.prevReport = nil
	p.profPath = ""
	p.htmlPath = ""
	p.overrides = make(map[string]layerOverrideDraft)
	p.crossVersionBaseline = false
	p.pendingStrategy = quantStrategySnapshot{}
	p.committedStrategy = quantStrategySnapshot{}
	p.prevStrategy = quantStrategySnapshot{}
	p.undoIsRedo = false
	p.pendingUndoToggle = false
	p.calibPath = ""
	p.preset = "auto"
	p.actMethod = "minmax"
	p.percentile = 99.99
	p.weightMethod = "per_channel_minmax"
	p.maxSamples = 0
	p.biasCorrection = false
	p.cle = false
	p.sensitivity = false
	p.useCache = true
	p.dumpOutputs = ""
	p.cursor = 0
	p.scroll = 0
	p.detailScroll = 0
	p.chartPan = 0
	p.chartZoom = 1
	p.diffMode = false
	p.searchMode = false
	p.searchQuery = ""
	p.ovrOpen = false
	p.riskOpen = false
	p.histOpen = false
	p.showConfig = true
}

func (p *QuantizePlugin) Layout() (*workbench.SplitNode, map[string]bool) {
	if p.showConfig || p.report == nil {
		return p.setupTree, map[string]bool{"quant_setup": true}
	}
	vis := map[string]bool{
		"quant_summary": true,
		"quant_table":   true,
		"quant_detail":  p.showDetail,
		"quant_sqnr":    p.showSQNR,
		"quant_hist":    p.showHist,
	}
	return p.diagTree, vis
}

// SetReport injects a QuantReport directly (used by preload / tests).
func (p *QuantizePlugin) SetReport(rep *quantreport.Report) {
	if p.report != nil {
		p.prevReport = p.report
	}
	p.report = rep
	p.cursor = 0
	p.scroll = 0
	p.chartPan = 0
	if rep != nil {
		p.showConfig = false
		p.committedStrategy = p.captureStrategy()
		p.prevStrategy = quantStrategySnapshot{}
		if rep.Summary.HighRiskCount > 0 {
			p.status = workbench.StatusWarn
		} else {
			p.status = workbench.StatusPass
		}
	} else {
		p.showConfig = true
	}
	if p.host != nil {
		p.host.RefreshLayout()
	}
}

func (p *QuantizePlugin) setLayoutPreset(lp quantLayoutPreset) {
	p.presetLayout = lp
	switch lp {
	case qLayout2Pane:
		p.showDetail, p.showSQNR, p.showHist = false, true, false
	case qLayout3Pane:
		p.showDetail, p.showSQNR, p.showHist = true, true, false
	default:
		p.showDetail, p.showSQNR, p.showHist = true, true, true
	}
	p.diagTree = p.buildDiagTree()
	if p.host != nil {
		p.host.RefreshLayout()
	}
}

func (p *QuantizePlugin) Actions() []workbench.ActionSpec {
	return []workbench.ActionSpec{
		{ID: "quant.run", Scope: "page:quantize", Key: "r", MenuRune: 'r', LabelKey: "action.run", DescKey: "desc.quant_run", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { return p.StartQuantize() }},
		{ID: "quant.run_full", Scope: "page:quantize", Key: "R", MenuRune: 'R', LabelKey: "action.run_full", DescKey: "desc.quant_run_full", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { return p.StartQuantizeFull() }},
		{ID: "quant.config", Scope: "page:quantize", Key: "o", MenuRune: 'o', LabelKey: "action.setup_view", DescKey: "desc.quant_setup", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { p.toggleConfigView(); return nil }},
		{ID: "quant.sort", Scope: "page:quantize", Key: "s", MenuRune: 's', LabelKey: "action.sort", DescKey: "desc.quant_sort", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { p.sortMode = (p.sortMode + 1) % 4; p.cursor = 0; return nil }},
		{ID: "quant.filter", Scope: "page:quantize", Key: "f", MenuRune: 'f', LabelKey: "action.filter", DescKey: "desc.quant_filter", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { p.filterMode = (p.filterMode + 1) % 5; p.cursor = 0; return nil }},
		{ID: "quant.search", Scope: "page:quantize", Key: "/", MenuRune: '/', LabelKey: "action.search", DescKey: "desc.quant_search", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { p.searchMode = true; return nil }},
		{ID: "quant.diff", Scope: "page:quantize", Key: "d", MenuRune: 'd', LabelKey: "action.diff", DescKey: "desc.quant_diff", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { p.diffMode = !p.diffMode; return nil }},
		{ID: "quant.hist.mode", Scope: "page:quantize", Key: "m", MenuRune: 'm', LabelKey: "action.hist_mode", DescKey: "desc.hist_mode", Category: "chart", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { p.cycleHistMode(); return nil }},
		{ID: "quant.risk.thresholds", Scope: "page:quantize", Key: "t", MenuRune: 't', LabelKey: "action.risk_thresholds", DescKey: "desc.risk_thresholds", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { p.openRiskModal(); return nil }},
		{ID: "quant.export", Scope: "page:quantize", Key: "e", MenuRune: 'e', LabelKey: "action.export_report", DescKey: "desc.quant_export", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { p.exportReport(); return nil }},
		{ID: "quant.bind", Scope: "page:quantize", Key: "b", MenuRune: 'b', LabelKey: "action.bind_compile", DescKey: "desc.quant_bind", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { p.bindToCompile(); return nil }},
		{ID: "quant.undo", Scope: "page:quantize", Key: "u", MenuRune: 'u', LabelKey: "action.undo_strategy", DescKey: "desc.quant_undo", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { return p.UndoLastStrategy() }},
		{ID: "quant.clear_ovr", Scope: "page:quantize", Key: "x", MenuRune: 'x', LabelKey: "menu.item.clear_overrides", DescKey: "desc.quant_clear_ovr", Category: "page", InEditMenu: true, InHelp: true, Run: func() tea.Cmd { p.overrides = make(map[string]layerOverrideDraft); p.s.MarkProjectDirty(p.host); return nil }},
		{ID: "quant.chart.zoomin", Scope: "pane:quant_sqnr", Key: "+", LabelKey: "action.chart_zoom_in", DescKey: "desc.chart_zoom", Category: "chart", InHelp: true, Run: func() tea.Cmd { p.zoomChart(1); return nil }},
		{ID: "quant.chart.zoomout", Scope: "pane:quant_sqnr", Key: "-", LabelKey: "action.chart_zoom_out", DescKey: "desc.chart_zoom", Category: "chart", InHelp: true, Run: func() tea.Cmd { p.zoomChart(-1); return nil }},
		{ID: "quant.chart.reset", Scope: "pane:quant_sqnr", Key: "0", LabelKey: "action.chart_reset", DescKey: "desc.chart_reset", Category: "chart", InHelp: true, Run: func() tea.Cmd { p.chartZoom = 1; p.chartPan = 0; return nil }},
	}
}

// ContextMenu contributes the MS Office-style contextual accent menu ("量化工具(X)").
func (p *QuantizePlugin) ContextMenu() *workbench.ContextMenuSpec {
	loc := p.host.Loc()
	l4 := p.presetLayout == qLayout4Pane
	l3 := p.presetLayout == qLayout3Pane
	l2 := p.presetLayout == qLayout2Pane
	sd, ss, sh := p.showDetail, p.showSQNR, p.showHist
	return &workbench.ContextMenuSpec{
		Label: loc.T("menu.context.quantize"),
		Key:   'X',
		Items: []workbench.MenuItemSpec{
			{Key: '4', Label: loc.T("menu.item.layout_4pane"), Checked: &l4, Run: func() tea.Cmd { p.showConfig = false; p.setLayoutPreset(qLayout4Pane); return nil }},
			{Key: '3', Label: loc.T("menu.item.layout_3pane"), Checked: &l3, Run: func() tea.Cmd { p.showConfig = false; p.setLayoutPreset(qLayout3Pane); return nil }},
			{Key: '2', Label: loc.T("menu.item.layout_2pane"), Checked: &l2, Run: func() tea.Cmd { p.showConfig = false; p.setLayoutPreset(qLayout2Pane); return nil }},
			{Key: 'd', Label: loc.T("menu.item.pane_detail"), Checked: &sd, Run: func() tea.Cmd { p.showDetail = !p.showDetail; p.host.RefreshLayout(); return nil }},
			{Key: 'q', Label: loc.T("menu.item.pane_sqnr"), Checked: &ss, Run: func() tea.Cmd { p.showSQNR = !p.showSQNR; p.host.RefreshLayout(); return nil }},
			{Key: 'h', Label: loc.T("menu.item.pane_hist"), Checked: &sh, Run: func() tea.Cmd { p.showHist = !p.showHist; p.host.RefreshLayout(); return nil }},
			{Key: 'o', Label: loc.T("menu.item.reconfigure"), Run: func() tea.Cmd { p.toggleConfigView(); return nil }},
			{Key: 'm', Label: loc.T("menu.item.hist_mode"), Detail: p.histModeLabel(), Run: func() tea.Cmd { p.cycleHistMode(); return nil }},
			{Key: 't', Label: loc.T("menu.item.risk_thresholds"), Run: func() tea.Cmd { p.openRiskModal(); return nil }},
			{Key: 'c', Label: loc.T("menu.item.pick_baseline"), Run: func() tea.Cmd { p.pickDiffBaseline(); return nil }},
			{Key: 'f', Label: loc.T("menu.item.force_full_quant"), Run: func() tea.Cmd { return p.StartQuantizeFull() }},
			{Key: 'u', Label: loc.T("menu.item.undo_strategy"), Run: func() tea.Cmd { return p.UndoLastStrategy() }},
			{Key: 'x', Label: loc.T("menu.item.clear_overrides"), Run: func() tea.Cmd { p.overrides = make(map[string]layerOverrideDraft); p.s.MarkProjectDirty(p.host); return nil }},
		},
	}
}

func (p *QuantizePlugin) toggleConfigView() {
	p.cfgEdit = false
	p.cfgBuf = ""
	if p.report == nil {
		p.showConfig = true
		return
	}
	p.showConfig = !p.showConfig
	if p.host != nil {
		p.host.RefreshLayout()
	}
}

func (p *QuantizePlugin) zoomChart(dir int) {
	if dir > 0 {
		if p.chartZoom < 8 {
			p.chartZoom *= 2
		}
	} else {
		if p.chartZoom > 1 {
			p.chartZoom /= 2
		}
	}
	p.centerChartOnCursor()
}

func (p *QuantizePlugin) chartWindow() (start, end int) {
	if p.report == nil || len(p.report.Layers) == 0 {
		return 0, 0
	}
	n := len(p.report.Layers)
	if p.chartZoom <= 1 || n <= 6 {
		return 0, n
	}
	win := maxInt(6, n/p.chartZoom)
	if p.chartPan < 0 {
		p.chartPan = 0
	}
	if p.chartPan+win > n {
		p.chartPan = maxInt(0, n-win)
	}
	return p.chartPan, minInt(n, p.chartPan+win)
}

func (p *QuantizePlugin) centerChartOnCursor() {
	if p.report == nil || len(p.report.Layers) == 0 || p.chartZoom <= 1 {
		p.chartPan = 0
		return
	}
	layers := p.filteredLayers()
	if len(layers) == 0 || p.cursor >= len(layers) {
		return
	}
	n := len(p.report.Layers)
	win := maxInt(6, n/p.chartZoom)
	idx := layers[p.cursor].OpIdx
	p.chartPan = maxInt(0, minInt(n-win, idx-win/2))
}

func (p *QuantizePlugin) writeHTMLWithThresholds(destPath string) error {
	if p.report == nil || destPath == "" {
		return nil
	}
	exp := *p.report
	exp.Layers = make([]quantreport.LayerMetrics, len(p.report.Layers))
	var pc, wc, hc int
	for i, l := range p.report.Layers {
		l.RiskLevel = p.evalLayerRisk(l)
		switch l.RiskLevel {
		case "HIGH_RISK":
			hc++
		case "WARN":
			wc++
		default:
			pc++
		}
		exp.Layers[i] = l
	}
	exp.Summary.PassCount = pc
	exp.Summary.WarnCount = wc
	exp.Summary.HighRiskCount = hc
	return quantreport.WriteHTML(&exp, destPath)
}

func (p *QuantizePlugin) exportReport() {
	if p.report == nil {
		return
	}
	initDir := existingOrParentDir(p.outDir)
	p.host.OpenPicker(p.host.Loc().T("picker.save_report_dir"), initDir, workbench.PickerDir, nil, func(sel string) tea.Cmd {
		if sel == "" {
			return nil
		}
		dest := filepath.Join(sel, "quant_report.html")
		if err := p.writeHTMLWithThresholds(dest); err != nil {
			p.host.SetError(err.Error())
			p.host.Log("Save HTML report failed: " + err.Error())
			return nil
		}
		p.host.SetStatus("status.report_exported")
		p.host.Log(fmt.Sprintf("%s -> %s", p.host.Loc().T("action.export_report"), dest))
		return nil
	})
}

func (p *QuantizePlugin) bindToCompile() {
	if p.report == nil {
		return
	}
	if p.profPath == "" {
		p.profPath = filepath.Join(p.outDir, "quant_profile.json")
	}
	p.s.Params["quant_profile"] = p.profPath
	p.s.MarkProjectDirty(p.host)
	p.host.Bus().Publish("quant.profile_bound", p.profPath)
	p.host.SetStatus("status.profile_bound")
	p.host.Log(fmt.Sprintf("%s -> %s", p.host.Loc().T("action.bind_compile"), p.profPath))
}

// StartQuantize runs `anf-cc quantize` using the incremental cache setting.
func (p *QuantizePlugin) StartQuantize() tea.Cmd {
	return p.startQuantize(false)
}

// StartQuantizeFull bypasses incremental cache reads and forces full recomputation.
func (p *QuantizePlugin) StartQuantizeFull() tea.Cmd {
	return p.startQuantize(true)
}

func (p *QuantizePlugin) startQuantize(forceFull bool) tea.Cmd {
	return p.startQuantizeInternal(forceFull, false)
}

func (p *QuantizePlugin) startQuantizeInternal(forceFull, fromUndo bool) tea.Cmd {
	p.cfgEdit = false
	p.cfgBuf = ""
	if p.s.ONNXPath == "" {
		p.host.SetError(p.host.Loc().T("error.missing_onnx"))
		return nil
	}
	if p.s.Client == nil {
		p.host.SetError(p.host.Loc().T("error.core_not_found"))
		return nil
	}
	if p.outDir == "" {
		p.outDir = "./quant_out"
	}
	if p.s.CheckInMemoryWriteGuard != nil && p.s.CheckInMemoryWriteGuard(p.outDir) {
		return nil
	}
	if !fromUndo && p.s.CheckPrereqInspect != nil && p.s.CheckPrereqInspect(func() tea.Cmd { return p.startQuantizeInternal(forceFull, false) }) {
		return nil
	}
	if !fromUndo {
		p.pendingUndoToggle = false
		p.undoIsRedo = false
	}

	ctx, tid := p.host.BeginTask("quantize", "status.quantizing")
	p.activeTaskID = tid
	p.pendingStrategy = p.captureStrategy()
	p.status = workbench.StatusRunning
	ch := make(chan coreclient.CoreEvent, 32)
	p.evCh = ch

	clientCopy := *p.s.Client
	onnxPath := p.s.ONNXPath
	targetOut := p.outDir
	cacheDir := ""
	if p.s != nil && p.s.ProjectDir != "" && !p.s.ProjectInMemoryOnly {
		cacheDir = filepath.Join(p.s.ProjectDir, ".anf_quant_cache")
	} else if absOut, aerr := filepath.Abs(targetOut); aerr == nil {
		cacheDir = filepath.Join(filepath.Dir(absOut), ".anf_quant_cache")
	}
	noCache := forceFull || !p.useCache
	pipe := p.s.EffectivePipeline()
	if pipe == "" {
		pipe = "auto"
	}
	calibArgIn := p.calibPath
	preset := p.preset
	actMethod := p.actMethod
	pct := p.percentile
	wMethod := p.weightMethod
	maxS := p.maxSamples
	bc := p.biasCorrection
	cle := p.cle
	sens := p.sensitivity
	dump := p.dumpOutputs

	var ovSpecs []string
	keys := make([]string, 0, len(p.overrides))
	for k := range p.overrides {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		if sp := p.overrides[k].toCLISpec(); sp != "" {
			ovSpecs = append(ovSpecs, sp)
		}
	}

	runCmd := func() tea.Msg {
		defer close(ch)
		stageDir, stageCleanup, serr := workbench.MakeStageDir(targetOut)
		if serr != nil {
			return quantDoneMsg{taskID: tid, err: serr}
		}
		defer stageCleanup()

		calibArg := calibArgIn
		cleanup := func() {}
		if calibArg != "" {
			info, ierr := clientCopy.InspectModel(ctx, onnxPath)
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
			pcfg, perr := calibprep.ResolvePreset(preset, sugg)
			if perr != nil {
				return quantDoneMsg{taskID: tid, err: perr}
			}
			prep, perr := calibprep.PrepareContext(ctx, calibArg, inShape, pcfg, maxS)
			if perr != nil {
				return quantDoneMsg{taskID: tid, err: perr}
			}
			cleanup = prep.Cleanup
			calibArg = prep.Path
		}
		defer cleanup()

		req := coreclient.QuantizeRequest{
			ONNXPath:        onnxPath,
			OutDir:          stageDir,
			Pipeline:        pipe,
			CalibPath:       calibArg,
			Method:          actMethod,
			Percentile:      pct,
			WeightMethod:    wMethod,
			MaxSamples:      maxS,
			BiasCorrection:  bc,
			CLE:             cle,
			Sensitivity:     sens,
			DumpOutputsPath: dump,
			CacheDir:        cacheDir,
			NoCache:         noCache,
			LayerOverrides:  ovSpecs,
		}
		res, err := clientCopy.QuantizeStream(ctx, req, func(ev coreclient.CoreEvent) {
			select {
			case ch <- ev:
			default:
			}
		})
		if err != nil {
			return quantDoneMsg{taskID: tid, err: err}
		}
		rep, rerr := quantreport.LoadReport(filepath.Join(stageDir, "quant_report.json"))
		if rerr != nil {
			return quantDoneMsg{taskID: tid, res: res, err: rerr}
		}
		_ = quantreport.WriteHTML(rep, filepath.Join(stageDir, "quant_report.html"))

		// Commit staging directory atomically only after full verification & report generation!
		if swapErr := workbench.AtomicSwapDir(stageDir, targetOut); swapErr != nil {
			return quantDoneMsg{taskID: tid, err: swapErr}
		}
		return quantDoneMsg{
			taskID:   tid,
			res:      res,
			report:   rep,
			profPath: filepath.Join(targetOut, "quant_profile.json"),
			htmlPath: filepath.Join(targetOut, "quant_report.html"),
		}
	}
	return tea.Batch(runCmd, waitNextQuantEvent(ch, tid))
}

func (p *QuantizePlugin) HandleMsg(msg tea.Msg) tea.Cmd {
	switch m := msg.(type) {
	case quantEventMsg:
		if p.evCh == nil || (m.taskID != 0 && m.taskID != p.activeTaskID) {
			return nil
		}
		ev := m.ev
		if ev.Event == "progress" {
			p.host.UpdateProgress(ev.Percent)
			if ev.I18nKey != "" {
				line := fmt.Sprintf("[%3d%%] %s", ev.Percent, p.host.Loc().T(ev.I18nKey))
				if ev.Message != "" {
					line += " · " + ev.Message
				}
				p.host.Log(line)
			} else if ev.Message != "" {
				p.host.Log(fmt.Sprintf("[%3d%%] %s", ev.Percent, ev.Message))
			}
		} else if ev.Event == "error" {
			msgStr := p.host.Loc().TFallback("diag."+ev.Code, ev.Message)
			p.host.SetError(msgStr)
			p.host.Log(msgStr)
		}
		return waitNextQuantEvent(p.evCh, p.activeTaskID)

	case quantDoneMsg:
		if m.taskID != 0 && m.taskID != p.activeTaskID {
			return nil
		}
		p.evCh = nil
		if m.err != nil {
			p.pendingUndoToggle = false
			p.pendingStrategy = quantStrategySnapshot{}
			p.status = workbench.StatusFail
			var cerr *coreclient.CoreError
			if errors.As(m.err, &cerr) {
				p.host.SetError(p.host.Loc().TFallback("diag."+cerr.Code, cerr.Message))
			} else {
				p.host.SetError(m.err.Error())
			}
			p.host.Log(p.host.Loc().T("error.generic", map[string]any{"msg": m.err.Error()}))
			p.host.FinishTask("quantize", m.taskID, m.err, false)
			return nil
		}
		p.host.UpdateProgress(100)
		if p.report != nil {
			p.prevReport = p.report
		}
		p.report = m.report
		p.profPath = m.profPath
		p.htmlPath = m.htmlPath
		nextStrat := p.pendingStrategy
		if !nextStrat.valid {
			nextStrat = p.captureStrategy()
		}
		if p.committedStrategy.valid && !strategyEqual(p.committedStrategy, nextStrat) {
			p.prevStrategy = p.committedStrategy
		}
		p.committedStrategy = nextStrat
		p.pendingStrategy = quantStrategySnapshot{}
		p.s.MarkProjectDirty(p.host)
		if m.report != nil {
			if _, herr := project.SaveLightweightHistory(p.historyWriteBaseDir(), m.report); herr != nil {
				p.host.Log("Save history snapshot failed: " + herr.Error())
			}
		}
		if p.crossVersionBaseline && p.prevReport != nil {
			p.diffMode = true
			p.crossVersionBaseline = false
			p.host.Log(p.host.Loc().TFallback("log.project_diff_auto",
				"Cross-version re-quantize detected: enabled Diff against pre-upgrade baseline report."))
		}
		if m.profPath != "" {
			p.s.LatestQuantProfile = m.profPath
			p.host.Bus().Publish("quant.completed", m.profPath)
		}
		p.cursor = 0
		p.scroll = 0
		p.chartPan = 0
		p.showConfig = false
		warn := false
		if m.report != nil {
			s := m.report.Summary
			warn = s.HighRiskCount > 0
			p.host.Log(fmt.Sprintf("%s (%s, %d): Out SQNR=%.2f dB, Cos=%.5f, %dP/%dW/%dH",
				p.host.Loc().T("status.quant_done"), s.ActMethod, s.CalibSamples,
				s.OutputSQNRdB, s.OutputCosineSim, s.PassCount, s.WarnCount, s.HighRiskCount))
			if s.CacheStatus != "" && s.CacheStatus != "disabled" {
				p.host.Log(p.host.Loc().TFallback("log.quant_cache_hit",
					"Cache: {status} (reused {reused}/{total} layers, fp32_hit={fp32})",
					map[string]any{
						"status": s.CacheStatus,
						"reused": s.CacheReusedLayers,
						"total":  s.TotalLayers,
						"fp32":   s.CacheFP32Hit,
					}))
			}
		}
		if warn {
			p.status = workbench.StatusWarn
		} else {
			p.status = workbench.StatusPass
		}
		if p.pendingUndoToggle {
			p.undoIsRedo = !p.undoIsRedo
			p.pendingUndoToggle = false
			if p.undoIsRedo {
				p.host.SetStatus("status.quant_undo_done")
			} else {
				p.host.SetStatus("status.quant_redo_done")
			}
		} else {
			p.host.SetStatus("status.quant_done")
		}
		p.host.RefreshLayout()
		p.host.FinishTask("quantize", m.taskID, nil, warn)
	}
	return nil
}

func (p *QuantizePlugin) filteredLayers() []quantreport.LayerMetrics {
	if p.report == nil {
		return nil
	}
	q := strings.ToLower(strings.TrimSpace(p.searchQuery))
	out := make([]quantreport.LayerMetrics, 0, len(p.report.Layers))
	for _, l := range p.report.Layers {
		if q != "" &&
			!strings.Contains(strings.ToLower(l.Name), q) &&
			!strings.Contains(strings.ToLower(l.OpType), q) &&
			!strings.Contains(strings.ToLower(l.OutName), q) {
			continue
		}
		_, hasLocalOv := p.overrides[l.Name]
		risk := p.evalLayerRisk(l)
		switch p.filterMode {
		case qFilterRisk:
			if risk != "WARN" && risk != "HIGH_RISK" {
				continue
			}
		case qFilterHigh:
			if risk != "HIGH_RISK" {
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
	switch p.sortMode {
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

func (p *QuantizePlugin) HandleKey(msg tea.KeyMsg, focusedPane string) (bool, tea.Cmd) {
	key := msg.String()
	if p.ovrOpen {
		return true, p.handleOverrideKey(msg)
	}
	if p.histOpen {
		return true, p.handleHistoryKey(msg)
	}
	if p.riskOpen {
		return true, p.handleRiskKey(msg)
	}
	if p.searchMode {
		switch key {
		case "esc":
			p.searchMode = false
			p.searchQuery = ""
			p.cursor = 0
		case "enter":
			p.searchMode = false
			p.cursor = 0
		case "backspace":
			r := []rune(p.searchQuery)
			if len(r) > 0 {
				p.searchQuery = string(r[:len(r)-1])
				p.cursor = 0
			}
		default:
			for _, r := range msg.Runes {
				if isPrintableInputRune(r) {
					p.searchQuery += string(r)
					p.cursor = 0
				}
			}
		}
		return true, nil
	}

	// Flattened setup view
	if p.showConfig || p.report == nil {
		return p.handleSetupKey(msg)
	}

	// Chart zoom keys work anywhere in report view; ←/→ pan when SQNR chart is focused
	switch key {
	case "+", "=":
		p.zoomChart(1)
		return true, nil
	case "-":
		p.zoomChart(-1)
		return true, nil
	case "0":
		p.chartZoom = 1
		p.chartPan = 0
		return true, nil
	}
	if focusedPane == "quant_sqnr" {
		switch key {
		case "left":
			p.chartPan = maxInt(0, p.chartPan-maxInt(1, len(p.report.Layers)/(p.chartZoom*4)))
			return true, nil
		case "right":
			start, end := p.chartWindow()
			win := end - start
			p.chartPan = minInt(maxInt(0, len(p.report.Layers)-win), p.chartPan+maxInt(1, len(p.report.Layers)/(p.chartZoom*4)))
			return true, nil
		}
	}

	layers := p.filteredLayers()
	switch key {
	case "up", "k":
		if p.cursor > 0 {
			p.cursor--
			p.centerChartOnCursor()
		}
		return true, nil
	case "down", "j":
		if p.cursor+1 < len(layers) {
			p.cursor++
			p.centerChartOnCursor()
		}
		return true, nil
	case "pgup":
		p.cursor = maxInt(0, p.cursor-8)
		p.centerChartOnCursor()
		return true, nil
	case "pgdown":
		if len(layers) > 0 {
			p.cursor = minInt(len(layers)-1, p.cursor+8)
			p.centerChartOnCursor()
		}
		return true, nil
	case "s":
		p.sortMode = (p.sortMode + 1) % 4
		p.cursor = 0
		return true, nil
	case "f":
		p.filterMode = (p.filterMode + 1) % 5
		p.cursor = 0
		return true, nil
	case "/":
		p.searchMode = true
		return true, nil
	case "d":
		p.diffMode = !p.diffMode
		return true, nil
	case "m":
		p.cycleHistMode()
		return true, nil
	case "t":
		p.openRiskModal()
		return true, nil
	case "g":
		// Quick toggle histogram pane visibility
		p.showHist = !p.showHist
		p.host.RefreshLayout()
		return true, nil
	case "o":
		p.toggleConfigView()
		return true, nil
	case "r":
		return true, p.StartQuantize()
	case "R":
		return true, p.StartQuantizeFull()
	case "e":
		p.exportReport()
		return true, nil
	case "b":
		p.bindToCompile()
		return true, nil
	case "u":
		return true, p.UndoLastStrategy()
	case "x":
		p.overrides = make(map[string]layerOverrideDraft)
		p.s.MarkProjectDirty(p.host)
		return true, nil
	case "enter", " ":
		p.openOverrideForCursor(layers)
		return true, nil
	}
	return false, nil
}

func (p *QuantizePlugin) handleSetupKey(msg tea.KeyMsg) (bool, tea.Cmd) {
	key := msg.String()
	if p.cfgEdit {
		switch key {
		case "esc":
			p.cfgEdit = false
			p.cfgBuf = ""
		case "enter":
			p.commitSetupEdit()
			p.cfgEdit = false
		case "backspace":
			r := []rune(p.cfgBuf)
			if len(r) > 0 {
				p.cfgBuf = string(r[:len(r)-1])
			}
		default:
			for _, r := range msg.Runes {
				if isPrintableInputRune(r) {
					p.cfgBuf += string(r)
				}
			}
		}
		return true, nil
	}
	maxRow := 12 // 0..11 + Run; 12 = View Report if exists
	if p.report != nil {
		maxRow = 13
	}
	switch key {
	case "up", "k":
		if p.cfgCursor > 0 {
			p.cfgCursor--
		}
		return true, nil
	case "down", "j":
		if p.cfgCursor+1 < maxRow {
			p.cfgCursor++
		}
		return true, nil
	case "o":
		if p.report != nil {
			p.showConfig = false
			p.host.RefreshLayout()
		}
		return true, nil
	case "r":
		return true, p.StartQuantize()
	case "R":
		return true, p.StartQuantizeFull()
	case "delete", "backspace":
		if p.cfgCursor == 0 {
			p.calibPath = ""
			p.s.MarkProjectDirty(p.host)
		} else if p.cfgCursor == 10 {
			p.outDir = "./quant_out"
			p.s.MarkProjectDirty(p.host)
		}
		return true, nil
	case "enter", " ":
		return true, p.activateSetupRow(p.cfgCursor)
	}
	return false, nil
}

func (p *QuantizePlugin) activateSetupRow(row int) tea.Cmd {
	p.cfgEdit = false
	p.cfgBuf = ""
	loc := p.host.Loc()
	switch row {
	case 0: // Calibration path -> directly open PathPicker!
		p.host.OpenPicker(loc.T("picker.open_calib"), p.calibPath, workbench.PickerAny, []string{".npy", ".npz", ".txt", ".json", ".jpg", ".png"}, func(sel string) tea.Cmd {
			p.calibPath = coreclient.SanitizeInputPath(sel)
			p.s.MarkProjectDirty(p.host)
			return nil
		})
	case 1:
		p.preset = cycleString(p.preset, []string{"auto", "yolo", "imagenet", "raw-01", "custom"})
		p.s.MarkProjectDirty(p.host)
	case 2:
		p.actMethod = cycleString(p.actMethod, []string{"minmax", "percentile", "entropy", "mse"})
		p.s.MarkProjectDirty(p.host)
	case 3:
		p.cfgEdit = true
		p.cfgBuf = strconv.FormatFloat(p.percentile, 'f', -1, 64)
	case 4:
		p.weightMethod = cycleString(p.weightMethod, []string{"per_channel_minmax", "per_channel_mse"})
		p.s.MarkProjectDirty(p.host)
	case 5:
		p.cfgEdit = true
		p.cfgBuf = strconv.Itoa(p.maxSamples)
	case 6:
		p.biasCorrection = !p.biasCorrection
		p.s.MarkProjectDirty(p.host)
	case 7:
		p.cle = !p.cle
		p.s.MarkProjectDirty(p.host)
	case 8:
		p.sensitivity = !p.sensitivity
		p.s.MarkProjectDirty(p.host)
	case 9:
		p.useCache = !p.useCache
		p.s.MarkProjectDirty(p.host)
	case 10: // Output directory -> directly open PathPicker!
		p.host.OpenPicker(loc.T("picker.open_out"), p.outDir, workbench.PickerDir, nil, func(sel string) tea.Cmd {
			if sel == "" {
				p.outDir = "./quant_out"
			} else {
				p.outDir = coreclient.SanitizeInputPath(sel)
			}
			p.s.MarkProjectDirty(p.host)
			return nil
		})
	case 11:
		return p.StartQuantize()
	case 12:
		if p.report != nil {
			p.showConfig = false
			p.host.RefreshLayout()
		}
	}
	return nil
}

func (p *QuantizePlugin) commitSetupEdit() {
	val := strings.TrimSpace(p.cfgBuf)
	switch p.cfgCursor {
	case 3:
		if f, err := strconv.ParseFloat(val, 64); err == nil && f > 50 && f <= 100 {
			p.percentile = f
			p.s.MarkProjectDirty(p.host)
			p.host.SetError("")
		} else if val != "" {
			p.host.SetError("Percentile must be in (50, 100]")
		}
	case 5:
		if n, err := strconv.Atoi(val); err == nil && n >= 0 {
			p.maxSamples = n
			p.s.MarkProjectDirty(p.host)
			p.host.SetError("")
		} else if val != "" {
			p.host.SetError("Max samples must be an integer >= 0")
		}
	}
}

func (p *QuantizePlugin) openOverrideForCursor(layers []quantreport.LayerMetrics) {
	if len(layers) == 0 || p.cursor >= len(layers) {
		return
	}
	sel := layers[p.cursor]
	draft, ok := p.overrides[sel.Name]
	if !ok {
		draft = layerOverrideDraft{LayerName: sel.Name, OutName: sel.OutName}
	}
	p.draft = draft
	p.ovrOpen = true
	p.ovrCursor = 0
	p.ovrEdit = false
}

func (p *QuantizePlugin) commitOvrEdit() {
	if !p.ovrEdit {
		return
	}
	val := strings.TrimSpace(p.ovrBuf)
	if strings.Contains(val, ",") {
		p.host.SetError("Override value must not contain ','")
		p.ovrEdit = false
		p.ovrBuf = ""
		return
	}
	if p.ovrCursor == 1 {
		if val == "" {
			p.draft.Percentile = ""
			p.host.SetError("")
		} else if f, err := strconv.ParseFloat(val, 64); err == nil && f > 50 && f <= 100 {
			p.draft.Percentile = val
			p.host.SetError("")
		} else {
			p.host.SetError("Override percentile must be in (50, 100]")
		}
	} else if p.ovrCursor == 3 {
		if val == "" {
			p.draft.FixedScale = ""
			p.host.SetError("")
		} else if f, err := strconv.ParseFloat(val, 64); err == nil && f > 0 && !math.IsNaN(f) && !math.IsInf(f, 0) {
			p.draft.FixedScale = val
			p.host.SetError("")
		} else {
			p.host.SetError("Override fixed scale must be a finite number > 0")
		}
	}
	p.ovrEdit = false
	p.ovrBuf = ""
}

func (p *QuantizePlugin) handleOverrideKey(msg tea.KeyMsg) tea.Cmd {
	key := msg.String()
	if p.ovrEdit {
		switch key {
		case "esc":
			p.ovrEdit = false
			p.ovrBuf = ""
		case "enter":
			p.commitOvrEdit()
		case "backspace":
			r := []rune(p.ovrBuf)
			if len(r) > 0 {
				p.ovrBuf = string(r[:len(r)-1])
			}
		default:
			for _, r := range msg.Runes {
				if isPrintableInputRune(r) {
					p.ovrBuf += string(r)
				}
			}
		}
		return nil
	}
	switch key {
	case "esc", "q":
		p.ovrOpen = false
	case "up", "k":
		if p.ovrCursor > 0 {
			p.ovrCursor--
		}
	case "down", "j":
		if p.ovrCursor < 6 {
			p.ovrCursor++
		}
	case "enter", " ":
		switch p.ovrCursor {
		case 0:
			p.draft.ActMethod = cycleString(p.draft.ActMethod, []string{"", "minmax", "percentile", "entropy", "mse"})
		case 1:
			p.ovrEdit = true
			p.ovrBuf = p.draft.Percentile
		case 2:
			p.draft.WeightMethod = cycleString(p.draft.WeightMethod, []string{"", "per_channel_minmax", "per_channel_mse"})
		case 3:
			p.ovrEdit = true
			p.ovrBuf = p.draft.FixedScale
		case 4:
			p.draft.BiasCorrect = cycleString(p.draft.BiasCorrect, []string{"", "on", "off"})
		case 5:
			if p.draft.isEmpty() {
				delete(p.overrides, p.draft.LayerName)
			} else {
				p.overrides[p.draft.LayerName] = p.draft
			}
			p.s.MarkProjectDirty(p.host)
			p.ovrOpen = false
		case 6:
			delete(p.overrides, p.draft.LayerName)
			p.s.MarkProjectDirty(p.host)
			p.ovrOpen = false
		}
	}
	return nil
}

func (p *QuantizePlugin) HandleMouse(ev workbench.PaneMouseEvent) tea.Cmd {
	msg := ev.Msg
	// Handle drag release anywhere
	if p.chartDragging {
		if msg.Action == tea.MouseActionRelease {
			p.chartDragging = false
			return nil
		}
		if msg.Action == tea.MouseActionMotion && p.report != nil && p.chartZoom > 1 {
			dx := p.chartDragStart - ev.LocalX
			n := len(p.report.Layers)
			win := maxInt(6, n/p.chartZoom)
			deltaIdx := dx * win / maxInt(1, ev.W-4)
			p.chartPan = maxInt(0, minInt(n-win, p.chartPanStart+deltaIdx))
			return nil
		}
	}

	// Setup form mouse clicks
	if ev.PaneID == "quant_setup" {
		if msg.Action == tea.MouseActionPress && (msg.Button == tea.MouseButtonWheelUp || msg.Button == tea.MouseButtonWheelDown) {
			p.cfgEdit = false
			p.cfgBuf = ""
			maxRow := 12
			if p.report != nil {
				maxRow = 13
			}
			if msg.Button == tea.MouseButtonWheelUp && p.cfgCursor > 0 {
				p.cfgCursor--
			} else if msg.Button == tea.MouseButtonWheelDown && p.cfgCursor+1 < maxRow {
				p.cfgCursor++
			}
			return nil
		}
		if msg.Action == tea.MouseActionPress && msg.Button == tea.MouseButtonLeft {
			if p.cfgEdit {
				p.commitSetupEdit()
			}
			p.cfgEdit = false
			p.cfgBuf = ""
			// Rows start at LocalY=4 inside setup card
			row := ev.LocalY - 4
			if row >= 0 && row <= 12 {
				if row == 0 && p.calibPath != "" && ev.LocalX >= ev.W-6 {
					p.cfgCursor = 0
					p.calibPath = ""
					p.s.MarkProjectDirty(p.host)
					return nil
				}
				if row == 11 {
					return p.activateSetupRow(11)
				}
				if row == 12 && p.report != nil {
					return p.activateSetupRow(12)
				}
				if row < 11 {
					p.cfgCursor = row
					return p.activateSetupRow(row)
				}
			}
		}
		return nil
	}

	// Wheel scroll on detail pane
	if ev.PaneID == "quant_detail" {
		if msg.Action == tea.MouseActionPress && msg.Button == tea.MouseButtonWheelUp {
			if p.detailScroll > 0 {
				p.detailScroll--
			}
			return nil
		}
		if msg.Action == tea.MouseActionPress && msg.Button == tea.MouseButtonWheelDown {
			p.detailScroll++
			return nil
		}
		if msg.Action == tea.MouseActionPress && msg.Button == tea.MouseButtonLeft && ev.LocalY == 0 {
			loc := p.host.Loc()
			wBtn := lipgloss.Width("Enter "+loc.T("quant.detail.override")) + 4
			if ev.LocalX >= ev.W-wBtn {
				p.openOverrideForCursor(p.filteredLayers())
			}
			return nil
		}
	}

	// Clickable top-border actions on quant_summary
	if ev.PaneID == "quant_summary" && msg.Action == tea.MouseActionPress && msg.Button == tea.MouseButtonLeft && ev.LocalY == 0 {
		loc := p.host.Loc()
		th := p.host.Theme()
		rx := ev.W - 3 - ev.LocalX
		wBind := lipgloss.Width(workbench.Mnemonic(loc.T("action.bind_compile"), 'b', th, false))
		wRep := lipgloss.Width(workbench.Mnemonic(loc.T("action.export_report"), 'e', th, false))
		wDiff := lipgloss.Width(workbench.Mnemonic(loc.T("action.diff"), 'd', th, false))
		wSetup := lipgloss.Width(workbench.Mnemonic(loc.T("action.setup_view"), 'o', th, false))
		wUndo := lipgloss.Width(workbench.Mnemonic(p.undoPillLabel(), 'u', th, false))
		wRun := lipgloss.Width(workbench.Mnemonic(loc.T("action.run"), 'r', th, false))
		cur := 0
		switch {
		case rx >= cur && rx < cur+wBind:
			p.bindToCompile()
		case rx >= cur+wBind+1 && rx < cur+wBind+1+wRep:
			p.exportReport()
		case rx >= cur+wBind+1+wRep+1 && rx < cur+wBind+1+wRep+1+wDiff:
			p.diffMode = !p.diffMode
		case rx >= cur+wBind+1+wRep+1+wDiff+1 && rx < cur+wBind+1+wRep+1+wDiff+1+wSetup:
			p.toggleConfigView()
		case rx >= cur+wBind+1+wRep+1+wDiff+1+wSetup+1 && rx < cur+wBind+1+wRep+1+wDiff+1+wSetup+1+wUndo:
			return p.UndoLastStrategy()
		case rx >= cur+wBind+1+wRep+1+wDiff+1+wSetup+1+wUndo+1 && rx < cur+wBind+1+wRep+1+wDiff+1+wSetup+1+wUndo+1+wRun:
			return p.StartQuantize()
		}
		return nil
	}

	// Clickable sort / filter on quant_table top border
	if ev.PaneID == "quant_table" && msg.Action == tea.MouseActionPress && msg.Button == tea.MouseButtonLeft && ev.LocalY == 0 {
		loc := p.host.Loc()
		rx := ev.W - 3 - ev.LocalX
		wCount := len(fmt.Sprintf("%d/%d", len(p.filteredLayers()), func() int {
			if p.report == nil {
				return 0
			}
			return len(p.report.Layers)
		}())) + 1
		wFlt := lipgloss.Width(loc.T("action.filter")) + 3 + lipgloss.Width(p.filterLabel()) + 2
		wSort := lipgloss.Width(loc.T("action.sort")) + 3 + lipgloss.Width(p.sortLabel()) + 2
		if rx >= wCount && rx < wCount+wFlt {
			p.filterMode = (p.filterMode + 1) % 5
			p.cursor = 0
			return nil
		}
		if rx >= wCount+wFlt && rx < wCount+wFlt+wSort {
			p.sortMode = (p.sortMode + 1) % 4
			p.cursor = 0
			return nil
		}
	}

	// Histogram pane top-border click cycles Log / Diff / Linear scale
	if ev.PaneID == "quant_hist" && p.report != nil && msg.Action == tea.MouseActionPress && msg.Button == tea.MouseButtonLeft && ev.LocalY == 0 {
		p.cycleHistMode()
		return nil
	}

	// Chart zoom wheel, top-border click & drag pan
	if ev.PaneID == "quant_sqnr" && p.report != nil {
		if msg.Action == tea.MouseActionPress && msg.Button == tea.MouseButtonLeft && ev.LocalY == 0 {
			if ev.LocalX >= ev.W-20 {
				p.zoomChart(1)
			}
			return nil
		}
		if msg.Action == tea.MouseActionPress && (msg.Button == tea.MouseButtonWheelUp || msg.Button == tea.MouseButtonWheelDown) {
			if msg.Button == tea.MouseButtonWheelUp {
				p.zoomChart(1)
			} else {
				p.zoomChart(-1)
			}
			return nil
		}
		if msg.Action == tea.MouseActionPress && msg.Button == tea.MouseButtonLeft {
			p.chartDragging = true
			p.chartDragStart = ev.LocalX
			p.chartPanStart = p.chartPan
			return nil
		}
	}

	// Layer table wheel & click / double-click
	if ev.PaneID == "quant_table" {
		layers := p.filteredLayers()
		if msg.Action == tea.MouseActionPress && (msg.Button == tea.MouseButtonWheelUp || msg.Button == tea.MouseButtonWheelDown) {
			if msg.Button == tea.MouseButtonWheelUp {
				p.cursor = maxInt(0, p.cursor-2)
			} else if len(layers) > 0 {
				p.cursor = minInt(len(layers)-1, p.cursor+2)
			}
			p.centerChartOnCursor()
			return nil
		}
		if msg.Action == tea.MouseActionPress && msg.Button == tea.MouseButtonLeft {
			headerRows := 3 // border + hdr + div
			if p.searchMode || p.searchQuery != "" {
				headerRows++
			}
			idx := p.scroll + (ev.LocalY - headerRows)
			if idx >= 0 && idx < len(layers) {
				now := time.Now()
				isDouble := (idx == p.lastClickRow && now.Sub(p.lastClickTime) < 480*time.Millisecond)
				p.cursor = idx
				p.lastClickRow = idx
				p.lastClickTime = now
				p.centerChartOnCursor()
				if isDouble {
					p.openOverrideForCursor(layers)
				}
			}
			return nil
		}
	}
	return nil
}

func (p *QuantizePlugin) commitRiskEdit() {
	if !p.riskEdit {
		return
	}
	raw := strings.TrimSpace(p.riskBuf)
	f, err := strconv.ParseFloat(raw, 64)
	if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
		p.host.SetError("Invalid threshold number: " + raw)
		p.riskEdit = false
		p.riskBuf = ""
		return
	}
	next := p.riskDraft
	switch p.riskCursor {
	case 3:
		next.PassSQNR = f
	case 4:
		next.WarnSQNR = f
	case 5:
		if !(f > 0 && f <= 1) {
			p.host.SetError("Pass Cosine must be in (0, 1]")
			p.riskEdit = false
			p.riskBuf = ""
			return
		}
		next.PassCos = f
	case 6:
		if !(f > 0 && f <= 1) {
			p.host.SetError("Warn Cosine must be in (0, 1]")
			p.riskEdit = false
			p.riskBuf = ""
			return
		}
		next.WarnCos = f
	case 7:
		if !(f >= 0 && f <= 100) {
			p.host.SetError("Warn Clip% must be in [0, 100]")
			p.riskEdit = false
			p.riskBuf = ""
			return
		}
		next.WarnClipPct = f
	case 8:
		if !(f >= 0 && f <= 100) {
			p.host.SetError("High Clip% must be in [0, 100]")
			p.riskEdit = false
			p.riskBuf = ""
			return
		}
		next.HighClipPct = f
	}
	if next.PassSQNR < next.WarnSQNR {
		p.host.SetError("Pass SQNR must be >= Warn SQNR")
	} else if next.PassCos < next.WarnCos {
		p.host.SetError("Pass Cosine must be >= Warn Cosine")
	} else if next.WarnClipPct > next.HighClipPct {
		p.host.SetError("Warn Clip% must be <= High Clip%")
	} else {
		p.riskDraft = next
		p.host.SetError("")
	}
	p.riskEdit = false
	p.riskBuf = ""
}

func (p *QuantizePlugin) handleRiskKey(msg tea.KeyMsg) tea.Cmd {
	key := msg.String()
	if p.riskEdit {
		switch key {
		case "esc":
			p.riskEdit = false
			p.riskBuf = ""
		case "enter":
			p.commitRiskEdit()
		case "backspace":
			r := []rune(p.riskBuf)
			if len(r) > 0 {
				p.riskBuf = string(r[:len(r)-1])
			}
		default:
			for _, r := range msg.Runes {
				if (r >= '0' && r <= '9') || r == '.' || r == '-' {
					p.riskBuf += string(r)
				}
			}
		}
		return nil
	}
	switch key {
	case "esc", "q":
		p.riskOpen = false
	case "up", "k":
		if p.riskCursor > 0 {
			p.riskCursor--
		}
	case "down", "j":
		if p.riskCursor < 10 {
			p.riskCursor++
		}
	case "enter", " ":
		switch p.riskCursor {
		case 0:
			p.riskDraft = defaultRiskThresholds()
		case 1:
			p.riskDraft = detectionRiskThresholds()
		case 2:
			p.riskDraft = relaxedRiskThresholds()
		case 3:
			p.riskEdit = true
			p.riskBuf = strconv.FormatFloat(p.riskDraft.PassSQNR, 'f', -1, 64)
		case 4:
			p.riskEdit = true
			p.riskBuf = strconv.FormatFloat(p.riskDraft.WarnSQNR, 'f', -1, 64)
		case 5:
			p.riskEdit = true
			p.riskBuf = strconv.FormatFloat(p.riskDraft.PassCos, 'f', -1, 64)
		case 6:
			p.riskEdit = true
			p.riskBuf = strconv.FormatFloat(p.riskDraft.WarnCos, 'f', -1, 64)
		case 7:
			p.riskEdit = true
			p.riskBuf = strconv.FormatFloat(p.riskDraft.WarnClipPct, 'f', -1, 64)
		case 8:
			p.riskEdit = true
			p.riskBuf = strconv.FormatFloat(p.riskDraft.HighClipPct, 'f', -1, 64)
		case 9:
			p.riskThresh = p.riskDraft
			p.syncStatusFromReport()
			if p.report != nil && p.htmlPath != "" {
				_ = p.writeHTMLWithThresholds(p.htmlPath)
			}
			p.s.MarkProjectDirty(p.host)
			p.riskOpen = false
		case 10:
			p.riskThresh = defaultRiskThresholds()
			p.riskDraft = p.riskThresh
			p.syncStatusFromReport()
			if p.report != nil && p.htmlPath != "" {
				_ = p.writeHTMLWithThresholds(p.htmlPath)
			}
			p.s.MarkProjectDirty(p.host)
			p.riskOpen = false
		}
	}
	return nil
}

func (p *QuantizePlugin) handleHistoryKey(msg tea.KeyMsg) tea.Cmd {
	total := len(p.histEntries) + 1 // +1 for "browse external .json..."
	switch msg.String() {
	case "esc", "q":
		p.histOpen = false
	case "up", "k":
		if p.histCursor > 0 {
			p.histCursor--
		}
	case "down", "j":
		if p.histCursor+1 < total {
			p.histCursor++
		}
	case "enter", " ":
		p.histOpen = false
		if p.histCursor >= 0 && p.histCursor < len(p.histEntries) {
			e := p.histEntries[p.histCursor]
			rep, err := quantreport.LoadReport(e.FullPath)
			if err != nil {
				p.host.SetError(err.Error())
				p.host.Log("Load history baseline failed: " + err.Error())
				return nil
			}
			p.prevReport = rep
			p.diffMode = true
			p.host.Log(p.host.Loc().TFallback("log.diff_baseline_loaded", "Diff baseline loaded: {path}", map[string]any{"path": e.Filename}))
			return nil
		}
		p.browseExternalBaseline()
	}
	return nil
}

// HandleModalMouse handles mouse strictly inside the active modal (zero bleed-through).
func (p *QuantizePlugin) HandleModalMouse(msg tea.MouseMsg, w, h int) tea.Cmd {
	if p.histOpen {
		total := len(p.histEntries) + 1
		mw := minInt(76, maxInt(48, w-6))
		mh := minInt(h-4, total+4)
		mx, my := workbench.CenterBounds(w, h, mw, mh)
		if msg.Action == tea.MouseActionPress && (msg.Button == tea.MouseButtonWheelUp || msg.Button == tea.MouseButtonWheelDown) {
			if msg.Button == tea.MouseButtonWheelUp && p.histCursor > 0 {
				p.histCursor--
			} else if msg.Button == tea.MouseButtonWheelDown && p.histCursor+1 < total {
				p.histCursor++
			}
			return nil
		}
		if msg.Action != tea.MouseActionPress || msg.Button != tea.MouseButtonLeft {
			return nil
		}
		if msg.X < mx || msg.X >= mx+mw || msg.Y < my || msg.Y >= my+mh {
			p.histOpen = false
			return nil
		}
		ly := msg.Y - my
		if ly == 0 && msg.X-mx >= mw-9 {
			p.histOpen = false
			return nil
		}
		idx := ly - 1
		if idx >= 0 && idx < total {
			p.histCursor = idx
			return p.handleHistoryKey(tea.KeyMsg{Type: tea.KeyEnter})
		}
		return nil
	}
	if p.riskOpen {
		mw := minInt(66, maxInt(44, w-6))
		mh := 16 // 14 lines + 2 border
		mx, my := workbench.CenterBounds(w, h, mw, mh)
		if msg.Action == tea.MouseActionPress && (msg.Button == tea.MouseButtonWheelUp || msg.Button == tea.MouseButtonWheelDown) {
			p.riskEdit = false
			p.riskBuf = ""
			if msg.Button == tea.MouseButtonWheelUp && p.riskCursor > 0 {
				p.riskCursor--
			} else if msg.Button == tea.MouseButtonWheelDown && p.riskCursor < 10 {
				p.riskCursor++
			}
			return nil
		}
		if msg.Action != tea.MouseActionPress || msg.Button != tea.MouseButtonLeft {
			return nil
		}
		if msg.X < mx || msg.X >= mx+mw || msg.Y < my || msg.Y >= my+mh {
			p.riskOpen = false
			p.riskEdit = false
			p.riskBuf = ""
			return nil
		}
		localY := msg.Y - my
		localX := msg.X - mx
		if localY == 0 && localX >= mw-9 {
			p.riskOpen = false
			p.riskEdit = false
			p.riskBuf = ""
			return nil
		}
		// 1=row0, 2=row1, 3=row2, 4=div, 5..10=rows3..8, 11=div, 12=row9(apply), 13=row10(reset)
		mapped := -1
		switch localY {
		case 1, 2, 3:
			mapped = localY - 1
		case 5, 6, 7, 8, 9, 10:
			mapped = localY - 2
		case 12:
			mapped = 9
		case 13:
			mapped = 10
		}
		if mapped >= 0 {
			if p.riskEdit {
				p.commitRiskEdit()
			}
			p.riskCursor = mapped
			p.handleRiskKey(tea.KeyMsg{Type: tea.KeyEnter})
		}
		return nil
	}
	if !p.ovrOpen {
		return nil
	}
	mw := minInt(66, maxInt(44, w-6))
	mh := 14 // 12 lines + 2 border
	mx := maxInt(0, (w-mw)/2)
	my := maxInt(0, (h-mh)/2)

	if msg.Action == tea.MouseActionPress && (msg.Button == tea.MouseButtonWheelUp || msg.Button == tea.MouseButtonWheelDown) {
		p.ovrEdit = false
		p.ovrBuf = ""
		if msg.Button == tea.MouseButtonWheelUp && p.ovrCursor > 0 {
			p.ovrCursor--
		} else if msg.Button == tea.MouseButtonWheelDown && p.ovrCursor < 6 {
			p.ovrCursor++
		}
		return nil
	}
	if msg.Action != tea.MouseActionPress || msg.Button != tea.MouseButtonLeft {
		return nil
	}
	// Click outside modal or top-right Esc closes
	if msg.X < mx || msg.X >= mx+mw || msg.Y < my || msg.Y >= my+mh {
		p.ovrOpen = false
		p.ovrEdit = false
		p.ovrBuf = ""
		return nil
	}
	localY := msg.Y - my
	localX := msg.X - mx
	if localY == 0 && localX >= mw-9 {
		p.ovrOpen = false
		p.ovrEdit = false
		p.ovrBuf = ""
		return nil
	}
	// Row mapping inside modal box:
	// 1=Target, 2=div, 3=row0, 4=row1, 5=row2, 6=row3, 7=row4, 8=div, 9=Save(row5), 10=Clear(row6)
	mapped := -1
	switch localY {
	case 3, 4, 5, 6, 7:
		mapped = localY - 3
	case 9:
		mapped = 5
	case 10:
		mapped = 6
	}
	if mapped >= 0 {
		if p.ovrEdit {
			p.commitOvrEdit()
		}
		p.ovrCursor = mapped
		p.handleOverrideKey(tea.KeyMsg{Type: tea.KeyEnter})
	}
	return nil
}

func (p *QuantizePlugin) sortLabel() string {
	loc := p.host.Loc()
	switch p.sortMode {
	case qSortSQNRAsc:
		return loc.T("quant.sort.sqnr")
	case qSortClipDesc:
		return loc.T("quant.sort.clip")
	case qSortErrDesc:
		return loc.T("quant.sort.err")
	default:
		return loc.T("quant.sort.idx")
	}
}

func (p *QuantizePlugin) filterLabel() string {
	loc := p.host.Loc()
	switch p.filterMode {
	case qFilterRisk:
		return loc.T("quant.filter.risk")
	case qFilterHigh:
		return loc.T("quant.filter.high")
	case qFilterOverridden:
		return loc.T("quant.filter.ovr")
	case qFilterConv:
		return loc.T("quant.filter.conv")
	default:
		return loc.T("quant.filter.all")
	}
}

func (p *QuantizePlugin) riskBadge(risk string) string {
	th := p.host.Theme()
	loc := p.host.Loc()
	switch risk {
	case "HIGH_RISK":
		return fg(th.Red, true).Render(loc.T("quant.risk.high"))
	case "WARN":
		return fg(th.Amber, true).Render(loc.T("quant.risk.warn"))
	default:
		return fg(th.Green, true).Render(loc.T("quant.risk.pass"))
	}
}

func (p *QuantizePlugin) RenderPane(paneID string, w, h int, focused bool) string {
	switch paneID {
	case "quant_setup":
		return p.renderSetupPane(w, h, focused)
	case "quant_summary":
		return p.renderSummaryStrip(w, h)
	case "quant_table":
		return p.renderTablePane(w, h, focused)
	case "quant_detail":
		return p.renderDetailPane(w, h, focused)
	case "quant_sqnr":
		return p.renderSQNRPane(w, h, focused)
	case "quant_hist":
		return p.renderHistPane(w, h, focused)
	}
	return ""
}

func (p *QuantizePlugin) formatPreset(v string) string {
	key := strings.ReplaceAll(v, "-", "_")
	return p.host.Loc().TFallback("choice.quant_preset."+key, v)
}

func (p *QuantizePlugin) formatActMethod(v string) string {
	return p.host.Loc().TFallback("choice.quant_method."+v, v)
}

func (p *QuantizePlugin) formatWeightMethod(v string) string {
	switch v {
	case "per_channel_minmax":
		return p.host.Loc().TFallback("choice.quant_weight.minmax", v)
	case "per_channel_mse":
		return p.host.Loc().TFallback("choice.quant_weight.mse", v)
	default:
		return v
	}
}

func (p *QuantizePlugin) formatOverrideBias(v string) string {
	if v == "" {
		return ""
	}
	loc := p.host.Loc()
	isZH := strings.HasPrefix(strings.ToLower(loc.Active()), "zh")
	switch v {
	case "on":
		if isZH {
			return loc.T("label.on") + " (on)"
		}
		return loc.T("label.on")
	case "off":
		if isZH {
			return loc.T("label.off") + " (off)"
		}
		return loc.T("label.off")
	default:
		return v
	}
}

func (p *QuantizePlugin) renderSetupPane(w, h int, focused bool) string {
	th := p.host.Theme()
	loc := p.host.Loc()
	ascii := p.host.ASCIIMode()
	innerW := maxInt(16, w-4)
	divCh := "─"
	if ascii {
		divCh = "-"
	}

	boolStr := func(v bool) string {
		if v {
			return fg(th.Green, true).Render("● " + loc.T("label.on"))
		}
		return fg(th.Dim, false).Render("○ " + loc.T("label.off"))
	}
	lw := minInt(26, maxInt(14, innerW/3))
	valAvail := maxInt(6, innerW-(2+lw+3))
	row := func(idx int, label, val string) string {
		ptr := "  "
		if p.cfgCursor == idx {
			ptr = "▸ "
		}
		if p.cfgCursor == idx && p.cfgEdit && (idx == 3 || idx == 5) {
			val = workbench.InlineEditValue(p.cfgBuf, valAvail, loc.T("input.enter_confirm"))
		}
		dispLbl := workbench.PadRight(workbench.Truncate(label, lw), lw)
		if p.cfgCursor == idx && lipgloss.Width(label) > lw {
			dispLbl = workbench.Marquee(label, lw, p.host.UITick())
		}
		txt := ptr + dispLbl + " : " + val
		if idx == 0 && p.calibPath != "" {
			clearTag := " " + fg(th.Muted, false).Render("[×]")
			gap := maxInt(1, innerW-lipgloss.Width(txt)-4)
			txt = txt + strings.Repeat(" ", gap) + clearTag
		}
		if p.cfgCursor == idx {
			return lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(workbench.PadRight(workbench.SliceColumns(txt, 0, innerW), innerW))
		}
		return workbench.SliceColumns(txt, 0, innerW)
	}

	calibVal := workbench.TailFit(p.calibPath, maxInt(4, valAvail-4-len(p.calibDirHint()))) + fg(th.Muted, false).Render(p.calibDirHint())
	if p.calibPath == "" {
		calibVal = fg(th.Dim, false).Render(loc.T("quant.cfg.synthetic"))
	}
	totalRows := 12
	if p.report != nil {
		totalRows = 13
	}
	lines := []string{
		fmt.Sprintf("  ONNX: %s", workbench.TailFit(valueOrDash(p.s.ONNXPath), maxInt(12, innerW-10))),
		fg(th.Dim, false).Render(strings.Repeat(divCh, innerW)),
		fg(th.Muted, false).Render("  " + loc.T("quant.cfg.subtitle")),
		row(0, loc.T("quant.cfg.calib"), calibVal),
		row(1, loc.T("quant.cfg.preset"), p.formatPreset(p.preset)),
		row(2, loc.T("quant.cfg.act_method"), p.formatActMethod(p.actMethod)),
		row(3, loc.T("quant.cfg.percentile"), strconv.FormatFloat(p.percentile, 'f', -1, 64)),
		row(4, loc.T("quant.cfg.weight_method"), p.formatWeightMethod(p.weightMethod)),
		row(5, loc.T("quant.cfg.max_samples"), strconv.Itoa(p.maxSamples)),
		row(6, loc.T("quant.cfg.bias_corr"), boolStr(p.biasCorrection)),
		row(7, loc.T("quant.cfg.cle"), boolStr(p.cle)),
		row(8, loc.T("quant.cfg.sensitivity"), boolStr(p.sensitivity)),
		row(9, loc.T("quant.cfg.cache"), boolStr(p.useCache)),
		row(10, loc.T("quant.cfg.out_dir"), workbench.TailFit(p.outDir, valAvail)),
		row(11, workbench.Mnemonic(loc.T("quant.cfg.run_btn"), 'r', th, p.cfgCursor == 11), "⏎"),
	}
	if p.report != nil {
		lines = append(lines, row(12, workbench.Mnemonic(loc.T("quant.cfg.back_report"), 'o', th, p.cfgCursor == 12), "⏎"))
	}
	meta := fmt.Sprintf("%d/%d", p.cfgCursor+1, totalRows)
	return workbench.TitledBox(loc.T("quant.pane.setup"), meta, strings.Join(lines, "\n"), w, h, focused, th, ascii)
}

func (p *QuantizePlugin) renderSummaryStrip(w, h int) string {
	th := p.host.Theme()
	loc := p.host.Loc()
	ascii := p.host.ASCIIMode()
	if p.report == nil {
		meta := workbench.Mnemonic(loc.T("action.setup_view"), 'o', th, false)
		return workbench.TitledBox(loc.T("quant.pane.telemetry"), meta, fg(th.Muted, false).Render("-"), w, h, false, th, ascii)
	}
	s := p.report.Summary

	passCnt, warnCnt, highCnt := p.riskCounts()
	sqnrCol := workbench.GradientColor(math.Min(1.0, math.Max(0.0, s.OutputSQNRdB/35.0)), true)
	sqnrTxt := lipgloss.NewStyle().Foreground(sqnrCol).Bold(true).Render(fmt.Sprintf("%.2fdB", s.OutputSQNRdB))
	riskTxt := fmt.Sprintf("%s/%s/%s",
		fg(th.Green, true).Render(fmt.Sprintf("%dP", passCnt)),
		fg(th.Amber, true).Render(fmt.Sprintf("%dW", warnCnt)),
		fg(th.Red, true).Render(fmt.Sprintf("%dH", highCnt)))
	bar := workbench.GradientBar(math.Min(1.0, math.Max(0.0, s.OutputSQNRdB/40.0)), 8, true, th, ascii)
	line := fmt.Sprintf("%s %d(%s) │ OUT %s %s Cos %.4f │ %s",
		loc.T("quant.kpi.cal"), s.CalibSamples, s.ActMethod, sqnrTxt, bar, s.OutputCosineSim, riskTxt)
	if p.profPath != "" && asStr(p.s.Params["quant_profile"]) == p.profPath {
		line += " │ " + fg(th.Green, true).Render("✓ "+loc.T("status.profile_active"))
	}
	if s.CacheStatus == "full_hit" {
		line += " │ " + fg(th.Green, true).Render("CACHE FULL")
	} else if s.CacheStatus == "partial_hit" {
		line += " │ " + fg(th.Accent, true).Render(fmt.Sprintf("CACHE %d/%d", s.CacheReusedLayers, s.TotalLayers))
	} else if s.CacheStatus == "fp32_hit" {
		line += " │ " + fg(th.Accent, true).Render("CACHE FP32")
	}
	if p.diffMode && p.prevReport != nil {
		d := s.OutputSQNRdB - p.prevReport.Summary.OutputSQNRdB
		col := th.Green
		if d < 0 {
			col = th.Red
		}
		line += " │ Δ " + fg(col, true).Render(fmt.Sprintf("%+.2fdB", d))
	}

	undoPill := workbench.MnemonicWithColors(p.undoPillLabel(), 'u', th.Dim, th.Dim, th.Dim, th.Dim, false)
	if p.canUndoOrRedo() {
		undoPill = workbench.Mnemonic(p.undoPillLabel(), 'u', th, p.undoIsRedo && p.prevStrategy.valid)
	}
	meta := strings.Join([]string{
		workbench.Mnemonic(loc.T("action.run"), 'r', th, false),
		undoPill,
		workbench.Mnemonic(loc.T("action.setup_view"), 'o', th, false),
		workbench.Mnemonic(loc.T("action.diff"), 'd', th, p.diffMode),
		workbench.Mnemonic(loc.T("action.export_report"), 'e', th, false),
		workbench.Mnemonic(loc.T("action.bind_compile"), 'b', th, false),
	}, " ")
	return workbench.TitledBox(loc.T("quant.pane.telemetry"), meta, line, w, h, false, th, ascii)
}

func (p *QuantizePlugin) renderTablePane(w, h int, focused bool) string {
	th := p.host.Theme()
	loc := p.host.Loc()
	ascii := p.host.ASCIIMode()
	if p.report == nil {
		return workbench.TitledBox(loc.T("quant.pane.layers"), "", fg(th.Muted, false).Render("-"), w, h, focused, th, ascii)
	}
	layers := p.filteredLayers()
	if p.cursor >= len(layers) && len(layers) > 0 {
		p.cursor = len(layers) - 1
	}
	innerW := maxInt(16, w-4)
	rowsAvail := maxInt(2, h-4)
	if p.searchMode || p.searchQuery != "" {
		rowsAvail--
	}
	if p.cursor < p.scroll {
		p.scroll = p.cursor
	}
	if p.cursor >= p.scroll+rowsAvail {
		p.scroll = p.cursor - rowsAvail + 1
	}
	if p.scroll < 0 {
		p.scroll = 0
	}

	var diffMap map[string]quantreport.LayerDiff
	if p.diffMode && p.prevReport != nil && p.report != nil {
		dr := quantreport.CompareReports(p.prevReport, p.report, "prev", "cur")
		diffMap = make(map[string]quantreport.LayerDiff, len(dr.Layers))
		for _, dl := range dr.Layers {
			diffMap[dl.Name] = dl
		}
	}

	var lines []string
	if p.searchMode || p.searchQuery != "" {
		if p.searchMode {
			lines = append(lines, fg(th.Accent, true).Render("/")+" "+workbench.InlineEditValue(p.searchQuery, maxInt(4, innerW-2), loc.T("input.enter_confirm")))
		} else {
			lines = append(lines, fg(th.Accent, true).Render("/")+" "+workbench.TailFit(p.searchQuery, maxInt(4, innerW-4)))
		}
	}

	nameW := maxInt(10, innerW-40)
	if p.diffMode && diffMap != nil {
		hdr := "  " + workbench.PadRight("#", 3) + " " +
			workbench.PadRight(workbench.Truncate(loc.T("quant.col.layer"), nameW), nameW) + " " +
			workbench.PadLeft(loc.T("quant.col.base"), 7) + " " +
			workbench.PadLeft(loc.T("quant.col.cur"), 7) + " " +
			workbench.PadLeft("ΔSQNR", 7) + " " +
			workbench.PadRight(loc.T("quant.col.risk"), 4)
		lines = append(lines, fg(th.Muted, false).Render(hdr))
	} else {
		hdr := "  " + workbench.PadRight("#", 3) + " " +
			workbench.PadRight(workbench.Truncate(loc.T("quant.col.layer"), nameW), nameW) + " " +
			workbench.PadRight(loc.T("quant.col.op"), 6) + " " +
			workbench.PadLeft("SQNR", 6) + " " +
			workbench.PadLeft("Cos", 6) + " " +
			workbench.PadLeft("Clip%", 6) + " " +
			workbench.PadRight(loc.T("quant.col.risk"), 4)
		lines = append(lines, fg(th.Muted, false).Render(hdr))
	}
	divCh := "─"
	if ascii {
		divCh = "-"
	}
	lines = append(lines, fg(th.Dim, false).Render(strings.Repeat(divCh, innerW)))

	end := minInt(len(layers), p.scroll+rowsAvail)
	for i := p.scroll; i < end; i++ {
		l := layers[i]
		_, hasLocalOv := p.overrides[l.Name]
		tag := ""
		if l.Overridden || hasLocalOv {
			tag = "*"
		}
		ptr := "  "
		if i == p.cursor {
			ptr = "▸ "
		}
		dispName := workbench.Truncate(l.Name+tag, nameW)
		if i == p.cursor && lipgloss.Width(l.Name+tag) > nameW {
			dispName = workbench.Marquee(l.Name+tag, nameW, p.host.UITick())
		}
		var row string
		risk := p.evalLayerRisk(l)
		if p.diffMode && diffMap != nil {
			dl := diffMap[l.Name]
			dCol := th.Green
			if dl.DeltaSQNRdB < -0.05 {
				dCol = th.Red
			} else if math.Abs(dl.DeltaSQNRdB) <= 0.05 {
				dCol = th.Muted
			}
			row = fmt.Sprintf("%s%-3d %s %7.2f %7.2f %s %s",
				ptr, l.OpIdx, workbench.PadRight(dispName, nameW),
				dl.BaseSQNRdB, dl.CurSQNRdB, fg(dCol, false).Render(fmt.Sprintf("%+7.2f", dl.DeltaSQNRdB)),
				p.riskBadge(risk))
		} else {
			sqCol := workbench.GradientColor(math.Min(1.0, math.Max(0.0, l.SQNRdB/35.0)), true)
			row = fmt.Sprintf("%s%-3d %s %-6s %s %6.4f %5.1f%% %s",
				ptr, l.OpIdx, workbench.PadRight(dispName, nameW), workbench.Truncate(l.OpType, 6),
				fg(sqCol, false).Render(fmt.Sprintf("%6.2f", l.SQNRdB)), l.CosineSim, l.ClipRate*100.0, p.riskBadge(risk))
		}
		if i == p.cursor {
			row = lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(workbench.PadRight(workbench.SliceColumns(row, 0, innerW), innerW))
		}
		lines = append(lines, row)
	}
	title := loc.T("quant.pane.layers")
	if p.diffMode {
		title += " [" + loc.T("action.diff") + "]"
	}
	meta := fmt.Sprintf("%s:%s %s:%s %d/%d",
		workbench.Mnemonic(loc.T("action.sort"), 's', th, false), p.sortLabel(),
		workbench.Mnemonic(loc.T("action.filter"), 'f', th, false), p.filterLabel(),
		len(layers), len(p.report.Layers))
	return workbench.TitledBox(title, meta, strings.Join(lines, "\n"), w, h, focused, th, ascii)
}

func (p *QuantizePlugin) renderDetailPane(w, h int, focused bool) string {
	th := p.host.Theme()
	loc := p.host.Loc()
	ascii := p.host.ASCIIMode()
	layers := p.filteredLayers()
	innerW := maxInt(12, w-4)
	if len(layers) == 0 || p.cursor >= len(layers) {
		return workbench.TitledBox(loc.T("quant.pane.detail"), "", fg(th.Muted, false).Render("-"), w, h, focused, th, ascii)
	}
	l := layers[p.cursor]
	ovTxt := fg(th.Dim, false).Render(loc.T("quant.ovr.default"))
	if ov, ok := p.overrides[l.Name]; ok && !ov.isEmpty() {
		ovTxt = fg(th.Amber, true).Render(ov.toCLISpec())
	} else if l.Overridden {
		ovTxt = fg(th.Amber, true).Render(loc.T("quant.ovr.active"))
	}
	barW := maxInt(6, minInt(16, innerW-32))
	utilBar := workbench.GradientBar(math.Min(1.0, math.Max(0.0, l.DynamicRangeUtil)), barW, true, th, ascii)
	lines := []string{
		fmt.Sprintf("#%d %s (%s) %s", l.OpIdx, fg(th.Accent, true).Render(l.Name), l.OpType, p.riskBadge(p.evalLayerRisk(l))),
		fmt.Sprintf("Scale %.2e · Sh %d · MSE %.2e · Max %.3f", l.OutScale, l.Shift, l.MSE, l.MaxAbsErr),
		fmt.Sprintf("%s %s %3.0f%%  Clip %.2f%%  Sat %.2f%%", loc.T("quant.detail.util"), utilBar, l.DynamicRangeUtil*100.0, l.ClipRate*100.0, l.SaturationRate*100.0),
		fmt.Sprintf("WP486 %d · %s: %s", l.WP486ClampedCount, loc.T("quant.detail.override"), ovTxt),
	}
	if l.SensitivitySQNRdB != nil {
		lines = append(lines, fmt.Sprintf("%s %.2f dB · %s", loc.T("quant.detail.sens"), *l.SensitivitySQNRdB, l.Suggestion))
	}
	availRows := maxInt(1, h-2)
	maxDS := maxInt(0, len(lines)-availRows)
	sc := minInt(p.detailScroll, maxDS)
	body := strings.Join(lines[sc:], "\n")
	return workbench.TitledBox(loc.T("quant.pane.detail"), "Enter "+loc.T("quant.detail.override"), body, w, h, focused, th, ascii)
}

func (p *QuantizePlugin) renderSQNRPane(w, h int, focused bool) string {
	th := p.host.Theme()
	loc := p.host.Loc()
	ascii := p.host.ASCIIMode()
	if p.report == nil {
		return workbench.TitledBox(loc.T("quant.pane.sqnr_curve"), "", fg(th.Muted, false).Render("-"), w, h, focused, th, ascii)
	}
	innerW := maxInt(8, w-4)
	chartH := maxInt(2, h-3)

	all := p.report.Layers
	vals := make([]float64, len(all))
	maxV := 40.0
	for i, l := range all {
		v := math.Max(0, math.Min(60, l.SQNRdB))
		vals[i] = v
		if v > maxV {
			maxV = math.Ceil(v/5.0) * 5.0
		}
	}
	layers := p.filteredLayers()
	hlIdx := -1
	if len(layers) > 0 && p.cursor < len(layers) {
		hlIdx = layers[p.cursor].OpIdx
	}
	start, end := p.chartWindow()
	chart := workbench.BrailleLineChartWindow(vals, start, end, 0, maxV, innerW, chartH, hlIdx, th, ascii)
	axis := fg(th.Dim, false).Render(fmt.Sprintf("L%d..L%d/%d (%dx) │ 0..%.0fdB │ mean %.1f │ min %.1f",
		start, maxInt(0, end-1), len(all), p.chartZoom, maxV, p.report.Summary.MeanSQNRdB, p.report.Summary.MinSQNRdB))
	meta := "+/- " + loc.T("quant.chart.zoom") + " · ←/→"
	return workbench.TitledBox(loc.T("quant.pane.sqnr_curve"), meta, chart+"\n"+workbench.Truncate(axis, innerW), w, h, focused, th, ascii)
}

func (p *QuantizePlugin) renderHistPane(w, h int, focused bool) string {
	th := p.host.Theme()
	loc := p.host.Loc()
	ascii := p.host.ASCIIMode()
	innerW := maxInt(8, w-4)
	chartH := maxInt(2, h-3)
	layers := p.filteredLayers()
	if len(layers) == 0 || p.cursor >= len(layers) {
		return workbench.TitledBox(loc.T("quant.pane.hist"), "", fg(th.Muted, false).Render("-"), w, h, focused, th, ascii)
	}
	l := layers[p.cursor]
	hist := workbench.DualHistogramChartMode(l.FP32Hist, l.INT8Hist, innerW, chartH, p.histMode, th, ascii)
	var legend string
	if p.histMode == workbench.HistDiff {
		maxAbs := 0.0
		for i := range l.FP32Hist {
			iv := 0.0
			if i < len(l.INT8Hist) {
				iv = l.INT8Hist[i]
			}
			if d := math.Abs(iv - l.FP32Hist[i]); d > maxAbs {
				maxAbs = d
			}
		}
		legend = fmt.Sprintf("%s INT8>FP32  %s FP32>INT8 │ Δmax %.2f%% │ [%.2f, %.2f]",
			fg(th.Amber, false).Render("■"),
			fg(th.Accent, false).Render("■"),
			maxAbs*100.0, l.HistLo, l.HistHi)
	} else {
		legend = fmt.Sprintf("%s FP32  %s INT8  %s %s │ %s │ [%.2f, %.2f]",
			fg(th.Accent, false).Render("■"),
			fg(th.Amber, false).Render("■"),
			fg(th.Green, false).Render("■"),
			loc.T("quant.chart.overlap"),
			p.histModeLabel(),
			l.HistLo, l.HistHi)
	}
	meta := fmt.Sprintf("#%d %s", l.OpIdx, workbench.Mnemonic(p.histModeLabel(), 'm', th, false))
	return workbench.TitledBox(loc.T("quant.pane.hist"), meta, hist+"\n"+legend, w, h, focused, th, ascii)
}

func (p *QuantizePlugin) RenderModal(w, h int) string {
	if p.histOpen {
		th := p.host.Theme()
		loc := p.host.Loc()
		ascii := p.host.ASCIIMode()
		mw := minInt(76, maxInt(48, w-6))
		innerW := mw - 4
		totalItems := len(p.histEntries) + 1
		listAvail := maxInt(3, h-8)
		start := 0
		if p.histCursor >= listAvail {
			start = p.histCursor - listAvail + 1
		}
		if start+listAvail > totalItems {
			start = maxInt(0, totalItems-listAvail)
		}
		end := minInt(totalItems, start+listAvail)
		var lines []string
		for i := start; i < end; i++ {
			ptr := "  "
			if p.histCursor == i {
				ptr = "▸ "
			}
			if i < len(p.histEntries) {
				e := p.histEntries[i]
				txt := fmt.Sprintf("%s#%d %s · %s (%d) · Out %.2fdB · %dP/%dW/%dH",
					ptr, i+1, e.Timestamp, e.ActMethod, e.CalibSamples, e.OutputSQNRdB,
					e.PassCount, e.WarnCount, e.HighRiskCount)
				if p.histCursor == i {
					lines = append(lines, lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(workbench.PadRight(workbench.SliceColumns(txt, 0, innerW), innerW)))
				} else {
					lines = append(lines, workbench.Truncate(txt, innerW))
				}
			} else {
				extTxt := ptr + loc.T("quant.history.browse_ext")
				if p.histCursor == i {
					lines = append(lines, lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(workbench.PadRight(workbench.SliceColumns(extTxt, 0, innerW), innerW)))
				} else {
					lines = append(lines, fg(th.Accent, false).Render(extTxt))
				}
			}
		}
		lines = append(lines, "", fg(th.Dim, false).Render(loc.T("quant.history.hint")))
		mh := maxInt(5, minInt(maxInt(5, h-4), len(lines)+2))
		return workbench.TitledBox(loc.T("quant.history.title"), "Esc", strings.Join(lines, "\n"), mw, mh, true, th, ascii)
	}
	if p.riskOpen {
		th := p.host.Theme()
		loc := p.host.Loc()
		ascii := p.host.ASCIIMode()
		mw := minInt(66, maxInt(44, w-6))
		innerW := mw - 4
		divCh := "─"
		if ascii {
			divCh = "-"
		}
		valAvail := maxInt(6, innerW-(2+24+3))
		row := func(idx int, label, val string) string {
			ptr := "  "
			if p.riskCursor == idx {
				ptr = "▸ "
			}
			if p.riskCursor == idx && p.riskEdit && idx >= 3 && idx <= 8 {
				val = workbench.InlineEditValue(p.riskBuf, valAvail, loc.T("input.enter_confirm"))
			}
			txt := ptr + workbench.PadRight(label, 24) + " : " + val
			if val == "" {
				txt = ptr + label
			}
			if p.riskCursor == idx {
				return lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(workbench.PadRight(workbench.SliceColumns(txt, 0, innerW), innerW))
			}
			return txt
		}
		d := p.riskDraft
		lines := []string{
			row(0, loc.T("quant.risk.preset_strict"), ""),
			row(1, loc.T("quant.risk.preset_det"), ""),
			row(2, loc.T("quant.risk.preset_relaxed"), ""),
			fg(th.Dim, false).Render(strings.Repeat(divCh, innerW)),
			row(3, loc.T("quant.risk.pass_sqnr"), strconv.FormatFloat(d.PassSQNR, 'f', -1, 64)),
			row(4, loc.T("quant.risk.warn_sqnr"), strconv.FormatFloat(d.WarnSQNR, 'f', -1, 64)),
			row(5, loc.T("quant.risk.pass_cos"), strconv.FormatFloat(d.PassCos, 'f', -1, 64)),
			row(6, loc.T("quant.risk.warn_cos"), strconv.FormatFloat(d.WarnCos, 'f', -1, 64)),
			row(7, loc.T("quant.risk.warn_clip"), strconv.FormatFloat(d.WarnClipPct, 'f', -1, 64)),
			row(8, loc.T("quant.risk.high_clip"), strconv.FormatFloat(d.HighClipPct, 'f', -1, 64)),
			fg(th.Dim, false).Render(strings.Repeat(divCh, innerW)),
			row(9, loc.T("quant.risk.apply"), "⏎"),
			row(10, loc.T("quant.risk.reset"), "⏎"),
			fg(th.Dim, false).Render(loc.T("quant.risk.hint")),
		}
		return workbench.TitledBox(loc.T("quant.risk.modal_title"), "Esc", strings.Join(lines, "\n"), mw, len(lines)+2, true, th, ascii)
	}
	if !p.ovrOpen {
		return ""
	}
	th := p.host.Theme()
	loc := p.host.Loc()
	ascii := p.host.ASCIIMode()
	mw := minInt(66, maxInt(44, w-6))
	innerW := mw - 4
	divCh := "─"
	if ascii {
		divCh = "-"
	}
	inh := func(s string) string {
		if s == "" {
			return fg(th.Dim, false).Render("<" + loc.T("quant.ovr.default") + ">")
		}
		return s
	}
	valAvail := maxInt(6, innerW-(2+22+3))
	row := func(idx int, label, val string) string {
		ptr := "  "
		if p.ovrCursor == idx {
			ptr = "▸ "
		}
		if p.ovrCursor == idx && p.ovrEdit && (idx == 1 || idx == 3) {
			val = workbench.InlineEditValue(p.ovrBuf, valAvail, loc.T("input.enter_confirm"))
		}
		txt := ptr + workbench.PadRight(label, 22) + " : " + val
		if p.ovrCursor == idx {
			return lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(workbench.PadRight(workbench.Truncate(txt, innerW), innerW))
		}
		return workbench.Truncate(txt, innerW)
	}
	d := p.draft
	actDisp := ""
	if d.ActMethod != "" {
		actDisp = p.formatActMethod(d.ActMethod)
	}
	wgtDisp := ""
	if d.WeightMethod != "" {
		wgtDisp = p.formatWeightMethod(d.WeightMethod)
	}
	lines := []string{
		fg(th.Muted, false).Render(workbench.Truncate(fmt.Sprintf("%s: %s", loc.T("quant.col.layer"), d.LayerName), innerW)),
		fg(th.Dim, false).Render(strings.Repeat(divCh, innerW)),
		row(0, loc.T("quant.cfg.act_method"), inh(actDisp)),
		row(1, loc.T("quant.cfg.percentile"), inh(d.Percentile)),
		row(2, loc.T("quant.cfg.weight_method"), inh(wgtDisp)),
		row(3, loc.T("quant.ovr.fixed_scale"), inh(d.FixedScale)),
		row(4, loc.T("quant.cfg.bias_corr"), inh(p.formatOverrideBias(d.BiasCorrect))),
		fg(th.Dim, false).Render(strings.Repeat(divCh, innerW)),
		row(5, loc.T("quant.ovr.save"), "⏎"),
		row(6, loc.T("quant.ovr.clear"), "⏎"),
		"",
		fg(th.Dim, false).Render(loc.T("quant.ovr.hint")),
	}
	return workbench.TitledBox(loc.T("quant.modal.override_title"), "Esc", strings.Join(lines, "\n"), mw, len(lines)+2, true, th, ascii)
}
