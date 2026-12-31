package tui

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/coreclient"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/i18n"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/quantreport"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/tui/widgets"
)

func testSchema() *coreclient.SchemaDocument {
	return &coreclient.SchemaDocument{
		SchemaVersion:       1,
		BundleSchemaVersion: 1,
		CoreVersion:         "1.1.0",
		MinHWABI:            "1.0.0",
		MaxHWABI:            "1.1.999",
		Targets: []coreclient.TargetSchema{
			{
				ID:          "kv260",
				DisplayName: "AMD Kria KV260",
				Params: []coreclient.ParamSchema{
					{ID: "dual_bank", Type: "bool", LabelKey: "param.dual_bank.label", DescKey: "param.dual_bank.desc", Default: true},
					{
						ID: "pipeline", Type: "enum", LabelKey: "param.pipeline.label", DescKey: "param.pipeline.desc", Default: "auto",
						Choices: []coreclient.ParamChoice{
							{Value: "auto", LabelKey: "choice.pipeline.auto"},
							{Value: "detection", LabelKey: "choice.pipeline.detection"},
						},
					},
					{ID: "compact_heads", Type: "bool", GroupKey: "group.detection", LabelKey: "param.compact.label", DescKey: "param.compact.desc", Default: false},
				},
			},
		},
	}
}

func sampleReport(outSQNR float64) *quantreport.Report {
	sens := 21.5
	return &quantreport.Report{
		QuantReportSchema: 1,
		CoreVersion:       "1.1.0",
		ModelPath:         "det.onnx",
		Summary: quantreport.Summary{
			Pipeline:        "detection",
			CalibSamples:    4,
			ActMethod:       "percentile",
			WeightMethod:    "per_channel_minmax",
			OutputSQNRdB:    outSQNR,
			OutputCosineSim: 0.9965,
			MeanSQNRdB:      18.2,
			MinSQNRdB:       9.4,
			WorstSQNRLayer:  "conv_head",
			PassCount:       1,
			WarnCount:       1,
			HighRiskCount:   1,
		},
		Layers: []quantreport.LayerMetrics{
			{
				OpIdx: 0, Name: "conv_stem", OpType: "Conv", OutName: "t0",
				OutScale: 0.02, Shift: 8, SQNRdB: 28.4, CosineSim: 0.9994,
				ClipRate: 0.001, DynamicRangeUtil: 0.92, RiskLevel: "PASS",
				FP32Hist: []float64{0.1, 0.5, 0.3, 0.1}, INT8Hist: []float64{0.1, 0.48, 0.32, 0.1},
			},
			{
				OpIdx: 1, Name: "add_blk", OpType: "Add", OutName: "t1",
				OutScale: 0.04, Shift: 7, SQNRdB: 17.8, CosineSim: 0.9912,
				ClipRate: 0.015, DynamicRangeUtil: 0.85, RiskLevel: "WARN",
				FP32Hist: []float64{0.2, 0.4, 0.25, 0.15}, INT8Hist: []float64{0.18, 0.42, 0.25, 0.15},
			},
			{
				OpIdx: 2, Name: "conv_head", OpType: "Conv", OutName: "t2",
				OutScale: 0.08, Shift: 6, SQNRdB: 9.4, CosineSim: 0.9610,
				ClipRate: 0.068, MaxAbsErr: 1.4, DynamicRangeUtil: 1.0, RiskLevel: "HIGH_RISK",
				SensitivitySQNRdB: &sens, Suggestion: "try percentile",
				FP32Hist: []float64{0.05, 0.6, 0.25, 0.1}, INT8Hist: []float64{0.1, 0.5, 0.2, 0.2},
			},
		},
	}
}

func keyRune(r rune) tea.KeyMsg {
	return tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{r}}
}

func TestBannerOnlyOnHomeAndFullViewport(t *testing.T) {
	loc, err := i18n.NewBundle("", "en-US")
	if err != nil {
		t.Fatal(err)
	}
	m := NewModel(nil, testSchema(), loc, "", "out_dir")
	for _, sz := range [][2]int{{80, 24}, {120, 38}, {200, 55}} {
		u, _ := m.Update(tea.WindowSizeMsg{Width: sz[0], Height: sz[1]})
		m = u.(Model)
		home := m.View()
		lines := strings.Split(home, "\n")
		if len(lines) != sz[1] {
			t.Fatalf("size %dx%d: expected %d lines, got %d", sz[0], sz[1], sz[1], len(lines))
		}
		if sz[0] >= 92 && !strings.Contains(home, "/ ____/___") {
			t.Fatalf("size %dx%d: expected centered ASCII banner on Home", sz[0], sz[1])
		}
		if sz[0] == 80 && !strings.Contains(home, "NPU4FPGA Compiler") {
			t.Fatalf("size 80x24: expected banner subtitle on Home, got:\n%s", home)
		}
	}

	// Switch to Inspect..Verify -> NO ASCII banner
	m.width = 120
	m.height = 38
	for p := PageInspect; p < pageCount; p++ {
		m.activePage = p
		v := m.View()
		if strings.Contains(v, "/ ____/___") || strings.Contains(v, "/___    |__") {
			t.Fatalf("page %d must not display Home ASCII banner", p)
		}
	}
}

func TestCaseSensitiveMenusSlidingAndViewToggles(t *testing.T) {
	loc, err := i18n.NewBundle("", "en-US")
	if err != nil {
		t.Fatal(err)
	}
	m := NewModel(nil, testSchema(), loc, "model.onnx", "out_dir")
	m.SetQuantReport(sampleReport(21.5))

	// Jump to Quantize: lowercase 'f' cycles filter, uppercase 'F' opens File menu!
	u, _ := m.Update(keyRune('3'))
	m = u.(Model)
	if m.activePage != PageQuantize {
		t.Fatalf("expected PageQuantize")
	}
	u, _ = m.Update(keyRune('f'))
	m = u.(Model)
	if m.openMenu != MenuNone || m.quant.filterMode != qFilterRisk {
		t.Fatalf("expected lowercase f to cycle filter without opening File menu, got menu=%v filter=%v", m.openMenu, m.quant.filterMode)
	}
	u, _ = m.Update(keyRune('F'))
	m = u.(Model)
	if m.openMenu != MenuFile {
		t.Fatalf("expected uppercase F to open MenuFile, got %v", m.openMenu)
	}

	// Slide right to View menu
	u, _ = m.Update(tea.KeyMsg{Type: tea.KeyRight})
	m = u.(Model)
	if m.openMenu != MenuView {
		t.Fatalf("expected MenuView after Right, got %v", m.openMenu)
	}
	// Toggle Navigator off via 'n'
	u, _ = m.Update(keyRune('n'))
	m = u.(Model)
	if m.showNavigator || m.openMenu != MenuNone {
		t.Fatalf("expected navigator hidden and menu closed")
	}
	// Toggle Focus mode via View -> 'f'
	u, _ = m.Update(keyRune('V'))
	m = u.(Model)
	u, _ = m.Update(keyRune('f'))
	m = u.(Model)
	if !m.focusMode || m.showNavigator || m.consoleMode != ConsoleHidden {
		t.Fatalf("expected focus mode active (nav hidden, console hidden)")
	}
	// Toggle Focus mode off restores ConsoleCollapsed
	u, _ = m.Update(keyRune('V'))
	m = u.(Model)
	u, _ = m.Update(keyRune('f'))
	m = u.(Model)
	if m.focusMode || m.consoleMode != ConsoleCollapsed {
		t.Fatalf("expected focus mode restored")
	}

	// Toggle mouse off returns command
	u, _ = m.Update(keyRune('V'))
	m = u.(Model)
	u, cmd := m.Update(keyRune('m'))
	m = u.(Model)
	if m.mouseEnabled || cmd == nil {
		t.Fatalf("expected mouse disabled with tea.DisableMouse cmd")
	}

	// Theme picker live preview & Esc revert
	u, _ = m.Update(keyRune('V'))
	m = u.(Model)
	u, _ = m.Update(keyRune('t'))
	m = u.(Model)
	if m.globalModal != ModalTheme {
		t.Fatalf("expected ModalTheme")
	}
	origTheme := m.themeIdx
	u, _ = m.Update(tea.KeyMsg{Type: tea.KeyDown})
	m = u.(Model)
	if m.themeIdx == origTheme {
		t.Fatalf("expected live theme preview on Down")
	}
	u, _ = m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	m = u.(Model)
	if m.themeIdx != origTheme || m.globalModal != ModalNone {
		t.Fatalf("expected Esc to revert theme")
	}
	// Confirm Cyberpunk theme
	m.globalModal = ModalTheme
	m.savedThemeIdx = origTheme
	m.modalCursor = 2
	u, _ = m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	m = u.(Model)
	if m.theme().ID != widgets.Themes()[2].ID {
		t.Fatalf("expected theme confirmed as %s, got %s", widgets.Themes()[2].ID, m.theme().ID)
	}

	// Toggle language via View -> 'g'
	u, _ = m.Update(keyRune('V'))
	m = u.(Model)
	u, _ = m.Update(keyRune('g'))
	m = u.(Model)
	if !strings.HasPrefix(m.loc.Active(), "zh") {
		t.Fatalf("expected zh locale after toggle, got %s", m.loc.Active())
	}

	// Cycle Console drawer with uppercase 'L'
	prev := m.consoleMode
	u, _ = m.Update(keyRune('L'))
	m = u.(Model)
	if m.consoleMode == prev {
		t.Fatalf("expected L to cycle console mode")
	}
}

func TestConsoleAutoBehaviorOnTaskLifecycle(t *testing.T) {
	loc, _ := i18n.NewBundle("", "en-US")
	m := NewModel(nil, testSchema(), loc, "model.onnx", "out_dir")
	if m.consoleMode != ConsoleCollapsed {
		t.Fatalf("expected initial ConsoleCollapsed")
	}
	m.beginTask(PageInspect, "status.inspecting")
	if m.consoleMode != ConsoleDocked || m.stepStatus[PageInspect] != StatusRunning {
		t.Fatalf("expected auto-docked console and running status")
	}
	u, _ := m.Update(inspectDoneMsg{path: "model.onnx", info: map[string]any{"node_count": 5}})
	m = u.(Model)
	if m.consoleMode != ConsoleCollapsed || m.stepStatus[PageInspect] != StatusPass {
		t.Fatalf("expected auto-collapse and pass status on success")
	}

	m.beginTask(PageCompile, "status.compiling")
	u, _ = m.Update(compileDoneMsg{err: errors.New("boom")})
	m = u.(Model)
	if m.consoleMode != ConsoleDocked || m.stepStatus[PageCompile] != StatusFail {
		t.Fatalf("expected console to stay docked on failure")
	}
}

func TestInspectCompatibilityIssuesView(t *testing.T) {
	loc, err := i18n.NewBundle("", "zh-CN")
	if err != nil {
		t.Fatal(err)
	}
	m := NewModel(nil, testSchema(), loc, "bad.onnx", "out_dir")
	m.activePage = PageInspect
	m.width = 120
	m.height = 36
	info := map[string]any{
		"node_count":         3,
		"parameter_count":    1024,
		"opset_version":      14,
		"suggested_pipeline": "detection",
		"op_counts":          map[string]any{"Conv": float64(2), "Softmax": float64(1)},
		"compatibility": map[string]any{
			"compatible":        false,
			"unsupported_count": 2,
			"issues": []any{
				map[string]any{
					"node_index": 0,
					"node_name":  "dw_conv",
					"op_type":    "Conv",
					"reason_key": "compat.reason.conv_groups",
					"hint_key":   "compat.hint.conv_groups",
					"detail":     "group=2",
				},
				map[string]any{
					"node_index": 2,
					"node_name":  "tail_softmax",
					"op_type":    "Softmax",
					"reason_key": "compat.reason.unsupported_op",
					"hint_key":   "compat.hint.softmax",
					"detail":     "Softmax unsupported",
				},
			},
		},
	}
	u, _ := m.Update(inspectDoneMsg{path: "bad.onnx", info: info})
	m = u.(Model)
	v := m.View()
	for _, want := range []string{"dw_conv", "group=1", "tail_softmax", "Softmax", "PS/CPU"} {
		if !strings.Contains(v, want) {
			t.Fatalf("expected %q in Inspect view, got:\n%s", want, v)
		}
	}
}

func TestQuantizeWorkbenchAndCompileBinding(t *testing.T) {
	loc, _ := i18n.NewBundle("", "en-US")
	m := NewModel(nil, testSchema(), loc, "det.onnx", "out_dir")
	m.activePage = PageQuantize
	m.width = 132
	m.height = 38
	m.SetQuantReport(sampleReport(19.0))
	m.SetQuantReport(sampleReport(22.5))

	// Sort by SQNR asc -> conv_head first
	u, _ := m.Update(keyRune('s'))
	m = u.(Model)
	layers := m.filteredQuantLayers()
	if layers[0].Name != "conv_head" {
		t.Fatalf("expected conv_head first when sorted by SQNR asc, got %s", layers[0].Name)
	}

	// Graph toggle shows dual histogram
	u, _ = m.Update(keyRune('g'))
	m = u.(Model)
	if !m.quant.showHist || !strings.Contains(m.View(), "FP32") {
		t.Fatalf("expected dual histogram after g toggle")
	}

	// Export binds quant_profile into Compile
	u, _ = m.Update(keyRune('e'))
	m = u.(Model)
	if asStr(m.params["quant_profile"]) == "" {
		t.Fatalf("expected quant_profile bound after export")
	}

	// Diff toggle renders ΔSQNR
	u, _ = m.Update(keyRune('d'))
	m = u.(Model)
	if !strings.Contains(m.View(), "DIFF") {
		t.Fatalf("expected DIFF indicator in view")
	}

	// Compile page param toggle
	u, _ = m.Update(keyRune('4'))
	m = u.(Model)
	u, _ = m.Update(tea.KeyMsg{Type: tea.KeySpace})
	m = u.(Model)
	if m.params["dual_bank"] != false {
		t.Fatalf("expected dual_bank toggled false")
	}
	u, _ = m.Update(tea.KeyMsg{Type: tea.KeyDown})
	m = u.(Model)
	u, _ = m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	m = u.(Model)
	if m.params["pipeline"] != "detection" {
		t.Fatalf("expected pipeline cycled to detection")
	}
}

func TestAnalyzeVerifyAndMouseClicks(t *testing.T) {
	loc, _ := i18n.NewBundle("", "en-US")
	m := NewModel(nil, testSchema(), loc, "det.onnx", "out_dir")
	m.width = 120
	m.height = 36

	m.analysis = map[string]any{
		"target": "kv260",
		"compute": map[string]any{
			"logical_macs":     12e6,
			"physical_macs":    13e6,
			"num_instructions": 420.0,
			"op_counts":        map[string]any{"CONV": 120.0, "VEC": 80.0},
		},
		"memory": map[string]any{
			"act_bank0_peak_bytes":     102400.0,
			"act_bank0_capacity_bytes": 1048576.0,
			"lut_pages_used":           3.0,
			"lut_pages_capacity":       8.0,
		},
		"ddr": map[string]any{
			"total_rd_bytes": 2097152.0,
			"total_wr_bytes": 524288.0,
			"ops_per_byte":   9.1,
		},
		"latency": map[string]any{
			"freq_mhz":          250.0,
			"overlap_ms":        4.2,
			"overlap_fps":       238.1,
			"serial_ms":         6.8,
			"speedup_vs_serial": 1.62,
		},
	}
	m.activePage = PageAnalyze
	av := m.View()
	if !strings.Contains(av, "4.200 ms") || !strings.Contains(av, "ACT_BANK0") {
		t.Fatalf("expected latency and memory bars in Analyze view")
	}

	m.verifyRes = map[string]any{
		"passed":                 true,
		"num_instructions":       420.0,
		"physical_bytes_checked": 65536.0,
		"total_mismatches":       0.0,
		"outputs": []any{
			map[string]any{"name": "logits", "bytes_checked": 65536.0, "mismatches": 0.0},
		},
	}
	m.activePage = PageVerify
	vv := m.View()
	if !strings.Contains(vv, "PASS") || !strings.Contains(vv, "logits") {
		t.Fatalf("expected PASS and output tensor in Verify view")
	}

	// Mouse click on TopBar File menu
	u, _ := m.Update(tea.MouseMsg{X: 2, Y: 0, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft})
	m = u.(Model)
	if m.openMenu != MenuFile {
		t.Fatalf("expected click on File to open MenuFile, got %v", m.openMenu)
	}
	// Click outside closes menu
	u, _ = m.Update(tea.MouseMsg{X: 60, Y: 10, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft})
	m = u.(Model)
	if m.openMenu != MenuNone {
		t.Fatalf("expected outside click to close dropdown")
	}

	// Path picker loads quant report
	dir := t.TempDir()
	rp := filepath.Join(dir, "r.json")
	if err := os.WriteFile(rp, []byte(`{"quant_report_schema":1,"summary":{"output_sqnr_db":30.5,"pass_count":1},"layers":[{"op_idx":0,"name":"c0","op_type":"Conv","sqnr_db":30.5,"risk_level":"PASS"}]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	cmd := m.applyPickedPath("quant_report", rp)
	_ = cmd
	if m.activePage != PageQuantize || m.quant.report == nil || m.quant.report.Summary.OutputSQNRdB != 30.5 {
		t.Fatalf("expected loaded quant report to switch to PageQuantize")
	}
	_ = lipgloss.Width(m.View())
}
