package tui

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/config"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/coreclient"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/i18n"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/project"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/quantreport"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/pkg/workbench"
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
	layers := make([]quantreport.LayerMetrics, 0, 12)
	for i := 0; i < 12; i++ {
		name := "conv_blk"
		risk := "PASS"
		sq := 26.0 - float64(i)
		if i == 11 {
			name = "conv_head"
			risk = "HIGH_RISK"
			sq = 9.4
		} else if i >= 7 {
			risk = "WARN"
		}
		layers = append(layers, quantreport.LayerMetrics{
			OpIdx: i, Name: name, OpType: "Conv", OutName: "t",
			OutScale: 0.04, Shift: 8, SQNRdB: sq, CosineSim: 0.99,
			ClipRate: 0.01, DynamicRangeUtil: 1.0, RiskLevel: risk,
			SensitivitySQNRdB: &sens, Suggestion: "try percentile",
			FP32Hist: []float64{0.1, 0.5, 0.3, 0.1}, INT8Hist: []float64{0.1, 0.45, 0.35, 0.1},
		})
	}
	return &quantreport.Report{
		QuantReportSchema: 1,
		CoreVersion:       "1.1.0",
		ModelPath:         "det.onnx",
		Summary: quantreport.Summary{
			Pipeline:        "detection",
			CalibSamples:    8,
			ActMethod:       "percentile",
			WeightMethod:    "per_channel_minmax",
			OutputSQNRdB:    outSQNR,
			OutputCosineSim: 0.9965,
			MeanSQNRdB:      18.2,
			MinSQNRdB:       9.4,
			WorstSQNRLayer:  "conv_head",
			PassCount:       7,
			WarnCount:       4,
			HighRiskCount:   1,
		},
		Layers: layers,
	}
}

func keyRune(r rune) tea.KeyMsg {
	return tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{r}}
}

func TestRegistryZeroConflictsAndJKGuard(t *testing.T) {
	loc, err := i18n.NewBundle("", "zh-CN")
	if err != nil {
		t.Fatal(err)
	}
	m := NewModel(nil, testSchema(), loc, "", "out_dir")
	if errs := m.WB.Registry().Validate(); len(errs) > 0 {
		t.Fatalf("ActionRegistry validation failed: %v", errs)
	}
}

func TestBannerOnlyOnHomeAndFullViewport(t *testing.T) {
	loc, err := i18n.NewBundle("", "en-US")
	if err != nil {
		t.Fatal(err)
	}
	m := NewModel(nil, testSchema(), loc, "", "out_dir")
	for _, sz := range [][2]int{{80, 24}, {120, 38}, {180, 50}} {
		u, _ := m.Update(tea.WindowSizeMsg{Width: sz[0], Height: sz[1]})
		m = u.(Model)
		home := m.View()
		if len(strings.Split(home, "\n")) != sz[1] {
			t.Fatalf("size %dx%d: expected %d rows, got %d", sz[0], sz[1], sz[1], len(strings.Split(home, "\n")))
		}
		if sz[0] >= 120 && !strings.Contains(home, "/ ____/___") {
			t.Fatalf("size %dx%d: expected full ASCII banner on Home", sz[0], sz[1])
		}
	}

	m.WB.Update(tea.WindowSizeMsg{Width: 120, Height: 38})
	for _, pageID := range []string{"inspect", "quantize", "compile", "analyze", "verify"} {
		m.WB.Navigate(pageID)
		v := m.View()
		if strings.Contains(v, "/ ____/___") || strings.Contains(v, "___    _   __") {
			t.Fatalf("page %s must not display Home ASCII banner", pageID)
		}
	}
}

func TestTopMenusToggleSettingsAndContextMenu(t *testing.T) {
	loc, err := i18n.NewBundle("", "zh-CN")
	if err != nil {
		t.Fatal(err)
	}
	m := NewModel(nil, testSchema(), loc, "det.onnx", "out_dir")
	m.WB.Update(tea.WindowSizeMsg{Width: 140, Height: 42})

	// Home has NO contextual Quantize menu, and DOES have Home Banner (B) context menu
	hv := m.View()
	if strings.Contains(hv, "量化工具") {
		t.Fatalf("expected no Quantize context menu on Home")
	}
	if !strings.Contains(hv, "首页横幅") {
		t.Fatalf("expected Home Banner context menu on Home, got:\n%s", hv)
	}

	// Open File with F, close with F again!
	m.Update(keyRune('F'))
	if !strings.Contains(m.View(), "退出") {
		t.Fatalf("expected File dropdown open after F")
	}
	m.Update(keyRune('F'))
	if strings.Contains(m.View(), "退出") {
		t.Fatalf("expected second F to close File dropdown")
	}

	// Switch to Settings (S) -> verify Theme & Language moved out of View
	m.Update(keyRune('S'))
	sv := m.View()
	if !strings.Contains(sv, "配色主题") || !strings.Contains(sv, "切换语言") {
		t.Fatalf("expected Theme and Language under Settings(S), got:\n%s", sv)
	}
	m.Update(keyRune('S')) // close Settings

	// Navigate to Quantize -> contextual menu 量化工具(X) lights up!
	m.WB.Navigate("quantize")
	qvSetup := m.View()
	if !strings.Contains(qvSetup, "量化工具") || !strings.Contains(qvSetup, "校准与量化配置") {
		t.Fatalf("expected contextual menu 量化工具 and flattened setup form on Quantize:\n%s", qvSetup)
	}
	// Verify NO stray English headers in flattened Chinese setup
	for _, bad := range []string{"Calibration Path", "Output Directory", "Act Method"} {
		if strings.Contains(qvSetup, bad) {
			t.Fatalf("found untranslated English label %q in ZH Quantize setup", bad)
		}
	}

	// Open Edit(E) fallback menu -> lists current page actions
	m.Update(keyRune('E'))
	ev := m.View()
	if !strings.Contains(ev, "报告另存为") || !strings.Contains(ev, "用于编译") {
		t.Fatalf("expected Edit(E) menu to aggregate Quantize actions:\n%s", ev)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEsc})

	// Load report -> 4-pane simultaneous SQNR curve AND Histogram visible together + visible Util bar!
	m.SetQuantReport(sampleReport(25.0))
	qv := workbench.StripANSI(m.View())
	for _, want := range []string{"逐层诊断指标", "选中层详情", "全网 SQNR 趋势曲线", "FP32 与 INT8 分布直方图", "利用率"} {
		if !strings.Contains(qv, want) {
			t.Fatalf("expected %q in 4-pane Quantize view, got:\n%s", want, qv)
		}
	}
	if !strings.Contains(qv, "█") {
		t.Fatalf("expected visible █ blocks in Util gradient bar:\n%s", qv)
	}

	// Test chart zoom & pan via focusing quant_sqnr (Tab x2 from table -> detail -> sqnr)
	m.Update(tea.KeyMsg{Type: tea.KeyTab})
	m.Update(tea.KeyMsg{Type: tea.KeyTab})
	m.Update(keyRune('+'))
	if m.quantize.chartZoom != 2 {
		t.Fatalf("expected chartZoom=2 after +, got %d", m.quantize.chartZoom)
	}
	m.Update(keyRune('0'))
	if m.quantize.chartZoom != 1 {
		t.Fatalf("expected chartZoom=1 after 0, got %d", m.quantize.chartZoom)
	}

	// Distinct Bind action (b) binds quant_profile to Compile
	m.Update(keyRune('b'))
	if asStr(m.Session.Params["quant_profile"]) == "" {
		t.Fatalf("expected quant_profile bound after b")
	}

	// Reconfigure (o) returns cleanly to flattened setup while preserving report
	m.Update(keyRune('o'))
	if !m.quantize.showConfig || m.quantize.report == nil {
		t.Fatalf("expected showConfig=true while keeping previous report")
	}
	if !strings.Contains(m.View(), "返回诊断报告") {
		t.Fatalf("expected 'Back to Report' row on setup after report exists")
	}

	// Modal mouse isolation: opening override modal blocks background table click/wheel
	m.Update(keyRune('o')) // back to report
	m.quantize.cursor = 2
	m.quantize.openOverrideForCursor(m.quantize.filteredLayers())
	if !m.quantize.ovrOpen {
		t.Fatal("expected override modal open")
	}
	m.Update(tea.MouseMsg{X: 30, Y: 10, Action: tea.MouseActionPress, Button: tea.MouseButtonWheelDown})
	if m.quantize.cursor != 2 {
		t.Fatalf("background table cursor leaked while override modal open: got %d", m.quantize.cursor)
	}
	if m.quantize.ovrCursor != 1 {
		t.Fatalf("expected wheel inside override modal to advance ovrCursor to 1, got %d", m.quantize.ovrCursor)
	}
	// Clicking outside modal closes it cleanly
	m.Update(tea.MouseMsg{X: 0, Y: 2, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft})
	if m.quantize.ovrOpen {
		t.Fatalf("expected outside click to close override modal")
	}
	// Target label displays K26 SOM while retaining kv260 ID
	if !strings.Contains(m.View(), "K26 SOM") {
		t.Fatalf("expected K26 SOM label in top bar")
	}
}

func TestInspectCompatibilityIssuesViewAndConsoleAuto(t *testing.T) {
	loc, _ := i18n.NewBundle("", "zh-CN")
	m := NewModel(nil, testSchema(), loc, "bad.onnx", "out_dir")
	m.WB.Update(tea.WindowSizeMsg{Width: 120, Height: 36})
	m.WB.Navigate("inspect")

	_, tid1 := m.WB.BeginTask("inspect", "status.inspecting")
	m.inspect.activeTaskID = tid1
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
					"node_index": 0, "node_name": "dw_conv", "op_type": "Conv",
					"reason_key": "compat.reason.conv_groups", "hint_key": "compat.hint.conv_groups", "detail": "group=2",
				},
				map[string]any{
					"node_index": 2, "node_name": "tail_softmax", "op_type": "Softmax",
					"reason_key": "compat.reason.unsupported_op", "hint_key": "compat.hint.softmax", "detail": "Softmax unsupported",
				},
			},
		},
	}
	m.Update(inspectDoneMsg{taskID: tid1, path: "bad.onnx", info: info})
	v := m.View()
	for _, want := range []string{"dw_conv", "group=1", "tail_softmax", "Softmax", "PS/CPU"} {
		if !strings.Contains(v, want) {
			t.Fatalf("expected %q in Inspect view, got:\n%s", want, v)
		}
	}

	// Failure keeps console docked
	_, tid2 := m.WB.BeginTask("compile", "status.compiling")
	m.compile.activeTaskID = tid2
	m.Update(compileDoneMsg{taskID: tid2, err: errors.New("boom")})
	if m.compile.Status() != workbench.StatusFail {
		t.Fatalf("expected compile status fail")
	}
	_ = lipgloss.Width(v)
}

func TestCompileAnalyzeVerifyPlugins(t *testing.T) {
	loc, _ := i18n.NewBundle("", "en-US")
	m := NewModel(nil, testSchema(), loc, "det.onnx", "out_dir")
	m.WB.Update(tea.WindowSizeMsg{Width: 120, Height: 36})

	m.WB.Navigate("compile")
	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	if m.Session.Params["dual_bank"] != false {
		t.Fatalf("expected dual_bank toggled false")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyDown})
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if m.Session.Params["pipeline"] != "detection" {
		t.Fatalf("expected pipeline cycled to detection")
	}

	m.Session.Analysis = map[string]any{
		"target":  "kv260",
		"compute": map[string]any{"logical_macs": 12e6, "physical_macs": 13e6, "num_instructions": 420.0, "op_counts": map[string]any{"CONV": 120.0}},
		"memory":  map[string]any{"act_bank0_peak_bytes": 102400.0, "act_bank0_capacity_bytes": 1048576.0, "lut_pages_used": 3.0, "lut_pages_capacity": 8.0},
		"ddr":     map[string]any{"total_rd_bytes": 2097152.0, "total_wr_bytes": 524288.0, "ops_per_byte": 9.1},
		"latency": map[string]any{"freq_mhz": 250.0, "overlap_ms": 4.2, "overlap_fps": 238.1, "serial_ms": 6.8, "speedup_vs_serial": 1.62},
	}
	m.WB.Navigate("analyze")
	if !strings.Contains(m.View(), "4.200 ms") {
		t.Fatalf("expected latency in Analyze view")
	}

	m.Session.VerifyRes = map[string]any{
		"passed": true, "num_instructions": 420.0, "physical_bytes_checked": 65536.0, "total_mismatches": 0.0,
		"outputs": []any{map[string]any{"name": "logits", "bytes_checked": 65536.0, "mismatches": 0.0}},
	}
	m.WB.Navigate("verify")
	vv := m.View()
	if !strings.Contains(vv, "PASS") || !strings.Contains(vv, "logits") {
		t.Fatalf("expected PASS and logits in Verify view")
	}
}

func TestSixBugFixesAndUXPolish(t *testing.T) {
	loc, err := i18n.NewBundle("", "zh-CN")
	if err != nil {
		t.Fatal(err)
	}
	sch := testSchema()
	sch.Targets[0].Params = append(sch.Targets[0].Params, coreclient.ParamSchema{
		ID: "sample", Type: "path", LabelKey: "param.sample.label", DescKey: "param.sample.desc", Default: "",
	})
	m := NewModel(nil, sch, loc, "det.onnx", "out_dir")
	m.WB.Update(tea.WindowSizeMsg{Width: 120, Height: 36})

	// Bug #1: Compile page mouse-clicking bool row while path row is editing clears edit mode
	m.WB.Navigate("compile")
	m.compile.cursor = 2 // sample (path; compact_heads is hidden unless detection)
	m.compile.activateParam(m.Session.VisibleParams())
	if !m.compile.edit {
		t.Fatal("expected sample path param to enter edit mode")
	}
	// Click row 0 (dual_bank bool) -> edit must clear and dual_bank must stay bool
	m.compile.HandleMouse(workbench.PaneMouseEvent{
		PaneID: "compile_params", LocalX: 6, LocalY: 1, W: 60, H: 20,
		Msg: tea.MouseMsg{Action: tea.MouseActionPress, Button: tea.MouseButtonLeft},
	})
	if m.compile.edit {
		t.Fatal("expected edit mode cleared when clicking bool row")
	}
	if _, ok := m.Session.Params["dual_bank"].(bool); !ok {
		t.Fatalf("expected dual_bank to stay bool, got %T (%v)", m.Session.Params["dual_bank"], m.Session.Params["dual_bank"])
	}
	renderedCompile := workbench.StripANSI(m.compile.RenderPane("compile_params", 56, 18, true))
	if strings.Contains(renderedCompile, "█") {
		t.Fatalf("bool row must not render text input cursor:\n%s", renderedCompile)
	}

	// UX #3: Long path input in compile_params shows tail with leading ellipsis and cursor
	m.compile.cursor = 2
	m.compile.edit = true
	m.compile.editBuf = `D:\workspace\very\deep\nested\datasets\calibration\tail_target_file.npy`
	renderedEdit := workbench.StripANSI(m.compile.RenderPane("compile_params", 62, 18, true))
	if !strings.Contains(renderedEdit, "…") || !strings.Contains(renderedEdit, "tail_target_file.npy█") {
		t.Fatalf("expected tail-aligned path editor with ellipsis and cursor, got:\n%s", renderedEdit)
	}
	m.compile.edit = false

	// Bug #1 on Quantize setup: editing numeric row 3 then clicking bool row 6 clears cfgEdit
	m.WB.Navigate("quantize")
	m.quantize.cfgCursor = 3 // percentile
	m.quantize.activateSetupRow(3)
	if !m.quantize.cfgEdit {
		t.Fatal("expected percentile row to enter cfgEdit mode")
	}
	m.quantize.HandleMouse(workbench.PaneMouseEvent{
		PaneID: "quant_setup", LocalX: 8, LocalY: 10, W: 80, H: 24, // row = 10 - 4 = 6 (biasCorrection)
		Msg: tea.MouseMsg{Action: tea.MouseActionPress, Button: tea.MouseButtonLeft},
	})
	if m.quantize.cfgEdit || !m.quantize.biasCorrection {
		t.Fatalf("expected cfgEdit=false and biasCorrection=true after click, edit=%v bc=%v", m.quantize.cfgEdit, m.quantize.biasCorrection)
	}
	qv := workbench.StripANSI(m.quantize.renderSetupPane(90, 24, true))
	if strings.Contains(qv, "█") {
		t.Fatalf("quant setup bool row must not render cursor:\n%s", qv)
	}

	// UX #2: ZH Quantize setup displays Chinese (English) labels
	for _, want := range []string{"自动识别 (auto)", "极值法 (MinMax)", "逐通道极值 (Per-Channel MinMax)"} {
		if !strings.Contains(qv, want) {
			t.Fatalf("expected %q in ZH quantize setup, got:\n%s", want, qv)
		}
	}

	// UX #4: Clearing single calibPath with Delete preserves other quantize options
	m.quantize.calibPath = `D:\very\long\path\to\calib_dir`
	m.quantize.actMethod = "entropy"
	m.quantize.cfgCursor = 0
	m.quantize.handleSetupKey(tea.KeyMsg{Type: tea.KeyDelete})
	if m.quantize.calibPath != "" {
		t.Fatalf("expected calibPath cleared on Delete, got %q", m.quantize.calibPath)
	}
	if m.quantize.actMethod != "entropy" || !m.quantize.biasCorrection {
		t.Fatalf("expected other settings preserved when clearing single path, act=%q bc=%v", m.quantize.actMethod, m.quantize.biasCorrection)
	}

	// Clicking [×] on quant_setup row 0 also clears calibPath
	m.quantize.calibPath = `D:\another\calib.npy`
	m.quantize.HandleMouse(workbench.PaneMouseEvent{
		PaneID: "quant_setup", LocalX: 88, LocalY: 4, W: 90, H: 24,
		Msg: tea.MouseMsg{Action: tea.MouseActionPress, Button: tea.MouseButtonLeft},
	})
	if m.quantize.calibPath != "" {
		t.Fatalf("expected clicking [×] on row 0 to clear calibPath, got %q", m.quantize.calibPath)
	}

	// UX #6: Analyze page maps raw "kv260" target to "K26 SOM (kv260)"
	m.Session.Analysis = map[string]any{
		"target":  "kv260",
		"compute": map[string]any{"logical_macs": 1e6, "physical_macs": 1e6, "num_instructions": 10.0, "op_counts": map[string]any{"CONV": 2.0}},
		"memory":  map[string]any{"act_bank0_peak_bytes": 1024.0, "act_bank0_capacity_bytes": 1048576.0},
		"ddr":     map[string]any{"total_rd_bytes": 1024.0, "total_wr_bytes": 512.0, "ops_per_byte": 1.0},
		"latency": map[string]any{"freq_mhz": 250.0, "overlap_ms": 1.0, "overlap_fps": 1000.0, "serial_ms": 1.5, "speedup_vs_serial": 1.5},
	}
	m.WB.Navigate("analyze")
	av := workbench.StripANSI(m.View())
	if !strings.Contains(av, "K26 SOM (kv260)") {
		t.Fatalf("expected 'K26 SOM (kv260)' in Analyze view, got:\n%s", av)
	}
}

func TestHomeBannerModesGlowingIconsAndTargetLabel(t *testing.T) {
	// Verify Braille icon has zero U+2800 blank braille runes and zero trailing spaces
	if len(bannerIconBraille) != 20 || len(bannerIconASCII) != 20 {
		t.Fatalf("expected 20-line icons, got braille=%d ascii=%d", len(bannerIconBraille), len(bannerIconASCII))
	}
	maxBrailleW := 0
	for i, ln := range bannerIconBraille {
		if strings.ContainsRune(ln, '\u2800') {
			t.Fatalf("bannerIconBraille line %d contains U+2800 blank braille", i+1)
		}
		if strings.HasSuffix(ln, " ") {
			t.Fatalf("bannerIconBraille line %d has trailing space", i+1)
		}
		if w := len([]rune(ln)); w > maxBrailleW {
			maxBrailleW = w
		}
	}
	if w2 := len([]rune(bannerIconBraille[1])); w2 != 30 {
		t.Fatalf("bannerIconBraille row 2 expected width 30 (aligned apex), got %d", w2)
	}
	if w9, w10, w11 := len([]rune(bannerIconBraille[8])), len([]rune(bannerIconBraille[9])), len([]rune(bannerIconBraille[10])); w9 != 37 || w10 != 37 || w11 != 38 {
		t.Fatalf("bannerIconBraille rows 9-11 expected widths 37/37/38, got %d/%d/%d", w9, w10, w11)
	}
	if maxBrailleW != 47 {
		t.Fatalf("bannerIconBraille expected max width 47 (aligned right leg), got %d", maxBrailleW)
	}
	for i, ln := range bannerIconASCII {
		if strings.HasSuffix(ln, " ") || len(ln) > 45 {
			t.Fatalf("bannerIconASCII line %d unexpected trailing space or width %d", i+1, len(ln))
		}
	}

	// Verify ANF slant alignment (all 5 lines width 24, row 1 starts with 4 spaces)
	if len(bannerANFLines) != 5 || !strings.HasPrefix(bannerANFLines[0], "    ___") {
		t.Fatalf("unexpected bannerANFLines[0]: %q", bannerANFLines[0])
	}
	for i, ln := range bannerANFLines {
		if len(ln) != 24 {
			t.Fatalf("bannerANFLines[%d] expected len 24, got %d: %q", i, len(ln), ln)
		}
	}

	loc, err := i18n.NewBundle("", "zh-CN")
	if err != nil {
		t.Fatal(err)
	}
	m := NewModel(nil, testSchema(), loc, "det.onnx", "out_dir")
	m.WB.Update(tea.WindowSizeMsg{Width: 130, Height: 42})

	// Default mode: glowing Braille icon + ANF Compiler + K26 SOM (kv260) (not raw ": kv260")
	vIcon := workbench.StripANSI(m.View())
	if !strings.Contains(vIcon, "⢠⣤⣤⣤⣤⣤⣤⡄") || !strings.Contains(vIcon, "/ ____/___") {
		t.Fatalf("expected Braille icon + Compiler art text in default Home mode")
	}
	if !strings.Contains(vIcon, "K26 SOM (kv260)") || strings.Contains(vIcon, "目标: kv260") {
		t.Fatalf("expected K26 SOM (kv260) label on Home subtitle, got:\n%s", vIcon)
	}
	// ASCII fallback swaps to pure ASCII icon
	m.SetASCIIMode(true)
	vASCII := workbench.StripANSI(m.View())
	if !strings.Contains(vASCII, "o---(*)---o") || strings.Contains(vASCII, "⢠⣤⣤⣤⣤⣤⣤⡄") {
		t.Fatalf("expected ASCII icon when ASCII mode is enabled")
	}
	m.SetASCIIMode(false)

	// Switch via Home contextual menu (B) -> Text Only ('t') -> Hide ('h')
	m.Update(keyRune('B'))
	m.Update(keyRune('t'))
	vText := workbench.StripANSI(m.View())
	if strings.Contains(vText, "⢠⣤⣤⣤⣤⣤⣤⡄") || !strings.Contains(vText, "/ ____/___") {
		t.Fatalf("expected text-only mode without Braille icon")
	}
	m.Update(keyRune('B'))
	m.Update(keyRune('h'))
	vOff := workbench.StripANSI(m.View())
	if strings.Contains(vOff, "/ ____/___") || !strings.Contains(vOff, "K26 SOM (kv260)") {
		t.Fatalf("expected hidden banner mode keeping subtitle strip")
	}

	// Verify Quantize incremental cache toggle (row 9), full recompute action, and CACHE badge
	m.WB.Navigate("quantize")
	if !m.quantize.useCache {
		t.Fatal("expected incremental cache enabled by default")
	}
	m.quantize.activateSetupRow(9)
	if m.quantize.useCache {
		t.Fatal("expected row 9 to toggle incremental cache off")
	}
	rep := sampleReport(24.0)
	rep.Summary.CacheStatus = "partial_hit"
	rep.Summary.CacheFP32Hit = true
	rep.Summary.CacheReusedLayers = 8
	rep.Summary.TotalLayers = 12
	m.SetQuantReport(rep)
	if !strings.Contains(workbench.StripANSI(m.View()), "CACHE 8/12") {
		t.Fatalf("expected CACHE 8/12 badge in quantize summary strip")
	}
	if errs := m.WB.Registry().Validate(); len(errs) > 0 {
		t.Fatalf("ActionRegistry validation failed: %v", errs)
	}

	// Verify CJK table header shows full "风险" without "Clip%…" truncation
	tbl := workbench.StripANSI(m.quantize.renderTablePane(68, 16, true))
	if strings.Contains(tbl, "Clip%…") || !strings.Contains(tbl, "风险") {
		t.Fatalf("expected clean CJK table header without Clip%%…, got:\n%s", tbl)
	}

	// Verify histogram mode cycles Log -> Diff -> Linear via 'm'
	if m.quantize.histMode != workbench.HistLog {
		t.Fatalf("expected default histogram mode HistLog, got %v", m.quantize.histMode)
	}
	m.Update(keyRune('m'))
	if m.quantize.histMode != workbench.HistDiff {
		t.Fatalf("expected HistDiff after first m, got %v", m.quantize.histMode)
	}
	m.Update(keyRune('m'))
	if m.quantize.histMode != workbench.HistLinear {
		t.Fatalf("expected HistLinear after second m, got %v", m.quantize.histMode)
	}

	// Verify Risk Thresholds modal (t): applying Detection/YOLO preset changes 13dB/0.985 layer from HIGH_RISK -> WARN
	m.quantize.report.Layers[0].SQNRdB = 13.0
	m.quantize.report.Layers[0].CosineSim = 0.985
	m.quantize.report.Layers[0].ClipRate = 0.0
	if got := m.quantize.evalLayerRisk(m.quantize.report.Layers[0]); got != "HIGH_RISK" {
		t.Fatalf("expected HIGH_RISK under default strict threshold, got %s", got)
	}
	m.Update(keyRune('t'))
	if !m.quantize.riskOpen {
		t.Fatal("expected risk thresholds modal open after 't'")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyDown}) // row 1 = Detection preset
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	m.quantize.riskCursor = 9 // Apply
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if m.quantize.riskOpen {
		t.Fatal("expected risk thresholds modal closed after apply")
	}
	if got := m.quantize.evalLayerRisk(m.quantize.report.Layers[0]); got != "WARN" {
		t.Fatalf("expected WARN under Detection/YOLO preset, got %s", got)
	}
}

func TestRiskHintAndCompileProfileBindingPolicy(t *testing.T) {
	zhLoc, err := i18n.NewBundle("", "zh-CN")
	if err != nil {
		t.Fatal(err)
	}
	enLoc, err := i18n.NewBundle("", "en-US")
	if err != nil {
		t.Fatal(err)
	}
	// Verify unambiguous Risk Thresholds modal hint in both locales
	zhHint := zhLoc.T("quant.risk.hint")
	if !strings.Contains(zhHint, "应用阈值") || !strings.Contains(zhHint, "Esc 取消") {
		t.Fatalf("unexpected zh quant.risk.hint: %q", zhHint)
	}
	enHint := enLoc.T("quant.risk.hint")
	if !strings.Contains(enHint, "Apply Thresholds") || !strings.Contains(enHint, "Esc cancel") {
		t.Fatalf("unexpected en quant.risk.hint: %q", enHint)
	}

	m := NewModel(nil, testSchema(), zhLoc, "det.onnx", "out_dir")
	m.quantize.outDir = t.TempDir()
	m.WB.Update(tea.WindowSizeMsg{Width: 130, Height: 42})

	if errs := m.WB.Registry().Validate(); len(errs) > 0 {
		t.Fatalf("ActionRegistry validation failed: %v", errs)
	}

	// Default policy auto-binds the latest completed quantization profile
	run1 := "/tmp/run1/quant_profile.json"
	m.quantize.HandleMsg(quantDoneMsg{report: sampleReport(24.0), profPath: run1})
	if m.Session.LatestQuantProfile != run1 {
		t.Fatalf("expected LatestQuantProfile=%q, got %q", run1, m.Session.LatestQuantProfile)
	}
	if got := asStr(m.Session.Params["quant_profile"]); got != run1 {
		t.Fatalf("expected auto-bound quant_profile=%q, got %q", run1, got)
	}

	// Navigating to Compile shows contextual menu "编译工具" (C) and [自动] badge
	m.WB.Navigate("compile")
	vc := workbench.StripANSI(m.View())
	if !strings.Contains(vc, "编译工具") || !strings.Contains(vc, "[自动]") {
		t.Fatalf("expected Compile contextual menu '编译工具' and [自动] badge, got:\n%s", vc)
	}

	// Switch to Keep Manual via C -> m; subsequent quant run must not overwrite quant_profile
	m.Update(keyRune('C'))
	m.Update(keyRune('m'))
	if m.compile.profilePolicy != profilePolicyKeepManual {
		t.Fatalf("expected profilePolicyKeepManual after C->m")
	}
	if !strings.Contains(workbench.StripANSI(m.View()), "[固定]") {
		t.Fatalf("expected [固定] badge in Compile bindings pane")
	}

	run2 := "/tmp/run2/quant_profile.json"
	m.quantize.HandleMsg(quantDoneMsg{report: sampleReport(25.0), profPath: run2})
	if m.Session.LatestQuantProfile != run2 {
		t.Fatalf("expected LatestQuantProfile updated to %q, got %q", run2, m.Session.LatestQuantProfile)
	}
	if got := asStr(m.Session.Params["quant_profile"]); got != run1 {
		t.Fatalf("expected pinned quant_profile to stay %q, got %q", run1, got)
	}

	// Switch back to Auto via C -> a; must immediately sync to latest run2
	m.Update(keyRune('C'))
	m.Update(keyRune('a'))
	if m.compile.profilePolicy != profilePolicyAutoLatest {
		t.Fatalf("expected profilePolicyAutoLatest after C->a")
	}
	if got := asStr(m.Session.Params["quant_profile"]); got != run2 {
		t.Fatalf("expected quant_profile synced to latest %q after C->a, got %q", run2, got)
	}
	if !strings.Contains(workbench.StripANSI(m.View()), "[自动]") {
		t.Fatalf("expected [自动] badge after switching back")
	}
}

func TestPersistentConfigAndProjectLifecycleModals(t *testing.T) {
	zhLoc, err := i18n.NewBundle("", "zh-CN")
	if err != nil {
		t.Fatal(err)
	}
	wsDir := t.TempDir()
	m := NewModel(nil, testSchema(), zhLoc, "", filepath.Join(wsDir, "bundle_out"))
	m.Session.WorkDir = wsDir
	m.WB.Update(tea.WindowSizeMsg{Width: 130, Height: 42})

	if errs := m.WB.Registry().Validate(); len(errs) > 0 {
		t.Fatalf("ActionRegistry validation failed: %v", errs)
	}

	// 1. Save persistent config to workspace, mutate state, reload -> restored!
	m.WB.SetThemeByID("tokyo_night")
	m.WB.SetShowNavigator(false)
	m.WB.SetConsoleMode(workbench.ConsoleDocked)
	m.home.SetBannerModeByName("text_only")
	m.compile.SetProfilePolicyByName("keep_manual")
	m.quantize.histMode = workbench.HistDiff
	if err := m.SavePersistentConfig(false); err != nil {
		t.Fatalf("SavePersistentConfig failed: %v", err)
	}
	m.WB.SetThemeByID("slate_cyan")
	m.WB.SetShowNavigator(true)
	m.home.SetBannerModeByName("icon_and_text")
	m.compile.SetProfilePolicyByName("auto_latest")
	m.quantize.histMode = workbench.HistLinear
	_ = m.ReloadPersistentConfig()
	if m.WB.ThemeID() != "tokyo_night" || m.WB.ShowNavigator() || m.home.BannerModeName() != "text_only" ||
		m.compile.ProfilePolicyName() != "keep_manual" || m.quantize.histMode != workbench.HistDiff {
		t.Fatalf("ReloadPersistentConfig did not restore all preferences: theme=%s nav=%v banner=%s policy=%s hist=%v",
			m.WB.ThemeID(), m.WB.ShowNavigator(), m.home.BannerModeName(), m.compile.ProfilePolicyName(), m.quantize.histMode)
	}

	// 2. Create project + 3-option Soft/Hard overwrite confirmation modal
	projDir := filepath.Join(wsDir, "my_proj")
	onnxPath := filepath.Join(projDir, "demo.onnx")
	if err := os.MkdirAll(projDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(onnxPath, []byte("onnx-bytes"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(projDir, "keep_me.txt"), []byte("user"), 0o644); err != nil {
		t.Fatal(err)
	}
	m.Session.SetONNXPath(onnxPath)
	m.CreateOrSaveProject(projDir, "MyProj", false)
	if m.Session.ProjectName != "MyProj" {
		t.Fatalf("expected active ProjectName=MyProj, got %q", m.Session.ProjectName)
	}
	// Attempting non-forced create in same directory MUST show 3-option overwrite modal (Soft / Hard / Cancel)
	m.CreateOrSaveProject(projDir, "MyProj2", false)
	ov := workbench.StripANSI(m.View())
	if !strings.Contains(ov, "软覆写") || !strings.Contains(ov, "硬覆写") {
		t.Fatalf("expected 3-option soft/hard overwrite modal, got:\n%s", ov)
	}
	// Move from Cancel (2) -> Soft Overwrite (0) and confirm
	m.Update(tea.KeyMsg{Type: tea.KeyUp})
	m.Update(tea.KeyMsg{Type: tea.KeyUp})
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if m.Session.ProjectName != "MyProj2" {
		t.Fatalf("expected ProjectName updated to MyProj2 after soft overwrite, got %q", m.Session.ProjectName)
	}
	manPath := filepath.Join(projDir, project.ManifestFileName)
	if _, err := os.Stat(manPath + ".bak"); err != nil {
		t.Fatalf("expected .bak created on soft overwrite: %v", err)
	}

	// Hard overwrite cleans ANF-managed dirs but strictly preserves unrelated keep_me.txt
	_ = os.MkdirAll(filepath.Join(projDir, "quant_out"), 0o755)
	_ = os.MkdirAll(filepath.Join(projDir, ".anf_quant_cache"), 0o755)
	m.CreateOrSaveProject(projDir, "MyProjClean", false)
	m.Update(tea.KeyMsg{Type: tea.KeyUp}) // Cancel (2) -> Hard Overwrite (1)
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if m.Session.ProjectName != "MyProjClean" {
		t.Fatalf("expected ProjectName=MyProjClean after hard overwrite, got %q", m.Session.ProjectName)
	}
	if _, err := os.Stat(filepath.Join(projDir, ".anf_quant_cache")); !os.IsNotExist(err) {
		t.Fatalf("expected .anf_quant_cache removed by hard overwrite")
	}
	if _, err := os.Stat(filepath.Join(projDir, "keep_me.txt")); err != nil {
		t.Fatalf("hard overwrite MUST preserve unrelated user file keep_me.txt: %v", err)
	}

	// 3. Cross-version Severe Warning modal: unknown key + version diff NEVER loads silently
	origRaw, _ := os.ReadFile(manPath)
	var rawMap map[string]any
	_ = json.Unmarshal(origRaw, &rawMap)
	rawMap["future_setting"] = "mystery"
	cb := rawMap["created_by"].(map[string]any)
	cb["frontend_version"] = "2.5.0"
	patched, _ := json.MarshalIndent(rawMap, "", "  ")
	_ = os.WriteFile(manPath, patched, 0o644)

	m.Session.ProjectDir = ""
	m.Session.ProjectName = ""
	m.OpenProjectPath(projDir)
	if m.Session.ProjectName != "" {
		t.Fatalf("cross-version project must NOT load silently before confirmation")
	}
	wv := workbench.StripANSI(m.View())
	if !strings.Contains(wv, "严重兼容警告") || !strings.Contains(wv, "future_setting") || !strings.Contains(wv, "重建工程") {
		t.Fatalf("expected severe warning modal with unknown key and rebuild recommendation, got:\n%s", wv)
	}
	// Explicitly confirm open anyway (in-memory only)
	m.Update(tea.KeyMsg{Type: tea.KeyUp})
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if m.Session.ProjectName != "MyProjClean" {
		t.Fatalf("expected project loaded in memory after explicit confirm, got %q", m.Session.ProjectName)
	}
	afterRaw, _ := os.ReadFile(manPath)
	if string(afterRaw) != string(patched) {
		t.Fatalf("opening project in memory must NOT modify anf_compiler.proj.json on disk")
	}

	// 4. Export full portable .anfc.zip and re-open round-trip
	zipPath := filepath.Join(wsDir, "shared"+project.ArchiveExt)
	m.ExecuteExportPackage(project.ExportOptions{Mode: project.ExportFullPortable, OutputZipPath: zipPath}, false)
	if _, err := os.Stat(zipPath); err != nil {
		t.Fatalf("expected exported archive at %s: %v", zipPath, err)
	}
	m.Session.ProjectDir = ""
	m.Session.ProjectName = ""
	m.OpenProjectPath(zipPath)
	// Because exported manifest inherited unknown field "future_setting", it again warns loudly instead of hiding it!
	if !strings.Contains(workbench.StripANSI(m.View()), "future_setting") {
		t.Fatalf("expected preserved unknown key warning when reopening exported archive")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyUp})
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if m.Session.ProjectName != "MyProjClean" {
		t.Fatalf("expected reopened archive project MyProjClean, got %q", m.Session.ProjectName)
	}

	// 5. History Diff Baseline modal loads lightweight snapshot and enables Diff mode
	rep := sampleReport(24.0)
	if _, err := project.SaveLightweightHistory(m.Session.ProjectDir, rep); err != nil {
		t.Fatal(err)
	}
	m.quantize.pickDiffBaseline()
	if !m.quantize.histOpen || len(m.quantize.histEntries) != 1 {
		t.Fatalf("expected history modal open with 1 snapshot, got open=%v len=%d", m.quantize.histOpen, len(m.quantize.histEntries))
	}
	m.quantize.handleHistoryKey(tea.KeyMsg{Type: tea.KeyEnter})
	if !m.quantize.diffMode || m.quantize.prevReport == nil {
		t.Fatalf("expected selecting history entry to enable Diff mode and populate prevReport")
	}
}

func TestProjectModalExactMouseHitsAndGlobalConfigEditor(t *testing.T) {
	zhLoc, err := i18n.NewBundle("", "zh-CN")
	if err != nil {
		t.Fatal(err)
	}
	wsDir := t.TempDir()
	fakeHome := t.TempDir()
	t.Setenv("HOME", fakeHome)
	t.Setenv("USERPROFILE", fakeHome)

	m := NewModel(nil, testSchema(), zhLoc, "", filepath.Join(wsDir, "bundle_out"))
	m.Session.WorkDir = wsDir

	if errs := m.WB.Registry().Validate(); len(errs) > 0 {
		t.Fatalf("ActionRegistry validation failed: %v", errs)
	}

	// Verify OpenConfigInEditor(true) creates ~/.anf/compiler_cfg.json template
	_ = m.OpenConfigInEditor(true)
	globalCfgPath := filepath.Join(fakeHome, ".anf", "compiler_cfg.json")
	if _, err := os.Stat(globalCfgPath); err != nil {
		t.Fatalf("expected global config template created at %s: %v", globalCfgPath, err)
	}

	findRow := func(rendered, needle string) int {
		lines := strings.Split(workbench.StripANSI(rendered), "\n")
		for i, ln := range lines {
			if strings.Contains(ln, needle) {
				return i
			}
		}
		t.Fatalf("could not find %q in rendered view:\n%s", needle, workbench.StripANSI(rendered))
		return -1
	}

	// Test exact mouse hits on BOTH even (42) and odd (43) terminal heights
	for _, h := range []int{42, 43} {
		m.WB.Update(tea.WindowSizeMsg{Width: 130, Height: h})

		// New Project modal: clicking exact "存放位置" row opens PathPicker ("选择工程存放目录")
		m.OpenNewProjectModal()
		vNew := m.View()
		dirRow := findRow(vNew, "存放位置")
		m.Update(tea.MouseMsg{X: 65, Y: dirRow, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft})
		vPick := workbench.StripANSI(m.View())
		if !strings.Contains(vPick, "选择工程存放目录") {
			t.Fatalf("H=%d: clicking exact '存放位置' row (%d) did not open PathPicker, got:\n%s", h, dirRow, vPick)
		}
		// Close picker -> back in New Project modal; click exact subdir toggle -> preview updates!
		m.Update(tea.KeyMsg{Type: tea.KeyEsc})
		m.projState.newParentDir = wsDir
		m.projState.newName = "ClickProj"
		if !m.projState.newCreateSubdir {
			t.Fatalf("H=%d: expected create-subdir enabled by default", h)
		}
		subRow := findRow(m.View(), "创建同名工程子目录")
		m.Update(tea.MouseMsg{X: 65, Y: subRow, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft})
		if m.projState.newCreateSubdir {
			t.Fatalf("H=%d: clicking exact subdir toggle row (%d) should turn it off", h, subRow)
		}
		// Turn it back ON so it creates <wsDir>/ClickProj cleanly (zero pollution!)
		m.Update(tea.MouseMsg{X: 65, Y: subRow, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft})
		m.projState.newName = "ClickProj_" + string(rune('0'+h%10))
		createRow := findRow(m.View(), "创建 / 保存工程")
		m.Update(tea.MouseMsg{X: 65, Y: createRow, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft})
		if m.Session.ProjectName != "ClickProj_"+string(rune('0'+h%10)) {
			t.Fatalf("H=%d: clicking exact '创建 / 保存工程' row (%d) did not create project", h, createRow)
		}

		// Export Project modal: clicking exact "输出路径" row opens export dir PathPicker
		m.OpenExportProjectModal()
		vExp := m.View()
		outRow := findRow(vExp, "输出路径")
		m.Update(tea.MouseMsg{X: 65, Y: outRow, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft})
		vExpPick := workbench.StripANSI(m.View())
		if !strings.Contains(vExpPick, "选择工程包导出目录") {
			t.Fatalf("H=%d: clicking exact '输出路径' row (%d) did not open export PathPicker, got:\n%s", h, outRow, vExpPick)
		}
		m.Update(tea.KeyMsg{Type: tea.KeyEsc})
		expZip := filepath.Join(wsDir, "click_export_"+string(rune('0'+h%10))+project.ArchiveExt)
		m.projState.expOutZip = expZip
		expRow := findRow(m.View(), "立即导出工程包")
		m.Update(tea.MouseMsg{X: 65, Y: expRow, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft})
		if _, err := os.Stat(expZip); err != nil {
			t.Fatalf("H=%d: clicking exact '立即导出工程包' row (%d) did not export archive: %v", h, expRow, err)
		}
	}
}

func assertNoNilConfigPointers(t *testing.T, v reflect.Value, prefix string) {
	t.Helper()
	typ := v.Type()
	for i := 0; i < v.NumField(); i++ {
		f := v.Field(i)
		name := typ.Field(i).Name
		full := name
		if prefix != "" {
			full = prefix + "." + name
		}
		if f.Kind() == reflect.Struct {
			assertNoNilConfigPointers(t, f, full)
		} else if f.Kind() == reflect.Ptr && f.IsNil() {
			t.Errorf("DRIFT: CapturePersistentConfig left %s nil", full)
		}
	}
}

func TestAntiDriftContractsAndNewFeatures(t *testing.T) {
	zhLoc, err := i18n.NewBundle("", "zh-CN")
	if err != nil {
		t.Fatal(err)
	}
	enLoc, err := i18n.NewBundle("", "en-US")
	if err != nil {
		t.Fatal(err)
	}

	// 1. Legacy shortcut hint audit across both locales
	for _, bad := range []string{"按 i 解析", "Tab → 3", "按 3 查看"} {
		for _, k := range []string{"compat.pending", "label.see_logs_hint", "compat.more_issues"} {
			if strings.Contains(zhLoc.T(k), bad) {
				t.Errorf("stale zh hint in %s: %q", k, zhLoc.T(k))
			}
		}
	}
	if strings.Contains(enLoc.T("compat.pending"), "press i") || strings.Contains(enLoc.T("label.see_logs_hint"), "press 3") {
		t.Errorf("stale en hint found: pending=%q logs=%q", enLoc.T("compat.pending"), enLoc.T("label.see_logs_hint"))
	}

	wsDir := t.TempDir()
	m := NewModel(nil, testSchema(), zhLoc, "", filepath.Join(wsDir, "bundle_out"))
	m.Session.WorkDir = wsDir
	m.WB.Update(tea.WindowSizeMsg{Width: 130, Height: 42})

	// 2. CapturePersistentConfig must populate EVERY pointer field in CompilerConfig
	captured := m.CapturePersistentConfig()
	assertNoNilConfigPointers(t, reflect.ValueOf(captured).Elem(), "")
	cfgPath := config.WorkspaceConfigPath(wsDir)
	if err := config.SaveConfig(cfgPath, captured); err != nil {
		t.Fatal(err)
	}
	loaded := config.LoadFromDirs("", wsDir)
	if len(loaded.Warnings) > 0 || len(loaded.UnknownKeys) > 0 {
		t.Fatalf("captured config reload produced warnings=%v unknown=%v", loaded.Warnings, loaded.UnknownKeys)
	}

	// 3. Exhaustive all-page top-bar & dropdown menu contract audit (zero dupes, zero j/k, zero empty labels)
	pages := []string{"home", "inspect", "quantize", "compile", "analyze", "verify"}
	menus := []workbench.MenuID{workbench.MenuFile, workbench.MenuEdit, workbench.MenuView, workbench.MenuTarget, workbench.MenuSettings, workbench.MenuHelp, workbench.MenuContext}
	for _, pid := range pages {
		m.WB.Navigate(pid)
		if errs := m.WB.Registry().Validate(); len(errs) > 0 {
			t.Fatalf("page %s ActionRegistry validation failed: %v", pid, errs)
		}
		topSeen := make(map[rune]bool)
		for _, rk := range m.WB.TopMenuKeys() {
			if rk == 'j' || rk == 'k' {
				t.Errorf("page %s top menu uses reserved rune %q", pid, rk)
			}
			if topSeen[rk] {
				t.Errorf("page %s duplicate top menu rune %q", pid, rk)
			}
			topSeen[rk] = true
		}
		for _, mid := range menus {
			items := m.WB.MenuItemsSnapshot(mid)
			seen := make(map[rune]string)
			for _, it := range items {
				if strings.TrimSpace(it.Label) == "" {
					t.Errorf("page %s menu %s has empty item label", pid, mid)
				}
				if it.Key == 'j' || it.Key == 'k' {
					t.Errorf("page %s menu %s item %q uses reserved rune %q", pid, mid, it.Label, it.Key)
				}
				if it.Key != 0 {
					if prev, dup := seen[it.Key]; dup {
						t.Errorf("page %s menu %s duplicate rune %q between %q and %q", pid, mid, it.Key, prev, it.Label)
					}
					seen[it.Key] = it.Label
				}
			}
		}
	}

	// 4. Dirty badge [Demo*] + Auto-Save Project (default OFF)
	projDir := filepath.Join(wsDir, "demo")
	m.CreateOrSaveProject(projDir, "Demo", false)
	if m.Session.AutoSaveProject {
		t.Fatal("expected AutoSaveProject default OFF")
	}
	if strings.Contains(workbench.StripANSI(m.View()), "[Demo*]") {
		t.Fatal("freshly saved project must not show dirty marker")
	}
	m.Session.MarkProjectDirty(m.WB)
	if !strings.Contains(workbench.StripANSI(m.View()), "[Demo* Ctrl+S]") {
		t.Fatalf("expected high-contrast dirty marker [Demo* Ctrl+S] when Auto-Save is OFF, got:\n%s", workbench.StripANSI(m.View()))
	}
	// Global Ctrl+S clears dirty marker immediately without Auto-Save enabled
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlS})
	if m.Session.ProjectDirty || strings.Contains(workbench.StripANSI(m.View()), "Demo*") {
		t.Fatalf("expected global Ctrl+S to save project and clear dirty badge")
	}
	// Enable Auto-Save -> next mutation schedules async write via Update() and clears '*'
	m.Session.AutoSaveProject = true
	m.Session.VerifyAfterCompile = true
	m.Session.MarkProjectDirty(m.WB)
	_, saveCmd := m.Update(nil)
	if saveCmd == nil {
		t.Fatal("expected Auto-Save to return async save command from Update()")
	}
	if msg := saveCmd(); msg != nil {
		m.Update(msg)
	}
	if m.Session.ProjectDirty || strings.Contains(workbench.StripANSI(m.View()), "Demo*") {
		t.Fatal("expected Auto-Save to persist project and clear dirty badge")
	}
	_, reloaded, _, err := project.LoadManifest(projDir)
	if err != nil || !reloaded.Compile.VerifyAfterCompile {
		t.Fatalf("expected auto-saved manifest to contain VerifyAfterCompile=true: %+v err=%v", reloaded, err)
	}

	// 4b. CPU threads & OOC floating modal (S -> n) opens cleanly with exact mouse hit-testing
	if m.Session.Threads != 0 || !m.Session.OOCParallel {
		t.Fatalf("expected default Threads=0 (auto) and OOCParallel=true, got threads=%d ooc=%v", m.Session.Threads, m.Session.OOCParallel)
	}
	for _, h := range []int{42, 43} {
		m.Update(tea.WindowSizeMsg{Width: 120, Height: h})
		m.Update(keyRune('S'))
		m.Update(keyRune('n'))
		mw, mh := threadsModalSize(120, h)
		mx, my := workbench.CenterBounds(120, h, mw, mh)
		if !strings.Contains(workbench.StripANSI(m.View()), "CPU 并行与 OOC 设置") {
			t.Fatalf("H=%d: expected CPU threads & OOC modal to open", h)
		}
		// Click preset row 3 (4 cores) -> relY == 3
		m.Update(tea.MouseMsg{X: mx + 6, Y: my + 1 + 3, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft})
		if m.Session.Threads != 4 {
			t.Fatalf("H=%d: expected clicking preset 4 row to set Threads=4, got %d", h, m.Session.Threads)
		}
		// Click OOC toggle row -> relY == 8
		prevOOC := m.Session.OOCParallel
		m.Update(tea.MouseMsg{X: mx + 6, Y: my + 1 + 8, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft})
		if m.Session.OOCParallel == prevOOC {
			t.Fatalf("H=%d: expected clicking OOC row to toggle OOCParallel", h)
		}
		// Toggle back on via keyboard 'o'
		m.Update(keyRune('o'))
		if m.Session.OOCParallel != prevOOC {
			t.Fatalf("H=%d: expected 'o' to toggle OOCParallel back", h)
		}
		// Click custom row (relY == 6), type "12", Enter
		m.Update(tea.MouseMsg{X: mx + 6, Y: my + 1 + 6, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft})
		m.Update(keyRune('1'))
		m.Update(keyRune('2'))
		m.Update(tea.KeyMsg{Type: tea.KeyEnter})
		if m.Session.Threads != 12 {
			t.Fatalf("H=%d: expected custom input '12' to set Threads=12, got %d", h, m.Session.Threads)
		}
		// Click OOC memory cap row (relY == 9), type "1024", Enter
		m.Update(tea.MouseMsg{X: mx + 6, Y: my + 1 + 9, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft})
		for _, r := range "1024" {
			m.Update(keyRune(r))
		}
		m.Update(tea.KeyMsg{Type: tea.KeyEnter})
		if m.Session.OOCMemMB != 1024 || (m.Session.Client != nil && m.Session.Client.OOCMemMB != 1024) {
			t.Fatalf("H=%d: expected OOCMemMB=1024 after typing '1024', got session=%d", h, m.Session.OOCMemMB)
		}
		// Click Done/Close row (relY == 11)
		m.Update(tea.MouseMsg{X: mx + 6, Y: my + 1 + 11, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft})
		if strings.Contains(workbench.StripANSI(m.View()), "CPU 并行与 OOC 设置") {
			t.Fatalf("H=%d: expected clicking Done row to close modal", h)
		}
	}
	// Restore auto (0) and default OOC mem cap (0) for subsequent checks
	m.Session.Threads = 0
	m.Session.OOCMemMB = 0
	if m.Session.Client != nil {
		m.Session.Client.Threads = 0
		m.Session.Client.OOCMemMB = 0
	}
	m.Update(tea.WindowSizeMsg{Width: 120, Height: 42})

	// 4c. Vivado prerequisite inspect gate & inspected_sha256 cache
	fakeONNX := filepath.Join(projDir, "gate.onnx")
	_ = os.WriteFile(fakeONNX, []byte("gate-model"), 0o644)
	m.Session.SetONNXPath(fakeONNX)
	m.inspect.status = workbench.StatusIdle
	blocked := m.Session.CheckPrereqInspect(func() tea.Cmd { return nil })
	if !blocked || !strings.Contains(workbench.StripANSI(m.View()), "前置步骤未完成") {
		t.Fatalf("expected Vivado prerequisite inspect prompt modal, blocked=%v", blocked)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	// Save InspectedSHA256 matching fakeONNX -> reload marks inspect StatusPass (no prompt!)
	hash, _ := project.FileSHA256(fakeONNX)
	m.Session.InspectedSHA256 = hash
	m.CreateOrSaveProject(projDir, "Demo", true)
	m.inspect.status = workbench.StatusIdle
	m.OpenProjectPath(projDir)
	if m.inspect.Status() != workbench.StatusPass {
		t.Fatalf("expected matching inspected_sha256 to restore Inspect StatusPass, got %v", m.inspect.Status())
	}
	if m.Session.CheckPrereqInspect(func() tea.Cmd { return nil }) {
		t.Fatal("expected up-to-date inspected project to pass prerequisite gate without prompt")
	}

	// 5. 3-option .anfc.zip overwrite safeguard (timestamped new archive / overwrite+.bak / cancel)
	zipPath := filepath.Join(wsDir, "pkg"+project.ArchiveExt)
	m.ExecuteExportPackage(project.ExportOptions{Mode: project.ExportLightweight, OutputZipPath: zipPath}, false)
	origBytes, err := os.ReadFile(zipPath)
	if err != nil {
		t.Fatal(err)
	}
	// Attempt second export -> must open 3-option modal
	m.ExecuteExportPackage(project.ExportOptions{Mode: project.ExportLightweight, OutputZipPath: zipPath}, false)
	zv := workbench.StripANSI(m.View())
	if !strings.Contains(zv, "另存为带时间戳的新包") || !strings.Contains(zv, "覆盖原包") {
		t.Fatalf("expected 3-option archive overwrite modal, got:\n%s", zv)
	}
	// Move Cancel (2) -> Timestamped (0) and press Enter
	m.Update(tea.KeyMsg{Type: tea.KeyUp})
	m.Update(tea.KeyMsg{Type: tea.KeyUp})
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	matches, _ := filepath.Glob(filepath.Join(wsDir, "pkg_*"+project.ArchiveExt))
	if len(matches) != 1 {
		t.Fatalf("expected 1 timestamped archive created, got %v", matches)
	}
	stillOrig, _ := os.ReadFile(zipPath)
	if string(stillOrig) != string(origBytes) {
		t.Fatal("timestamped save must not modify original archive")
	}
	// Now test Button 1 (overwrite with .bak)
	m.ExecuteExportPackage(project.ExportOptions{Mode: project.ExportLightweight, OutputZipPath: zipPath}, false)
	m.Update(tea.KeyMsg{Type: tea.KeyUp}) // Cancel (2) -> Overwrite+.bak (1)
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if _, err := os.Stat(zipPath + ".bak"); err != nil {
		t.Fatalf("expected .anfc.zip.bak backup created on overwrite: %v", err)
	}

	// 6. 1-step quantization strategy undo (u): Case A (unrun edit) & Case B (completed run)
	m.WB.Navigate("quantize")
	m.quantize.outDir = t.TempDir()
	m.quantize.actMethod = "minmax"
	m.quantize.pendingStrategy = m.quantize.captureStrategy()
	m.quantize.HandleMsg(quantDoneMsg{report: sampleReport(24.0), profPath: ""})

	// Case A: unrun local override edit -> 'u' reverts without touching prevStrategy
	m.quantize.overrides["conv_0"] = layerOverrideDraft{LayerName: "conv_0", ActMethod: "mse"}
	m.quantize.UndoLastStrategy()
	if len(m.quantize.overrides) != 0 {
		t.Fatalf("expected Case A undo to revert unrun override edit, got %+v", m.quantize.overrides)
	}

	// Case B: completed strategy change (Run 2) -> 'u' rolls back to Run 1 (minmax, no overrides)
	m.quantize.actMethod = "percentile"
	m.quantize.overrides["conv_0"] = layerOverrideDraft{LayerName: "conv_0", ActMethod: "percentile"}
	m.quantize.pendingStrategy = m.quantize.captureStrategy()
	m.quantize.HandleMsg(quantDoneMsg{report: sampleReport(23.0), profPath: ""})
	if m.quantize.actMethod != "percentile" || len(m.quantize.overrides) != 1 {
		t.Fatal("expected Run 2 strategy active before undo")
	}
	m.Update(keyRune('u'))
	if m.quantize.actMethod != "minmax" || len(m.quantize.overrides) != 0 {
		t.Fatalf("expected Case B undo ('u') to restore Run 1 strategy (minmax, no overrides), got method=%s overrides=%+v",
			m.quantize.actMethod, m.quantize.overrides)
	}
	if !m.quantize.undoIsRedo || !strings.Contains(workbench.StripANSI(m.View()), "重做(u)") {
		t.Fatalf("expected A<->B ping-pong pill flipped to '重做(u)' after first undo")
	}
	// Second 'u' MUST redo back to Run 2 (percentile + override) and flip pill back to '撤回(u)'
	m.Update(keyRune('u'))
	if m.quantize.actMethod != "percentile" || len(m.quantize.overrides) != 1 {
		t.Fatalf("expected second 'u' to redo Run 2 strategy, got method=%s overrides=%+v",
			m.quantize.actMethod, m.quantize.overrides)
	}
	if m.quantize.undoIsRedo || !strings.Contains(workbench.StripANSI(m.View()), "撤回(u)") {
		t.Fatalf("expected A<->B ping-pong pill flipped back to '撤回(u)' after redo")
	}
}

func TestInlineEditHintsAndAutoCommitOnClick(t *testing.T) {
	loc, err := i18n.NewBundle("", "zh-CN")
	if err != nil {
		t.Fatal(err)
	}
	schema := &coreclient.SchemaDocument{
		CoreVersion:   "1.1.0",
		SchemaVersion: 1,
		Targets: []coreclient.TargetSchema{
			{
				ID:          "kv260",
				DisplayName: "K26 SOM",
				Params: []coreclient.ParamSchema{
					{ID: "sample", Type: "path", LabelKey: "action.calib", DefaultLabel: "Sample", Default: ""},
				},
			},
		},
	}
	client := &coreclient.Client{CoreBin: "dummy"}
	m := NewModel(client, schema, loc, "", t.TempDir())
	m.Session.WorkDir = t.TempDir()
	m.Update(tea.WindowSizeMsg{Width: 120, Height: 42})

	// 1. Compile params inline edit shows Enter hint
	m.compile.edit = true
	m.compile.editBuf = "foo.npy"
	cv := workbench.StripANSI(m.compile.RenderPane("compile_params", 70, 18, true))
	if !strings.Contains(cv, "Enter 确认") {
		t.Fatalf("expected inline Enter hint in compile_params, got:\n%s", cv)
	}
	m.compile.edit = false

	// 2. Quantize setup inline edit shows Enter hint
	m.quantize.cfgCursor = 3
	m.quantize.cfgEdit = true
	m.quantize.cfgBuf = "99.9"
	qv := workbench.StripANSI(m.quantize.RenderPane("quant_setup", 80, 20, true))
	if !strings.Contains(qv, "Enter 确认") {
		t.Fatalf("expected inline Enter hint in quant_setup, got:\n%s", qv)
	}
	m.quantize.cfgEdit = false

	// 3. Layer override modal inline edit shows Enter hint
	m.quantize.ovrOpen = true
	m.quantize.ovrCursor = 1
	m.quantize.ovrEdit = true
	m.quantize.ovrBuf = "99.5"
	ov := workbench.StripANSI(m.quantize.RenderModal(120, 42))
	if !strings.Contains(ov, "Enter 确认") {
		t.Fatalf("expected inline Enter hint in layer override modal, got:\n%s", ov)
	}
	m.quantize.ovrOpen = false
	m.quantize.ovrEdit = false

	// 4. Risk thresholds modal: inline hint + click [应用阈值] WITHOUT pressing Enter auto-commits
	m.quantize.riskOpen = true
	m.quantize.riskDraft = defaultRiskThresholds()
	m.quantize.riskCursor = 3
	m.quantize.riskEdit = true
	m.quantize.riskBuf = "19"
	rv := workbench.StripANSI(m.quantize.RenderModal(120, 42))
	if !strings.Contains(rv, "Enter 确认") {
		t.Fatalf("expected inline Enter hint in risk thresholds modal, got:\n%s", rv)
	}
	mw, mh := minInt(66, maxInt(44, 120-6)), 16
	mx, my := workbench.CenterBounds(120, 42, mw, mh)
	// Row 12 inside modal box maps to row9 (Apply)
	m.quantize.HandleModalMouse(tea.MouseMsg{X: mx + 6, Y: my + 12, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft}, 120, 42)
	if m.quantize.riskOpen {
		t.Fatal("expected clicking Apply to close risk thresholds modal")
	}
	if m.quantize.riskThresh.PassSQNR != 19 {
		t.Fatalf("expected auto-committed PassSQNR=19 without pressing Enter, got %v", m.quantize.riskThresh.PassSQNR)
	}

	// 5. New Project modal: inline hint + click [✓ 创建工程] WITHOUT pressing Enter auto-commits name
	parentDir := t.TempDir()
	m.OpenNewProjectModal()
	m.projState.newParentDir = parentDir
	m.projState.newCreateSubdir = true
	m.projState.newCursor = 0
	m.projState.newEdit = true
	m.projState.newBuf = "AutoCommitDemo"
	nv := workbench.StripANSI(m.View())
	if !strings.Contains(nv, "Enter 确认") {
		t.Fatalf("expected inline Enter hint in New Project modal, got:\n%s", nv)
	}
	pmw, pmh := projectNewBox(120, 42)
	pmx, pmy := workbench.CenterBounds(120, 42, pmw, pmh)
	// ly == 5 is Create/Save button
	m.Update(tea.MouseMsg{X: pmx + 6, Y: pmy + 5, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft})
	if m.Session.ProjectName != "AutoCommitDemo" {
		t.Fatalf("expected auto-committed project name 'AutoCommitDemo' without pressing Enter, got %q", m.Session.ProjectName)
	}

	// 6. Threads/OOC modal: edit OOC mem cap to "768" and click Done WITHOUT pressing Enter -> auto-commits
	m.Update(keyRune('S'))
	m.Update(keyRune('n'))
	tmw, tmh := threadsModalSize(120, 42)
	tmx, tmy := workbench.CenterBounds(120, 42, tmw, tmh)
	m.Update(tea.MouseMsg{X: tmx + 6, Y: tmy + 1 + 9, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft})
	for _, r := range "768" {
		m.Update(keyRune(r))
	}
	// Click Done (relY == 11) directly WITHOUT Enter
	m.Update(tea.MouseMsg{X: tmx + 6, Y: tmy + 1 + 11, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft})
	if m.Session.OOCMemMB != 768 {
		t.Fatalf("expected auto-committed OOCMemMB=768 without pressing Enter, got %d", m.Session.OOCMemMB)
	}
	if strings.Contains(workbench.StripANSI(m.View()), "CPU 并行与 OOC 设置") {
		t.Fatal("expected Threads/OOC modal closed after clicking Done")
	}
}

func TestAuditConcurrencyZoomedPaneProjectResetAndDirty(t *testing.T) {
	loc, _ := i18n.NewBundle("", "en-US")
	m := NewModel(&coreclient.Client{CoreBin: "missing-anf-cc"}, testSchema(), loc, "a.onnx", "out_a")
	m.WB.Update(tea.WindowSizeMsg{Width: 120, Height: 36})

	// 1. Inspect stale path mismatch MUST still call FinishTask for active taskID (no spinner deadlock)
	_, tid := m.WB.BeginTask("inspect", "status.inspecting")
	m.inspect.activeTaskID = tid
	m.Session.SetONNXPath("b.onnx")
	m.Update(inspectDoneMsg{taskID: tid, path: "a.onnx", info: map[string]any{"node_count": 9}})
	if m.Session.ModelInfo != nil {
		t.Fatal("stale inspect result must not populate ModelInfo for b.onnx")
	}
	// Verify new task is not cancelled and stale quantDoneMsg cannot pollute new project
	_, qOld := m.WB.BeginTask("quantize", "status.quantizing")
	m.quantize.activeTaskID = qOld
	m.Session.ProjectDir = t.TempDir()
	m.Session.ProjectName = "proj_new"
	m.resetSessionForProjectSwitch()
	m.Update(quantDoneMsg{
		taskID: qOld,
		report: &quantreport.Report{Summary: quantreport.Summary{OutputSQNRdB: 12.3}},
		profPath: "stale.json",
	})
	if m.quantize.report != nil || m.quantize.profPath != "" {
		t.Fatal("stale quantDoneMsg after project switch polluted new project state")
	}

	// 2. zoomedPane cleared & no panic when report is cleared
	m.SetQuantReport(&quantreport.Report{
		Summary: quantreport.Summary{ActMethod: "minmax", OutputSQNRdB: 25.0, TotalLayers: 1},
		Layers:  []quantreport.LayerMetrics{{OpIdx: 0, Name: "c0", OpType: "Conv", SQNRdB: 25.0, RiskLevel: "PASS"}},
	})
	m.WB.Navigate("quantize")
	m.quantize.showConfig = false
	m.WB.RefreshLayout()
	m.Update(keyRune('z'))
	m.quantize.report = nil
	m.WB.RefreshLayout()
	_ = m.View() // must NOT panic

	// 3. resetSessionForProjectSwitch clears stale session fields
	m.Session.Analysis = map[string]any{"cycles": 10}
	m.Session.VerifyRes = map[string]any{"passed": true}
	m.Session.LatestQuantProfile = "old.json"
	m.resetSessionForProjectSwitch()
	if m.Session.ONNXPath != "" || m.Session.Analysis != nil || m.Session.VerifyRes != nil || m.Session.LatestQuantProfile != "" {
		t.Fatal("expected resetSessionForProjectSwitch to clear all stale session artifacts")
	}

	// 4. Dirty marking on Compile param toggle and Quantize setup toggle
	m.Session.ProjectDir = t.TempDir()
	m.Session.ProjectDirty = false
	m.WB.Navigate("compile")
	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	if !m.Session.ProjectDirty {
		t.Fatal("expected Compile param toggle to mark project dirty")
	}
	m.Session.ProjectDirty = false
	m.WB.Navigate("quantize")
	m.quantize.showConfig = true
	m.quantize.cfgCursor = 6 // bias correction toggle
	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	if !m.Session.ProjectDirty {
		t.Fatal("expected Quantize setup toggle to mark project dirty")
	}

	// 5. Validation on override & risk threshold edits
	m.quantize.ovrOpen = true
	m.quantize.ovrCursor = 1
	m.quantize.ovrEdit = true
	m.quantize.ovrBuf = "99.9,bad"
	m.quantize.commitOvrEdit()
	if m.quantize.draft.Percentile != "" {
		t.Fatalf("expected comma-injected override rejected, got %q", m.quantize.draft.Percentile)
	}
	m.quantize.riskOpen = true
	m.quantize.riskDraft = defaultRiskThresholds()
	m.quantize.riskCursor = 3 // PassSQNR
	m.quantize.riskEdit = true
	m.quantize.riskBuf = "1.0" // < WarnSQNR
	m.quantize.commitRiskEdit()
	if m.quantize.riskDraft.PassSQNR == 1.0 {
		t.Fatal("expected PassSQNR < WarnSQNR rejected by commitRiskEdit")
	}

	// 6. English top-bar button hitbox works via measured Mnemonic width
	m.SetQuantReport(&quantreport.Report{
		Summary: quantreport.Summary{ActMethod: "minmax", OutputSQNRdB: 25.0, TotalLayers: 1},
		Layers:  []quantreport.LayerMetrics{{OpIdx: 0, Name: "c0", OpType: "Conv", SQNRdB: 25.0, RiskLevel: "PASS"}},
	})
	m.quantize.showConfig = false
	m.quantize.diffMode = false
	m.quantize.HandleMouse(workbench.PaneMouseEvent{
		PaneID: "quant_summary",
		W:      100,
		H:      3,
		LocalY: 0,
		LocalX: 100 - 3 - lipgloss.Width(workbench.Mnemonic(loc.T("action.bind_compile"), 'b', m.WB.Theme(), false)) - 1 - lipgloss.Width(workbench.Mnemonic(loc.T("action.export_report"), 'e', m.WB.Theme(), false)) - 2,
		Msg:    tea.MouseMsg{Action: tea.MouseActionPress, Button: tea.MouseButtonLeft},
	})
	if !m.quantize.diffMode {
		t.Fatal("expected clicking English Diff button on quant_summary top border to toggle diffMode")
	}
}

func TestProjectAssetWarningSaveAsInMemoryAndAutoThreadsCap(t *testing.T) {
	zhLoc, err := i18n.NewBundle("", "zh-CN")
	if err != nil {
		t.Fatal(err)
	}
	wsDir := t.TempDir()
	m := NewModel(nil, testSchema(), zhLoc, "", "")
	m.Session.WorkDir = wsDir
	m.Update(tea.WindowSizeMsg{Width: 120, Height: 42})

	// 1. AutoThreadsCap formula: min(16, max(1, hw-2))
	cases := map[int]int{1: 1, 2: 1, 3: 1, 4: 2, 8: 6, 16: 14, 18: 16, 28: 16, 64: 16}
	for hw, want := range cases {
		if got := AutoThreadsCap(hw); got != want {
			t.Fatalf("AutoThreadsCap(%d) = %d, want %d", hw, got, want)
		}
	}
	m.Update(keyRune('S'))
	m.Update(keyRune('n'))
	hw := runtime.NumCPU()
	wantAuto := fmt.Sprintf("自动 (≤%d/%d 核)", AutoThreadsCap(hw), hw)
	if !strings.Contains(workbench.StripANSI(m.View()), wantAuto) {
		t.Fatalf("expected ThreadsModal to display %q, got:\n%s", wantAuto, workbench.StripANSI(m.View()))
	}
	m.WB.CloseModal()

	// 2. Same-version lightweight export with external ONNX opens with NO warning modal
	projDir := filepath.Join(wsDir, "same_ver_proj")
	onnxPath := filepath.Join(wsDir, "ext_model.onnx")
	_ = os.WriteFile(onnxPath, []byte("onnx-bytes"), 0o644)
	m.Session.SetONNXPath(onnxPath)
	m.CreateOrSaveProject(projDir, "SameVer", false)
	_ = os.MkdirAll(filepath.Join(projDir, "quant_out"), 0o755)
	_ = os.WriteFile(filepath.Join(projDir, "quant_out", "quant_profile.json"), []byte(`{"p":1}`), 0o644)
	_ = os.MkdirAll(filepath.Join(projDir, project.HistoryDirName), 0o755)
	_ = os.WriteFile(filepath.Join(projDir, project.HistoryDirName, "h1.json"), []byte(`{"h":1}`), 0o644)
	_ = os.MkdirAll(filepath.Join(projDir, ".anf_quant_cache"), 0o755)
	_ = os.WriteFile(filepath.Join(projDir, ".anf_quant_cache", "cache.bin"), []byte("big"), 0o644)

	zipPath := filepath.Join(wsDir, "exports", "same_ver"+project.ArchiveExt)
	m.ExecuteExportPackage(project.ExportOptions{Mode: project.ExportLightweight, OutputZipPath: zipPath}, true)
	m.Session.ProjectDir = ""
	m.Session.ProjectName = ""
	m.OpenProjectPath(zipPath)
	cleanView := workbench.StripANSI(m.View())
	if strings.Contains(cleanView, "版本差异警告") || strings.Contains(cleanView, "工程资产与完整性提示") || strings.Contains(cleanView, "严重兼容警告") {
		t.Fatalf("expected same-version lightweight archive to open cleanly without warning modal, got:\n%s", cleanView)
	}
	if m.Session.ProjectName != "SameVer" || m.Session.ProjectInMemoryOnly {
		t.Fatalf("unexpected loaded state: name=%q inMem=%v", m.Session.ProjectName, m.Session.ProjectInMemoryOnly)
	}

	// 3. Asset-only warning (missing ONNX, matching version) shows asset title, NOT version diff title
	assetDir := filepath.Join(wsDir, "asset_only_proj")
	assetMan := &project.Manifest{
		ProjectSchemaVersion: project.ProjectSchemaVersion,
		Tool:                 project.ToolName,
		Name:                 "AssetOnly",
		CreatedBy:            m.currentCompilerMeta(),
		Model:                project.ModelRef{Path: "gone.onnx"},
	}
	if err := project.SaveManifest(assetDir, assetMan, false); err != nil {
		t.Fatal(err)
	}
	m.OpenProjectPath(assetDir)
	av := workbench.StripANSI(m.View())
	if !strings.Contains(av, "工程资产与完整性提示") || strings.Contains(av, "版本差异警告") {
		t.Fatalf("expected asset-only warning title (not version diff), got:\n%s", av)
	}
	if !strings.Contains(av, "另存为新工程并打开") {
		t.Fatalf("expected Save As New Project & Open option in warning modal, got:\n%s", av)
	}
	m.WB.CloseModal()

	// 4. Version/unknown-key warning: Save As New Project & Open migrates to new dir without modifying original
	manPath := filepath.Join(projDir, project.ManifestFileName)
	origRaw, _ := os.ReadFile(manPath)
	var rawMap map[string]any
	_ = json.Unmarshal(origRaw, &rawMap)
	rawMap["future_setting"] = "x"
	rawMap["created_by"].(map[string]any)["frontend_version"] = "2.9.0"
	patched, _ := json.MarshalIndent(rawMap, "", "  ")
	_ = os.WriteFile(manPath, patched, 0o644)

	m.OpenProjectPath(projDir)
	// Move cursor from Cancel(2) -> Open Anyway(1) -> Save As & Open(0)
	m.Update(tea.KeyMsg{Type: tea.KeyUp})
	m.Update(tea.KeyMsg{Type: tea.KeyUp})
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if !strings.Contains(workbench.StripANSI(m.View()), "另存为新工程并打开") {
		t.Fatalf("expected Save As New Project & Open dialog, got:\n%s", workbench.StripANSI(m.View()))
	}
	migratedDir := m.projState.effectiveNewProjectDir()
	// Submit button row cursor=3
	m.projState.newCursor = 3
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if m.Session.ProjectDir != migratedDir || m.Session.ProjectInMemoryOnly {
		t.Fatalf("expected active project switched to migrated dir %q (disk-backed), got dir=%q inMem=%v", migratedDir, m.Session.ProjectDir, m.Session.ProjectInMemoryOnly)
	}
	if _, err := os.Stat(filepath.Join(migratedDir, "quant_out", "quant_profile.json")); err != nil {
		t.Fatalf("expected quant_out copied to migrated dir: %v", err)
	}
	if _, err := os.Stat(filepath.Join(migratedDir, project.HistoryDirName, "h1.json")); err != nil {
		t.Fatalf("expected .history copied to migrated dir: %v", err)
	}
	if _, err := os.Stat(filepath.Join(migratedDir, ".anf_quant_cache")); !os.IsNotExist(err) {
		t.Fatalf("expected .anf_quant_cache skipped on migration: %v", err)
	}
	if afterOrig, _ := os.ReadFile(manPath); string(afterOrig) != string(patched) {
		t.Fatalf("original manifest MUST remain untouched after Save As New Project & Open")
	}

	// 5. Open Anyway (In-Memory) unbinds auto-save and redirects SaveActiveProject to Save As modal
	m.Session.AutoSaveProject = true
	m.OpenProjectPath(projDir)
	m.Update(tea.KeyMsg{Type: tea.KeyUp}) // Open Anyway(1)
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if !m.Session.ProjectInMemoryOnly {
		t.Fatal("expected ProjectInMemoryOnly=true after Open Anyway (In-Memory)")
	}
	if !strings.Contains(workbench.StripANSI(m.View()), "(RAM)") {
		t.Fatalf("expected (RAM) badge for in-memory project, got:\n%s", workbench.StripANSI(m.View()))
	}
	m.Session.MarkProjectDirty(m.WB)
	if saveCmd := m.autoSaveActiveProjectCmd(); saveCmd != nil {
		t.Fatal("expected autoSaveActiveProjectCmd to return nil for in-memory project")
	}
	m.SaveActiveProject()
	if !strings.Contains(workbench.StripANSI(m.View()), "另存为工程") {
		t.Fatalf("expected SaveActiveProject on in-memory project to open Save As modal, got:\n%s", workbench.StripANSI(m.View()))
	}
	m.WB.CloseModal()
	if afterOrig, _ := os.ReadFile(manPath); string(afterOrig) != string(patched) {
		t.Fatalf("in-memory session MUST NOT overwrite original manifest on disk")
	}

	// 6. File -> a (save_project_as) works for normal projects
	m.OpenProjectPath(migratedDir)
	m.Update(keyRune('F'))
	m.Update(keyRune('a'))
	if !strings.Contains(workbench.StripANSI(m.View()), "另存为工程") {
		t.Fatalf("expected File -> a to open Save Project As modal, got:\n%s", workbench.StripANSI(m.View()))
	}
	copyDir := m.projState.effectiveNewProjectDir()
	m.projState.newCursor = 3
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if m.Session.ProjectDir != copyDir || m.Session.ProjectInMemoryOnly {
		t.Fatalf("expected active project switched to %q after File -> Save As, got %q", copyDir, m.Session.ProjectDir)
	}
	if _, err := os.Stat(filepath.Join(copyDir, project.ManifestFileName)); err != nil {
		t.Fatalf("expected manifest created in %q: %v", copyDir, err)
	}
}

func TestPR28AuditRegressionFixes(t *testing.T) {
	zhLoc, err := i18n.NewBundle("", "zh-CN")
	if err != nil {
		t.Fatal(err)
	}
	wsDir := t.TempDir()
	m := NewModel(nil, testSchema(), zhLoc, "", "")
	m.Session.WorkDir = wsDir
	m.Update(tea.WindowSizeMsg{Width: 120, Height: 42})

	// Build source project with quant_out, .history, custom quant config, and missing model metadata
	srcDir := filepath.Join(wsDir, "src_old")
	_ = os.MkdirAll(filepath.Join(srcDir, "quant_out"), 0o755)
	_ = os.MkdirAll(filepath.Join(srcDir, project.HistoryDirName), 0o755)
	_ = os.WriteFile(filepath.Join(srcDir, "quant_out", "quant_profile.json"), []byte(`{"p":2}`), 0o644)
	_ = os.WriteFile(filepath.Join(srcDir, project.HistoryDirName, "snap1.json"), []byte(`{"h":2}`), 0o644)
	srcMan := &project.Manifest{
		ProjectSchemaVersion: project.ProjectSchemaVersion,
		Tool:                 project.ToolName,
		Name:                 "OldSrc",
		CreatedBy:            project.CompilerMeta{FrontendVersion: "2.5.0", CoreVersion: "1.1.0", CoreSchema: 1, BundleSchema: 1, ISA: "ANF-ISA-v1"},
		Target:               "kv260",
		Model:                project.ModelRef{Path: "missing_model.onnx", OriginalName: "missing_model.onnx", SHA256: "abc123def456"},
		Quantize: project.QuantizeSpec{
			OutDir:    "quant_out",
			ActMethod: "entropy",
			CalibPath: "calib_dir",
			Overrides: map[string]project.LayerOverrideSpec{"conv_0": {LayerName: "conv_0", ActMethod: "mse"}},
			Snapshot:  project.QuantSnapshotRef{ProfilePath: "quant_out/quant_profile.json"},
		},
		Compile: project.CompileSpec{
			OutDir:        "bundle_out",
			ProfilePolicy: "auto_latest",
		},
	}
	if err := project.SaveManifest(srcDir, srcMan, false); err != nil {
		t.Fatal(err)
	}
	srcOrigRaw, _ := os.ReadFile(filepath.Join(srcDir, project.ManifestFileName))
	srcEval := project.EvaluateCompat(srcDir, srcMan, []string{"future_k"}, m.currentCompilerMeta())

	// P1-1: Failing SaveAsNewProjectAndOpen MUST NOT bind session as writable srcDir
	m.Session.ProjectDir = ""
	m.Session.ProjectName = ""
	m.Session.ProjectInMemoryOnly = false
	m.SaveAsNewProjectAndOpen(srcDir, filepath.Join(srcDir, "quant_out", "nested_fail"), "FailProj", srcMan, srcEval, true)
	if m.Session.ProjectDir == srcDir && !m.Session.ProjectInMemoryOnly {
		t.Fatal("failed SaveAsNewProjectAndOpen MUST NOT bind session as writable srcDir")
	}
	if afterRaw, _ := os.ReadFile(filepath.Join(srcDir, project.ManifestFileName)); string(afterRaw) != string(srcOrigRaw) {
		t.Fatal("original manifest MUST remain untouched after failed SaveAsNewProjectAndOpen")
	}

	// P1-2 & P2-2(A): SaveAsNewProjectAndOpen with overwriteHard into another existing dir preserves source config/artifacts & missing model metadata
	dstHard := filepath.Join(wsDir, "dst_hard")
	_ = os.MkdirAll(dstHard, 0o755)
	_ = os.WriteFile(filepath.Join(dstHard, "keep_user.txt"), []byte("keep"), 0o644)
	_ = project.SaveManifest(dstHard, &project.Manifest{ProjectSchemaVersion: 1, Tool: project.ToolName, Name: "OldDst"}, false)
	cmd := m.saveAsNewProjectAndOpenMode(srcDir, dstHard, "MigratedHard", srcMan, srcEval, overwriteHard)
	if cmd != nil {
		t.Fatal("expected no cancelled inspect cmd when model is missing / hard migrating")
	}
	if m.Session.ProjectDir != dstHard || m.Session.ProjectInMemoryOnly {
		t.Fatalf("expected active project=%q (disk-backed), got %q inMem=%v", dstHard, m.Session.ProjectDir, m.Session.ProjectInMemoryOnly)
	}
	if m.quantize.actMethod != "entropy" || len(m.quantize.overrides) != 1 {
		t.Fatalf("expected source quantize config preserved on cross-dir hard overwrite, got act=%q overrides=%v", m.quantize.actMethod, m.quantize.overrides)
	}
	if _, err := os.Stat(filepath.Join(dstHard, "quant_out", "quant_profile.json")); err != nil {
		t.Fatalf("expected quant_out copied on cross-dir hard overwrite: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dstHard, project.HistoryDirName, "snap1.json")); err != nil {
		t.Fatalf("expected .history copied on cross-dir hard overwrite: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dstHard, "keep_user.txt")); err != nil {
		t.Fatalf("expected unrelated user file preserved on hard overwrite: %v", err)
	}
	_, migMan, _, err := project.LoadManifest(dstHard)
	if err != nil {
		t.Fatal(err)
	}
	if migMan.Model.OriginalName != "missing_model.onnx" || migMan.Model.SHA256 != "abc123def456" {
		t.Fatalf("expected missing model metadata preserved on migration, got %+v", migMan.Model)
	}

	// P1-2 (Path B) & P2-2 (Path B): SaveProjectAs with overwriteHard preserves source quantize config and external keep_manual quant_profile
	extProf := filepath.Join(wsDir, "external_profile.json")
	_ = os.WriteFile(extProf, []byte(`{"ext":true}`), 0o644)
	m.compile.SetProfilePolicyByName("keep_manual")
	m.Session.Params["quant_profile"] = extProf
	dstHard2 := filepath.Join(wsDir, "dst_hard2")
	_ = project.SaveManifest(dstHard2, &project.Manifest{ProjectSchemaVersion: 1, Tool: project.ToolName, Name: "OldDst2"}, false)
	m.saveProjectAsMode(dstHard2, "CopyHard", overwriteHard)
	if m.quantize.actMethod != "entropy" || len(m.quantize.overrides) != 1 {
		t.Fatalf("expected SaveProjectAs hard overwrite into different dir to preserve source quant config, got act=%q ov=%v", m.quantize.actMethod, m.quantize.overrides)
	}
	if gotProf, _ := m.Session.Params["quant_profile"].(string); gotProf != extProf {
		t.Fatalf("expected keep_manual external quant_profile preserved as %q, got %q", extProf, gotProf)
	}
	if _, err := os.Stat(filepath.Join(dstHard2, "quant_out", "quant_profile.json")); err != nil {
		t.Fatalf("expected quant_out copied during SaveProjectAs hard overwrite: %v", err)
	}

	// P2-1: (RAM) in-memory mode blocks quantize/compile targeting inside ProjectDir and isolates history/cache when redirected
	ramDir := filepath.Join(wsDir, "ram_proj")
	onnxPath := filepath.Join(ramDir, "m.onnx")
	_ = os.MkdirAll(ramDir, 0o755)
	_ = os.WriteFile(onnxPath, []byte("onnx"), 0o644)
	m.Session.Client = &coreclient.Client{CoreBin: "dummy-anf-cc"}
	m.Session.ProjectDir = ramDir
	m.Session.ProjectName = "RamProj"
	m.Session.ProjectInMemoryOnly = true
	m.Session.SetONNXPath(onnxPath)
	m.SetProjectOutDirs(ramDir)

	m.quantize.StartQuantize()
	if !strings.Contains(workbench.StripANSI(m.View()), "只读内存模式") {
		t.Fatalf("expected (RAM) guard modal when StartQuantize targets inside ProjectDir, got:\n%s", workbench.StripANSI(m.View()))
	}
	m.WB.CloseModal()
	m.compile.StartCompile()
	if !strings.Contains(workbench.StripANSI(m.View()), "只读内存模式") {
		t.Fatalf("expected (RAM) guard modal when StartCompile targets inside ProjectDir, got:\n%s", workbench.StripANSI(m.View()))
	}
	m.WB.CloseModal()

	extOut := filepath.Join(wsDir, "external_out")
	m.quantize.outDir = filepath.Join(extOut, "quant_out")
	if m.Session.CheckInMemoryWriteGuard(m.quantize.outDir) {
		t.Fatal("expected redirected external outDir to bypass RAM write guard")
	}
	if wb := m.quantize.historyWriteBaseDir(); wb == ramDir {
		t.Fatalf("expected historyWriteBaseDir in RAM mode to avoid original ProjectDir %q", ramDir)
	}
}
