package tui

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/coreclient"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/i18n"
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
				},
			},
		},
	}
}

func TestTUILanguageToggleAndSchemaParams(t *testing.T) {
	loc, err := i18n.NewBundle("", "zh-CN")
	if err != nil {
		t.Fatal(err)
	}
	m := NewModel(nil, testSchema(), loc, "model.onnx", "out_dir")
	viewZH := m.View()
	if !strings.Contains(viewZH, "ANF 编译器工作台") {
		t.Fatalf("expected Chinese title in view, got:\n%s", viewZH)
	}

	// Switch to English via 'L' hotkey
	updated, _ := m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'L'}})
	m = updated.(Model)
	viewEN := m.View()
	if !strings.Contains(viewEN, "ANF Compiler Workbench") {
		t.Fatalf("expected English title after toggle, got:\n%s", viewEN)
	}

	// Navigate to params tab and toggle bool param
	updated, _ = m.Update(tea.KeyMsg{Type: tea.KeyTab})
	m = updated.(Model)
	if m.activeTab != tabParams {
		t.Fatalf("expected tabParams, got %v", m.activeTab)
	}
	updated, _ = m.Update(tea.KeyMsg{Type: tea.KeySpace})
	m = updated.(Model)
	if m.params["dual_bank"] != false {
		t.Fatalf("expected dual_bank toggled to false, got %v", m.params["dual_bank"])
	}

	// Cycle enum param
	updated, _ = m.Update(tea.KeyMsg{Type: tea.KeyDown})
	m = updated.(Model)
	updated, _ = m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	m = updated.(Model)
	if m.params["pipeline"] != "detection" {
		t.Fatalf("expected pipeline cycled to detection, got %v", m.params["pipeline"])
	}
}

func TestHeroResponsiveAndCJKAlignment(t *testing.T) {
	loc, err := i18n.NewBundle("", "zh-CN")
	if err != nil {
		t.Fatal(err)
	}
	m := NewModel(nil, testSchema(), loc, "", "out_dir")

	// Wide terminal renders full ASCII banner
	m.width = 112
	m.height = 34
	wide := m.View()
	if !strings.Contains(wide, "___    |__  | / /__  ____/") || !strings.Contains(wide, "/ ____/___") {
		t.Fatalf("expected ANF/Compiler ASCII art on wide terminal, got:\n%s", wide)
	}

	// Narrow terminal collapses ASCII art cleanly
	m.width = 76
	m.height = 22
	narrow := m.View()
	if strings.Contains(narrow, "/ ____/___") {
		t.Fatalf("expected compact header on narrow terminal, got:\n%s", narrow)
	}
	if !strings.Contains(narrow, "ANF 编译器工作台") {
		t.Fatalf("expected compact title on narrow terminal, got:\n%s", narrow)
	}

	// CJK display width alignment
	zh := padDisplay("目标硬件后端", 24)
	en := padDisplay("ONNX Model Path", 24)
	if lipgloss.Width(zh) != 24 || lipgloss.Width(en) != 24 {
		t.Fatalf("expected both labels padded to width 24, got zh=%d en=%d", lipgloss.Width(zh), lipgloss.Width(en))
	}
}

func TestInspectCompatibilityIssuesView(t *testing.T) {
	loc, err := i18n.NewBundle("", "zh-CN")
	if err != nil {
		t.Fatal(err)
	}
	m := NewModel(nil, testSchema(), loc, "bad.onnx", "out_dir")
	m.width = 112
	m.height = 34
	info := map[string]any{
		"node_count":         3,
		"parameter_count":    1024,
		"opset_version":      14,
		"suggested_pipeline": "detection",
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
	updated, _ := m.Update(inspectDoneMsg{info: info})
	m = updated.(Model)
	v := m.View()
	for _, want := range []string{"dw_conv", "group=1", "tail_softmax", "Softmax", "PS/CPU"} {
		if !strings.Contains(v, want) {
			t.Fatalf("expected %q in compatibility report view, got:\n%s", want, v)
		}
	}
}

func TestWrapDisplayAndLogScrolling(t *testing.T) {
	loc, err := i18n.NewBundle("", "zh-CN")
	if err != nil {
		t.Fatal(err)
	}
	m := NewModel(nil, testSchema(), loc, "model.onnx", "out_dir")
	m.width = 96
	m.height = 28
	m.activeTab = tabLogs

	longErr := `fork/exec D:\very\long\workspace\path\compiler\cli\dist\windows-amd64\anf-cc.exe: An invalid argument was supplied while creating child process (ERROR_INVALID_PARAMETER_TAIL_MARKER)`
	m.lastErr = longErr
	m.appendLog("发生错误：" + longErr)
	for i := 0; i < 12; i++ {
		m.appendLog("trailing log line number " + string(rune('A'+i)))
	}

	// Default view shows bottom; footer hints to press 3 for full log.
	footer := m.renderFooter(94)
	if !strings.Contains(footer, "按 3 查看完整日志") {
		t.Fatalf("expected footer hint to see full logs, got: %q", footer)
	}

	// Scroll up to the long error line and confirm full text is preserved (never truncated with …).
	m.logScroll = 100
	rendered := m.renderLogsTab(90)
	compact := strings.ReplaceAll(rendered, "\n", "")
	if !strings.Contains(compact, "ERROR_INVALID_PARAMETER_TAIL_MARKER") {
		t.Fatalf("expected full unwrapped error tail in logs tab, got:\n%s", rendered)
	}
	if !strings.Contains(rendered, "↑/↓ 滚动") {
		t.Fatalf("expected scroll indicator when logs exceed viewport height, got:\n%s", rendered)
	}

	// Up/down/end keys adjust logScroll on tabLogs.
	m.logScroll = 0
	u, _ := m.Update(tea.KeyMsg{Type: tea.KeyUp})
	m = u.(Model)
	if m.logScroll != 1 {
		t.Fatalf("expected logScroll=1 after up, got %d", m.logScroll)
	}
	u, _ = m.Update(tea.KeyMsg{Type: tea.KeyDown})
	m = u.(Model)
	if m.logScroll != 0 {
		t.Fatalf("expected logScroll=0 after down, got %d", m.logScroll)
	}
}

func TestEditStripsNulAndQuotes(t *testing.T) {
	loc, err := i18n.NewBundle("", "zh-CN")
	if err != nil {
		t.Fatal(err)
	}
	m := NewModel(nil, testSchema(), loc, "", "out_dir")
	m.activeTab = tabCompile
	m.cursor = 1
	m.editing = true
	m.editBuf = ""
	u, _ := m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("\"D:\\m\\\x00res.onnx\"")})
	m = u.(Model)
	if strings.ContainsRune(m.editBuf, 0) {
		t.Fatalf("editBuf should not retain NUL byte: %q", m.editBuf)
	}
	u, _ = m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	m = u.(Model)
	if m.onnxPath != `D:\m\res.onnx` {
		t.Fatalf("expected sanitized path, got %q", m.onnxPath)
	}
}

func TestWideTerminalUnclampedBoxWidth(t *testing.T) {
	loc, err := i18n.NewBundle("", "en-US")
	if err != nil {
		t.Fatal(err)
	}
	m := NewModel(nil, testSchema(), loc, "model.onnx", "out_dir")
	m.width = 180
	m.height = 42
	outerW, innerW := m.boxWidths()
	if outerW != 178 || innerW != 174 {
		t.Fatalf("expected unclamped box widths (178, 174) for width=180, got (%d, %d)", outerW, innerW)
	}
}

func TestHeroVersionsAndCompatTab(t *testing.T) {
	loc, err := i18n.NewBundle("", "zh-CN")
	if err != nil {
		t.Fatal(err)
	}
	tmp := t.TempDir()
	bdir := filepath.Join(tmp, "bundle")
	if err := os.MkdirAll(bdir, 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(filepath.Join(bdir, "manifest.json"), []byte(`{"layout":"nhwc16","isa":"ANF-ISA-v1","bundle_schema":1,"min_hw_version":"1.0"}`), 0o644)
	hwBad := filepath.Join(tmp, "bad.hw_manifest.json")
	_ = os.WriteFile(hwBad, []byte(`{"hw_version":"2.0.0","capabilities":["CAPS_VALID"],"git_sha":"deadbeef"}`), 0o644)

	m := NewModel(nil, testSchema(), loc, "", bdir)
	m.width = 120
	m.height = 40
	view := m.View()
	for _, want := range []string{"v1.1.0", "版本兼容"} {
		if !strings.Contains(view, want) {
			t.Fatalf("expected %q in hero view, got:\n%s", want, view)
		}
	}

	// Switch to tab 5 (Software & Compat) and inspect incompatible HW manifest
	u, _ := m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'5'}})
	m = u.(Model)
	if m.activeTab != tabCompat {
		t.Fatalf("expected tabCompat, got %v", m.activeTab)
	}
	m.compatHWManifest = hwBad
	u, _ = m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'a'}})
	m = u.(Model)
	tabView := m.View()
	for _, want := range []string{"软件详情与契约信息", "[FAIL]", "Apache-2.0", "建议"} {
		if !strings.Contains(tabView, want) {
			t.Fatalf("expected %q in compat tab view, got:\n%s", want, tabView)
		}
	}

	// Toggle ignoreCompat -> FAIL becomes WARN*
	m.SetIgnoreCompat(true)
	tabWarn := m.View()
	if !strings.Contains(tabWarn, "[WARN*]") {
		t.Fatalf("expected [WARN*] when ignoreCompat enabled, got:\n%s", tabWarn)
	}
}

func TestDetectionParamsFollowPipeline(t *testing.T) {
	loc, err := i18n.NewBundle("", "zh-CN")
	if err != nil {
		t.Fatal(err)
	}
	schema := testSchema()
	target := &schema.Targets[0]
	target.Params[1].Choices = append(target.Params[1].Choices, coreclient.ParamChoice{Value: "classification", LabelKey: "choice.pipeline.classification"})
	target.Params = append(target.Params,
		coreclient.ParamSchema{ID: "compact_heads", Type: "bool", GroupKey: "group.detection", LabelKey: "param.compact.label", Default: false},
		coreclient.ParamSchema{ID: "nms_threshold", Type: "number", GroupKey: "group.detection", LabelKey: "param.nms_threshold.label", Default: 0.1},
		coreclient.ParamSchema{ID: "opt_concat_fuse", Type: "bool", GroupKey: "group.detection", Default: true},
		coreclient.ParamSchema{ID: "verify", Type: "bool", Default: true})
	m := NewModel(nil, schema, loc, "model.onnx", "")
	m.activeTab = tabParams
	update := func(msg tea.Msg) {
		next, _ := m.Update(msg)
		m = next.(Model)
	}
	inspect := func(mode string) {
		update(inspectDoneMsg{path: "model.onnx", info: map[string]any{"suggested_pipeline": mode}})
	}
	checkHidden := func() {
		t.Helper()
		if m.listLenForTab() != 3 || strings.Contains(m.renderParamsTab(90), "检测头筛选") {
			t.Fatal("unexpected detection controls", m.renderParamsTab(90))
		}
		submitted := m.compileParams()
		for _, id := range []string{"compact_heads", "nms_threshold", "opt_concat_fuse"} {
			if _, ok := submitted[id]; ok {
				t.Fatal("hidden setting submitted", id)
			}
		}
	}
	enter := tea.KeyMsg{Type: tea.KeyEnter}
	checkHidden()
	inspect("detection")
	if m.listLenForTab() != 5 || !strings.Contains(m.renderParamsTab(90), "检测头筛选") {
		t.Fatal(m.renderParamsTab(90))
	}
	m.cursor = 2
	update(enter)
	if m.listLenForTab() != 6 || m.compileParams()["nms_threshold"] != 0.1 {
		t.Fatal(m.compileParams())
	}
	update(tea.KeyMsg{Type: tea.KeyDown})
	for _, value := range []string{"0", "1", "-1", "NaN", "bad", "0.35"} {
		update(enter)
		update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(value)})
		update(enter)
		if value != "0.35" && (m.lastErr == "" || m.params["nms_threshold"] != 0.1) {
			t.Fatalf("invalid confidence %q was accepted", value)
		}
	}
	if m.compileParams()["nms_threshold"] != 0.35 || m.lastErr != "" {
		t.Fatal(m.compileParams())
	}
	m.cursor = 1
	update(enter) // auto -> detection
	inspect("classification")
	if m.compileParams()["nms_threshold"] != 0.35 {
		t.Fatal("automatic result overrode manual mode")
	}
	update(enter) // detection -> classification
	checkHidden()
	update(enter) // classification -> auto
	checkHidden()
	m.cursor = 2
	update(enter)
	if m.compileParams()["verify"] != false {
		t.Fatal("wrong cursor mapping after filtering")
	}
	inspect("detection")
	if m.compileParams()["nms_threshold"] != 0.35 {
		t.Fatal("lost detection setting")
	}
	m.cursor = 2
	update(enter)
	if _, ok := m.compileParams()["nms_threshold"]; ok {
		t.Fatal("threshold active with filter off")
	}
}

func TestContractBadgeAfterCompilation(t *testing.T) {
	loc, err := i18n.NewBundle("", "zh-CN")
	if err != nil {
		t.Fatal(err)
	}
	out := t.TempDir()
	m := NewModel(nil, testSchema(), loc, "", out)
	m.activeTab = tabCompat
	if view := m.View(); !strings.Contains(view, "○ 待验证") || !strings.Contains(view, "[待验证]") || strings.Contains(view, "[FAIL]") {
		t.Fatal(view)
	}
	manifest := []byte(`{"layout":"nhwc16","isa":"ANF-ISA-v1","bundle_schema":1,"min_hw_version":"1.0"}`)
	if err := os.WriteFile(filepath.Join(out, "manifest.json"), manifest, 0600); err != nil {
		t.Fatal(err)
	}
	next, _ := m.Update(compileDoneMsg{})
	m = next.(Model)
	if badge, _ := m.sysCompatBadge(); !strings.Contains(badge, "版本兼容") {
		t.Fatal(badge)
	}
	m.activeTab, m.cursor, m.editBuf = tabCompat, 0, ""
	m.commitEdit()
	if badge, _ := m.sysCompatBadge(); !strings.Contains(badge, "待验证") {
		t.Fatal(badge)
	}
	m.loc.CycleLocale()
	if badge, _ := m.sysCompatBadge(); !strings.Contains(badge, "Pending") {
		t.Fatal(badge)
	}
}
