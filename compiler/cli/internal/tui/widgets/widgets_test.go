package widgets

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
)

func TestThemesAndLookup(t *testing.T) {
	themes := Themes()
	if len(themes) != 6 {
		t.Fatalf("expected 6 built-in themes, got %d", len(themes))
	}
	want := []string{"slate_cyan", "tokyo_night", "cyberpunk", "macaron", "terminal_native", "high_contrast"}
	for _, id := range want {
		th := ThemeByID(id)
		if th.ID != id {
			t.Fatalf("expected theme %q, got %q", id, th.ID)
		}
	}
	if ThemeByID("nonexistent").ID != "slate_cyan" {
		t.Fatalf("expected fallback to slate_cyan")
	}
}

func TestMnemonicCaseSensitiveAndCJK(t *testing.T) {
	th := ThemeByID("slate_cyan")
	en := Mnemonic("File", 'F', th, false)
	if !strings.Contains(en, "F") || strings.Contains(en, "(F)") {
		t.Fatalf("expected inline F without parens, got %q", en)
	}
	if lipgloss.Width(en) != lipgloss.Width("File") {
		t.Fatalf("expected exact width 4 for File, got %d", lipgloss.Width(en))
	}
	// Case-sensitive: lowercase 'f' must NOT match uppercase 'F' in "File"
	enLower := Mnemonic("File", 'f', th, false)
	if !strings.Contains(enLower, "(f)") {
		t.Fatalf("expected case-sensitive fallback (f) when key lowercase missing from File, got %q", enLower)
	}
	// Mid-word match
	mid := Mnemonic("calib", 'a', th, false)
	if lipgloss.Width(mid) != lipgloss.Width("calib") {
		t.Fatalf("expected inline mid-word match without extra width, got %q", mid)
	}
	// CJK suffix fallback
	zh := Mnemonic("运行", 'r', th, false)
	if !strings.Contains(zh, "运行") || !strings.Contains(zh, "(r)") {
		t.Fatalf("expected CJK suffix fallback, got %q", zh)
	}
}

func TestTitledBoxAndCharts(t *testing.T) {
	th := ThemeByID("slate_cyan")
	box := TitledBox("逐层诊断", "s:Idx f:ALL", "line1\n中文行2", 42, 6, true, th, false)
	lines := strings.Split(box, "\n")
	if len(lines) != 6 {
		t.Fatalf("expected height 6, got %d", len(lines))
	}
	for i, ln := range lines {
		if w := lipgloss.Width(ln); w != 42 {
			t.Fatalf("line %d expected width 42, got %d: %q", i, w, ln)
		}
	}

	bar := GradientBar(0.75, 16, true, th, false)
	if lipgloss.Width(bar) != 16 {
		t.Fatalf("expected bar width 16, got %d", lipgloss.Width(bar))
	}

	vals := []float64{5, 12, 18, 22, 15, 29, 34}
	chart := BrailleLineChart(vals, 0, 40, 24, 5, 3, th, false)
	if len(strings.Split(chart, "\n")) != 5 {
		t.Fatalf("expected 5-row Braille chart")
	}
	achart := BrailleLineChart(vals, 0, 40, 24, 5, 3, th, true)
	if !strings.Contains(achart, "#") {
		t.Fatalf("expected ASCII fallback chart chars")
	}

	fp := []float64{0.05, 0.2, 0.5, 0.2, 0.05}
	q8 := []float64{0.0, 0.25, 0.45, 0.25, 0.05}
	hist := DualHistogramChart(fp, q8, 20, 4, th, false)
	if len(strings.Split(hist, "\n")) != 4 {
		t.Fatalf("expected 4-row dual histogram")
	}
}

func TestSliceColumnsAndPlaceOverlayANSI(t *testing.T) {
	styled := lipgloss.NewStyle().Foreground(lipgloss.Color("#38bdf8")).Render("ABCDEFGHIJKL")
	sl := SliceColumns(styled, 2, 6)
	if lipgloss.Width(sl) != 4 {
		t.Fatalf("expected sliced width 4, got %d (%q)", lipgloss.Width(sl), sl)
	}
	if !strings.Contains(sl, "CDEF") {
		t.Fatalf("expected CDEF in slice, got %q", sl)
	}

	bg := strings.Join([]string{
		lipgloss.NewStyle().Foreground(lipgloss.Color("#34d399")).Render("01234567890123456789"),
		"中文测试AABBCCDDEEFF",
		"....................",
		"....................",
	}, "\n")
	ov := "╭──╮\n│OK│\n╰──╯"
	out := PlaceOverlay(bg, ov, 5, 1, 20, 4)
	lines := strings.Split(out, "\n")
	if len(lines) != 4 {
		t.Fatalf("expected 4 rows, got %d", len(lines))
	}
	for i, ln := range lines {
		if w := lipgloss.Width(ln); w != 20 {
			t.Fatalf("row %d expected width 20, got %d", i, w)
		}
	}
	if !strings.Contains(lines[2], "│OK│") {
		t.Fatalf("expected overlay content on row 2, got %q", lines[2])
	}
}

func TestPathPickerNavigationAndSelect(t *testing.T) {
	root := t.TempDir()
	sub := filepath.Join(root, "models")
	if err := os.MkdirAll(sub, 0o755); err != nil {
		t.Fatal(err)
	}
	onnx := filepath.Join(sub, "net.onnx")
	if err := os.WriteFile(onnx, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(sub, "notes.txt"), []byte("y"), 0o644); err != nil {
		t.Fatal(err)
	}

	var p PathPicker
	p.Open("Pick ONNX", "onnx", root, PickerFile, []string{".onnx"})
	if !p.Active {
		t.Fatal("expected picker active")
	}
	// Move to models/ dir and enter it
	found := false
	for i, e := range p.Entries {
		if e.Name == "models" {
			p.Cursor = i
			found = true
			break
		}
	}
	if !found {
		t.Fatalf("expected models dir in entries: %+v", p.Entries)
	}
	conf, _, canc := p.HandleKey(tea.KeyMsg{Type: tea.KeyEnter})
	if conf || canc {
		t.Fatalf("expected entering directory, not confirm/cancel")
	}
	// net.onnx should sort before notes.txt due to matching extension
	if p.Dir != sub {
		t.Fatalf("expected dir %q, got %q", sub, p.Dir)
	}
	for i, e := range p.Entries {
		if e.Name == "net.onnx" {
			p.Cursor = i
			break
		}
	}
	conf, sel, canc := p.HandleKey(tea.KeyMsg{Type: tea.KeyEnter})
	if !conf || canc || sel != onnx {
		t.Fatalf("expected confirm %q, got conf=%v sel=%q canc=%v", onnx, conf, sel, canc)
	}

	// Render view check
	p.Open("Pick Dir", "out", root, PickerDir, nil)
	v := p.View(100, 30, ThemeByID("slate_cyan"), false)
	if !strings.Contains(v, "Pick Dir") {
		t.Fatalf("expected picker title in view")
	}
	conf, sel, _ = p.HandleKey(tea.KeyMsg{Type: tea.KeySpace})
	if !conf || sel != root {
		t.Fatalf("expected Space to pick current dir %q, got conf=%v sel=%q", root, conf, sel)
	}
}
