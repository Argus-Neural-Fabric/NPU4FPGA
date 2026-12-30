package btop

import (
	"strings"
	"testing"

	"github.com/charmbracelet/lipgloss"
)

func TestTitledBoxUnicodeAndASCII(t *testing.T) {
	box := TitledBox("Quantize", "s:SQNR", "line1\n中文测试行", 40, 6, ColBorder, ColAccent, false)
	lines := strings.Split(box, "\n")
	if len(lines) != 6 {
		t.Fatalf("expected 6 rows, got %d", len(lines))
	}
	for i, l := range lines {
		if w := lipgloss.Width(l); w != 40 {
			t.Fatalf("row %d width mismatch: got %d want 40 (%q)", i, w, l)
		}
	}

	asciiBox := TitledBox("Quantize", "ASCII", "hello", 36, 4, ColBorder, ColAccent, true)
	if strings.Contains(asciiBox, "╭") || !strings.Contains(asciiBox, "+-") {
		t.Fatalf("expected ASCII box chars, got:\n%s", asciiBox)
	}
}

func TestBrailleAndDualHistCharts(t *testing.T) {
	vals := []float64{32, 28, 25, 20, 14, 18, 24, 29}
	braille := BrailleLineChart(vals, 0, 40, 24, 5, 4, false)
	if len(strings.Split(braille, "\n")) != 5 {
		t.Fatalf("expected 5 rows in Braille chart")
	}
	asc := BrailleLineChart(vals, 0, 40, 24, 5, 4, true)
	if !strings.Contains(asc, "#") {
		t.Fatalf("expected ASCII # markers in fallback chart, got:\n%s", asc)
	}

	fp := make([]float64, 32)
	iq := make([]float64, 32)
	for i := range fp {
		fp[i] = float64(i+1) / 32.0
		iq[i] = float64(32-i) / 32.0
	}
	hist := DualHistogramChart(fp, iq, 24, 4, false)
	if len(strings.Split(hist, "\n")) != 4 {
		t.Fatalf("expected 4 rows in DualHistogramChart")
	}
}
