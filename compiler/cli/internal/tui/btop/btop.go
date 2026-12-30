package btop

import (
	"fmt"
	"math"
	"strings"

	"github.com/charmbracelet/lipgloss"
)

// Palette defines cohesive btop-inspired dark terminal colors.
var (
	ColBg      = lipgloss.Color("#0b1120")
	ColSurface = lipgloss.Color("#1e293b")
	ColBorder  = lipgloss.Color("#334155")
	ColAccent  = lipgloss.Color("#38bdf8")
	ColCyan    = lipgloss.Color("#22d3ee")
	ColGreen   = lipgloss.Color("#34d399")
	ColAmber   = lipgloss.Color("#fbbf24")
	ColRed     = lipgloss.Color("#f87171")
	ColPurple  = lipgloss.Color("#a78bfa")
	ColText    = lipgloss.Color("#e2e8f0")
	ColMuted   = lipgloss.Color("#94a3b8")
	ColDim     = lipgloss.Color("#64748b")
)

// PadRight pads s with spaces to reach exact terminal display width (CJK-safe).
func PadRight(s string, target int) string {
	w := lipgloss.Width(s)
	if w >= target {
		return s
	}
	return s + strings.Repeat(" ", target-w)
}

// Truncate trims s to fit within maxW terminal cells (CJK-safe).
func Truncate(s string, maxW int) string {
	if maxW <= 0 {
		return ""
	}
	if lipgloss.Width(s) <= maxW {
		return s
	}
	ell := "…"
	ellW := lipgloss.Width(ell)
	if maxW <= ellW {
		return strings.Repeat(".", maxW)
	}
	var out strings.Builder
	cur := 0
	for _, r := range s {
		rw := lipgloss.Width(string(r))
		if cur+rw+ellW > maxW {
			break
		}
		out.WriteRune(r)
		cur += rw
	}
	out.WriteString(ell)
	return out.String()
}

// TitledBox renders a btop-style rounded frame with title & right-aligned metadata
// embedded directly into the top border line (zero wasted header rows).
func TitledBox(title, rightMeta, body string, width, height int, borderCol, titleCol lipgloss.Color, ascii bool) string {
	if width < 10 {
		width = 10
	}
	innerW := width - 2
	tl, tr, bl, br, hz, vt := "╭", "╮", "╰", "╯", "─", "│"
	if ascii {
		tl, tr, bl, br, hz, vt = "+", "+", "+", "+", "-", "|"
	}
	bSty := lipgloss.NewStyle().Foreground(borderCol)
	tSty := lipgloss.NewStyle().Foreground(titleCol).Bold(true)
	mSty := lipgloss.NewStyle().Foreground(ColMuted)

	// Build top border: ╭─ title ──── rightMeta ─╮
	leftSeg := ""
	if title != "" {
		leftSeg = hz + " " + tSty.Render(title) + " "
	}
	rightSeg := ""
	if rightMeta != "" {
		rightSeg = " " + mSty.Render(rightMeta) + " " + hz
	}
	lw := lipgloss.Width(leftSeg)
	rw := lipgloss.Width(rightSeg)
	if lw+rw > innerW {
		// Trim rightMeta first, then title
		if rightMeta != "" {
			avail := innerW - lw - 4
			if avail > 4 {
				rightSeg = " " + mSty.Render(Truncate(rightMeta, avail)) + " " + hz
			} else {
				rightSeg = ""
			}
			rw = lipgloss.Width(rightSeg)
		}
		if lw+rw > innerW {
			avail := innerW - rw - 3
			if avail < 1 {
				avail = 1
			}
			leftSeg = hz + " " + tSty.Render(Truncate(title, avail)) + " "
			lw = lipgloss.Width(leftSeg)
		}
	}
	fill := innerW - lw - rw
	if fill < 0 {
		fill = 0
	}
	topLine := bSty.Render(tl) + leftSeg + bSty.Render(strings.Repeat(hz, fill)) + rightSeg + bSty.Render(tr)
	botLine := bSty.Render(bl + strings.Repeat(hz, innerW) + br)

	rawLines := strings.Split(body, "\n")
	innerH := len(rawLines)
	if height > 2 {
		innerH = height - 2
	}
	if innerH < 1 {
		innerH = 1
	}

	var rows []string
	rows = append(rows, topLine)
	contentW := innerW - 2 // 1-char horizontal inner padding
	if contentW < 1 {
		contentW = 1
	}
	for i := 0; i < innerH; i++ {
		ln := ""
		if i < len(rawLines) {
			ln = rawLines[i]
		}
		// Ensure exact width without stripping ANSI styling when already <= contentW
		if lipgloss.Width(ln) > contentW {
			ln = lipgloss.NewStyle().MaxWidth(contentW).Render(ln)
		}
		padded := " " + PadRight(ln, contentW) + " "
		if lipgloss.Width(padded) > innerW {
			padded = lipgloss.NewStyle().MaxWidth(innerW).Render(padded)
		}
		rows = append(rows, bSty.Render(vt)+PadRight(padded, innerW)+bSty.Render(vt))
	}
	rows = append(rows, botLine)
	return strings.Join(rows, "\n")
}

// GradientColor maps t in [0, 1] along a smooth btop emerald -> cyan -> amber -> red ramp.
// If higherIsBetter is true, 1.0 is green and 0.0 is red; otherwise 0.0 is green and 1.0 is red.
func GradientColor(t float64, higherIsBetter bool) lipgloss.Color {
	if math.IsNaN(t) || math.IsInf(t, 0) {
		return ColMuted
	}
	if t < 0 {
		t = 0
	}
	if t > 1 {
		t = 1
	}
	if higherIsBetter {
		t = 1.0 - t
	}
	// Stops: 0.0=#34d399 (green), 0.35=#38bdf8 (cyan), 0.70=#fbbf24 (amber), 1.0=#f87171 (red)
	type rgb struct{ r, g, b float64 }
	stops := []struct {
		p float64
		c rgb
	}{
		{0.00, rgb{52, 211, 153}},
		{0.35, rgb{56, 189, 248}},
		{0.70, rgb{251, 191, 36}},
		{1.00, rgb{248, 113, 113}},
	}
	for i := 0; i < len(stops)-1; i++ {
		if t <= stops[i+1].p {
			f := (t - stops[i].p) / (stops[i+1].p - stops[i].p)
			r := int(math.Round(stops[i].c.r*(1-f) + stops[i+1].c.r*f))
			g := int(math.Round(stops[i].c.g*(1-f) + stops[i+1].c.g*f))
			b := int(math.Round(stops[i].c.b*(1-f) + stops[i+1].c.b*f))
			return lipgloss.Color(fmt.Sprintf("#%02x%02x%02x", r, g, b))
		}
	}
	return ColRed
}

// GradientBar renders a segmented semantic color-ramped progress/utilization bar.
func GradientBar(ratio float64, width int, higherIsBetter bool, ascii bool) string {
	if width < 2 {
		width = 2
	}
	if ratio < 0 {
		ratio = 0
	}
	if ratio > 1 {
		ratio = 1
	}
	filled := int(math.Round(ratio * float64(width)))
	if filled > width {
		filled = width
	}
	fillCh, emptyCh := "█", "░"
	if ascii {
		fillCh, emptyCh = "#", "-"
	}
	var b strings.Builder
	for i := 0; i < filled; i++ {
		pos := float64(i) / float64(width)
		col := GradientColor(pos, higherIsBetter)
		b.WriteString(lipgloss.NewStyle().Foreground(col).Render(fillCh))
	}
	if filled < width {
		b.WriteString(lipgloss.NewStyle().Foreground(ColDim).Render(strings.Repeat(emptyCh, width-filled)))
	}
	return b.String()
}

// BrailleLineChart draws a btop-style 2x4 sub-pixel Unicode Braille chart (with ASCII fallback).
// highlightIdx highlights the selected layer column with a vertical marker.
func BrailleLineChart(values []float64, minV, maxV float64, width, height, highlightIdx int, ascii bool) string {
	if width < 4 {
		width = 4
	}
	if height < 2 {
		height = 2
	}
	if len(values) == 0 {
		return lipgloss.NewStyle().Foreground(ColDim).Render("No data")
	}
	if maxV <= minV {
		maxV = minV + 1.0
	}

	if ascii {
		return renderASCIILineChart(values, minV, maxV, width, height, highlightIdx)
	}

	pxW := width * 2
	pxH := height * 4
	grid := make([][]bool, pxH)
	for r := range grid {
		grid[r] = make([]bool, pxW)
	}

	sampleAt := func(px int) float64 {
		if len(values) == 1 {
			return values[0]
		}
		t := float64(px) / float64(pxW-1) * float64(len(values)-1)
		i0 := int(math.Floor(t))
		i1 := i0 + 1
		if i1 >= len(values) {
			i1 = len(values) - 1
		}
		frac := t - float64(i0)
		return values[i0]*(1-frac) + values[i1]*frac
	}

	colVal := make([]float64, width)
	for px := 0; px < pxW; px++ {
		v := sampleAt(px)
		if px%2 == 0 {
			colVal[px/2] = v
		}
		norm := (v - minV) / (maxV - minV)
		if norm < 0 {
			norm = 0
		}
		if norm > 1 {
			norm = 1
		}
		pyTop := int(math.Round((1.0 - norm) * float64(pxH-1)))
		for py := pyTop; py < pxH; py++ {
			grid[py][px] = true
		}
	}

	hlCol := -1
	if highlightIdx >= 0 && highlightIdx < len(values) {
		if len(values) == 1 {
			hlCol = width / 2
		} else {
			hlCol = int(math.Round(float64(highlightIdx) / float64(len(values)-1) * float64(width-1)))
		}
	}

	// Braille dot bit mapping:
	// left col (dx=0): rows 0..3 -> bits 0,1,2,6 (0x01,0x02,0x04,0x40)
	// right col (dx=1): rows 0..3 -> bits 3,4,5,7 (0x08,0x10,0x20,0x80)
	dotBits := [4][2]rune{
		{0x01, 0x08},
		{0x02, 0x10},
		{0x04, 0x20},
		{0x40, 0x80},
	}

	var rows []string
	for r := 0; r < height; r++ {
		var sb strings.Builder
		for c := 0; c < width; c++ {
			var mask rune
			for dy := 0; dy < 4; dy++ {
				for dx := 0; dx < 2; dx++ {
					if grid[r*4+dy][c*2+dx] {
						mask |= dotBits[dy][dx]
					}
				}
			}
			ch := rune(0x2800) + mask
			norm := (colVal[c] - minV) / (maxV - minV)
			col := GradientColor(norm, true)
			if c == hlCol {
				if mask == 0 {
					ch = '┆'
				}
				sb.WriteString(lipgloss.NewStyle().Foreground(lipgloss.Color("#ffffff")).Bold(true).Render(string(ch)))
			} else if mask == 0 {
				sb.WriteString(" ")
			} else {
				sb.WriteString(lipgloss.NewStyle().Foreground(col).Render(string(ch)))
			}
		}
		rows = append(rows, sb.String())
	}
	return strings.Join(rows, "\n")
}

func renderASCIILineChart(values []float64, minV, maxV float64, width, height, highlightIdx int) string {
	hlCol := -1
	if highlightIdx >= 0 && highlightIdx < len(values) && len(values) > 1 {
		hlCol = int(math.Round(float64(highlightIdx) / float64(len(values)-1) * float64(width-1)))
	}
	var rows []string
	for r := 0; r < height; r++ {
		rowThresh := maxV - (float64(r)+0.5)/float64(height)*(maxV-minV)
		var sb strings.Builder
		for c := 0; c < width; c++ {
			idx := 0
			if len(values) > 1 {
				idx = int(math.Round(float64(c) / float64(width-1) * float64(len(values)-1)))
			}
			v := values[idx]
			if c == hlCol {
				if v >= rowThresh {
					sb.WriteString(lipgloss.NewStyle().Foreground(lipgloss.Color("#ffffff")).Bold(true).Render("*"))
				} else {
					sb.WriteString(lipgloss.NewStyle().Foreground(ColDim).Render("|"))
				}
			} else if v >= rowThresh {
				col := GradientColor((v-minV)/(maxV-minV), true)
				sb.WriteString(lipgloss.NewStyle().Foreground(col).Render("#"))
			} else {
				sb.WriteString(" ")
			}
		}
		rows = append(rows, sb.String())
	}
	return strings.Join(rows, "\n")
}

// DualHistogramChart renders overlaid FP32 (cyan) vs Dequantized INT8 (amber) density bars.
func DualHistogramChart(fp32, int8Hist []float64, width, height int, ascii bool) string {
	if width < 8 {
		width = 8
	}
	if height < 2 {
		height = 2
	}
	if len(fp32) == 0 {
		return lipgloss.NewStyle().Foreground(ColDim).Render("No histogram")
	}

	maxV := 1e-9
	for i := range fp32 {
		if fp32[i] > maxV {
			maxV = fp32[i]
		}
		if i < len(int8Hist) && int8Hist[i] > maxV {
			maxV = int8Hist[i]
		}
	}

	resample := func(src []float64, cols int) []float64 {
		out := make([]float64, cols)
		if len(src) == 0 {
			return out
		}
		for c := 0; c < cols; c++ {
			i0 := c * len(src) / cols
			i1 := (c + 1) * len(src) / cols
			if i1 <= i0 {
				i1 = i0 + 1
			}
			if i1 > len(src) {
				i1 = len(src)
			}
			mx := 0.0
			for i := i0; i < i1; i++ {
				if src[i] > mx {
					mx = src[i]
				}
			}
			out[c] = mx / maxV
		}
		return out
	}

	fNorm := resample(fp32, width)
	qNorm := resample(int8Hist, width)
	fpSty := lipgloss.NewStyle().Foreground(ColAccent)
	qSty := lipgloss.NewStyle().Foreground(ColAmber)
	bothSty := lipgloss.NewStyle().Foreground(ColGreen)

	var rows []string
	for r := 0; r < height; r++ {
		lo := float64(height-1-r) / float64(height)
		mid := (float64(height-1-r) + 0.5) / float64(height)
		var sb strings.Builder
		for c := 0; c < width; c++ {
			fh := fNorm[c]
			qh := qNorm[c]
			fHi := fh >= mid
			fLo := fh > lo
			qHi := qh >= mid
			qLo := qh > lo
			if ascii {
				switch {
				case fLo && qLo:
					sb.WriteString(bothSty.Render("@"))
				case fLo:
					sb.WriteString(fpSty.Render("#"))
				case qLo:
					sb.WriteString(qSty.Render("+"))
				default:
					sb.WriteString(" ")
				}
				continue
			}
			switch {
			case fHi && qHi:
				sb.WriteString(bothSty.Render("█"))
			case fHi && !qLo:
				sb.WriteString(fpSty.Render("█"))
			case qHi && !fLo:
				sb.WriteString(qSty.Render("█"))
			case fHi && qLo:
				sb.WriteString(lipgloss.NewStyle().Foreground(ColAccent).Background(ColAmber).Render("▀"))
			case qHi && fLo:
				sb.WriteString(lipgloss.NewStyle().Foreground(ColAmber).Background(ColAccent).Render("▀"))
			case fLo && qLo:
				sb.WriteString(bothSty.Render("▄"))
			case fLo:
				sb.WriteString(fpSty.Render("▄"))
			case qLo:
				sb.WriteString(qSty.Render("▄"))
			default:
				sb.WriteString(" ")
			}
		}
		rows = append(rows, sb.String())
	}
	return strings.Join(rows, "\n")
}

// CenterOverlay places a floating modal box centered in a viewport of (width x height).
func CenterOverlay(modal string, width, height int) string {
	if width < 20 {
		width = 20
	}
	if height < 10 {
		height = 10
	}
	return lipgloss.Place(width, height, lipgloss.Center, lipgloss.Center, modal,
		lipgloss.WithWhitespaceChars(" "),
	)
}
