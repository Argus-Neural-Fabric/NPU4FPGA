package workbench

import (
	"fmt"
	"math"
	"strings"
	"sync/atomic"
	"unicode/utf8"

	"github.com/charmbracelet/lipgloss"
)

// PadRight pads s with ASCII spaces to reach exact terminal display width (CJK-safe).
func PadRight(s string, target int) string {
	w := lipgloss.Width(s)
	if w >= target {
		return s
	}
	return s + strings.Repeat(" ", target-w)
}

// PadLeft pads s with leading ASCII spaces to reach exact terminal display width (CJK-safe).
func PadLeft(s string, target int) string {
	w := lipgloss.Width(s)
	if w >= target {
		return s
	}
	return strings.Repeat(" ", target-w) + s
}

// Truncate trims s to fit within maxW terminal cells without splitting UTF-8 runes.
func Truncate(s string, maxW int) string {
	if maxW <= 0 {
		return ""
	}
	if strings.Contains(s, "\x1b[") {
		if lipgloss.Width(s) <= maxW {
			return s
		}
		if maxW <= 1 {
			return SliceColumns(s, 0, maxW)
		}
		return SliceColumns(s, 0, maxW-1) + "…"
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

// TailFit keeps the rightmost maxW visual columns of s (CJK- and ANSI-safe),
// prefixing "…" when trimmed so editable path/input cursors stay visible.
func TailFit(s string, maxW int) string {
	if maxW <= 0 {
		return ""
	}
	w := lipgloss.Width(s)
	if w <= maxW {
		return s
	}
	if maxW <= 1 {
		return SliceColumns(s, w-maxW, w)
	}
	return "…" + SliceColumns(s, w-(maxW-1), w)
}

// WrapDisplay wraps s into lines whose visual display width does not exceed maxWidth (CJK- & ANSI-safe).
func WrapDisplay(s string, maxWidth int) []string {
	if maxWidth <= 0 {
		return []string{s}
	}
	var result []string
	for _, hardLine := range strings.Split(s, "\n") {
		if lipgloss.Width(hardLine) <= maxWidth {
			result = append(result, hardLine)
			continue
		}
		var cur strings.Builder
		curW := 0
		for i := 0; i < len(hardLine); {
			if hardLine[i] == '\x1b' && i+1 < len(hardLine) && hardLine[i+1] == '[' {
				j := i + 2
				for j < len(hardLine) && !((hardLine[j] >= 'A' && hardLine[j] <= 'Z') || (hardLine[j] >= 'a' && hardLine[j] <= 'z')) {
					j++
				}
				if j < len(hardLine) {
					j++
				}
				cur.WriteString(hardLine[i:j])
				i = j
				continue
			}
			r, sz := utf8.DecodeRuneInString(hardLine[i:])
			rw := lipgloss.Width(hardLine[i : i+sz])
			if curW > 0 && curW+rw > maxWidth {
				result = append(result, cur.String())
				cur.Reset()
				curW = 0
			}
			cur.WriteRune(r)
			curW += rw
			i += sz
		}
		if cur.Len() > 0 {
			result = append(result, cur.String())
		}
	}
	if len(result) == 0 {
		return []string{""}
	}
	return result
}

// Mnemonic highlights the exact (case-sensitive) hotkey rune inline without brackets.
// If key does not appear verbatim in label (e.g., CJK labels), it appends "(key)" with
// only the hotkey rune highlighted.
func Mnemonic(label string, key rune, th Theme, active bool) string {
	return MnemonicWithColors(label, key, th.Text, th.Mnemonic, th.Accent, th.Dim, active)
}

// MnemonicWithColors renders an inline mnemonic using explicit foreground colors (e.g. context pill menus).
func MnemonicWithColors(label string, key rune, textCol, keyCol, activeCol, dimCol lipgloss.Color, active bool) string {
	keySty := lipgloss.NewStyle().Foreground(keyCol).Bold(true).Underline(true)
	txtSty := lipgloss.NewStyle().Foreground(textCol)
	if active {
		txtSty = lipgloss.NewStyle().Foreground(activeCol).Bold(true)
	}
	dimSty := lipgloss.NewStyle().Foreground(dimCol)

	runes := []rune(label)
	idx := -1
	for i, r := range runes {
		if r == key {
			idx = i
			break
		}
	}
	if idx >= 0 {
		var sb strings.Builder
		if idx > 0 {
			sb.WriteString(txtSty.Render(string(runes[:idx])))
		}
		sb.WriteString(keySty.Render(string(runes[idx])))
		if idx+1 < len(runes) {
			sb.WriteString(txtSty.Render(string(runes[idx+1:])))
		}
		return sb.String()
	}
	return txtSty.Render(label) + dimSty.Render("(") + keySty.Render(string(key)) + dimSty.Render(")")
}

// StripANSI removes CSI SGR sequences from s.
func StripANSI(s string) string {
	var out strings.Builder
	i := 0
	n := len(s)
	for i < n {
		if s[i] == '\x1b' && i+1 < n && s[i+1] == '[' {
			j := i + 2
			for j < n && !((s[j] >= 'a' && s[j] <= 'z') || (s[j] >= 'A' && s[j] <= 'Z')) {
				j++
			}
			if j < n {
				i = j + 1
				continue
			}
		}
		out.WriteByte(s[i])
		i++
	}
	return out.String()
}

var globalRenderTick atomic.Int64

// SetRenderTick updates the frame tick used by TitledBox auto-marquee.
func SetRenderTick(t int) { globalRenderTick.Store(int64(t)) }

// RenderTick returns the current frame tick.
func RenderTick() int { return int(globalRenderTick.Load()) }

func isDividerOnly(s string) bool {
	has := false
	for _, r := range s {
		if r == ' ' || r == '\t' {
			continue
		}
		if r != '─' && r != '-' && r != '=' && r != '━' {
			return false
		}
		has = true
	}
	return has
}

func kvPinWidth(plain string, maxW int) int {
	sepEnd := -1
	sepIdx := -1
	if i := strings.Index(plain, ": "); i >= 0 {
		sepIdx = i
		sepEnd = i + len(": ")
	}
	if i := strings.Index(plain, "："); i >= 0 && (sepIdx < 0 || i < sepIdx) {
		sepIdx = i
		sepEnd = i + len("：")
		if sepEnd < len(plain) && plain[sepEnd] == ' ' {
			sepEnd++
		}
	}
	if sepIdx < 0 {
		return 0
	}
	if strings.Contains(plain[:sepIdx], "│") || strings.Contains(plain[sepEnd:], " │ ") {
		return 0
	}
	pinW := lipgloss.Width(plain[:sepEnd])
	if pinW < 3 || pinW > maxW/2 || pinW > 28 || maxW-pinW < 8 {
		return 0
	}
	return pinW
}

func marqueeWindow(s string, maxW, tick int, ellSty lipgloss.Style) string {
	totalW := lipgloss.Width(s)
	if totalW <= maxW {
		return s
	}
	if maxW <= 2 {
		return SliceColumns(s, 0, maxW)
	}
	overflow := totalW - maxW
	const pauseTicks = 6
	span := pauseTicks + overflow + pauseTicks + overflow
	if span <= 0 {
		return SliceColumns(s, 0, maxW-1) + ellSty.Render("…")
	}
	pos := tick % span
	if pos < 0 {
		pos += span
	}
	var offset int
	switch {
	case pos < pauseTicks:
		offset = 0
	case pos < pauseTicks+overflow:
		offset = pos - pauseTicks
	case pos < pauseTicks+overflow+pauseTicks:
		offset = overflow
	default:
		offset = overflow - (pos - (pauseTicks + overflow + pauseTicks))
	}
	if offset < 0 {
		offset = 0
	}
	if offset > overflow {
		offset = overflow
	}
	switch {
	case offset == 0:
		return SliceColumns(s, 0, maxW-1) + ellSty.Render("…")
	case offset == overflow:
		return ellSty.Render("…") + SliceColumns(s, offset+1, offset+maxW)
	default:
		return ellSty.Render("…") + SliceColumns(s, offset+1, offset+maxW-1) + ellSty.Render("…")
	}
}

// MarqueeLine smoothly ping-pongs overflowing display lines while preserving ANSI colors
// and showing edge ellipsis indicators. Single key-value rows keep their label prefix pinned
// while only the value scrolls; active cursor lines ("█") and dividers stay static.
func MarqueeLine(line string, maxW, tick int, ellSty lipgloss.Style) string {
	if maxW <= 0 {
		return ""
	}
	totalW := lipgloss.Width(line)
	if totalW <= maxW {
		return line
	}
	if maxW <= 2 {
		return SliceColumns(line, 0, maxW)
	}
	plain := StripANSI(line)
	if strings.Contains(plain, "█") || strings.Contains(plain, "▏") || isDividerOnly(plain) {
		return SliceColumns(line, 0, maxW-1) + ellSty.Render("…")
	}
	if pinW := kvPinWidth(plain, maxW); pinW > 0 {
		prefix := SliceColumns(line, 0, pinW)
		val := SliceColumns(line, pinW, totalW)
		return prefix + marqueeWindow(val, maxW-pinW, tick, ellSty)
	}
	return marqueeWindow(line, maxW, tick, ellSty)
}

// InlineEditValue formats an active inline text/numeric input with a tail-fitted buffer,
// block cursor ("█"), and an optional confirmation hint placed right after the cursor.
// It is content-aware: short inputs always show the hint, while very long paths in narrow
// columns prioritize keeping the filename tail readable and fall back gracefully.
func InlineEditValue(buf string, avail int, hint string) string {
	if avail < 5 {
		return TailFit(buf, max(1, avail-1)) + "█"
	}
	bufW := lipgloss.Width(buf)
	if hint != "" {
		hintSuffix := "  (" + hint + ")"
		if hw := lipgloss.Width(hintSuffix); bufW+1+hw <= avail || avail >= hw+22 {
			return TailFit(buf, avail-hw-1) + "█" + hintSuffix
		}
		shortSuffix := " (Enter)"
		if sw := lipgloss.Width(shortSuffix); bufW+1+sw <= avail || avail >= sw+22 {
			return TailFit(buf, avail-sw-1) + "█" + shortSuffix
		}
	}
	return TailFit(buf, max(4, avail-1)) + "█"
}

// TitledBox renders a rounded frame with title and right-aligned metadata embedded directly
// into the top border line, highlighting the border and title when focused.
func TitledBox(title, rightMeta, body string, width, height int, focused bool, th Theme, ascii bool) string {
	borderCol := th.Border
	titleCol := th.Text
	if focused {
		borderCol = th.BorderFocus
		titleCol = th.Accent
	}
	return TitledBoxCustom(title, rightMeta, body, width, height, borderCol, titleCol, th.Muted, ascii)
}

// TitledBoxCustom renders a rounded frame with exact width x height (guaranteed no wrapping).
func TitledBoxCustom(title, rightMeta, body string, width, height int, borderCol, titleCol, metaCol lipgloss.Color, ascii bool) string {
	if width < 8 {
		width = 8
	}
	if height < 3 {
		height = 3
	}
	innerW := width - 2
	tl, tr, bl, br, hz, vt := "╭", "╮", "╰", "╯", "─", "│"
	if ascii {
		tl, tr, bl, br, hz, vt = "+", "+", "+", "+", "-", "|"
	}
	bSty := lipgloss.NewStyle().Foreground(borderCol)
	tSty := lipgloss.NewStyle().Foreground(titleCol).Bold(true)
	mSty := lipgloss.NewStyle().Foreground(metaCol)

	renderTitle := func(s string) string {
		if strings.Contains(s, "\x1b[") {
			return s
		}
		return tSty.Render(s)
	}
	renderMeta := func(s string) string {
		if strings.Contains(s, "\x1b[") {
			return s
		}
		return mSty.Render(s)
	}

	leftSeg := ""
	if title != "" {
		leftSeg = bSty.Render(hz) + " " + renderTitle(title) + " "
	}
	rightSeg := ""
	if rightMeta != "" {
		rightSeg = " " + renderMeta(rightMeta) + " " + bSty.Render(hz)
	}
	lw := lipgloss.Width(leftSeg)
	rw := lipgloss.Width(rightSeg)
	if lw+rw > innerW {
		if rightMeta != "" {
			avail := innerW - lw - 4
			if avail >= 4 {
				trimmed := SliceColumns(rightMeta, 0, avail)
				rightSeg = " " + renderMeta(trimmed) + " " + bSty.Render(hz)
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
			trimmed := SliceColumns(title, 0, avail)
			leftSeg = bSty.Render(hz) + " " + renderTitle(trimmed) + " "
			lw = lipgloss.Width(leftSeg)
		}
	}
	fill := innerW - lw - rw
	if fill < 0 {
		fill = 0
	}
	topLine := bSty.Render(tl) + leftSeg + bSty.Render(strings.Repeat(hz, fill)) + rightSeg + bSty.Render(tr)
	// Final hard clamp against any weird combining glyph overflow
	if lipgloss.Width(topLine) > width {
		topLine = SliceColumns(topLine, 0, width)
	}
	botLine := bSty.Render(bl + strings.Repeat(hz, innerW) + br)
	rawLines := strings.Split(body, "\n")
	innerH := height - 2
	if innerH < 1 {
		innerH = 1
	}
	if len(rawLines) > innerH {
		moreTxt := fmt.Sprintf("▼ +%d", len(rawLines)-innerH)
		if ascii {
			moreTxt = fmt.Sprintf("v +%d", len(rawLines)-innerH)
		}
		moreSeg := " " + mSty.Render(moreTxt) + " " + bSty.Render(hz)
		mw := lipgloss.Width(moreSeg)
		if mw < innerW-2 {
			botLine = bSty.Render(bl+strings.Repeat(hz, innerW-mw)) + moreSeg + bSty.Render(br)
		}
	}

	contentW := innerW - 2
	if contentW < 1 {
		contentW = 1
	}
	rows := make([]string, 0, innerH+2)
	rows = append(rows, topLine)
	for i := 0; i < innerH; i++ {
		ln := ""
		if i < len(rawLines) {
			ln = rawLines[i]
		}
		if lipgloss.Width(ln) > contentW {
			ln = MarqueeLine(ln, contentW, RenderTick(), mSty)
		}
		padded := " " + PadRight(ln, contentW) + " "
		if lipgloss.Width(padded) > innerW {
			padded = SliceColumns(padded, 0, innerW)
		}
		rows = append(rows, bSty.Render(vt)+PadRight(padded, innerW)+bSty.Render(vt))
	}
	rows = append(rows, botLine)
	return strings.Join(rows, "\n")
}

// GradientColor maps t in [0, 1] along an emerald -> cyan -> amber -> red ramp.
// If higherIsBetter is true, 1.0 is green and 0.0 is red; otherwise 0.0 is green and 1.0 is red.
func GradientColor(t float64, higherIsBetter bool) lipgloss.Color {
	if math.IsNaN(t) || math.IsInf(t, 0) {
		return lipgloss.Color("#94a3b8")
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
	return lipgloss.Color("#f87171")
}

// GradientBar renders a segmented semantic color-ramped progress/utilization bar.
func GradientBar(ratio float64, width int, higherIsBetter bool, th Theme, ascii bool) string {
	if width < 2 {
		width = 2
	}
	if math.IsNaN(ratio) || math.IsInf(ratio, 0) || ratio < 0 {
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
		b.WriteString(lipgloss.NewStyle().Foreground(th.Dim).Render(strings.Repeat(emptyCh, width-filled)))
	}
	return b.String()
}

// BrailleLineChart draws a full 2x4 sub-pixel Unicode Braille line/area chart (with ASCII fallback).
func BrailleLineChart(values []float64, minV, maxV float64, width, height, highlightIdx int, th Theme, ascii bool) string {
	return BrailleLineChartWindow(values, 0, len(values), minV, maxV, width, height, highlightIdx, th, ascii)
}

// BrailleLineChartWindow draws a zoomed/panned slice [startIdx, endIdx) of values.
// highlightIdx is in the original values index space.
func BrailleLineChartWindow(values []float64, startIdx, endIdx int, minV, maxV float64, width, height, highlightIdx int, th Theme, ascii bool) string {
	if width < 4 {
		width = 4
	}
	if height < 2 {
		height = 2
	}
	if len(values) == 0 {
		return lipgloss.NewStyle().Foreground(th.Dim).Render("No data")
	}
	if startIdx < 0 {
		startIdx = 0
	}
	if startIdx >= len(values) {
		startIdx = len(values) - 1
	}
	if endIdx > len(values) || endIdx <= startIdx {
		endIdx = len(values)
	}
	window := values[startIdx:endIdx]
	if len(window) == 0 {
		return lipgloss.NewStyle().Foreground(th.Dim).Render("No data")
	}
	hlLocal := -1
	if highlightIdx >= startIdx && highlightIdx < endIdx {
		hlLocal = highlightIdx - startIdx
	}
	if math.IsNaN(minV) || math.IsInf(minV, 0) {
		minV = 0
	}
	if math.IsNaN(maxV) || math.IsInf(maxV, 0) || maxV <= minV {
		maxV = minV + 1.0
	}
	if ascii {
		return renderASCIILineChart(window, minV, maxV, width, height, hlLocal, th)
	}

	pxW := width * 2
	pxH := height * 4
	grid := make([][]bool, pxH)
	for r := range grid {
		grid[r] = make([]bool, pxW)
	}

	sampleAt := func(px int) float64 {
		if len(window) == 1 {
			return window[0]
		}
		t := float64(px) / float64(pxW-1) * float64(len(window)-1)
		i0 := int(math.Floor(t))
		i1 := i0 + 1
		if i1 >= len(window) {
			i1 = len(window) - 1
		}
		frac := t - float64(i0)
		return window[i0]*(1-frac) + window[i1]*frac
	}

	colVal := make([]float64, width)
	for px := 0; px < pxW; px++ {
		v := sampleAt(px)
		if px%2 == 0 {
			colVal[px/2] = v
		}
		norm := (v - minV) / (maxV - minV)
		if math.IsNaN(norm) || math.IsInf(norm, 0) || norm < 0 {
			norm = 0
		} else if norm > 1 {
			norm = 1
		}
		pyTop := int(math.Round((1.0 - norm) * float64(pxH-1)))
		if pyTop < 0 {
			pyTop = 0
		}
		if pyTop >= pxH {
			pyTop = pxH - 1
		}
		for py := pyTop; py < pxH; py++ {
			grid[py][px] = true
		}
	}

	hlCol := -1
	if hlLocal >= 0 && hlLocal < len(window) {
		if len(window) == 1 {
			hlCol = width / 2
		} else {
			hlCol = int(math.Round(float64(hlLocal) / float64(len(window)-1) * float64(width-1)))
		}
	}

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
				sb.WriteString(lipgloss.NewStyle().Foreground(th.Text).Bold(true).Render(string(ch)))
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

func renderASCIILineChart(values []float64, minV, maxV float64, width, height, highlightIdx int, th Theme) string {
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
					sb.WriteString(lipgloss.NewStyle().Foreground(th.Text).Bold(true).Render("*"))
				} else {
					sb.WriteString(lipgloss.NewStyle().Foreground(th.Dim).Render("|"))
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

// HistMode controls how DualHistogramChartMode displays FP32 vs INT8 distributions.
type HistMode int

const (
	HistLinear HistMode = iota // linear density overlay
	HistLog                    // log10(1 + 1000*v) density overlay exposing clipping tails
	HistDiff                   // signed residual (INT8 - FP32) centered around zero baseline
)

// DualHistogramChart renders overlaid FP32 vs Dequantized INT8 density bars (linear scale).
func DualHistogramChart(fp32, int8Hist []float64, width, height int, th Theme, ascii bool) string {
	return DualHistogramChartMode(fp32, int8Hist, width, height, HistLinear, th, ascii)
}

// DualHistogramChartMode renders FP32 vs INT8 distributions in Linear, Log, or Signed-Diff mode.
func DualHistogramChartMode(fp32, int8Hist []float64, width, height int, mode HistMode, th Theme, ascii bool) string {
	if width < 8 {
		width = 8
	}
	if height < 2 {
		height = 2
	}
	if len(fp32) == 0 {
		return lipgloss.NewStyle().Foreground(th.Dim).Render("No histogram")
	}

	if mode == HistDiff {
		diff := make([]float64, len(fp32))
		maxAbs := 1e-9
		for i := range fp32 {
			iv := 0.0
			if i < len(int8Hist) {
				iv = int8Hist[i]
			}
			d := iv - fp32[i]
			diff[i] = d
			if math.Abs(d) > maxAbs {
				maxAbs = math.Abs(d)
			}
		}
		vals := make([]float64, width)
		for c := 0; c < width; c++ {
			i0 := c * len(diff) / width
			i1 := (c + 1) * len(diff) / width
			if i1 <= i0 {
				i1 = i0 + 1
			}
			if i1 > len(diff) {
				i1 = len(diff)
			}
			best := 0.0
			for i := i0; i < i1; i++ {
				if math.Abs(diff[i]) > math.Abs(best) {
					best = diff[i]
				}
			}
			vals[c] = best / maxAbs
		}
		mid := height / 2
		posSty := lipgloss.NewStyle().Foreground(th.Amber)
		negSty := lipgloss.NewStyle().Foreground(th.Accent)
		axisSty := lipgloss.NewStyle().Foreground(th.Dim)
		upHalf := float64(max(1, mid))
		dnHalf := float64(max(1, height-1-mid))
		axisCh := "─"
		posCh, negCh := "█", "█"
		if ascii {
			axisCh = "-"
			posCh, negCh = "+", "-"
		}
		var rows []string
		for r := 0; r < height; r++ {
			var sb strings.Builder
			for c := 0; c < width; c++ {
				v := vals[c]
				switch {
				case r == mid:
					if v > 0.06 {
						sb.WriteString(posSty.Render(posCh))
					} else if v < -0.06 {
						sb.WriteString(negSty.Render(negCh))
					} else {
						sb.WriteString(axisSty.Render(axisCh))
					}
				case r < mid:
					thresh := float64(mid-r) / upHalf
					if v >= thresh*0.85 {
						sb.WriteString(posSty.Render(posCh))
					} else {
						sb.WriteString(" ")
					}
				default:
					thresh := float64(r-mid) / dnHalf
					if -v >= thresh*0.85 {
						sb.WriteString(negSty.Render(negCh))
					} else {
						sb.WriteString(" ")
					}
				}
			}
			rows = append(rows, sb.String())
		}
		return strings.Join(rows, "\n")
	}

	transform := func(v float64) float64 {
		if v < 0 {
			return 0
		}
		if mode == HistLog {
			return math.Log10(1.0 + 1000.0*v)
		}
		return v
	}

	maxV := 1e-9
	for i := range fp32 {
		fv := transform(fp32[i])
		if fv > maxV {
			maxV = fv
		}
		if i < len(int8Hist) {
			qv := transform(int8Hist[i])
			if qv > maxV {
				maxV = qv
			}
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
				tv := transform(src[i])
				if tv > mx {
					mx = tv
				}
			}
			out[c] = mx / maxV
		}
		return out
	}

	fNorm := resample(fp32, width)
	qNorm := resample(int8Hist, width)
	fpSty := lipgloss.NewStyle().Foreground(th.Accent)
	qSty := lipgloss.NewStyle().Foreground(th.Amber)
	bothSty := lipgloss.NewStyle().Foreground(th.Green)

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
				sb.WriteString(lipgloss.NewStyle().Foreground(th.Accent).Background(th.Amber).Render("▀"))
			case qHi && fLo:
				sb.WriteString(lipgloss.NewStyle().Foreground(th.Amber).Background(th.Accent).Render("▀"))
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

// Marquee smoothly ping-pongs overflowing text horizontally across maxW display columns (CJK-safe).
func Marquee(text string, maxW int, tick int) string {
	if maxW <= 0 {
		return ""
	}
	totalW := lipgloss.Width(text)
	if totalW <= maxW {
		return text
	}
	overflow := totalW - maxW
	const pauseTicks = 6
	span := pauseTicks + overflow + pauseTicks + overflow
	if span <= 0 {
		return Truncate(text, maxW)
	}
	pos := tick % span
	if pos < 0 {
		pos += span
	}
	var offset int
	switch {
	case pos < pauseTicks:
		offset = 0
	case pos < pauseTicks+overflow:
		offset = pos - pauseTicks
	case pos < pauseTicks+overflow+pauseTicks:
		offset = overflow
	default:
		offset = overflow - (pos - (pauseTicks + overflow + pauseTicks))
	}
	if offset < 0 {
		offset = 0
	}
	if offset > overflow {
		offset = overflow
	}
	return PadRight(SliceColumns(text, offset, offset+maxW), maxW)
}

// CenterOverlay places a floating modal box centered in a viewport of (width x height).
// CenterBounds returns the integer top-left (mx, my) used by CenterOverlay.
// Sharing this helper guarantees mouse hit-testing matches rendered modal positions
// identically on both even and odd terminal dimensions.
func CenterBounds(totalW, totalH, boxW, boxH int) (mx, my int) {
	if totalW < 20 {
		totalW = 20
	}
	if totalH < 10 {
		totalH = 10
	}
	mx = max(0, (totalW-boxW)/2)
	my = max(0, (totalH-boxH)/2)
	return mx, my
}

// CenterOverlay places modal centered inside width x height using exact integer offsets
// matching CenterBounds (avoiding lipgloss.Place float rounding drift on odd dimensions).
func CenterOverlay(modal string, width, height int) string {
	if width < 20 {
		width = 20
	}
	if height < 10 {
		height = 10
	}
	rawLines := strings.Split(modal, "\n")
	boxH := len(rawLines)
	boxW := 0
	for _, ln := range rawLines {
		if lw := lipgloss.Width(ln); lw > boxW {
			boxW = lw
		}
	}
	mx, my := CenterBounds(width, height, boxW, boxH)
	leftPad := strings.Repeat(" ", mx)
	blankLine := strings.Repeat(" ", width)

	out := make([]string, 0, height)
	for y := 0; y < height; y++ {
		idx := y - my
		if idx < 0 || idx >= boxH {
			out = append(out, blankLine)
			continue
		}
		line := leftPad + rawLines[idx]
		rem := width - lipgloss.Width(line)
		if rem > 0 {
			line += strings.Repeat(" ", rem)
		} else if rem < 0 {
			line = SliceColumns(line, 0, width)
		}
		out = append(out, line)
	}
	return strings.Join(out, "\n")
}

// SliceColumns extracts visual columns [start, end) from an ANSI-styled line safely.
// Wide CJK characters that straddle a boundary are replaced with spaces to preserve alignment.
func SliceColumns(s string, start, end int) string {
	if end <= start {
		return ""
	}
	if start < 0 {
		start = 0
	}
	var out strings.Builder
	var activeSGR strings.Builder
	col := 0
	wroteAny := false
	inTarget := false

	i := 0
	n := len(s)
	for i < n {
		if s[i] == '\x1b' && i+1 < n && s[i+1] == '[' {
			j := i + 2
			for j < n && !((s[j] >= 'a' && s[j] <= 'z') || (s[j] >= 'A' && s[j] <= 'Z')) {
				j++
			}
			if j < n {
				seq := s[i : j+1]
				if s[j] == 'm' {
					if seq == "\x1b[0m" || seq == "\x1b[m" {
						activeSGR.Reset()
					} else {
						activeSGR.WriteString(seq)
					}
					if inTarget {
						out.WriteString(seq)
					}
				}
				i = j + 1
				continue
			}
		}
		r, size := decodeRuneAt(s, i)
		i += size
		rw := lipgloss.Width(string(r))
		if rw == 0 {
			if inTarget && col < end {
				out.WriteRune(r)
			}
			continue
		}
		runeEnd := col + rw
		if runeEnd <= start {
			col = runeEnd
			continue
		}
		if col >= end {
			break
		}
		if !inTarget {
			inTarget = true
			if activeSGR.Len() > 0 {
				out.WriteString(activeSGR.String())
			}
		}
		if col < start && runeEnd > start {
			fill := runeEnd - start
			if runeEnd > end {
				fill = end - start
			}
			out.WriteString(strings.Repeat(" ", fill))
			wroteAny = true
		} else if runeEnd > end {
			out.WriteString(strings.Repeat(" ", end-col))
			wroteAny = true
		} else {
			out.WriteRune(r)
			wroteAny = true
		}
		col = runeEnd
	}
	if wroteAny && activeSGR.Len() > 0 {
		out.WriteString("\x1b[0m")
	}
	return out.String()
}

func decodeRuneAt(s string, i int) (rune, int) {
	if i >= len(s) {
		return 0, 1
	}
	b := s[i]
	if b < 0x80 {
		return rune(b), 1
	}
	r, sz := utf8.DecodeRuneInString(s[i:])
	if sz <= 0 {
		return utf8.RuneError, 1
	}
	return r, sz
}

// PlaceOverlay composites overlay on top of bg at column x, row y within bgW x bgH.
func PlaceOverlay(bg, overlay string, x, y, bgW, bgH int) string {
	bgLines := strings.Split(bg, "\n")
	if bgH <= 0 {
		bgH = len(bgLines)
	}
	for len(bgLines) < bgH {
		bgLines = append(bgLines, "")
	}
	if len(bgLines) > bgH {
		bgLines = bgLines[:bgH]
	}

	ovLines := strings.Split(overlay, "\n")
	ovW := 0
	for _, l := range ovLines {
		if w := lipgloss.Width(l); w > ovW {
			ovW = w
		}
	}
	if x+ovW > bgW {
		x = bgW - ovW
	}
	if x < 0 {
		x = 0
	}
	if y+len(ovLines) > bgH {
		y = bgH - len(ovLines)
	}
	if y < 0 {
		y = 0
	}

	for r, ov := range ovLines {
		row := y + r
		if row < 0 || row >= bgH {
			continue
		}
		base := bgLines[row]
		left := SliceColumns(base, 0, x)
		if lw := lipgloss.Width(left); lw < x {
			left += strings.Repeat(" ", x-lw)
		}
		wOv := lipgloss.Width(ov)
		rightStart := x + wOv
		right := ""
		if rightStart < bgW {
			right = SliceColumns(base, rightStart, bgW)
		}
		bgLines[row] = left + "\x1b[0m" + ov + "\x1b[0m" + right
	}
	return strings.Join(bgLines, "\n")
}
