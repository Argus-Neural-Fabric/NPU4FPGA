package tui

import (
	"math"
	"strings"

	"github.com/charmbracelet/lipgloss"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/pkg/workbench"
)

// HomeBannerMode controls which elements appear in the Home landing banner.
type HomeBannerMode int

const (
	HomeBannerIconAndText HomeBannerMode = iota // default: glowing icon + ANF Compiler art text
	HomeBannerTextOnly                          // ANF Compiler art text only
	HomeBannerOff                               // banner hidden (subtitle strip only)
)

// Fixed 45-degree slant alignment across all 5 rows (uniform width 24).
var bannerANFLines = []string{
	`    ___    _   __ ______`,
	`   /   |  / | / // ____/`,
	`  / /| | /  |/ // /_    `,
	` / ___ |/ /|  // __/    `,
	`/_/  |_/_/ |_//_/       `,
}

var bannerCompilerLines = []string{
	`   ______                      _ __         `,
	`  / ____/___  ____ ___  ____  (_) /__  _____`,
	` / /   / __ \/ __ ` + "`" + `__ \/ __ \/ / / _ \/ ___/`,
	`/ /___/ /_/ / / / / / / /_/ / / /  __/ /    `,
	`\____/\____/_/ /_/ /_/ .___/_/_/\___/_/     `,
	`                    /_/                     `,
}

// Cleaned Argus Braille icon (20 lines, maxW=50, zero U+2800 blank braille, zero trailing spaces).
var bannerIconBraille = []string{
	`                     ⢠⣤⣤⣤⣤⣤⣤⡄`,
	`                    ⢠⡿⠁     ⠈⢿⡄`,
	`                   ⢠⡿⠁⢀⣶⠶⠶⣶⡀⠈⢿⡄`,
	`                  ⢠⡿⠁⢀⣾⠏  ⠹⣷⡀⠈⢿⡄`,
	`                 ⢠⡿⠁ ⣼⠏ ⣰⣆ ⠹⣧ ⠈⢿⡄`,
	`                ⢠⣿⠃ ⣼⠏ ⣰⡟⢻⣆ ⠹⣧ ⠘⣿⡄`,
	`               ⢠⣿⠃ ⣼⠏ ⣰⡟  ⢻⣆ ⠹⣧ ⠘⣿⡄`,
	`              ⢠⣿⠃ ⣼⠏ ⣰⡟    ⢻⣆ ⠹⣧ ⠘⣿⡄`,
	`             ⢠⣿⠃ ⠘⠋⣀⣴⣿⣤⣶⣶⣶⣶⣤⣿⣦⣀⠹⣧⠘⣿⡄`,
	`             ⠃⣀⣴⡾⠟⠋⠉⣀⣀⣀⣤⣤⣀⣀⣀⠉⠙⠻⠿⣧⣀⠘⣿`,
	`           ⢀⣴⡾⠋⠁⣠⣴⡾⠟⠛⠋⠉⠉⠉⠉⠙⠛⠻⢷⣦⣄⠈⠙⠧⠘⣷`,
	`         ⢀⣴⠟⠁⢀⣴⠿⠋⠁  ⠐⠳⣀⢠⡀⣀⠞⠂  ⠈⠙⠿⣦⡀ ⣼⡇`,
	`        ⢠⣾⠋⢀⣴⡟⠁  ⠠⠄ ⠠⠤⣼⣿⣿⣧⠤⠄ ⠠⠄  ⠈⢻⣾⠏ ⣴⡄`,
	`       ⢠⣿⠃⢠⡿⠋⠻⣶⣄     ⣀⠞⢻⠟⠳⣀     ⣠⣶⠟⠁⣠⣾⠛⢷⡄`,
	`      ⢠⣿⠃ ⣿⠁⢴⣄ ⠙⠿⣶⣤⣀⡈⠉    ⠉⢀⣀⣤⣶⠿⠋ ⣠⡾⠟⡁ ⠘⣿⡄`,
	`      ⣿⠃ ⣰⡿  ⣹⡿⣶⣄⣀⠉⠙⠛⠿⠿⠾⠷⠿⠿⠛⠋⠉⣀⣠⣶⢿⣏  ⢿⣄ ⠘⣿`,
	`    ⣀⣿⣴⠾⠿⣧ ⣰⡟  ⠉⠛⠻⠷⢶⣦⣤⣤⣤⣤⣴⡶⠾⠟⠛⠉   ⢻⣆ ⣸⠿⢷⣦⣿⣀`,
	`  ⢀⣾⠋⠹⣇⣀⣤⣿⡾⠛                         ⠙⢷⣿⣤⣀⣸⠏⠙⣷⡀`,
	` ⢀⣾⠃ ⢠⡿⠋⠁⢸⡇                            ⢸⡇⠈⠙⢿⡄ ⠘⣷⡀`,
	`⢀⣾⣧⣤⣤⡿⠁⣤⣴⡿⠁                            ⠈⢿⣦⣤⠈⢿⣤⣤⣼⣷⡀`,
}

// Cleaned Argus ASCII icon (20 lines, maxW=45, zero trailing spaces).
var bannerIconASCII = []string{
	`                   _______`,
	`                  / _____ \`,
	`                 / / ___ \ \`,
	`                / / / ^ \ \ \`,
	`               / / / / \ \ \ \`,
	`              / / / /   \ \ \ \`,
	`             / / / /     \ \ \ \`,
	`            / / .-- -~~~- --. \ \`,
	`           / /.' .-'  |  '-. '.\ \`,
	`          / // .' o-\ | /-o '. \\ \`,
	`         / /( <  o---(*)---o  > )\ \`,
	`        / /  \ '. o-/ | \-o .' /  \ \`,
	`       / /  / '. '-.  |  .-' .' \  \ \`,
	`      / /  / /  '-----------'  \ \  \ \`,
	`     / /  / /                   \ \  \ \`,
	`    /  \_/ /                     \ \_/  \`,
	`   / /\   /                       \   /\ \`,
	`  / /  \_/                         \_/  \ \`,
	` / /__/ /                           \ \__\ \`,
	`/______/                             \______\`,
}

func iconColorAt(x, y int, ascii, light bool) (lipgloss.Color, bool) {
	var cx, cy, rx, ry float64
	if ascii {
		cx, cy, rx, ry = 22.0, 10.0, 11.5, 2.8
	} else {
		cx, cy, rx, ry = 24.5, 12.2, 13.5, 3.2
	}
	dx := (float64(x) - cx) / rx
	dy := (float64(y) - cy) / ry
	d := math.Sqrt(dx*dx + dy*dy)

	if light {
		switch {
		case d < 0.24:
			return lipgloss.Color("#0369a1"), true
		case d < 0.52:
			return lipgloss.Color("#0284c7"), true
		case d < 0.78:
			return lipgloss.Color("#0891b2"), false
		case d < 0.94:
			return lipgloss.Color("#0e7490"), false
		case d < 1.28:
			return lipgloss.Color("#1d4ed8"), false
		case y >= 15:
			return lipgloss.Color("#475569"), false
		default:
			return lipgloss.Color("#1e293b"), false
		}
	}
	switch {
	case d < 0.24:
		return lipgloss.Color("#f8fdff"), true
	case d < 0.52:
		return lipgloss.Color("#38e8ff"), true
	case d < 0.78:
		return lipgloss.Color("#0ea5e9"), false
	case d < 0.94:
		return lipgloss.Color("#0284c7"), false
	case d < 1.28:
		return lipgloss.Color("#bae6fd"), false
	case y >= 15:
		return lipgloss.Color("#94a3b8"), false
	default:
		return lipgloss.Color("#e2e8f0"), false
	}
}

func renderGlowingIcon(ascii bool, th workbench.Theme) ([]string, int) {
	src := bannerIconBraille
	iconW := 50
	if ascii {
		src = bannerIconASCII
		iconW = 45
	}
	light := th.ID == "paper_light"
	out := make([]string, len(src))
	for y, raw := range src {
		runes := []rune(raw)
		var sb strings.Builder
		var run strings.Builder
		hasRun := false
		var curCol lipgloss.Color
		curBold := false

		flush := func() {
			if !hasRun || run.Len() == 0 {
				return
			}
			sty := lipgloss.NewStyle().Foreground(curCol)
			if curBold {
				sty = sty.Bold(true)
			}
			sb.WriteString(sty.Render(run.String()))
			run.Reset()
			hasRun = false
		}

		for x, r := range runes {
			if r == ' ' {
				flush()
				sb.WriteRune(' ')
				continue
			}
			col, bold := iconColorAt(x, y, ascii, light)
			if hasRun && (col != curCol || bold != curBold) {
				flush()
			}
			curCol = col
			curBold = bold
			hasRun = true
			run.WriteRune(r)
		}
		flush()
		out[y] = workbench.PadRight(sb.String(), iconW)
	}
	return out, iconW
}

func renderCenteredBanner(width int, compact bool, th workbench.Theme) string {
	anfSty := lipgloss.NewStyle().Foreground(th.Accent).Bold(true)
	compSty := lipgloss.NewStyle().Foreground(th.Secondary)

	var lines []string
	if compact {
		lines = append(lines, anfSty.Render("ANF"))
		lines = append(lines, compSty.Render("NPU4FPGA Compiler"))
	} else if width >= 92 {
		for _, l := range bannerANFLines {
			lines = append(lines, anfSty.Render(l))
		}
		for _, l := range bannerCompilerLines {
			lines = append(lines, compSty.Render(l))
		}
	} else {
		for _, l := range bannerANFLines {
			lines = append(lines, anfSty.Render(l))
		}
	}

	out := make([]string, len(lines))
	for i, l := range lines {
		pad := (width - lipgloss.Width(l)) / 2
		if pad < 0 {
			pad = 0
		}
		out[i] = strings.Repeat(" ", pad) + l
	}
	return strings.Join(out, "\n")
}

func renderHomeBannerBlock(width, height int, mode HomeBannerMode, ascii bool, subtitle string, th workbench.Theme) string {
	subSty := lipgloss.NewStyle().Foreground(th.Muted)
	centerLine := func(s string) string {
		pad := (width - lipgloss.Width(s)) / 2
		if pad < 0 {
			pad = 0
		}
		return strings.Repeat(" ", pad) + s
	}

	if mode == HomeBannerOff {
		return centerLine(subSty.Render(subtitle))
	}

	compact := width < 62 || height < 20
	if mode == HomeBannerIconAndText && width >= 96 && height >= 30 {
		iconLines, iconW := renderGlowingIcon(ascii, th)
		anfSty := lipgloss.NewStyle().Foreground(th.Accent).Bold(true)
		compSty := lipgloss.NewStyle().Foreground(th.Secondary)

		gap := 4
		wordW := 44
		subW := lipgloss.Width(subtitle)
		subInline := iconW+gap+subW <= width
		rightW := wordW
		if subInline && subW > rightW {
			rightW = subW
		}
		if iconW+gap+rightW > width {
			gap = 2
		}

		// Right stack: 3 blank top pad + 5 ANF + 6 Compiler + optional blank + subtitle
		right := make([]string, len(iconLines))
		topOffset := 3
		for i, l := range bannerANFLines {
			row := topOffset + i
			if row < len(right) {
				p := (wordW - lipgloss.Width(l)) / 2
				if p < 0 {
					p = 0
				}
				right[row] = strings.Repeat(" ", p) + anfSty.Render(l)
			}
		}
		compOffset := topOffset + len(bannerANFLines)
		for i, l := range bannerCompilerLines {
			row := compOffset + i
			if row < len(right) {
				right[row] = compSty.Render(l)
			}
		}
		if subInline {
			subRow := compOffset + len(bannerCompilerLines) + 1
			if subRow < len(right) {
				p := (rightW - subW) / 2
				if p < 0 {
					p = 0
				}
				right[subRow] = strings.Repeat(" ", p) + subSty.Render(subtitle)
			}
		}

		totalW := iconW + gap + rightW
		leftPad := (width - totalW) / 2
		if leftPad < 0 {
			leftPad = 0
		}
		lpStr := strings.Repeat(" ", leftPad)
		gapStr := strings.Repeat(" ", gap)
		combined := make([]string, 0, len(iconLines)+1)
		for i := range iconLines {
			combined = append(combined, lpStr+iconLines[i]+gapStr+right[i])
		}
		if !subInline {
			combined = append(combined, centerLine(subSty.Render(subtitle)))
		}
		return strings.Join(combined, "\n")
	}

	banner := renderCenteredBanner(width, compact, th)
	return banner + "\n" + centerLine(subSty.Render(subtitle))
}
