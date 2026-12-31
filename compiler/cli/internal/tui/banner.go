package tui

import (
	"strings"

	"github.com/charmbracelet/lipgloss"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/tui/widgets"
)

var bannerANFLines = []string{
	`   ___    _   __ ______`,
	`  /   |  / | / // ____/`,
	` / /| | /  |/ // /_    `,
	`/ ___ |/ /|  // __/    `,
	`/_/  |_/_/ |_//_/      `,
}

var bannerCompilerLines = []string{
	`   ______                      _ __         `,
	`  / ____/___  ____ ___  ____  (_) /__  _____`,
	` / /   / __ \/ __ ` + "`" + `__ \/ __ \/ / / _ \/ ___/`,
	`/ /___/ /_/ / / / / / / /_/ / / /  __/ /    `,
	`\____/\____/_/ /_/ /_/ .___/_/_/\___/_/     `,
	`                    /_/                     `,
}

func renderCenteredBanner(width int, compact bool, th widgets.Theme) string {
	anfSty := lipgloss.NewStyle().Foreground(th.Accent).Bold(true)
	compSty := lipgloss.NewStyle().Foreground(th.Secondary)

	var lines []string
	if compact {
		lines = append(lines, anfSty.Render("ANF"))
		lines = append(lines, compSty.Render("NPU4FPGA Compiler"))
	} else if width >= 92 {
		// Side-by-side crisp emblem when plenty of horizontal space
		for i := 0; i < len(bannerANFLines); i++ {
			lines = append(lines, anfSty.Render(bannerANFLines[i]))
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
		w := lipgloss.Width(l)
		pad := (width - w) / 2
		if pad < 0 {
			pad = 0
		}
		out[i] = strings.Repeat(" ", pad) + l
	}
	return strings.Join(out, "\n")
}
