package tui

import (
	"strings"

	"github.com/charmbracelet/lipgloss"
)

// Exact ANF / Compiler ASCII art banner embedded directly in the frontend (zero external file dependency).
var bannerANFLines = []string{
	`____________   ___________`,
	`___    |__  | / /__  ____/`,
	`__  /| |_   |/ /__  /_    `,
	`_  ___ |  /|  / _  __/    `,
	`/_/  |_/_/ |_/  /_/       `,
}

var bannerCompilerLines = []string{
	`   ______                      _ __         `,
	`  / ____/___  ____ ___  ____  (_) /__  _____`,
	` / /   / __ \/ __ ` + "`" + `__ \/ __ \/ / / _ \/ ___/`,
	`/ /___/ /_/ / / / / / / /_/ / / /  __/ /    `,
	`\____/\____/_/ /_/ /_/ .___/_/_/\___/_/     `,
	`                    /_/                     `,
}

const bannerWidth = 44

func renderASCIIBanner() string {
	anfStyle := lipgloss.NewStyle().Foreground(lipgloss.Color("#38bdf8")).Bold(true)
	compStyle := lipgloss.NewStyle().Foreground(lipgloss.Color("#93c5fd"))
	var out []string
	for _, l := range bannerANFLines {
		out = append(out, anfStyle.Render(l))
	}
	for _, l := range bannerCompilerLines {
		out = append(out, compStyle.Render(l))
	}
	return strings.Join(out, "\n")
}
