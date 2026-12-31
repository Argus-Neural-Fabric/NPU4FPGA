package workbench

import "github.com/charmbracelet/lipgloss"

// Theme defines a cohesive color palette for workbench applications.
type Theme struct {
	ID            string
	Name          string
	Category      string // "aesthetic" or "functional"
	Surface       lipgloss.Color
	Border        lipgloss.Color
	BorderFocus   lipgloss.Color
	Accent        lipgloss.Color
	Secondary     lipgloss.Color
	Green         lipgloss.Color
	Amber         lipgloss.Color
	Red           lipgloss.Color
	Text          lipgloss.Color
	Muted         lipgloss.Color
	Dim           lipgloss.Color
	Mnemonic      lipgloss.Color
	SelectionBg   lipgloss.Color
	SelectionFg   lipgloss.Color
	MenuBg        lipgloss.Color
	ContextMenuBg lipgloss.Color
	ContextMenuFg lipgloss.Color
}

var builtinThemes = []Theme{
	{
		ID:            "slate_cyan",
		Name:          "Slate Cyan",
		Category:      "aesthetic",
		Surface:       lipgloss.Color("#1e293b"),
		Border:        lipgloss.Color("#475569"),
		BorderFocus:   lipgloss.Color("#38bdf8"),
		Accent:        lipgloss.Color("#38bdf8"),
		Secondary:     lipgloss.Color("#22d3ee"),
		Green:         lipgloss.Color("#34d399"),
		Amber:         lipgloss.Color("#fbbf24"),
		Red:           lipgloss.Color("#f87171"),
		Text:          lipgloss.Color("#e2e8f0"),
		Muted:         lipgloss.Color("#94a3b8"),
		Dim:           lipgloss.Color("#64748b"),
		Mnemonic:      lipgloss.Color("#fbbf24"),
		SelectionBg:   lipgloss.Color("#1e3a5f"),
		SelectionFg:   lipgloss.Color("#f8fafc"),
		MenuBg:        lipgloss.Color("#0f172a"),
		ContextMenuBg: lipgloss.Color("#0284c7"),
		ContextMenuFg: lipgloss.Color("#f8fafc"),
	},
	{
		ID:            "tokyo_night",
		Name:          "Tokyo Night",
		Category:      "aesthetic",
		Surface:       lipgloss.Color("#24283b"),
		Border:        lipgloss.Color("#4b527a"),
		BorderFocus:   lipgloss.Color("#7aa2f7"),
		Accent:        lipgloss.Color("#7aa2f7"),
		Secondary:     lipgloss.Color("#7dcfff"),
		Green:         lipgloss.Color("#9ece6a"),
		Amber:         lipgloss.Color("#e0af68"),
		Red:           lipgloss.Color("#f7768e"),
		Text:          lipgloss.Color("#c0caf5"),
		Muted:         lipgloss.Color("#9aa5ce"),
		Dim:           lipgloss.Color("#565f89"),
		Mnemonic:      lipgloss.Color("#e0af68"),
		SelectionBg:   lipgloss.Color("#2f3e6e"),
		SelectionFg:   lipgloss.Color("#e0e6ff"),
		MenuBg:        lipgloss.Color("#1a1b26"),
		ContextMenuBg: lipgloss.Color("#3d59a1"),
		ContextMenuFg: lipgloss.Color("#ffffff"),
	},
	{
		ID:            "cyberpunk",
		Name:          "Cyberpunk",
		Category:      "aesthetic",
		Surface:       lipgloss.Color("#1b1035"),
		Border:        lipgloss.Color("#6d28d9"),
		BorderFocus:   lipgloss.Color("#00f5d4"),
		Accent:        lipgloss.Color("#00f5d4"),
		Secondary:     lipgloss.Color("#ff2a85"),
		Green:         lipgloss.Color("#39ff14"),
		Amber:         lipgloss.Color("#ffb703"),
		Red:           lipgloss.Color("#ff2a85"),
		Text:          lipgloss.Color("#f8fafc"),
		Muted:         lipgloss.Color("#c4b5fd"),
		Dim:           lipgloss.Color("#7c3aed"),
		Mnemonic:      lipgloss.Color("#fcee09"),
		SelectionBg:   lipgloss.Color("#3b0764"),
		SelectionFg:   lipgloss.Color("#00f5d4"),
		MenuBg:        lipgloss.Color("#120926"),
		ContextMenuBg: lipgloss.Color("#db2777"),
		ContextMenuFg: lipgloss.Color("#ffffff"),
	},
	{
		ID:            "macaron",
		Name:          "Macaron",
		Category:      "aesthetic",
		Surface:       lipgloss.Color("#292534"),
		Border:        lipgloss.Color("#78716c"),
		BorderFocus:   lipgloss.Color("#93c5fd"),
		Accent:        lipgloss.Color("#93c5fd"),
		Secondary:     lipgloss.Color("#f9a8d4"),
		Green:         lipgloss.Color("#a7f3d0"),
		Amber:         lipgloss.Color("#fde68a"),
		Red:           lipgloss.Color("#fca5a5"),
		Text:          lipgloss.Color("#f1f5f9"),
		Muted:         lipgloss.Color("#cbd5e1"),
		Dim:           lipgloss.Color("#94a3b8"),
		Mnemonic:      lipgloss.Color("#fde68a"),
		SelectionBg:   lipgloss.Color("#443a59"),
		SelectionFg:   lipgloss.Color("#ffffff"),
		MenuBg:        lipgloss.Color("#1f1b28"),
		ContextMenuBg: lipgloss.Color("#be74a8"),
		ContextMenuFg: lipgloss.Color("#ffffff"),
	},
	{
		ID:            "terminal_native",
		Name:          "Terminal Native",
		Category:      "functional",
		Surface:       lipgloss.Color("0"),
		Border:        lipgloss.Color("8"),
		BorderFocus:   lipgloss.Color("6"),
		Accent:        lipgloss.Color("6"),
		Secondary:     lipgloss.Color("5"),
		Green:         lipgloss.Color("2"),
		Amber:         lipgloss.Color("3"),
		Red:           lipgloss.Color("1"),
		Text:          lipgloss.Color(""),
		Muted:         lipgloss.Color("7"),
		Dim:           lipgloss.Color("8"),
		Mnemonic:      lipgloss.Color("3"),
		SelectionBg:   lipgloss.Color("4"),
		SelectionFg:   lipgloss.Color("15"),
		MenuBg:        lipgloss.Color("0"),
		ContextMenuBg: lipgloss.Color("6"),
		ContextMenuFg: lipgloss.Color("0"),
	},
	{
		ID:            "high_contrast",
		Name:          "High Contrast",
		Category:      "functional",
		Surface:       lipgloss.Color("#111111"),
		Border:        lipgloss.Color("#cbd5e1"),
		BorderFocus:   lipgloss.Color("#ffffff"),
		Accent:        lipgloss.Color("#00ffff"),
		Secondary:     lipgloss.Color("#ffffff"),
		Green:         lipgloss.Color("#00ff00"),
		Amber:         lipgloss.Color("#ffff00"),
		Red:           lipgloss.Color("#ff4444"),
		Text:          lipgloss.Color("#ffffff"),
		Muted:         lipgloss.Color("#e2e8f0"),
		Dim:           lipgloss.Color("#94a3b8"),
		Mnemonic:      lipgloss.Color("#ffff00"),
		SelectionBg:   lipgloss.Color("#004b63"),
		SelectionFg:   lipgloss.Color("#ffffff"),
		MenuBg:        lipgloss.Color("#000000"),
		ContextMenuBg: lipgloss.Color("#00aaaa"),
		ContextMenuFg: lipgloss.Color("#000000"),
	},
}

// Themes returns a copy of all built-in workbench color themes.
func Themes() []Theme {
	out := make([]Theme, len(builtinThemes))
	copy(out, builtinThemes)
	return out
}

// ThemeByID looks up a theme by ID, falling back to slate_cyan.
func ThemeByID(id string) Theme {
	for _, th := range builtinThemes {
		if th.ID == id {
			return th
		}
	}
	return builtinThemes[0]
}
