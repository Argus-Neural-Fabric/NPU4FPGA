package workbench

import (
	"fmt"
	"sort"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
)

// ActionSpec declares a single workbench or plugin action (Single Source of Truth).
// It drives the Edit(E) menu, inline hints, and the searchable executable Command Palette / Help.
type ActionSpec struct {
	ID         string
	Scope      string // "global", "page:<id>", "pane:<id>"
	Key        string // display shortcut label, e.g. "s", "F", "+/-", "z"
	MenuRune   rune   // optional single rune for Edit/Context menu (must NOT be 'j' or 'k')
	LabelKey   string // i18n key (falls back to literal LabelKey)
	DescKey    string // i18n description key (optional)
	Category   string // "file", "edit", "view", "layout", "chart", "page", "settings"
	InEditMenu bool
	InHelp     bool
	Run        func() tea.Cmd
}

// Registry aggregates ActionSpecs from the workbench shell and all registered plugins.
type Registry struct {
	actions []ActionSpec
}

// NewRegistry creates an empty Registry.
func NewRegistry() *Registry {
	return &Registry{}
}

// Clear removes all registered actions.
func (r *Registry) Clear() {
	r.actions = r.actions[:0]
}

// Add appends one or more ActionSpecs.
func (r *Registry) Add(specs ...ActionSpec) {
	r.actions = append(r.actions, specs...)
}

// All returns a snapshot slice of all registered actions.
func (r *Registry) All() []ActionSpec {
	out := make([]ActionSpec, len(r.actions))
	copy(out, r.actions)
	return out
}

// EditActions returns actions visible in the Edit(E) menu for the active page.
// Pane-scoped actions are included only when they belong to pageID's own declared actions.
func (r *Registry) EditActions(pageID string) []ActionSpec {
	pageScope := "page:" + pageID
	var out []ActionSpec
	for _, a := range r.actions {
		if a.InEditMenu && (a.Scope == pageScope || (strings.HasPrefix(a.Scope, "pane:") && strings.HasPrefix(a.ID, pageID[:min(len(pageID), 5)]))) {
			out = append(out, a)
		}
	}
	return out
}

// Validate checks for forbidden menu runes ('j'/'k') and duplicate MenuRunes within the same scope.
func (r *Registry) Validate() []error {
	var errs []error
	seenMenu := make(map[string]map[rune]string)
	seenKey := make(map[string]map[string]string)

	for _, a := range r.actions {
		if a.MenuRune == 'j' || a.MenuRune == 'k' {
			errs = append(errs, fmt.Errorf("action %q (scope=%s): forbidden menu rune %q (reserved for up/down)", a.ID, a.Scope, a.MenuRune))
		}
		if a.InEditMenu && a.MenuRune != 0 {
			if seenMenu[a.Scope] == nil {
				seenMenu[a.Scope] = make(map[rune]string)
			}
			if prev, dup := seenMenu[a.Scope][a.MenuRune]; dup {
				errs = append(errs, fmt.Errorf("scope %s: duplicate MenuRune %q between %q and %q", a.Scope, a.MenuRune, prev, a.ID))
			} else {
				seenMenu[a.Scope][a.MenuRune] = a.ID
			}
		}
		if a.Key != "" && !strings.Contains(a.Key, "/") && a.Scope != "" && !strings.HasPrefix(a.Scope, "pane:") {
			if seenKey[a.Scope] == nil {
				seenKey[a.Scope] = make(map[string]string)
			}
			if prev, dup := seenKey[a.Scope][a.Key]; dup {
				errs = append(errs, fmt.Errorf("scope %s: duplicate Key %q between %q and %q", a.Scope, a.Key, prev, a.ID))
			} else {
				seenKey[a.Scope][a.Key] = a.ID
			}
		}
	}
	return errs
}

// Filter returns help-visible actions ranked for activePage matching query (case-insensitive substring).
func (r *Registry) Filter(activePage, query string, loc Translator) []ActionSpec {
	q := strings.ToLower(strings.TrimSpace(query))
	pageScope := "page:" + activePage
	type scored struct {
		spec  ActionSpec
		score int
	}
	var matches []scored
	for _, a := range r.actions {
		if !a.InHelp {
			continue
		}
		label := loc.TFallback(a.LabelKey, a.LabelKey)
		desc := ""
		if a.DescKey != "" {
			desc = loc.TFallback(a.DescKey, a.DescKey)
		}
		if q != "" {
			hay := strings.ToLower(a.ID + " " + a.Key + " " + label + " " + desc + " " + a.Category + " " + a.Scope)
			if !strings.Contains(hay, q) {
				continue
			}
		}
		rank := 4
		switch {
		case a.Scope == pageScope:
			rank = 0
		case a.Category == "layout" || a.Category == "chart":
			rank = 1
		case a.Scope == "global":
			rank = 2
		default:
			rank = 3
		}
		matches = append(matches, scored{spec: a, score: rank})
	}
	sort.SliceStable(matches, func(i, j int) bool {
		return matches[i].score < matches[j].score
	})
	out := make([]ActionSpec, len(matches))
	for i, m := range matches {
		out[i] = m.spec
	}
	return out
}

// CommandPalette is the VS Code-inspired searchable, executable Help & Action Palette.
type CommandPalette struct {
	Active bool
	Query  string
	Cursor int
	Scroll int
}

// Open resets and activates the CommandPalette.
func (cp *CommandPalette) Open() {
	cp.Active = true
	cp.Query = ""
	cp.Cursor = 0
	cp.Scroll = 0
}

// Close hides the CommandPalette.
func (cp *CommandPalette) Close() {
	cp.Active = false
}

func (cp *CommandPalette) geometry(viewW, viewH int) (mx, my, mw, mh, listH int) {
	mw = 78
	if viewW-6 < mw {
		mw = viewW - 6
	}
	if mw < 48 {
		mw = 48
	}
	mh = 22
	if viewH-4 < mh {
		mh = viewH - 4
	}
	if mh < 12 {
		mh = 12
	}
	listH = mh - 6
	if listH < 3 {
		listH = 3
	}
	mx = max(0, (viewW-mw)/2)
	my = max(0, (viewH-mh)/2)
	return
}

func (cp *CommandPalette) syncScroll(total, listH int) {
	if cp.Cursor >= total && total > 0 {
		cp.Cursor = total - 1
	}
	if cp.Cursor < 0 {
		cp.Cursor = 0
	}
	if cp.Cursor < cp.Scroll {
		cp.Scroll = cp.Cursor
	}
	if cp.Cursor >= cp.Scroll+listH {
		cp.Scroll = cp.Cursor - listH + 1
	}
	maxS := total - listH
	if maxS < 0 {
		maxS = 0
	}
	if cp.Scroll > maxS {
		cp.Scroll = maxS
	}
	if cp.Scroll < 0 {
		cp.Scroll = 0
	}
}

// HandleKey processes keyboard navigation, live search typing, and Enter execution.
func (cp *CommandPalette) HandleKey(msg tea.KeyMsg, items []ActionSpec) (executed *ActionSpec, closed bool) {
	switch msg.String() {
	case "esc":
		cp.Close()
		return nil, true
	case "up":
		if cp.Cursor > 0 {
			cp.Cursor--
		}
		return nil, false
	case "down":
		if cp.Cursor+1 < len(items) {
			cp.Cursor++
		}
		return nil, false
	case "pgup":
		cp.Cursor -= 6
		if cp.Cursor < 0 {
			cp.Cursor = 0
		}
		return nil, false
	case "pgdown":
		cp.Cursor += 6
		if len(items) > 0 && cp.Cursor >= len(items) {
			cp.Cursor = len(items) - 1
		}
		return nil, false
	case "enter":
		if len(items) > 0 && cp.Cursor < len(items) {
			sel := items[cp.Cursor]
			cp.Close()
			return &sel, true
		}
		cp.Close()
		return nil, true
	case "backspace":
		r := []rune(cp.Query)
		if len(r) > 0 {
			cp.Query = string(r[:len(r)-1])
			cp.Cursor = 0
			cp.Scroll = 0
		}
		return nil, false
	default:
		for _, r := range msg.Runes {
			if r >= 0x20 && r != 0x7f {
				cp.Query += string(r)
				cp.Cursor = 0
				cp.Scroll = 0
			}
		}
		return nil, false
	}
}

// HandleMouse handles wheel scroll, row click to select/run, and outside click to close.
func (cp *CommandPalette) HandleMouse(msg tea.MouseMsg, viewW, viewH int, items []ActionSpec) (executed *ActionSpec, closed bool) {
	mx, my, mw, mh, listH := cp.geometry(viewW, viewH)
	if msg.Action == tea.MouseActionPress && (msg.Button == tea.MouseButtonWheelUp || msg.Button == tea.MouseButtonWheelDown) {
		if msg.Button == tea.MouseButtonWheelUp {
			cp.Cursor -= 2
		} else {
			cp.Cursor += 2
		}
		cp.syncScroll(len(items), listH)
		return nil, false
	}
	if msg.Action != tea.MouseActionPress || msg.Button != tea.MouseButtonLeft {
		return nil, false
	}
	if msg.X < mx || msg.X >= mx+mw || msg.Y < my || msg.Y >= my+mh {
		cp.Close()
		return nil, true
	}
	localY := msg.Y - my
	if localY >= 3 && localY < 3+listH {
		idx := cp.Scroll + (localY - 3)
		if idx >= 0 && idx < len(items) {
			if idx == cp.Cursor {
				sel := items[idx]
				cp.Close()
				return &sel, true
			}
			cp.Cursor = idx
		}
	}
	return nil, false
}

// View renders the centered CommandPalette overlay.
func (cp *CommandPalette) View(width, height int, items []ActionSpec, loc Translator, th Theme, ascii bool) string {
	_, _, mw, mh, listH := cp.geometry(width, height)
	innerW := mw - 4
	cp.syncScroll(len(items), listH)

	divCh := "─"
	if ascii {
		divCh = "-"
	}
	searchHint := loc.TFallback("palette.search_hint", "type to search actions & shortcuts...")
	queryDisp := cp.Query
	if queryDisp == "" {
		queryDisp = lipgloss.NewStyle().Foreground(th.Dim).Render(searchHint)
	} else {
		queryDisp = TailFit(queryDisp, max(4, innerW-4))
	}
	rows := []string{
		lipgloss.NewStyle().Foreground(th.Accent).Bold(true).Render("> ") + queryDisp + lipgloss.NewStyle().Foreground(th.Accent).Render("█"),
		lipgloss.NewStyle().Foreground(th.Dim).Render(strings.Repeat(divCh, innerW)),
	}

	if len(items) == 0 {
		rows = append(rows, lipgloss.NewStyle().Foreground(th.Muted).Render("  "+loc.TFallback("palette.empty", "No matching commands.")))
	} else {
		end := cp.Scroll + listH
		if end > len(items) {
			end = len(items)
		}
		for i := cp.Scroll; i < end; i++ {
			a := items[i]
			label := loc.TFallback(a.LabelKey, a.LabelKey)
			keyBadge := a.Key
			if keyBadge == "" {
				keyBadge = "-"
			}
			scopeTag := a.Category
			if strings.HasPrefix(a.Scope, "page:") {
				scopeTag = strings.TrimPrefix(a.Scope, "page:")
			}
			ptr := "  "
			if i == cp.Cursor {
				ptr = "▸ "
			}
			left := fmt.Sprintf("%s%-10s %s", ptr, "["+Truncate(scopeTag, 8)+"]", Truncate(label, max(12, innerW-26)))
			right := keyBadge
			gap := innerW - lipgloss.Width(left) - lipgloss.Width(right)
			if gap < 1 {
				gap = 1
			}
			line := left + strings.Repeat(" ", gap) + right
			if i == cp.Cursor {
				line = lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(PadRight(SliceColumns(line, 0, innerW), innerW))
			} else {
				keySty := lipgloss.NewStyle().Foreground(th.Mnemonic).Bold(true)
				line = lipgloss.NewStyle().Foreground(th.Text).Render(left) + strings.Repeat(" ", gap) + keySty.Render(right)
			}
			rows = append(rows, line)
		}
	}
	for len(rows) < 2+listH {
		rows = append(rows, "")
	}

	footer := loc.TFallback("palette.exec_hint", "↑↓ select · Enter run command · Esc close")
	if len(items) > 0 && cp.Cursor < len(items) && items[cp.Cursor].DescKey != "" {
		desc := loc.TFallback(items[cp.Cursor].DescKey, "")
		if desc != "" {
			footer = desc
		}
	}
	rows = append(rows,
		lipgloss.NewStyle().Foreground(th.Dim).Render(strings.Repeat(divCh, innerW)),
		lipgloss.NewStyle().Foreground(th.Muted).Render(Truncate(footer, innerW)),
	)

	title := loc.TFallback("palette.title", "Help & Command Palette")
	meta := fmt.Sprintf("%d cmds", len(items))
	box := TitledBox(title, meta, strings.Join(rows, "\n"), mw, mh, true, th, ascii)
	return CenterOverlay(box, width, height)
}
