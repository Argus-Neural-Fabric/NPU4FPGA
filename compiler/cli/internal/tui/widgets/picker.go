package widgets

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
)

// PickerMode controls what kind of path the PathPicker selects.
type PickerMode int

const (
	PickerFile PickerMode = iota
	PickerDir
	PickerAny
)

// PickerEntry is one row inside the PathPicker directory listing.
type PickerEntry struct {
	Name     string
	Path     string
	IsDir    bool
	IsParent bool
	Matches  bool
}

// PathPicker is a reusable floating file/directory browser overlay.
type PathPicker struct {
	Active       bool
	Title        string
	TargetField  string
	Mode         PickerMode
	FilterExts   []string
	Input        string
	Dir          string
	Entries      []PickerEntry
	Cursor       int
	Scroll       int
	EditingInput bool
	ErrMsg       string
}

// Open initializes the picker at initialPath (or cwd if empty/missing).
func (p *PathPicker) Open(title, targetField, initialPath string, mode PickerMode, exts []string) {
	p.Active = true
	p.Title = title
	p.TargetField = targetField
	p.Mode = mode
	p.FilterExts = make([]string, len(exts))
	for i, e := range exts {
		p.FilterExts[i] = strings.ToLower(e)
	}
	p.EditingInput = false
	p.ErrMsg = ""
	p.Cursor = 0
	p.Scroll = 0

	start := strings.TrimSpace(initialPath)
	startDir := ""
	if start != "" {
		if abs, err := filepath.Abs(start); err == nil {
			start = abs
		}
		if info, err := os.Stat(start); err == nil {
			if info.IsDir() {
				startDir = start
			} else {
				startDir = filepath.Dir(start)
			}
		} else if info, err := os.Stat(filepath.Dir(start)); err == nil && info.IsDir() {
			startDir = filepath.Dir(start)
		}
	}
	if startDir == "" {
		if cwd, err := os.Getwd(); err == nil {
			startDir = cwd
		} else {
			startDir = "."
		}
	}
	p.Dir = startDir
	if start != "" {
		p.Input = start
	} else {
		p.Input = startDir
	}
	p.Reload()
}

// Close hides the picker.
func (p *PathPicker) Close() {
	p.Active = false
	p.EditingInput = false
	p.ErrMsg = ""
}

// Reload reads p.Dir and rebuilds the sorted entry list.
func (p *PathPicker) Reload() {
	p.ErrMsg = ""
	p.Entries = nil
	parent := filepath.Dir(p.Dir)
	if parent != p.Dir {
		p.Entries = append(p.Entries, PickerEntry{
			Name:     "..",
			Path:     parent,
			IsDir:    true,
			IsParent: true,
		})
	}
	items, err := os.ReadDir(p.Dir)
	if err != nil {
		p.ErrMsg = err.Error()
		p.Cursor = 0
		p.Scroll = 0
		return
	}
	var dirs, files []PickerEntry
	for _, it := range items {
		full := filepath.Join(p.Dir, it.Name())
		isDir := it.IsDir()
		if !isDir {
			// Check symlink target best effort
			if info, serr := os.Stat(full); serr == nil && info.IsDir() {
				isDir = true
			}
		}
		if isDir {
			dirs = append(dirs, PickerEntry{
				Name:    it.Name(),
				Path:    full,
				IsDir:   true,
				Matches: p.Mode != PickerFile,
			})
		} else if p.Mode != PickerDir {
			files = append(files, PickerEntry{
				Name:    it.Name(),
				Path:    full,
				IsDir:   false,
				Matches: p.extMatches(it.Name()),
			})
		}
	}
	sort.Slice(dirs, func(i, j int) bool { return strings.ToLower(dirs[i].Name) < strings.ToLower(dirs[j].Name) })
	sort.Slice(files, func(i, j int) bool {
		if files[i].Matches != files[j].Matches {
			return files[i].Matches
		}
		return strings.ToLower(files[i].Name) < strings.ToLower(files[j].Name)
	})
	p.Entries = append(p.Entries, dirs...)
	p.Entries = append(p.Entries, files...)
	if p.Cursor >= len(p.Entries) {
		p.Cursor = len(p.Entries) - 1
	}
	if p.Cursor < 0 {
		p.Cursor = 0
	}
	p.Scroll = 0
}

func (p *PathPicker) extMatches(name string) bool {
	if len(p.FilterExts) == 0 {
		return true
	}
	low := strings.ToLower(name)
	for _, ext := range p.FilterExts {
		if strings.HasSuffix(low, ext) {
			return true
		}
	}
	return false
}

// HandleKey processes a key event while the picker is open.
func (p *PathPicker) HandleKey(msg tea.KeyMsg) (confirmed bool, selectedPath string, cancelled bool) {
	key := msg.String()
	if key == "esc" {
		if p.EditingInput {
			p.EditingInput = false
			p.Input = p.Dir
			return false, "", false
		}
		p.Close()
		return false, "", true
	}

	if key == "tab" {
		p.completeInput()
		return false, "", false
	}

	if p.EditingInput {
		switch key {
		case "enter":
			target := strings.TrimSpace(p.Input)
			if target == "" {
				return false, "", false
			}
			if info, err := os.Stat(target); err == nil {
				if info.IsDir() {
					if p.Mode == PickerDir {
						p.Close()
						return true, target, false
					}
					p.Dir = target
					p.EditingInput = false
					p.Reload()
					return false, "", false
				}
				if p.Mode != PickerDir {
					p.Close()
					return true, target, false
				}
				p.ErrMsg = "Selected path is not a directory"
				return false, "", false
			}
			// Allow confirming a new output directory path directly
			if p.Mode == PickerDir || p.Mode == PickerAny {
				p.Close()
				return true, target, false
			}
			p.ErrMsg = "Path does not exist"
			return false, "", false
		case "backspace":
			r := []rune(p.Input)
			if len(r) > 0 {
				p.Input = string(r[:len(r)-1])
			}
			return false, "", false
		case "up":
			if p.Cursor > 0 {
				p.Cursor--
			}
			return false, "", false
		case "down":
			if p.Cursor+1 < len(p.Entries) {
				p.Cursor++
			}
			return false, "", false
		default:
			for _, r := range msg.Runes {
				if r >= 0x20 && r != 0x7f {
					p.Input += string(r)
				}
			}
			return false, "", false
		}
	}

	switch key {
	case "up", "k":
		if p.Cursor > 0 {
			p.Cursor--
		}
	case "down", "j":
		if p.Cursor+1 < len(p.Entries) {
			p.Cursor++
		}
	case "pgup":
		p.Cursor -= 8
		if p.Cursor < 0 {
			p.Cursor = 0
		}
	case "pgdown":
		p.Cursor += 8
		if p.Cursor >= len(p.Entries) && len(p.Entries) > 0 {
			p.Cursor = len(p.Entries) - 1
		}
	case "i":
		p.EditingInput = true
		p.Input = p.Dir
	case "backspace":
		parent := filepath.Dir(p.Dir)
		if parent != p.Dir {
			p.Dir = parent
			p.Input = p.Dir
			p.Reload()
		}
	case " ":
		if p.Mode != PickerFile {
			p.Close()
			return true, p.Dir, false
		}
	case "enter":
		if len(p.Entries) == 0 || p.Cursor >= len(p.Entries) {
			return false, "", false
		}
		e := p.Entries[p.Cursor]
		if e.IsDir {
			p.Dir = e.Path
			p.Input = p.Dir
			p.Reload()
			return false, "", false
		}
		p.Close()
		return true, e.Path, false
	}
	return false, "", false
}

func (p *PathPicker) completeInput() {
	raw := p.Input
	if raw == "" {
		raw = p.Dir
	}
	dir := raw
	prefix := ""
	if info, err := os.Stat(raw); err == nil && info.IsDir() {
		dir = raw
		prefix = ""
	} else {
		dir = filepath.Dir(raw)
		prefix = filepath.Base(raw)
	}
	items, err := os.ReadDir(dir)
	if err != nil {
		p.ErrMsg = err.Error()
		return
	}
	lowPref := strings.ToLower(prefix)
	var matches []string
	for _, it := range items {
		if prefix == "" || strings.HasPrefix(strings.ToLower(it.Name()), lowPref) {
			cand := filepath.Join(dir, it.Name())
			if it.IsDir() {
				cand += string(filepath.Separator)
			}
			matches = append(matches, cand)
		}
	}
	if len(matches) == 0 {
		return
	}
	sort.Strings(matches)
	if len(matches) == 1 {
		p.Input = matches[0]
		if info, err := os.Stat(p.Input); err == nil && info.IsDir() {
			p.Dir = strings.TrimSuffix(p.Input, string(filepath.Separator))
			p.Reload()
		}
		return
	}
	// Longest common prefix
	lcp := matches[0]
	for _, m := range matches[1:] {
		i := 0
		for i < len(lcp) && i < len(m) && strings.EqualFold(lcp[i:i+1], m[i:i+1]) {
			i++
		}
		lcp = lcp[:i]
	}
	if len(lcp) > len(p.Input) {
		p.Input = lcp
	}
}

// View renders the PathPicker centered over (width x height).
func (p *PathPicker) View(width, height int, th Theme, ascii bool) string {
	mw := 74
	if width-6 < mw {
		mw = width - 6
	}
	if mw < 48 {
		mw = 48
	}
	mh := 20
	if height-4 < mh {
		mh = height - 4
	}
	if mh < 12 {
		mh = 12
	}
	innerW := mw - 4
	listH := mh - 7
	if listH < 3 {
		listH = 3
	}

	if p.Cursor < p.Scroll {
		p.Scroll = p.Cursor
	}
	if p.Cursor >= p.Scroll+listH {
		p.Scroll = p.Cursor - listH + 1
	}
	if p.Scroll < 0 {
		p.Scroll = 0
	}

	dirLabel := lipgloss.NewStyle().Foreground(th.Muted).Render("Path: ")
	inputVal := p.Input
	if p.EditingInput {
		inputVal = Truncate(inputVal, innerW-8) + "█"
	} else {
		inputVal = Truncate(p.Dir, innerW-6)
	}
	inputLine := dirLabel + lipgloss.NewStyle().Foreground(th.Text).Render(inputVal)
	divCh := "─"
	if ascii {
		divCh = "-"
	}
	div := lipgloss.NewStyle().Foreground(th.Dim).Render(strings.Repeat(divCh, innerW))

	var rows []string
	rows = append(rows, inputLine, div)

	end := p.Scroll + listH
	if end > len(p.Entries) {
		end = len(p.Entries)
	}
	for i := p.Scroll; i < end; i++ {
		e := p.Entries[i]
		prefix := "  "
		if i == p.Cursor {
			prefix = "▸ "
		}
		var label string
		if e.IsParent {
			label = "[..]"
		} else if e.IsDir {
			label = e.Name + string(filepath.Separator)
		} else {
			label = e.Name
		}
		label = Truncate(label, innerW-4)
		var sty lipgloss.Style
		if e.IsDir {
			sty = lipgloss.NewStyle().Foreground(th.Accent).Bold(true)
		} else if e.Matches {
			sty = lipgloss.NewStyle().Foreground(th.Green)
		} else {
			sty = lipgloss.NewStyle().Foreground(th.Dim)
		}
		ln := prefix + sty.Render(label)
		if i == p.Cursor {
			ln = lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(PadRight(prefix+label, innerW))
		}
		rows = append(rows, ln)
	}
	for len(rows) < 2+listH {
		rows = append(rows, "")
	}

	if p.ErrMsg != "" {
		rows = append(rows, lipgloss.NewStyle().Foreground(th.Red).Render(Truncate(p.ErrMsg, innerW)))
	} else {
		rows = append(rows, div)
	}

	var hints []string
	hints = append(hints, Mnemonic("input", 'i', th, false))
	hints = append(hints, "Tab:complete")
	hints = append(hints, "Enter:open/pick")
	if p.Mode != PickerFile {
		hints = append(hints, "Space:pick dir")
	}
	hints = append(hints, "Esc:cancel")
	rows = append(rows, lipgloss.NewStyle().Foreground(th.Muted).Render(Truncate(strings.Join(hints, "  "), innerW)))

	meta := fmt.Sprintf("%d items", len(p.Entries))
	box := TitledBox(p.Title, meta, strings.Join(rows, "\n"), mw, mh, true, th, ascii)
	return CenterOverlay(box, width, height)
}
