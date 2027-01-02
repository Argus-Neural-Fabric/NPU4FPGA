package workbench

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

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

// PathPicker is a reusable floating file/directory browser overlay with full keyboard and mouse support.
type PathPicker struct {
	Active        bool
	Title         string
	Mode          PickerMode
	FilterExts    []string
	Input         string
	Dir           string
	Entries       []PickerEntry
	Cursor        int
	Scroll        int
	EditingInput  bool
	ErrMsg        string
	Loc           Translator
	OnPick        func(string) tea.Cmd
	lastClickIdx  int
	lastClickTime time.Time
}

func (p *PathPicker) tr(key, def string, vars ...map[string]any) string {
	if p.Loc == nil {
		out := def
		if len(vars) > 0 && vars[0] != nil {
			for k, v := range vars[0] {
				out = strings.ReplaceAll(out, "{"+k+"}", fmt.Sprint(v))
			}
		}
		return out
	}
	return p.Loc.TFallback(key, def, vars...)
}

// Open initializes the picker at initialPath (or cwd if empty/missing).
func (p *PathPicker) Open(title, initialPath string, mode PickerMode, exts []string, onPick func(string) tea.Cmd) {
	p.Active = true
	p.Title = title
	p.Mode = mode
	p.OnPick = onPick
	p.FilterExts = make([]string, len(exts))
	for i, e := range exts {
		p.FilterExts[i] = strings.ToLower(e)
	}
	p.EditingInput = false
	p.ErrMsg = ""
	p.Cursor = 0
	p.Scroll = 0
	p.lastClickIdx = -1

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
	p.OnPick = nil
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

func (p *PathPicker) geometry(viewW, viewH int) (mx, my, mw, mh, listH int) {
	mw = 76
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
	mx, my = CenterBounds(viewW, viewH, mw, mh)
	return
}

func (p *PathPicker) syncScroll(listH int) {
	if p.Cursor < p.Scroll {
		p.Scroll = p.Cursor
	}
	if p.Cursor >= p.Scroll+listH {
		p.Scroll = p.Cursor - listH + 1
	}
	maxScroll := len(p.Entries) - listH
	if maxScroll < 0 {
		maxScroll = 0
	}
	if p.Scroll > maxScroll {
		p.Scroll = maxScroll
	}
	if p.Scroll < 0 {
		p.Scroll = 0
	}
}

func (p *PathPicker) activateCursor() (confirmed bool, selectedPath string) {
	if len(p.Entries) == 0 || p.Cursor >= len(p.Entries) {
		return false, ""
	}
	e := p.Entries[p.Cursor]
	if e.IsDir {
		p.Dir = e.Path
		p.Input = p.Dir
		p.Cursor = 0
		p.Reload()
		return false, ""
	}
	return true, e.Path
}

type pickerSeg struct {
	id   string
	text string
}

func (p *PathPicker) bottomSegments(th Theme) []pickerSeg {
	var segs []pickerSeg
	if p.Mode != PickerFile {
		lbl := p.tr("picker.btn_pick_dir", "[✓ Pick This Dir(.)]")
		segs = append(segs, pickerSeg{id: "pick_dir", text: lipgloss.NewStyle().Foreground(th.Green).Bold(true).Render(lbl)})
	}
	segs = append(segs,
		pickerSeg{id: "input", text: Mnemonic(p.tr("picker.btn_input", "input"), 'i', th, p.EditingInput)},
		pickerSeg{id: "clear", text: p.tr("picker.btn_clear", "[× Clear]")},
		pickerSeg{id: "complete", text: p.tr("picker.btn_complete", "Tab:complete")},
		pickerSeg{id: "cancel", text: p.tr("picker.btn_cancel", "Esc:cancel")},
	)
	return segs
}

// HandleMouse handles wheel scrolling, click-to-select, double-click enter/confirm, path-bar edit, and outside dismiss.
func (p *PathPicker) HandleMouse(msg tea.MouseMsg, viewW, viewH int) (confirmed bool, selectedPath string, cancelled bool) {
	mx, my, mw, mh, listH := p.geometry(viewW, viewH)
	if msg.Action == tea.MouseActionPress && (msg.Button == tea.MouseButtonWheelUp || msg.Button == tea.MouseButtonWheelDown) {
		p.ErrMsg = ""
		delta := -3
		if msg.Button == tea.MouseButtonWheelDown {
			delta = 3
		}
		p.Cursor += delta
		if p.Cursor < 0 {
			p.Cursor = 0
		}
		if len(p.Entries) > 0 && p.Cursor >= len(p.Entries) {
			p.Cursor = len(p.Entries) - 1
		}
		p.syncScroll(listH)
		return false, "", false
	}

	if msg.Action != tea.MouseActionPress || msg.Button != tea.MouseButtonLeft {
		return false, "", false
	}

	// Outside modal cancels
	if msg.X < mx || msg.X >= mx+mw || msg.Y < my || msg.Y >= my+mh {
		return false, "", true
	}

	localY := msg.Y - my
	localX := msg.X - mx
	// Top border right-aligned Esc button
	if localY == 0 && localX >= mw-12 {
		return false, "", true
	}
	// Row 1 = editable path bar
	if localY == 1 {
		p.EditingInput = true
		p.Input = p.Dir
		return false, "", false
	}
	// List rows start at localY == 3
	if localY >= 3 && localY < 3+listH {
		p.EditingInput = false
		p.ErrMsg = ""
		idx := p.Scroll + (localY - 3)
		if idx >= 0 && idx < len(p.Entries) {
			e := p.Entries[idx]
			if p.Mode != PickerFile && e.IsDir && !e.IsParent {
				tag := p.tr("picker.tag_pick", "[Pick]")
				if idx == p.Cursor {
					tag = p.tr("picker.tag_pick_focus", "[Space:Pick]")
				}
				tagW := lipgloss.Width(tag)
				if localX >= mw-2-tagW-2 {
					return true, e.Path, false
				}
			}
			now := time.Now()
			isDouble := (idx == p.lastClickIdx && now.Sub(p.lastClickTime) < 480*time.Millisecond)
			alreadySelected := (idx == p.Cursor)
			p.Cursor = idx
			p.lastClickIdx = idx
			p.lastClickTime = now
			if isDouble || alreadySelected {
				if conf, sel := p.activateCursor(); conf {
					return true, sel, false
				}
			}
		}
		return false, "", false
	}
	// Bottom action hint row
	if localY == mh-2 {
		cx := msg.X - mx - 2
		if cx >= 0 {
			pos := 0
			for i, seg := range p.bottomSegments(ThemeByID("slate_cyan")) {
				if i > 0 {
					pos += 2
				}
				sw := lipgloss.Width(seg.text)
				if cx >= pos && cx < pos+sw {
					switch seg.id {
					case "input":
						p.EditingInput = true
						p.Input = p.Dir
						return false, "", false
					case "pick_dir":
						return true, p.Dir, false
					case "clear":
						return true, "", false
					case "cancel":
						return false, "", true
					}
					return false, "", false
				}
				pos += sw
			}
		}
	}
	return false, "", false
}

// HandleKey processes a key event while the picker is open.
func (p *PathPicker) HandleKey(msg tea.KeyMsg) (confirmed bool, selectedPath string, cancelled bool) {
	key := msg.String()
	if key == "ctrl+d" {
		return true, "", false
	}
	if key == "esc" {
		if p.EditingInput {
			p.EditingInput = false
			p.Input = p.Dir
			return false, "", false
		}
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
				return true, "", false
			}
			if info, err := os.Stat(target); err == nil {
				if info.IsDir() {
					if p.Mode == PickerDir {
						return true, target, false
					}
					p.Dir = target
					p.EditingInput = false
					p.Reload()
					return false, "", false
				}
				if p.Mode != PickerDir {
					return true, target, false
				}
				p.ErrMsg = p.tr("picker.err_not_dir", "Not a directory")
				return false, "", false
			}
			if p.Mode == PickerDir || p.Mode == PickerAny {
				return true, target, false
			}
			p.ErrMsg = p.tr("picker.err_not_found", "Path does not exist")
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
		p.ErrMsg = ""
		if p.Cursor > 0 {
			p.Cursor--
		}
	case "down", "j":
		p.ErrMsg = ""
		if p.Cursor+1 < len(p.Entries) {
			p.Cursor++
		}
	case "pgup":
		p.ErrMsg = ""
		p.Cursor -= 8
		if p.Cursor < 0 {
			p.Cursor = 0
		}
	case "pgdown":
		p.ErrMsg = ""
		p.Cursor += 8
		if p.Cursor >= len(p.Entries) && len(p.Entries) > 0 {
			p.Cursor = len(p.Entries) - 1
		}
	case "i":
		p.EditingInput = true
		p.Input = p.Dir
	case "delete":
		return true, "", false
	case "backspace":
		parent := filepath.Dir(p.Dir)
		if parent != p.Dir {
			p.Dir = parent
			p.Input = p.Dir
			p.Reload()
		}
	case ".":
		if p.Mode != PickerFile {
			return true, p.Dir, false
		}
	case " ":
		if p.Mode != PickerFile {
			if len(p.Entries) > 0 && p.Cursor >= 0 && p.Cursor < len(p.Entries) {
				e := p.Entries[p.Cursor]
				if e.IsDir && !e.IsParent {
					return true, e.Path, false
				}
				if !e.IsDir && p.Mode == PickerAny {
					return true, e.Path, false
				}
			}
			p.ErrMsg = p.tr("picker.hint_space_dir", "Cannot pick this row with Space: press . for current dir, or highlight a folder")
			return false, "", false
		}
	case "enter":
		if conf, sel := p.activateCursor(); conf {
			return true, sel, false
		}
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
	lcp := []rune(matches[0])
	for _, m := range matches[1:] {
		mr := []rune(m)
		i := 0
		for i < len(lcp) && i < len(mr) && strings.EqualFold(string(lcp[i]), string(mr[i])) {
			i++
		}
		lcp = lcp[:i]
	}
	if len(lcp) > len([]rune(p.Input)) {
		p.Input = string(lcp)
	}
}

// View renders the PathPicker centered over (width x height).
func (p *PathPicker) View(width, height int, th Theme, ascii bool) string {
	_, _, mw, mh, listH := p.geometry(width, height)
	innerW := mw - 4
	p.syncScroll(listH)

	pathLbl := p.tr("picker.path_label", "Path: ")
	dirLabel := lipgloss.NewStyle().Foreground(th.Muted).Render(pathLbl)
	lblW := lipgloss.Width(pathLbl)
	inputVal := p.Input
	if p.EditingInput {
		inputVal = InlineEditValue(inputVal, max(4, innerW-lblW), p.tr("input.enter_confirm", "Enter"))
	} else {
		inputVal = TailFit(p.Dir, max(4, innerW-lblW))
	}
	inputLine := dirLabel + lipgloss.NewStyle().Foreground(th.Text).Render(inputVal)
	divCh := "─"
	if ascii {
		divCh = "-"
	}
	div := lipgloss.NewStyle().Foreground(th.Dim).Render(strings.Repeat(divCh, innerW))

	var rows []string
	rows = append(rows, inputLine, div)

	pickTag := p.tr("picker.tag_pick", "[Pick]")
	pickFocusTag := p.tr("picker.tag_pick_focus", "[Space:Pick]")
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
		showPick := p.Mode != PickerFile && e.IsDir && !e.IsParent
		rowTag := pickTag
		if i == p.Cursor {
			rowTag = pickFocusTag
		}
		rowTagW := lipgloss.Width(rowTag)
		maxLabelW := innerW - 4
		if showPick {
			maxLabelW -= rowTagW + 2
		}
		label = Truncate(label, max(8, maxLabelW))
		var sty lipgloss.Style
		if e.IsDir {
			sty = lipgloss.NewStyle().Foreground(th.Accent).Bold(true)
		} else if e.Matches {
			sty = lipgloss.NewStyle().Foreground(th.Green)
		} else {
			sty = lipgloss.NewStyle().Foreground(th.Dim)
		}
		var ln string
		if i == p.Cursor {
			leftTxt := prefix + label
			if showPick {
				gap := max(1, innerW-lipgloss.Width(leftTxt)-rowTagW)
				leftTxt += strings.Repeat(" ", gap) + rowTag
			}
			ln = lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(PadRight(leftTxt, innerW))
		} else {
			ln = prefix + sty.Render(label)
			if showPick {
				gap := max(1, innerW-lipgloss.Width(prefix+label)-rowTagW)
				ln += strings.Repeat(" ", gap) + lipgloss.NewStyle().Foreground(th.Green).Render(rowTag)
			}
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

	segs := p.bottomSegments(th)
	hints := make([]string, len(segs))
	for i, seg := range segs {
		hints[i] = seg.text
	}
	rows = append(rows, lipgloss.NewStyle().Foreground(th.Muted).Render(SliceColumns(strings.Join(hints, "  "), 0, innerW)))

	meta := p.tr("picker.items_count", "{count} items", map[string]any{"count": len(p.Entries)})
	box := TitledBox(p.Title, meta, strings.Join(rows, "\n"), mw, mh, true, th, ascii)
	return CenterOverlay(box, width, height)
}
