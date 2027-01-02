package tui

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/compat"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/coreclient"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/i18n"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/project"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/pkg/workbench"
)

// Async backend messages routed via workbench to plugins.
type inspectDoneMsg struct {
	taskID uint64
	path   string
	info   map[string]any
	err    error
}

type compileEventMsg struct {
	taskID uint64
	ev     coreclient.CoreEvent
}

type quantEventMsg struct {
	taskID uint64
	ev     coreclient.CoreEvent
}

type compileDoneMsg struct {
	taskID uint64
	res    *coreclient.CoreEvent
	err    error
}

type analyzeDoneMsg struct {
	taskID    uint64
	bundleDir string
	res       map[string]any
	err       error
}

type verifyDoneMsg struct {
	taskID    uint64
	bundleDir string
	res       map[string]any
	err       error
}

type autoSaveDoneMsg struct {
	gen  uint64
	path string
	err  error
}

type shaCacheEntry struct {
	size    int64
	modTime time.Time
	sum     string
}

// CompilerSession holds shared domain state across all compiler workbench plugins.
type CompilerSession struct {
	Client           *coreclient.Client
	Schema           *coreclient.SchemaDocument
	TargetIdx        int
	Loc              *i18n.Bundle
	WorkDir          string
	IgnoreCompat     bool
	CompatBundleDir  string
	CompatHWManifest string
	CompatReport     *compat.Report

	ONNXPath           string
	RecentPaths        []string
	OutDir             string
	Params             map[string]any
	ModelInfo          map[string]any
	CompatIssues       []map[string]any
	Analysis           map[string]any
	VerifyRes          map[string]any
	CompileRes         map[string]any
	LatestQuantProfile string
	VerifyAfterCompile bool

	// Active Project state
	AutoSaveProject     bool
	ProjectDirty        bool
	ProjectInMemoryOnly bool
	ProjectDir          string
	ProjectName         string
	ProjectManifest     *project.Manifest
	ProjectCompat       *project.CompatEval
	Threads             int  // 0 = auto; 1..32 = explicit ANF_THREADS
	OOCParallel         bool // true (default) = ANF_OOC=1; false = ANF_OOC=0
	OOCMemMB            int  // 0 = default (512 MB); 64..8192 = explicit ANF_OOC_MEM_MB
	InspectedSHA256     string
	PendingAfterInspect     func() tea.Cmd
	CheckPrereqInspect      func(onContinue func() tea.Cmd) bool
	CheckInMemoryWriteGuard func(targetOut string) bool
	shaCache                map[string]shaCacheEntry
	autoSaveGen         uint64

	// Modal editing state for Compat modal
	CompatCursor int
	CompatEdit   bool
	CompatBuf    string

	// Modal editing state for CPU Threads & OOC modal
	ThreadsCursor int
	ThreadsEdit   bool
	ThreadsBuf    string
	OOCMemEdit    bool
	OOCMemBuf     string
}

func (s *CompilerSession) CurrentTarget() *coreclient.TargetSchema {
	if s.Schema == nil || len(s.Schema.Targets) == 0 {
		return nil
	}
	if s.TargetIdx < 0 || s.TargetIdx >= len(s.Schema.Targets) {
		s.TargetIdx = 0
	}
	return &s.Schema.Targets[s.TargetIdx]
}

func (s *CompilerSession) ResetParamsFromSchema() {
	s.Params = make(map[string]any)
	t := s.CurrentTarget()
	if t == nil {
		return
	}
	for _, p := range t.Params {
		s.Params[p.ID] = p.Default
	}
}

func (s *CompilerSession) EffectivePipeline() string {
	pipeline, _ := s.Params["pipeline"].(string)
	if pipeline == "auto" {
		pipeline, _ = s.ModelInfo["suggested_pipeline"].(string)
	}
	return pipeline
}

func (s *CompilerSession) VisibleParams() []coreclient.ParamSchema {
	t := s.CurrentTarget()
	if t == nil {
		return nil
	}
	detection := s.EffectivePipeline() == "detection"
	visible := make([]coreclient.ParamSchema, 0, len(t.Params))
	for _, p := range t.Params {
		detectionOnly := p.GroupKey == "group.detection" || p.ID == "compact_heads" ||
			p.ID == "opt_concat_fuse" || p.ID == "nms_threshold"
		if detectionOnly && !detection {
			continue
		}
		if p.ID == "nms_threshold" && s.Params["compact_heads"] != true {
			continue
		}
		visible = append(visible, p)
	}
	return visible
}

func (s *CompilerSession) CompileParams() map[string]any {
	params := make(map[string]any)
	for _, p := range s.VisibleParams() {
		params[p.ID] = s.Params[p.ID]
	}
	if s.VerifyAfterCompile {
		params["verify"] = true
	}
	return params
}

// CachedFileSHA256 returns the SHA-256 hex digest of path, reusing a cached value
// when (path, size, modTime) has not changed.
func (s *CompilerSession) CachedFileSHA256(path string) (string, error) {
	cleaned := coreclient.SanitizeInputPath(path)
	if cleaned == "" {
		return "", os.ErrNotExist
	}
	info, err := os.Stat(cleaned)
	if err != nil {
		return "", err
	}
	if s != nil {
		if s.shaCache == nil {
			s.shaCache = make(map[string]shaCacheEntry)
		}
		if ent, ok := s.shaCache[cleaned]; ok && ent.size == info.Size() && ent.modTime.Equal(info.ModTime()) && ent.sum != "" {
			return ent.sum, nil
		}
	}
	sum, err := project.FileSHA256(cleaned)
	if err != nil {
		return "", err
	}
	if s != nil {
		s.shaCache[cleaned] = shaCacheEntry{size: info.Size(), modTime: info.ModTime(), sum: sum}
	}
	return sum, nil
}

// MarkProjectDirty flags unsaved changes when a project is active and notifies Auto-Save listeners.
func (s *CompilerSession) MarkProjectDirty(host workbench.WorkbenchHost) {
	if s == nil || s.ProjectDir == "" {
		return
	}
	s.ProjectDirty = true
	if host != nil {
		host.Bus().Publish("project.dirty", s.ProjectDir)
	}
}

func (s *CompilerSession) SetONNXPath(p string) {
	cleaned := coreclient.SanitizeInputPath(p)
	if cleaned == "" {
		return
	}
	if cleaned != s.ONNXPath {
		s.ONNXPath = cleaned
		s.ModelInfo = nil
		s.CompatIssues = nil
		s.InspectedSHA256 = ""
	}
	out := []string{cleaned}
	for _, old := range s.RecentPaths {
		if old != cleaned && len(out) < 5 {
			out = append(out, old)
		}
	}
	s.RecentPaths = out
}

// ClearONNXPath clears the active ONNX model and derived inspection metadata.
func (s *CompilerSession) ClearONNXPath() {
	s.ONNXPath = ""
	s.ModelInfo = nil
	s.CompatIssues = nil
	s.InspectedSHA256 = ""
}

// FormatTargetLabel formats a target ID for human-readable display while preserving the raw ID.
func (s *CompilerSession) FormatTargetLabel(targetID string) string {
	id := strings.TrimSpace(targetID)
	if id == "" {
		return "-"
	}
	if id == "kv260" {
		return "K26 SOM (kv260)"
	}
	if s.Schema != nil {
		for _, t := range s.Schema.Targets {
			if t.ID == id && strings.TrimSpace(t.DisplayName) != "" {
				return t.DisplayName
			}
		}
	}
	return id
}

func (s *CompilerSession) SetOutDir(p string) {
	cleaned := coreclient.SanitizeInputPath(p)
	if cleaned == "" {
		return
	}
	follow := s.CompatBundleDir == "" || s.CompatBundleDir == s.OutDir
	s.OutDir = cleaned
	if follow {
		s.CompatBundleDir = cleaned
		s.RunCompatAnalysis()
	}
}

func (s *CompilerSession) RunCompatAnalysis() {
	corePath := ""
	if s.Client != nil {
		corePath = s.Client.CoreBin
	}
	rep := compat.Analyze(compat.AnalyzeInput{
		CoreBin:            corePath,
		Schema:             s.Schema,
		BundleDir:          s.CompatBundleDir,
		AllowPendingBundle: true,
		HWManifestPath:     s.CompatHWManifest,
		IgnoreCompat:       s.IgnoreCompat,
	})
	s.CompatReport = &rep
}

func (s *CompilerSession) ShortBase(p string) string {
	p = strings.TrimSpace(p)
	if p == "" {
		return "-"
	}
	return filepath.Base(p)
}

func (s *CompilerSession) CompatModal(host workbench.WorkbenchHost) workbench.CustomModal {
	commitCompatEdit := func() {
		if !s.CompatEdit {
			return
		}
		val := coreclient.SanitizeInputPath(s.CompatBuf)
		if s.CompatCursor == 0 {
			s.CompatBundleDir = val
		} else if s.CompatCursor == 1 {
			s.CompatHWManifest = val
		}
		s.CompatEdit = false
		s.CompatBuf = ""
		s.RunCompatAnalysis()
	}
	return workbench.CustomModal{
		ID: "compat",
		HandleMouse: func(msg tea.MouseMsg, w, h int) tea.Cmd {
			mw := minInt(82, maxInt(50, w-6))
			mh := minInt(26, maxInt(16, h-4))
			mx := maxInt(0, (w-mw)/2)
			my := maxInt(0, (h-mh)/2)
			if msg.Action == tea.MouseActionPress && (msg.Button == tea.MouseButtonWheelUp || msg.Button == tea.MouseButtonWheelDown) {
				s.CompatEdit = false
				s.CompatBuf = ""
				if msg.Button == tea.MouseButtonWheelUp && s.CompatCursor > 0 {
					s.CompatCursor--
				} else if msg.Button == tea.MouseButtonWheelDown && s.CompatCursor < 3 {
					s.CompatCursor++
				}
				return nil
			}
			if msg.Action != tea.MouseActionPress || msg.Button != tea.MouseButtonLeft {
				return nil
			}
			if msg.X < mx || msg.X >= mx+mw || msg.Y < my || msg.Y >= my+mh {
				s.CompatEdit = false
				s.CompatBuf = ""
				host.CloseModal()
				return nil
			}
			localY := msg.Y - my
			localX := msg.X - mx
			if localY == 0 && localX >= mw-9 {
				s.CompatEdit = false
				s.CompatBuf = ""
				host.CloseModal()
				return nil
			}
			row := localY - 1
			if row >= 0 && row <= 3 {
				if s.CompatEdit && row == s.CompatCursor {
					return nil
				}
				if s.CompatEdit && row != s.CompatCursor {
					commitCompatEdit()
				}
				s.CompatEdit = false
				s.CompatBuf = ""
				s.CompatCursor = row
				switch row {
				case 0:
					s.CompatEdit = true
					s.CompatBuf = s.CompatBundleDir
				case 1:
					s.CompatEdit = true
					s.CompatBuf = s.CompatHWManifest
				case 2:
					s.IgnoreCompat = !s.IgnoreCompat
					s.RunCompatAnalysis()
				case 3:
					s.RunCompatAnalysis()
				}
			}
			return nil
		},
		HandleKey: func(msg tea.KeyMsg) (bool, tea.Cmd) {
			key := msg.String()
			if s.CompatEdit {
				switch key {
				case "esc":
					s.CompatEdit = false
					s.CompatBuf = ""
				case "enter":
					commitCompatEdit()
				case "backspace":
					r := []rune(s.CompatBuf)
					if len(r) > 0 {
						s.CompatBuf = string(r[:len(r)-1])
					}
				default:
					for _, r := range msg.Runes {
						if isPrintableInputRune(r) {
							s.CompatBuf += string(r)
						}
					}
				}
				return true, nil
			}
			switch key {
			case "esc", "q":
				host.CloseModal()
			case "up", "k":
				if s.CompatCursor > 0 {
					s.CompatCursor--
				}
			case "down", "j":
				if s.CompatCursor < 3 {
					s.CompatCursor++
				}
			case "i":
				s.IgnoreCompat = !s.IgnoreCompat
				s.RunCompatAnalysis()
			case "r":
				s.RunCompatAnalysis()
			case "delete", "backspace":
				if s.CompatCursor == 0 {
					s.CompatBundleDir = ""
					s.RunCompatAnalysis()
				} else if s.CompatCursor == 1 {
					s.CompatHWManifest = ""
					s.RunCompatAnalysis()
				}
			case "enter", " ":
				switch s.CompatCursor {
				case 0:
					s.CompatEdit = true
					s.CompatBuf = s.CompatBundleDir
				case 1:
					s.CompatEdit = true
					s.CompatBuf = s.CompatHWManifest
				case 2:
					s.IgnoreCompat = !s.IgnoreCompat
					s.RunCompatAnalysis()
				case 3:
					s.RunCompatAnalysis()
				}
			}
			return true, nil
		},
		Render: func(w, h int, th workbench.Theme, ascii bool) string {
			mw := minInt(82, maxInt(50, w-6))
			mh := minInt(26, maxInt(16, h-4))
			innerW := mw - 4
			valAvail := maxInt(6, innerW-(2+22+3))
			row := func(idx int, label, val string) string {
				ptr := "  "
				if s.CompatCursor == idx {
					ptr = "▸ "
				}
				if s.CompatCursor == idx && s.CompatEdit && (idx == 0 || idx == 1) {
					val = workbench.InlineEditValue(s.CompatBuf, valAvail, s.Loc.T("input.enter_confirm"))
				} else if (idx == 0 || idx == 1) && val != "-" {
					val = workbench.TailFit(val, valAvail)
				}
				txt := ptr + workbench.PadRight(label, 22) + " : " + val
				if s.CompatCursor == idx {
					return lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(workbench.PadRight(workbench.Truncate(txt, innerW), innerW))
				}
				return workbench.Truncate(txt, innerW)
			}
			ign := s.Loc.T("label.off")
			if s.IgnoreCompat {
				ign = fg(th.Amber, true).Render(s.Loc.T("label.on"))
			}
			divCh := "─"
			if ascii {
				divCh = "-"
			}
			lines := []string{
				row(0, s.Loc.T("label.bundle_dir"), valueOrDash(s.CompatBundleDir)),
				row(1, s.Loc.T("label.hw_manifest"), valueOrDash(s.CompatHWManifest)),
				row(2, s.Loc.T("label.ignore_compat"), ign),
				row(3, workbench.Mnemonic(s.Loc.T("btn.run_compat"), 'r', th, s.CompatCursor == 3), "⏎"),
				fg(th.Dim, false).Render(strings.Repeat(divCh, innerW)),
			}
			if s.CompatReport == nil || len(s.CompatReport.Items) == 0 {
				lines = append(lines, fg(th.Muted, false).Render(s.Loc.T("compat.sys_pending")))
			} else {
				for _, it := range s.CompatReport.Items {
					var badge string
					switch it.Status {
					case compat.StatusPending:
						badge = fg(th.Dim, false).Render("[PEND]")
					case compat.StatusFail:
						badge = fg(th.Red, true).Render("[FAIL]")
					case compat.StatusWarn:
						badge = fg(th.Amber, true).Render("[WARN]")
					default:
						badge = fg(th.Green, true).Render("[PASS]")
					}
					if it.Overridden {
						badge = fg(th.Amber, true).Render("[WARN*]")
					}
					lines = append(lines, fmt.Sprintf(" %s %s  %s → %s", badge, s.Loc.T(it.TitleKey), it.Actual, it.Expected))
					if it.SuggestionKey != "" && it.Status != compat.StatusPass {
						lines = append(lines, fg(th.Muted, false).Render("        → "+s.Loc.T(it.SuggestionKey)))
					}
				}
			}
			box := workbench.TitledBox(s.Loc.T("compat.title"), "Esc", strings.Join(lines, "\n"), mw, mh, true, th, ascii)
			return workbench.CenterOverlay(box, w, h)
		},
	}
}

func (s *CompilerSession) AboutModal(host workbench.WorkbenchHost) workbench.CustomModal {
	return workbench.CustomModal{
		ID: "about",
		HandleMouse: func(msg tea.MouseMsg, w, h int) tea.Cmd {
			if msg.Action == tea.MouseActionPress && msg.Button == tea.MouseButtonLeft {
				host.CloseModal()
			}
			return nil
		},
		HandleKey: func(msg tea.KeyMsg) (bool, tea.Cmd) {
			if msg.String() == "esc" || msg.String() == "enter" || msg.String() == "q" || msg.String() == " " {
				host.CloseModal()
			}
			return true, nil
		},
		Render: func(w, h int, th workbench.Theme, ascii bool) string {
			mw := minInt(64, maxInt(42, w-8))
			coreVer, coreSchema, bundleSchema, isaName := "-", "-", "-", fmt.Sprintf("ANF-ISA-v%d.%d", compat.ISAMajor, compat.ISAMinorMin)
			if s.Schema != nil {
				if s.Schema.CoreVersion != "" {
					coreVer = "v" + s.Schema.CoreVersion
				}
				coreSchema = fmt.Sprintf("v%d", s.Schema.SchemaVersion)
				if s.Schema.BundleSchemaVersion > 0 {
					bundleSchema = fmt.Sprintf("v%d", s.Schema.BundleSchemaVersion)
				}
				if s.Schema.ISA != "" {
					isaName = s.Schema.ISA
				}
			}
			coreBin := "-"
			if s.Client != nil && s.Client.CoreBin != "" {
				coreBin = s.Client.CoreBin
			}
			lines := []string{
				fg(th.Accent, true).Render("NPU4FPGA — ANF Compiler Workbench"),
				fg(th.Muted, false).Render(s.Loc.T("app.subtitle")),
				"",
				fmt.Sprintf("  Frontend : v%s (git=%s)", compat.FrontendVersion, compat.GitCommit),
				fmt.Sprintf("  Core     : %s (%s)", coreVer, coreBin),
				fmt.Sprintf("  Schema   : Core %s / Bundle %s", coreSchema, bundleSchema),
				fmt.Sprintf("  HW ABI   : v%s .. v%s", compat.HWAbiMin, compat.HWAbiMax),
				fmt.Sprintf("  ISA      : %s", isaName),
				fmt.Sprintf("  Runtime  : %s/%s (%s)", runtime.GOOS, runtime.GOARCH, runtime.Version()),
				"  License  : Apache-2.0 · THIRD_PARTY_NOTICES",
				"",
				fg(th.Dim, false).Render("Esc / Enter"),
			}
			box := workbench.TitledBox(s.Loc.T("menu.item.about"), "Esc", strings.Join(lines, "\n"), mw, len(lines)+2, true, th, ascii)
			return workbench.CenterOverlay(box, w, h)
		},
	}
}

func threadsModalSize(w, h int) (mw, mh int) {
	mw = minInt(70, maxInt(50, w-6))
	mh = 15 // 13 body lines + 2 border rows
	if mh > h-2 {
		mh = maxInt(10, h-2)
	}
	return mw, mh
}

// AutoThreadsCap mirrors the native core automatic thread ceiling:
// reserve 2 logical cores of system headroom and cap at 16.
func AutoThreadsCap(hw int) int {
	if hw <= 2 {
		return 1
	}
	n := hw - 2
	if n > 16 {
		n = 16
	}
	return n
}

// ThreadsModal returns a floating selector modal for CPU worker threads, OOC mode, and OOC memory cap.
func (s *CompilerSession) ThreadsModal(host workbench.WorkbenchHost) workbench.CustomModal {
	presets := []int{0, 1, 2, 4, 8, 16}
	const itemCount = 10 // 0..5 presets, 6 custom threads, 7 OOC toggle, 8 OOC mem cap, 9 done

	syncClient := func() {
		if s.Client != nil {
			s.Client.Threads = s.Threads
			s.Client.ThreadsSet = s.Threads > 0
			s.Client.OOCDisabled = !s.OOCParallel
			s.Client.OOCSet = true
			s.Client.OOCMemMB = s.OOCMemMB
			s.Client.OOCMemSet = s.OOCMemMB > 0
		}
	}
	applyThreads := func(n int) {
		if n < 0 {
			n = 0
		}
		if n > 32 {
			n = 32
		}
		s.Threads = n
		syncClient()
		if n <= 0 {
			hw := runtime.NumCPU()
			host.Log("CPU threads set to auto (up to " + strconv.Itoa(AutoThreadsCap(hw)) + " of " + strconv.Itoa(hw) + " logical cores)")
		} else {
			host.Log("CPU threads set to " + strconv.Itoa(n))
		}
	}
	applyOOCMem := func(mb int) {
		if mb != 0 && (mb < 64 || mb > 8192) {
			return
		}
		s.OOCMemMB = mb
		syncClient()
		if mb == 0 {
			host.Log("OOC memory cap set to default (512 MB)")
		} else {
			host.Log("OOC memory cap set to " + strconv.Itoa(mb) + " MB")
		}
	}
	toggleOOC := func() {
		s.OOCParallel = !s.OOCParallel
		syncClient()
		if s.OOCParallel {
			host.Log("OOC multi-core parallelism: ON")
		} else {
			host.Log("OOC multi-core parallelism: OFF (low-RAM reference mode)")
		}
	}
	commitThreadsEdit := func() {
		if !s.ThreadsEdit {
			return
		}
		raw := strings.TrimSpace(s.ThreadsBuf)
		if raw == "0" {
			applyThreads(0)
		} else if n, err := strconv.Atoi(raw); err == nil && n >= 1 && n <= 32 {
			applyThreads(n)
		}
		s.ThreadsEdit = false
		s.ThreadsBuf = ""
	}
	commitOOCMemEdit := func() {
		if !s.OOCMemEdit {
			return
		}
		raw := strings.TrimSpace(s.OOCMemBuf)
		if raw == "0" {
			applyOOCMem(0)
		} else if mb, err := strconv.Atoi(raw); err == nil && mb >= 64 && mb <= 8192 {
			applyOOCMem(mb)
		}
		s.OOCMemEdit = false
		s.OOCMemBuf = ""
	}
	activateItem := func(idx int) {
		if idx >= 0 && idx < len(presets) {
			commitOOCMemEdit()
			s.ThreadsEdit = false
			s.ThreadsBuf = ""
			s.ThreadsCursor = idx
			applyThreads(presets[idx])
			return
		}
		if idx == 6 {
			if s.OOCMemEdit {
				commitOOCMemEdit()
			}
			if !s.ThreadsEdit {
				s.ThreadsCursor = idx
				s.ThreadsEdit = true
				s.ThreadsBuf = ""
			}
			return
		}
		if idx == 7 {
			commitThreadsEdit()
			commitOOCMemEdit()
			s.ThreadsCursor = idx
			toggleOOC()
			return
		}
		if idx == 8 {
			commitThreadsEdit()
			if !s.OOCMemEdit {
				s.ThreadsCursor = idx
				s.OOCMemEdit = true
				s.OOCMemBuf = ""
			}
			return
		}
		if idx == 9 {
			commitThreadsEdit()
			commitOOCMemEdit()
			s.ThreadsCursor = idx
			host.CloseModal()
		}
	}

	return workbench.CustomModal{
		ID: "threads",
		HandleMouse: func(msg tea.MouseMsg, w, h int) tea.Cmd {
			switch msg.Button {
			case tea.MouseButtonWheelUp:
				if !s.ThreadsEdit && !s.OOCMemEdit && s.ThreadsCursor > 0 {
					s.ThreadsCursor--
				}
				return nil
			case tea.MouseButtonWheelDown:
				if !s.ThreadsEdit && !s.OOCMemEdit && s.ThreadsCursor < itemCount-1 {
					s.ThreadsCursor++
				}
				return nil
			}
			if msg.Action != tea.MouseActionPress || msg.Button != tea.MouseButtonLeft {
				return nil
			}
			mw, mh := threadsModalSize(w, h)
			mx, my := workbench.CenterBounds(w, h, mw, mh)
			// Click outside closes modal
			if msg.X < mx || msg.X >= mx+mw || msg.Y < my || msg.Y >= my+mh {
				s.ThreadsEdit = false
				s.OOCMemEdit = false
				host.CloseModal()
				return nil
			}
			// Top-right Esc label on border row
			if msg.Y == my && msg.X >= mx+mw-7 {
				s.ThreadsEdit = false
				s.OOCMemEdit = false
				host.CloseModal()
				return nil
			}
			relY := msg.Y - (my + 1)
			switch {
			case relY >= 0 && relY <= 5:
				activateItem(relY)
			case relY == 6:
				activateItem(6)
			case relY == 8:
				activateItem(7)
			case relY == 9:
				activateItem(8)
			case relY == 11:
				activateItem(9)
			}
			return nil
		},
		HandleKey: func(msg tea.KeyMsg) (bool, tea.Cmd) {
			if s.ThreadsEdit {
				switch msg.Type {
				case tea.KeyEsc:
					s.ThreadsEdit = false
					return true, nil
				case tea.KeyEnter:
					commitThreadsEdit()
					return true, nil
				case tea.KeyBackspace, tea.KeyDelete:
					if len(s.ThreadsBuf) > 0 {
						s.ThreadsBuf = s.ThreadsBuf[:len(s.ThreadsBuf)-1]
					}
					return true, nil
				case tea.KeyRunes:
					for _, r := range msg.Runes {
						if r >= '0' && r <= '9' && len(s.ThreadsBuf) < 2 {
							s.ThreadsBuf += string(r)
						}
					}
					return true, nil
				}
				return true, nil
			}
			if s.OOCMemEdit {
				switch msg.Type {
				case tea.KeyEsc:
					s.OOCMemEdit = false
					return true, nil
				case tea.KeyEnter:
					commitOOCMemEdit()
					return true, nil
				case tea.KeyBackspace, tea.KeyDelete:
					if len(s.OOCMemBuf) > 0 {
						s.OOCMemBuf = s.OOCMemBuf[:len(s.OOCMemBuf)-1]
					}
					return true, nil
				case tea.KeyRunes:
					for _, r := range msg.Runes {
						if r >= '0' && r <= '9' && len(s.OOCMemBuf) < 4 {
							s.OOCMemBuf += string(r)
						}
					}
					return true, nil
				}
				return true, nil
			}
			switch msg.String() {
			case "esc", "q":
				host.CloseModal()
			case "up", "k":
				if s.ThreadsCursor > 0 {
					s.ThreadsCursor--
				}
			case "down", "j":
				if s.ThreadsCursor < itemCount-1 {
					s.ThreadsCursor++
				}
			case "enter", " ":
				activateItem(s.ThreadsCursor)
			case "o":
				toggleOOC()
			}
			return true, nil
		},
		Render: func(w, h int, th workbench.Theme, ascii bool) string {
			mw, mh := threadsModalSize(w, h)
			innerW := mw - 4
			selMark := func(active bool) string {
				if active {
					return "●"
				}
				return "○"
			}
			styleRow := func(idx int, text string, active bool) string {
				prefix := "  "
				if s.ThreadsCursor == idx {
					prefix = "▸ "
				}
				line := workbench.PadRight(workbench.Truncate(prefix+text, innerW), innerW)
				if s.ThreadsCursor == idx {
					return lipgloss.NewStyle().Background(th.SelectionBg).Foreground(th.SelectionFg).Bold(true).Render(line)
				}
				if active {
					return fg(th.Accent, true).Render(line)
				}
				return fg(th.Text, false).Render(line)
			}

			lines := make([]string, 0, 13)
			for i, p := range presets {
				isAct := (s.Threads == p) || (p == 0 && s.Threads <= 0)
				label := s.Loc.T("cpu.cores", map[string]any{"n": p})
				if p == 0 {
					hw := runtime.NumCPU()
					label = s.Loc.T("cpu.auto", map[string]any{"cap": AutoThreadsCap(hw), "total": hw})
				}
				lines = append(lines, styleRow(i, selMark(isAct)+" "+label, isAct))
			}

			customActive := s.Threads > 0 && s.Threads != 1 && s.Threads != 2 && s.Threads != 4 && s.Threads != 8 && s.Threads != 16
			customVal := "-"
			if s.ThreadsEdit {
				customVal = s.ThreadsBuf + "▏"
			} else if customActive {
				customVal = strconv.Itoa(s.Threads)
			}
			customText := fmt.Sprintf("%s %s : %s", selMark(customActive), s.Loc.T("cpu.custom_label"), customVal)
			if s.ThreadsEdit {
				customText += "  (" + s.Loc.T("cpu.custom_hint") + ")"
			}
			lines = append(lines, styleRow(6, customText, customActive))

			sepChar := "─"
			if ascii {
				sepChar = "-"
			}
			lines = append(lines, fg(th.Border, false).Render(strings.Repeat(sepChar, innerW)))

			oocState := s.Loc.T("cpu.ooc_state_off")
			if s.OOCParallel {
				oocState = s.Loc.T("cpu.ooc_state_on")
			}
			oocLine := fmt.Sprintf("%s : %s", s.Loc.T("cpu.ooc_label"), oocState)
			lines = append(lines, styleRow(7, oocLine, s.OOCParallel))

			memVal := s.Loc.T("cpu.ooc_mem_default")
			if s.OOCMemEdit {
				memVal = s.OOCMemBuf + "▏  (" + s.Loc.T("cpu.ooc_mem_hint") + ")"
			} else if s.OOCMemMB >= 64 && s.OOCMemMB <= 8192 {
				memVal = s.Loc.T("cpu.ooc_mem_mb", map[string]any{"n": s.OOCMemMB})
			}
			memLine := fmt.Sprintf("%s : %s", s.Loc.T("cpu.ooc_mem_label"), memVal)
			lines = append(lines, styleRow(8, memLine, s.OOCMemMB >= 64))

			lines = append(lines, fg(th.Dim, false).Render(workbench.Truncate("  "+s.Loc.T("cpu.ooc_desc"), innerW)))

			doneText := "[✓ " + s.Loc.T("cpu.btn_done") + "]"
			lines = append(lines, styleRow(9, doneText, false))
			lines = append(lines, fg(th.Dim, false).Render(workbench.Truncate("  "+s.Loc.T("cpu.modal_hint"), innerW)))

			box := workbench.TitledBox(s.Loc.T("cpu.modal_title"), "Esc", strings.Join(lines, "\n"), mw, mh, true, th, ascii)
			return workbench.CenterOverlay(box, w, h)
		},
	}
}

func waitNextEvent(ch <-chan coreclient.CoreEvent, taskID uint64) tea.Cmd {
	return func() tea.Msg {
		ev, ok := <-ch
		if !ok {
			return nil
		}
		return compileEventMsg{taskID: taskID, ev: ev}
	}
}

func waitNextQuantEvent(ch <-chan coreclient.CoreEvent, taskID uint64) tea.Cmd {
	return func() tea.Msg {
		ev, ok := <-ch
		if !ok {
			return nil
		}
		return quantEventMsg{taskID: taskID, ev: ev}
	}
}

func fg(col lipgloss.Color, bold bool) lipgloss.Style {
	st := lipgloss.NewStyle().Foreground(col)
	if bold {
		st = st.Bold(true)
	}
	return st
}

func isPrintableInputRune(r rune) bool {
	if r < 0x20 || r == 0x7f {
		return false
	}
	if r == '\ufeff' || r == '\u200e' || r == '\u200f' ||
		(r >= '\u202a' && r <= '\u202e') || (r >= '\u2066' && r <= '\u2069') {
		return false
	}
	return true
}

func asMap(v any) map[string]any {
	if mp, ok := v.(map[string]any); ok {
		return mp
	}
	return nil
}

func asNum(v any) float64 {
	if f, ok := v.(float64); ok {
		return f
	}
	if i, ok := v.(int); ok {
		return float64(i)
	}
	if i64, ok := v.(int64); ok {
		return float64(i64)
	}
	return 0
}

func asStr(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	if v == nil {
		return ""
	}
	return fmt.Sprint(v)
}

func extractIssues(v any) []map[string]any {
	if arr, ok := v.([]map[string]any); ok {
		return arr
	}
	raw, ok := v.([]any)
	if !ok {
		return nil
	}
	out := make([]map[string]any, 0, len(raw))
	for _, item := range raw {
		if mp, ok := item.(map[string]any); ok {
			out = append(out, mp)
		}
	}
	return out
}

func valueOrDash(s string) string {
	if strings.TrimSpace(s) == "" {
		return "-"
	}
	return s
}

func cycleString(cur string, choices []string) string {
	for i, c := range choices {
		if c == cur {
			return choices[(i+1)%len(choices)]
		}
	}
	return choices[0]
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
