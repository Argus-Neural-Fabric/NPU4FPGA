package workbench

import (
	"context"

	tea "github.com/charmbracelet/bubbletea"
)

// Translator abstracts localized string lookup so pkg/workbench stays decoupled from internal/i18n.
type Translator interface {
	T(key string, vars ...map[string]any) string
	TFallback(key, defaultLabel string, vars ...map[string]any) string
	Active() string
	SetLocale(code string) bool
	CycleLocale() string
}

// StepStatus reflects pipeline progress in the Flow Navigator.
type StepStatus int

const (
	StatusIdle StepStatus = iota
	StatusRunning
	StatusPass
	StatusWarn
	StatusFail
)

// ConsoleMode controls the height of the bottom collapsible log drawer.
type ConsoleMode int

const (
	ConsoleHidden ConsoleMode = iota
	ConsoleCollapsed
	ConsoleDocked
	ConsoleExpanded
)

// MenuItemSpec defines one dropdown menu entry.
type MenuItemSpec struct {
	Key     rune // MUST NOT be 'j' or 'k'
	Label   string
	Checked *bool
	Detail  string
	Run     func() tea.Cmd
}

// ContextMenuSpec defines an MS Office-style contextual accent menu contributed by the active page.
type ContextMenuSpec struct {
	Label string
	Key   rune // uppercase rune (e.g. 'X')
	Items []MenuItemSpec
}

// PaneMouseEvent carries a mouse event translated into pane-local coordinates.
type PaneMouseEvent struct {
	PaneID string
	LocalX int
	LocalY int
	W      int
	H      int
	Msg    tea.MouseMsg
}

// WorkbenchHost is the minimal API exposed by the shell to every PagePlugin.
type WorkbenchHost interface {
	Theme() Theme
	ASCIIMode() bool
	Loc() Translator
	Bus() *EventBus
	Width() int
	Height() int
	UITick() int
	Log(line string)
	SetError(msg string)
	SetStatus(i18nKey string)
	Navigate(pageID string)
	OpenPicker(title, initialPath string, mode PickerMode, exts []string, onPick func(string) tea.Cmd)
	BeginTask(pageID, stageKey string) (context.Context, uint64)
	UpdateProgress(pct int)
	FinishTask(pageID string, taskID uint64, err error, warn bool)
	CancelActiveTask()
	RefreshLayout()
	OpenCustomModal(id string)
	CloseModal()
}

// PagePlugin is the decoupled contract implemented by every page in an ANF SDK workbench app.
type PagePlugin interface {
	ID() string
	Title(loc Translator) string
	Status() StepStatus
	Init(host WorkbenchHost)
	Layout() (*SplitNode, map[string]bool)
	RenderPane(paneID string, w, h int, focused bool) string
	Actions() []ActionSpec
	ContextMenu() *ContextMenuSpec
	HasBlockingInput() bool
	HandleKey(msg tea.KeyMsg, focusedPane string) (bool, tea.Cmd)
	HandleMouse(ev PaneMouseEvent) tea.Cmd
	HandleModalMouse(msg tea.MouseMsg, w, h int) tea.Cmd
	HandleMsg(msg tea.Msg) tea.Cmd
	RenderModal(w, h int) string
}

// CustomModal allows host apps to plug in domain modals (e.g. Compatibility, About).
type CustomModal struct {
	ID          string
	HandleKey   func(msg tea.KeyMsg) (bool, tea.Cmd)
	HandleMouse func(msg tea.MouseMsg, w, h int) tea.Cmd
	Render      func(w, h int, th Theme, ascii bool) string
}
