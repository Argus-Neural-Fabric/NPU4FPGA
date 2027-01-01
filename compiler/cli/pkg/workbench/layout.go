package workbench

import (
	"math"
	"strings"

	"github.com/charmbracelet/lipgloss"
)

// SplitAxis defines how a SplitNode partitions its bounds.
type SplitAxis int

const (
	SplitNone       SplitAxis = iota
	SplitHorizontal           // A on left, B on right
	SplitVertical             // A on top, B on bottom
)

// Rect represents a rectangular terminal region in cell coordinates.
type Rect struct {
	X, Y, W, H int
}

// Contains reports whether (x, y) lies inside r.
func (r Rect) Contains(x, y int) bool {
	return x >= r.X && x < r.X+r.W && y >= r.Y && y < r.Y+r.H
}

// DividerRect describes a 1-cell draggable separator between two sibling subtrees.
type DividerRect struct {
	NodeID string
	Axis   SplitAxis
	X, Y   int
	W, H   int
}

// Contains reports whether (x, y) lies on the divider.
func (d DividerRect) Contains(x, y int) bool {
	return x >= d.X && x < d.X+d.W && y >= d.Y && y < d.Y+d.H
}

// SplitNode is a binary tiling tree node for adaptive, resizable pane layouts.
type SplitNode struct {
	ID      string
	Axis    SplitAxis
	Ratio   float64 // [0.18, 0.82]
	Default float64
	PaneID  string
	FixedA  int // optional fixed height/width in cells for A (0 = use Ratio)
	A, B    *SplitNode
}

// Leaf constructs a leaf pane node.
func Leaf(paneID string) *SplitNode {
	return &SplitNode{Axis: SplitNone, PaneID: paneID}
}

// HSplit constructs a left/right split node.
func HSplit(id string, ratio float64, left, right *SplitNode) *SplitNode {
	return &SplitNode{ID: id, Axis: SplitHorizontal, Ratio: ratio, Default: ratio, A: left, B: right}
}

// VSplit constructs a top/bottom split node.
func VSplit(id string, ratio float64, top, bottom *SplitNode) *SplitNode {
	return &SplitNode{ID: id, Axis: SplitVertical, Ratio: ratio, Default: ratio, A: top, B: bottom}
}

// VFixed constructs a vertical split where child A occupies a fixed number of rows.
func VFixed(id string, rowsA int, top, bottom *SplitNode) *SplitNode {
	return &SplitNode{ID: id, Axis: SplitVertical, FixedA: rowsA, A: top, B: bottom}
}

func (n *SplitNode) hasVisible(visible map[string]bool) bool {
	if n == nil {
		return false
	}
	if n.Axis == SplitNone {
		if visible == nil {
			return true
		}
		v, ok := visible[n.PaneID]
		return !ok || v
	}
	return n.A.hasVisible(visible) || n.B.hasVisible(visible)
}

func clampRatio(r float64) float64 {
	if r < 0.18 {
		return 0.18
	}
	if r > 0.82 {
		return 0.82
	}
	return r
}

// Compute resolves the visible leaf Rects and draggable DividerRects within bounds.
func (n *SplitNode) Compute(bounds Rect, visible map[string]bool) (map[string]Rect, []DividerRect) {
	panes := make(map[string]Rect)
	var dividers []DividerRect
	if n == nil || bounds.W <= 0 || bounds.H <= 0 {
		return panes, dividers
	}
	n.computeInto(bounds, visible, panes, &dividers)
	return panes, dividers
}

func (n *SplitNode) computeInto(b Rect, visible map[string]bool, panes map[string]Rect, divs *[]DividerRect) {
	if n == nil || b.W <= 0 || b.H <= 0 {
		return
	}
	if n.Axis == SplitNone {
		if n.hasVisible(visible) {
			panes[n.PaneID] = b
		}
		return
	}
	visA := n.A.hasVisible(visible)
	visB := n.B.hasVisible(visible)
	if visA && !visB {
		n.A.computeInto(b, visible, panes, divs)
		return
	}
	if !visA && visB {
		n.B.computeInto(b, visible, panes, divs)
		return
	}
	if !visA && !visB {
		return
	}

	if n.Axis == SplitHorizontal {
		if b.W < 18 {
			n.A.computeInto(b, visible, panes, divs)
			return
		}
		ratio := clampRatio(n.Ratio)
		wA := int(math.Round(float64(b.W-1) * ratio))
		if n.FixedA > 0 {
			wA = n.FixedA
		}
		if wA < 8 {
			wA = 8
		}
		if wA > b.W-9 {
			wA = b.W - 9
		}
		wB := b.W - wA - 1
		rA := Rect{X: b.X, Y: b.Y, W: wA, H: b.H}
		rB := Rect{X: b.X + wA + 1, Y: b.Y, W: wB, H: b.H}
		if n.FixedA == 0 {
			*divs = append(*divs, DividerRect{
				NodeID: n.ID, Axis: SplitHorizontal,
				X: b.X + wA, Y: b.Y, W: 1, H: b.H,
			})
		}
		n.A.computeInto(rA, visible, panes, divs)
		n.B.computeInto(rB, visible, panes, divs)
		return
	}

	// SplitVertical
	if b.H < 7 {
		n.A.computeInto(b, visible, panes, divs)
		return
	}
	if n.FixedA > 0 {
		hA := n.FixedA
		if hA < 3 {
			hA = 3
		}
		if hA > b.H-3 {
			hA = b.H - 3
		}
		rA := Rect{X: b.X, Y: b.Y, W: b.W, H: hA}
		rB := Rect{X: b.X, Y: b.Y + hA, W: b.W, H: b.H - hA}
		n.A.computeInto(rA, visible, panes, divs)
		n.B.computeInto(rB, visible, panes, divs)
		return
	}
	ratio := clampRatio(n.Ratio)
	hA := int(math.Round(float64(b.H-1) * ratio))
	if hA < 4 {
		hA = 4
	}
	if hA > b.H-5 {
		hA = b.H - 5
	}
	hB := b.H - hA - 1
	rA := Rect{X: b.X, Y: b.Y, W: b.W, H: hA}
	rB := Rect{X: b.X, Y: b.Y + hA + 1, W: b.W, H: hB}
	*divs = append(*divs, DividerRect{
		NodeID: n.ID, Axis: SplitVertical,
		X: b.X, Y: b.Y + hA, W: b.W, H: 1,
	})
	n.A.computeInto(rA, visible, panes, divs)
	n.B.computeInto(rB, visible, panes, divs)
}

// FindNode returns the split node with the given ID.
func (n *SplitNode) FindNode(id string) *SplitNode {
	if n == nil || id == "" {
		return nil
	}
	if n.ID == id {
		return n
	}
	if found := n.A.FindNode(id); found != nil {
		return found
	}
	return n.B.FindNode(id)
}

// AdjustRatio nudges the ratio of split node id by delta.
func (n *SplitNode) AdjustRatio(id string, delta float64) bool {
	nd := n.FindNode(id)
	if nd == nil || nd.Axis == SplitNone || nd.FixedA > 0 {
		return false
	}
	nd.Ratio = clampRatio(nd.Ratio + delta)
	return true
}

// ResetNode restores split node id to its default ratio.
func (n *SplitNode) ResetNode(id string) bool {
	nd := n.FindNode(id)
	if nd == nil || nd.Axis == SplitNone || nd.FixedA > 0 || nd.Default <= 0 {
		return false
	}
	nd.Ratio = nd.Default
	return true
}

// ResetRatios restores all split nodes in the tree to their default ratios.
func (n *SplitNode) ResetRatios() {
	if n == nil || n.Axis == SplitNone {
		return
	}
	if n.FixedA == 0 && n.Default > 0 {
		n.Ratio = n.Default
	}
	n.A.ResetRatios()
	n.B.ResetRatios()
}

// SetRatioFromCoord updates split node id's ratio from a mouse coordinate within bounds.
func (n *SplitNode) SetRatioFromCoord(id string, coord int, bounds Rect, visible map[string]bool) bool {
	if n == nil {
		return false
	}
	nodeRect := n.nodeBounds(id, bounds, visible)
	nd := n.FindNode(id)
	if nd == nil || nd.Axis == SplitNone || nd.FixedA > 0 {
		return false
	}
	if nd.Axis == SplitHorizontal && nodeRect.W > 2 {
		nd.Ratio = clampRatio(float64(coord-nodeRect.X) / float64(nodeRect.W-1))
		return true
	}
	if nd.Axis == SplitVertical && nodeRect.H > 2 {
		nd.Ratio = clampRatio(float64(coord-nodeRect.Y) / float64(nodeRect.H-1))
		return true
	}
	return false
}

func (n *SplitNode) nodeBounds(targetID string, b Rect, visible map[string]bool) Rect {
	if n == nil || n.Axis == SplitNone {
		return Rect{}
	}
	if n.ID == targetID {
		return b
	}
	visA := n.A.hasVisible(visible)
	visB := n.B.hasVisible(visible)
	if visA && !visB {
		return n.A.nodeBounds(targetID, b, visible)
	}
	if !visA && visB {
		return n.B.nodeBounds(targetID, b, visible)
	}
	if n.Axis == SplitHorizontal {
		if b.W < 18 {
			return n.A.nodeBounds(targetID, b, visible)
		}
		ratio := clampRatio(n.Ratio)
		wA := int(math.Round(float64(b.W-1) * ratio))
		if n.FixedA > 0 {
			wA = n.FixedA
		}
		wA = max(8, min(b.W-9, wA))
		if r := n.A.nodeBounds(targetID, Rect{b.X, b.Y, wA, b.H}, visible); r.W > 0 {
			return r
		}
		return n.B.nodeBounds(targetID, Rect{b.X + wA + 1, b.Y, b.W - wA - 1, b.H}, visible)
	}
	if b.H < 7 {
		return n.A.nodeBounds(targetID, b, visible)
	}
	if n.FixedA > 0 {
		hA := max(3, min(b.H-3, n.FixedA))
		if r := n.A.nodeBounds(targetID, Rect{b.X, b.Y, b.W, hA}, visible); r.H > 0 {
			return r
		}
		return n.B.nodeBounds(targetID, Rect{b.X, b.Y + hA, b.W, b.H - hA}, visible)
	}
	ratio := clampRatio(n.Ratio)
	hA := max(4, min(b.H-5, int(math.Round(float64(b.H-1)*ratio))))
	if r := n.A.nodeBounds(targetID, Rect{b.X, b.Y, b.W, hA}, visible); r.H > 0 {
		return r
	}
	return n.B.nodeBounds(targetID, Rect{b.X, b.Y + hA + 1, b.W, b.H - hA - 1}, visible)
}

func (n *SplitNode) containsPane(paneID string) bool {
	if n == nil {
		return false
	}
	if n.Axis == SplitNone {
		return n.PaneID == paneID
	}
	return n.A.containsPane(paneID) || n.B.containsPane(paneID)
}

// ResizeFocused adjusts the nearest ancestor split matching axis that contains paneID.
func (n *SplitNode) ResizeFocused(paneID string, axis SplitAxis, delta float64) bool {
	var best *SplitNode
	var walk func(cur *SplitNode)
	walk = func(cur *SplitNode) {
		if cur == nil || cur.Axis == SplitNone {
			return
		}
		if cur.Axis == axis && cur.FixedA == 0 && cur.containsPane(paneID) {
			best = cur
		}
		walk(cur.A)
		walk(cur.B)
	}
	walk(n)
	if best == nil {
		return false
	}
	if best.A.containsPane(paneID) {
		best.Ratio = clampRatio(best.Ratio + delta)
	} else {
		best.Ratio = clampRatio(best.Ratio - delta)
	}
	return true
}

// LeafOrder returns visible leaf pane IDs in visual order (left->right, top->bottom).
func (n *SplitNode) LeafOrder(visible map[string]bool) []string {
	var out []string
	var walk func(cur *SplitNode)
	walk = func(cur *SplitNode) {
		if cur == nil {
			return
		}
		if cur.Axis == SplitNone {
			if cur.hasVisible(visible) {
				out = append(out, cur.PaneID)
			}
			return
		}
		walk(cur.A)
		walk(cur.B)
	}
	walk(n)
	return out
}

// Compose renders every visible leaf into an exact (bounds.W x bounds.H) frame without reflow.
func (n *SplitNode) Compose(bounds Rect, visible map[string]bool, activeDiv string, renderLeaf func(paneID string, r Rect) string, th Theme, ascii bool) string {
	if bounds.W <= 0 || bounds.H <= 0 {
		return ""
	}
	panes, divs := n.Compute(bounds, visible)
	rows := make([]string, bounds.H)
	blank := strings.Repeat(" ", max(0, bounds.W))
	for i := range rows {
		rows[i] = blank
	}
	bg := strings.Join(rows, "\n")

	for paneID, r := range panes {
		content := renderLeaf(paneID, r)
		bg = PlaceOverlay(bg, content, r.X-bounds.X, r.Y-bounds.Y, bounds.W, bounds.H)
	}

	// Render subtle draggable dividers between siblings
	for _, d := range divs {
		col := th.Dim
		if d.NodeID == activeDiv {
			col = th.Accent
		}
		sty := lipgloss.NewStyle().Foreground(col)
		if d.Axis == SplitHorizontal {
			ch := "│"
			if ascii {
				ch = "|"
			}
			if d.NodeID == activeDiv {
				ch = "┃"
				if ascii {
					ch = "#"
				}
			}
			lines := make([]string, d.H)
			cell := sty.Render(ch)
			for i := range lines {
				lines[i] = cell
			}
			bg = PlaceOverlay(bg, strings.Join(lines, "\n"), d.X-bounds.X, d.Y-bounds.Y, bounds.W, bounds.H)
		} else {
			ch := "─"
			if ascii {
				ch = "-"
			}
			if d.NodeID == activeDiv {
				ch = "━"
				if ascii {
					ch = "="
				}
			}
			bar := sty.Render(strings.Repeat(ch, d.W))
			bg = PlaceOverlay(bg, bar, d.X-bounds.X, d.Y-bounds.Y, bounds.W, bounds.H)
		}
	}
	return bg
}
