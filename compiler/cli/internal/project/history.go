package project

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync/atomic"
	"time"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/quantreport"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/pkg/workbench"
)

const (
	// HistoryDirName holds controlled lightweight quantization snapshots inside a project/output root.
	HistoryDirName = ".history"
	// MaxHistoryEntries caps how many rolling run snapshots are retained in .history/.
	MaxHistoryEntries = 10
)

// HistoryEntry summarizes one saved lightweight quantization snapshot for the Diff baseline picker.
type HistoryEntry struct {
	Filename      string
	FullPath      string
	Timestamp     string
	ActMethod     string
	WeightMethod  string
	CalibSamples  int
	OutputSQNRdB  float64
	MeanSQNRdB    float64
	MinSQNRdB     float64
	PassCount     int
	WarnCount     int
	HighRiskCount int
	CacheStatus   string
}

func sanitizeTag(s string) string {
	s = strings.ToLower(strings.TrimSpace(s))
	if s == "" {
		return "run"
	}
	var b strings.Builder
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '_' || r == '-' {
			b.WriteRune(r)
		}
	}
	if b.Len() == 0 {
		return "run"
	}
	return b.String()
}

// SaveLightweightHistory writes a compact quant_report snapshot (with large histogram arrays stripped)
// into <baseDir>/.history/ and prunes oldest entries beyond MaxHistoryEntries.
func SaveLightweightHistory(baseDir string, rep *quantreport.Report) (string, error) {
	if strings.TrimSpace(baseDir) == "" || rep == nil {
		return "", nil
	}
	histDir := filepath.Join(baseDir, HistoryDirName)
	if err := os.MkdirAll(histDir, 0o755); err != nil {
		return "", err
	}

	// Copy report without heavy per-layer histogram slices.
	slim := *rep
	slim.Layers = make([]quantreport.LayerMetrics, len(rep.Layers))
	for i, l := range rep.Layers {
		l.FP32Hist = nil
		l.INT8Hist = nil
		slim.Layers[i] = l
	}

var historySeq atomic.Uint64

	now := time.Now().UTC()
	seq := historySeq.Add(1)
	methodTag := sanitizeTag(rep.Summary.ActMethod)
	name := fmt.Sprintf("run_%s_%09d_%03d_%s.json", now.Format("20060102_150405"), now.Nanosecond(), seq%1000, methodTag)
	fullPath := filepath.Join(histDir, name)

	data, err := json.Marshal(&slim)
	if err != nil {
		return "", err
	}
	if err := workbench.AtomicWriteFile(fullPath, data, 0o644); err != nil {
		return "", err
	}

	// Rolling prune to keep at most MaxHistoryEntries run_*.json snapshots.
	entries, err := os.ReadDir(histDir)
	if err == nil {
		var names []string
		for _, e := range entries {
			if !e.IsDir() && strings.HasPrefix(e.Name(), "run_") && strings.HasSuffix(e.Name(), ".json") {
				names = append(names, e.Name())
			}
		}
		sort.Strings(names)
		if len(names) > MaxHistoryEntries {
			for _, old := range names[:len(names)-MaxHistoryEntries] {
				_ = os.Remove(filepath.Join(histDir, old))
			}
		}
	}
	return fullPath, nil
}

// ListHistory returns saved quantization history snapshots sorted newest-first.
func ListHistory(baseDir string) []HistoryEntry {
	if strings.TrimSpace(baseDir) == "" {
		return nil
	}
	histDir := filepath.Join(baseDir, HistoryDirName)
	entries, err := os.ReadDir(histDir)
	if err != nil {
		return nil
	}
	var names []string
	for _, e := range entries {
		if !e.IsDir() && strings.HasPrefix(e.Name(), "run_") && strings.HasSuffix(e.Name(), ".json") {
			names = append(names, e.Name())
		}
	}
	sort.Sort(sort.Reverse(sort.StringSlice(names)))

	out := make([]HistoryEntry, 0, len(names))
	for _, name := range names {
		full := filepath.Join(histDir, name)
		rep, err := quantreport.LoadReport(full)
		if err != nil {
			continue
		}
		ts := name
		if len(name) >= 19 && strings.HasPrefix(name, "run_") {
			raw := name[4:19] // YYYYMMDD_HHMMSS
			if t, perr := time.Parse("20060102_150405", raw); perr == nil {
				ts = t.Format("01-02 15:04:05")
			}
		}
		s := rep.Summary
		out = append(out, HistoryEntry{
			Filename:      name,
			FullPath:      full,
			Timestamp:     ts,
			ActMethod:     s.ActMethod,
			WeightMethod:  s.WeightMethod,
			CalibSamples:  s.CalibSamples,
			OutputSQNRdB:  s.OutputSQNRdB,
			MeanSQNRdB:    s.MeanSQNRdB,
			MinSQNRdB:     s.MinSQNRdB,
			PassCount:     s.PassCount,
			WarnCount:     s.WarnCount,
			HighRiskCount: s.HighRiskCount,
			CacheStatus:   s.CacheStatus,
		})
	}
	return out
}
