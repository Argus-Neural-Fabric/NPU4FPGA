package quantreport

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
)

// Summary mirrors quant_report.json["summary"].
type Summary struct {
	QuantReportSchema  int     `json:"quant_report_schema"`
	Pipeline           string  `json:"pipeline"`
	CalibMode          string  `json:"calib_mode"`
	CalibSamples       int     `json:"calib_samples"`
	ActMethod          string  `json:"act_method"`
	WeightMethod       string  `json:"weight_method"`
	Percentile         float64 `json:"percentile"`
	BiasCorrection     bool    `json:"bias_correction"`
	CLE                bool    `json:"cle"`
	SensitivityScanned bool    `json:"sensitivity_scanned"`
	TotalLayers        int     `json:"total_layers"`
	MeanSQNRdB         float64 `json:"mean_sqnr_db"`
	MinSQNRdB          float64 `json:"min_sqnr_db"`
	WorstSQNRLayer     string  `json:"worst_sqnr_layer"`
	MeanCosineSim      float64 `json:"mean_cosine_sim"`
	MinCosineSim       float64 `json:"min_cosine_sim"`
	OutputSQNRdB       float64 `json:"output_sqnr_db"`
	OutputCosineSim    float64 `json:"output_cosine_sim"`
	PassCount          int     `json:"pass_count"`
	WarnCount          int     `json:"warn_count"`
	HighRiskCount      int     `json:"high_risk_count"`
	WP486ClampedTotal  int     `json:"wp486_clamped_total"`
	LUTLayersCount     int     `json:"lut_layers_count"`
	ElapsedS           float64 `json:"elapsed_s"`
	CacheStatus        string  `json:"cache_status,omitempty"`
	CacheFP32Hit       bool    `json:"cache_fp32_hit,omitempty"`
	CacheReusedLayers  int     `json:"cache_reused_layers,omitempty"`
}

// LayerMetrics mirrors each entry in quant_report.json["layers"].
type LayerMetrics struct {
	OpIdx              int       `json:"op_idx"`
	Name               string    `json:"name"`
	OpType             string    `json:"op_type"`
	OutName            string    `json:"out_name"`
	OutShape           []int     `json:"out_shape"`
	MethodUsed         string    `json:"method_used"`
	Overridden         bool      `json:"overridden"`
	OutScale           float64   `json:"out_scale"`
	Shift              int       `json:"shift"`
	FP32Min            float64   `json:"fp32_min"`
	FP32Max            float64   `json:"fp32_max"`
	FP32AbsMax         float64   `json:"fp32_absmax"`
	SQNRdB             float64   `json:"sqnr_db"`
	CosineSim          float64   `json:"cosine_sim"`
	MSE                float64   `json:"mse"`
	MAE                float64   `json:"mae"`
	MaxAbsErr          float64   `json:"max_abs_err"`
	ClipRate           float64   `json:"clip_rate"`
	SaturationRate     float64   `json:"saturation_rate"`
	DynamicRangeUtil   float64   `json:"dynamic_range_util"`
	WP486ClampedCount  int       `json:"wp486_clamped_count"`
	UsesLUT            bool      `json:"uses_lut"`
	RiskLevel          string    `json:"risk_level"`
	HistLo             float64   `json:"hist_lo"`
	HistHi             float64   `json:"hist_hi"`
	FP32Hist           []float64 `json:"fp32_hist"`
	INT8Hist           []float64 `json:"int8_hist"`
	SensitivitySQNRdB  *float64  `json:"sensitivity_sqnr_db,omitempty"`
	SensitivityCosine  *float64  `json:"sensitivity_cosine,omitempty"`
	Suggestion         string    `json:"suggestion,omitempty"`
}

// Report mirrors quant_report.json.
type Report struct {
	QuantReportSchema int            `json:"quant_report_schema"`
	CoreVersion       string         `json:"core_version"`
	ModelPath         string         `json:"model_path"`
	Summary           Summary        `json:"summary"`
	Layers            []LayerMetrics `json:"layers"`
}

// LayerDiff holds per-layer metric deltas between a baseline report and a candidate report.
type LayerDiff struct {
	OpIdx        int     `json:"op_idx"`
	Name         string  `json:"name"`
	OpType       string  `json:"op_type"`
	BaseSQNRdB   float64 `json:"base_sqnr_db"`
	CurSQNRdB    float64 `json:"cur_sqnr_db"`
	DeltaSQNRdB  float64 `json:"delta_sqnr_db"`
	BaseCosine   float64 `json:"base_cosine"`
	CurCosine    float64 `json:"cur_cosine"`
	DeltaCosine  float64 `json:"delta_cosine"`
	DeltaClipPct float64 `json:"delta_clip_pct"`
	BaseRisk     string  `json:"base_risk"`
	CurRisk      string  `json:"cur_risk"`
}

// DiffReport summarizes the comparison between two quantization runs.
type DiffReport struct {
	BaseLabel       string      `json:"base_label"`
	CurLabel        string      `json:"cur_label"`
	DeltaOutputSQNR float64     `json:"delta_output_sqnr_db"`
	DeltaMeanSQNR   float64     `json:"delta_mean_sqnr_db"`
	DeltaMinSQNR    float64     `json:"delta_min_sqnr_db"`
	DeltaHighRisk   int         `json:"delta_high_risk"`
	Layers          []LayerDiff `json:"layers"`
}

// LoadReport reads and schema-validates a quant_report.json file from disk.
func LoadReport(path string) (*Report, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var rep Report
	if err := json.Unmarshal(raw, &rep); err != nil {
		return nil, fmt.Errorf("invalid quant_report.json: %w", err)
	}
	if rep.QuantReportSchema != 0 && (rep.QuantReportSchema < 1 || rep.QuantReportSchema > 1) {
		return nil, fmt.Errorf("unsupported quant_report_schema=%d (expected 1)", rep.QuantReportSchema)
	}
	return &rep, nil
}

// FromMap converts a decoded map[string]any (from CoreEvent) into a typed Report.
func FromMap(m map[string]any) (*Report, error) {
	raw, err := json.Marshal(m)
	if err != nil {
		return nil, err
	}
	var rep Report
	if err := json.Unmarshal(raw, &rep); err != nil {
		return nil, err
	}
	return &rep, nil
}

// CompareReports compares a baseline Report against a new candidate Report.
func CompareReports(base, cur *Report, baseLabel, curLabel string) *DiffReport {
	if base == nil || cur == nil {
		return nil
	}
	diff := &DiffReport{
		BaseLabel:       baseLabel,
		CurLabel:        curLabel,
		DeltaOutputSQNR: cur.Summary.OutputSQNRdB - base.Summary.OutputSQNRdB,
		DeltaMeanSQNR:   cur.Summary.MeanSQNRdB - base.Summary.MeanSQNRdB,
		DeltaMinSQNR:    cur.Summary.MinSQNRdB - base.Summary.MinSQNRdB,
		DeltaHighRisk:   cur.Summary.HighRiskCount - base.Summary.HighRiskCount,
	}
	byName := make(map[string]LayerMetrics, len(base.Layers))
	for _, bl := range base.Layers {
		if bl.OutName != "" {
			byName[bl.OutName] = bl
		}
	}
	for _, cl := range cur.Layers {
		bl, ok := byName[cl.OutName]
		if !ok && cl.OpIdx >= 0 && cl.OpIdx < len(base.Layers) {
			bl = base.Layers[cl.OpIdx]
		}
		diff.Layers = append(diff.Layers, LayerDiff{
			OpIdx:        cl.OpIdx,
			Name:         cl.Name,
			OpType:       cl.OpType,
			BaseSQNRdB:   bl.SQNRdB,
			CurSQNRdB:    cl.SQNRdB,
			DeltaSQNRdB:  cl.SQNRdB - bl.SQNRdB,
			BaseCosine:   bl.CosineSim,
			CurCosine:    cl.CosineSim,
			DeltaCosine:  cl.CosineSim - bl.CosineSim,
			DeltaClipPct: (cl.ClipRate - bl.ClipRate) * 100.0,
			BaseRisk:     bl.RiskLevel,
			CurRisk:      cl.RiskLevel,
		})
	}
	return diff
}

// FormatSummaryTable formats a compact terminal-friendly table for CLI output.
func FormatSummaryTable(rep *Report, zh bool) string {
	if rep == nil {
		return ""
	}
	var b strings.Builder
	s := rep.Summary
	if zh {
		fmt.Fprintf(&b, "ANF 量化诊断摘要 | 管线=%s | 样本=%d (%s) | 算法=%s/%s\n",
			s.Pipeline, s.CalibSamples, s.CalibMode, s.ActMethod, s.WeightMethod)
		fmt.Fprintf(&b, "输出 SQNR=%.2f dB · Cosine=%.5f | 均值=%.2f dB · 最低=%.2f dB (%s)\n",
			s.OutputSQNRdB, s.OutputCosineSim, s.MeanSQNRdB, s.MinSQNRdB, s.WorstSQNRLayer)
		fmt.Fprintf(&b, "风险分布: PASS=%d  WARN=%d  HIGH_RISK=%d | WP486钳位=%d | LUT层=%d | 耗时=%.2fs\n",
			s.PassCount, s.WarnCount, s.HighRiskCount, s.WP486ClampedTotal, s.LUTLayersCount, s.ElapsedS)
	} else {
		fmt.Fprintf(&b, "ANF Quantization Summary | pipeline=%s | samples=%d (%s) | methods=%s/%s\n",
			s.Pipeline, s.CalibSamples, s.CalibMode, s.ActMethod, s.WeightMethod)
		fmt.Fprintf(&b, "Output SQNR=%.2f dB · Cosine=%.5f | Mean=%.2f dB · Min=%.2f dB (%s)\n",
			s.OutputSQNRdB, s.OutputCosineSim, s.MeanSQNRdB, s.MinSQNRdB, s.WorstSQNRLayer)
		fmt.Fprintf(&b, "Risk: PASS=%d  WARN=%d  HIGH_RISK=%d | WP486=%d | LUT=%d | Elapsed=%.2fs\n",
			s.PassCount, s.WarnCount, s.HighRiskCount, s.WP486ClampedTotal, s.LUTLayersCount, s.ElapsedS)
	}
	b.WriteString(strings.Repeat("-", 96) + "\n")
	fmt.Fprintf(&b, "%-4s %-28s %-10s %-10s %8s %8s %7s %7s %-9s\n",
		"#", "Layer", "Op", "Method", "SQNR(dB)", "Cosine", "Clip%", "Util%", "Risk")
	b.WriteString(strings.Repeat("-", 96) + "\n")
	for _, l := range rep.Layers {
		name := l.Name
		if len(name) > 28 {
			name = name[:25] + "..."
		}
		meth := l.MethodUsed
		if l.Overridden {
			meth += "*"
		}
		fmt.Fprintf(&b, "%-4d %-28s %-10s %-10s %8.2f %8.4f %6.2f%% %6.1f%% %-9s\n",
			l.OpIdx, name, l.OpType, meth, l.SQNRdB, l.CosineSim,
			l.ClipRate*100.0, l.DynamicRangeUtil*100.0, l.RiskLevel)
	}
	return b.String()
}
