package quantreport

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func sampleReport(sqnr float64) *Report {
	hist := make([]float64, 32)
	hist[15] = 0.4
	hist[16] = 0.6
	return &Report{
		QuantReportSchema: 1,
		CoreVersion:       "1.1.0",
		ModelPath:         "test.onnx",
		Summary: Summary{
			QuantReportSchema: 1,
			Pipeline:          "detection",
			CalibMode:         "images_dir",
			CalibSamples:      8,
			ActMethod:         "entropy",
			WeightMethod:      "per_channel_minmax",
			TotalLayers:       2,
			MeanSQNRdB:        sqnr,
			MinSQNRdB:         sqnr - 2,
			WorstSQNRLayer:    "conv_1",
			OutputSQNRdB:      sqnr,
			OutputCosineSim:   0.9985,
			PassCount:         1,
			WarnCount:         1,
		},
		Layers: []LayerMetrics{
			{OpIdx: 0, Name: "conv_0", OpType: "Conv", OutName: "t0", MethodUsed: "entropy", OutScale: 0.02, SQNRdB: sqnr + 2, CosineSim: 0.999, RiskLevel: "PASS", HistLo: -1, HistHi: 1, FP32Hist: hist, INT8Hist: hist},
			{OpIdx: 1, Name: "conv_1", OpType: "Conv", OutName: "t1", MethodUsed: "percentile", Overridden: true, OutScale: 0.05, SQNRdB: sqnr - 2, CosineSim: 0.991, RiskLevel: "WARN", HistLo: -2, HistHi: 2, FP32Hist: hist, INT8Hist: hist},
		},
	}
}

func TestRenderHTMLAndCompare(t *testing.T) {
	r1 := sampleReport(20.0)
	r2 := sampleReport(26.5)

	htmlOut := RenderHTML(r2)
	for _, want := range []string{"<svg", "ANF-Compiler Quantization Diagnostic Report", "conv_1", "percentile*", "badge-WARN", "#ffffff", "Layer Inspector", "--layer-override"} {
		if !strings.Contains(htmlOut, want) {
			t.Fatalf("expected HTML to contain %q", want)
		}
	}
	if strings.Contains(htmlOut, "#0b1120") {
		t.Fatalf("expected flat light EDA HTML report without old dark cyber background")
	}
	outPath := filepath.Join(t.TempDir(), "report.html")
	if err := WriteHTML(r2, outPath); err != nil {
		t.Fatal(err)
	}
	if st, err := os.Stat(outPath); err != nil || st.Size() == 0 {
		t.Fatalf("expected non-empty html file")
	}

	diff := CompareReports(r1, r2, "runA", "runB")
	if diff.DeltaOutputSQNR != 6.5 || len(diff.Layers) != 2 {
		t.Fatalf("unexpected diff: %+v", diff)
	}
	tbl := FormatSummaryTable(r2, true)
	if !strings.Contains(tbl, "ANF 量化诊断摘要") {
		t.Fatalf("expected zh summary header")
	}
}
