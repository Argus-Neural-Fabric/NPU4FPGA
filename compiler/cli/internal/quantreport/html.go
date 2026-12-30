package quantreport

import (
	"fmt"
	"html"
	"math"
	"os"
	"strings"
)

// RenderHTML generates a self-contained single-file offline HTML quantization report
// with inline SVG charts (zero external dependencies, zero web server).
func RenderHTML(rep *Report) string {
	if rep == nil {
		return "<html><body><p>Empty report</p></body></html>"
	}
	s := rep.Summary
	var b strings.Builder
	b.WriteString(`<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ANF-Compiler Quantization Report</title>
<style>
:root{--bg:#0b1120;--card:#111a2e;--border:#1e293b;--text:#e2e8f0;--muted:#94a3b8;--accent:#38bdf8;--green:#34d399;--amber:#fbbf24;--red:#f87171;}
*{box-sizing:border-box}
body{margin:0;padding:24px;background:var(--bg);color:var(--text);font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,monospace}
h1,h2,h3{margin:0 0 12px 0;font-weight:600}
h1{font-size:20px;color:var(--accent)}
h2{font-size:15px;color:#cbd5e1;margin-top:20px}
.meta{color:var(--muted);font-size:12px;margin-bottom:18px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:12px;margin-bottom:18px}
.card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:12px 14px}
.kpi-label{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.05em}
.kpi-val{font-size:22px;font-weight:700;margin-top:4px}
.pass{color:var(--green)} .warn{color:var(--amber)} .high{color:var(--red)} .accent{color:var(--accent)}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700}
.badge-PASS{background:rgba(52,211,153,.15);color:var(--green)}
.badge-WARN{background:rgba(251,191,36,.15);color:var(--amber)}
.badge-HIGH_RISK{background:rgba(248,113,113,.15);color:var(--red)}
.panel{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px;margin-bottom:18px;overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{padding:7px 9px;border-bottom:1px solid var(--border);text-align:right;white-space:nowrap}
th:nth-child(2),td:nth-child(2),th:nth-child(3),td:nth-child(3),th:nth-child(4),td:nth-child(4){text-align:left}
th{color:var(--muted);cursor:pointer;user-select:none;background:#0f172a;position:sticky;top:0}
tr:hover{background:rgba(56,189,248,.07)}
.controls{display:flex;gap:10px;align-items:center;margin-bottom:10px;flex-wrap:wrap}
input,select{background:#0f172a;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:5px 9px;font-size:12px}
.hist-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:12px}
.hist-card{background:#0f172a;border:1px solid var(--border);border-radius:8px;padding:10px}
.hist-title{font-size:12px;font-weight:600;margin-bottom:4px;display:flex;justify-content:space-between;gap:8px}
.hist-sub{font-size:11px;color:var(--muted);margin-bottom:6px}
</style>
</head>
<body>
`)
	fmt.Fprintf(&b, "<h1>ANF-Compiler Quantization Diagnostic Report</h1>\n")
	fmt.Fprintf(&b, `<div class="meta">Model: <b>%s</b> · Pipeline: <b>%s</b> · Calibration: <b>%s</b> (%d sample(s)) · Methods: <b>%s</b> / <b>%s</b> · Core v%s</div>`+"\n",
		html.EscapeString(rep.ModelPath), html.EscapeString(s.Pipeline), html.EscapeString(s.CalibMode),
		s.CalibSamples, html.EscapeString(s.ActMethod), html.EscapeString(s.WeightMethod), html.EscapeString(rep.CoreVersion))

	// Summary KPI grid
	b.WriteString(`<div class="grid">` + "\n")
	writeKPI(&b, "Output SQNR", fmt.Sprintf("%.2f dB", s.OutputSQNRdB), riskClassForSQNR(s.OutputSQNRdB))
	writeKPI(&b, "Output Cosine", fmt.Sprintf("%.5f", s.OutputCosineSim), "accent")
	writeKPI(&b, "Mean / Min SQNR", fmt.Sprintf("%.1f / %.1f dB", s.MeanSQNRdB, s.MinSQNRdB), riskClassForSQNR(s.MinSQNRdB))
	writeKPI(&b, "Risk Breakdown", fmt.Sprintf("%dP / %dW / %dH", s.PassCount, s.WarnCount, s.HighRiskCount),
		ternaryClass(s.HighRiskCount > 0, "high", ternaryClass(s.WarnCount > 0, "warn", "pass")))
	writeKPI(&b, "WP486 Clamped", fmt.Sprintf("%d", s.WP486ClampedTotal), "accent")
	writeKPI(&b, "LUT Layers", fmt.Sprintf("%d / %d", s.LUTLayersCount, s.TotalLayers), "accent")
	b.WriteString("</div>\n")

	// Per-layer SQNR & Cosine waterfall SVG
	b.WriteString(`<div class="panel"><h2>Per-Layer SQNR Waterfall (dB) &amp; Risk Profile</h2>` + "\n")
	b.WriteString(renderSQNRWaterfallSVG(rep.Layers))
	b.WriteString("</div>\n")

	// Sortable & filterable per-layer diagnostics table
	b.WriteString(`<div class="panel"><h2>Per-Layer Diagnostics Table</h2>
<div class="controls">
  <input id="searchBox" type="text" placeholder="Filter by layer name or op..." oninput="filterTable()">
  <select id="riskFilter" onchange="filterTable()">
    <option value="ALL">All Risk Levels</option>
    <option value="HIGH_RISK">HIGH_RISK only</option>
    <option value="WARN">WARN + HIGH_RISK</option>
    <option value="PASS">PASS only</option>
  </select>
</div>
<table id="layerTable">
<thead><tr>
  <th onclick="sortTable(0,true)">#</th>
  <th onclick="sortTable(1,false)">Layer</th>
  <th onclick="sortTable(2,false)">Op</th>
  <th onclick="sortTable(3,false)">Method</th>
  <th onclick="sortTable(4,true)">Scale</th>
  <th onclick="sortTable(5,true)">SQNR (dB)</th>
  <th onclick="sortTable(6,true)">Cosine</th>
  <th onclick="sortTable(7,true)">MSE</th>
  <th onclick="sortTable(8,true)">MaxErr</th>
  <th onclick="sortTable(9,true)">Clip%</th>
  <th onclick="sortTable(10,true)">Util%</th>
  <th onclick="sortTable(11,false)">Risk</th>
</tr></thead>
<tbody>
`)
	for _, l := range rep.Layers {
		meth := l.MethodUsed
		if l.Overridden {
			meth += "*"
		}
		fmt.Fprintf(&b, `<tr data-risk="%s"><td>%d</td><td>%s</td><td>%s</td><td>%s</td><td>%.3e</td><td>%.2f</td><td>%.5f</td><td>%.3e</td><td>%.4f</td><td>%.2f</td><td>%.1f</td><td><span class="badge badge-%s">%s</span></td></tr>`+"\n",
			html.EscapeString(l.RiskLevel), l.OpIdx, html.EscapeString(l.Name), html.EscapeString(l.OpType),
			html.EscapeString(meth), l.OutScale, l.SQNRdB, l.CosineSim, l.MSE, l.MaxAbsErr,
			l.ClipRate*100.0, l.DynamicRangeUtil*100.0, html.EscapeString(l.RiskLevel), html.EscapeString(l.RiskLevel))
	}
	b.WriteString("</tbody></table></div>\n")

	// Per-layer FP32 vs INT8 distribution histograms (inline SVGs)
	b.WriteString(`<div class="panel"><h2>Activation Distribution Histograms (Cyan: FP32 · Amber: Dequantized INT8)</h2><div class="hist-grid">` + "\n")
	for _, l := range rep.Layers {
		fmt.Fprintf(&b, `<div class="hist-card"><div class="hist-title"><span>#%d %s (%s)</span><span class="badge badge-%s">%s</span></div>`+"\n",
			l.OpIdx, html.EscapeString(l.Name), html.EscapeString(l.OpType), html.EscapeString(l.RiskLevel), html.EscapeString(l.RiskLevel))
		fmt.Fprintf(&b, `<div class="hist-sub">SQNR %.2f dB · Cos %.4f · Scale %.3e · Range [%.2f, %.2f]</div>`+"\n",
			l.SQNRdB, l.CosineSim, l.OutScale, l.HistLo, l.HistHi)
		b.WriteString(renderLayerHistSVG(l))
		b.WriteString("</div>\n")
	}
	b.WriteString("</div></div>\n")

	// Minimal pure inline JS for offline table sorting & filtering
	b.WriteString(`<script>
let sortDir={};
function sortTable(col,num){
  const tb=document.querySelector("#layerTable tbody");
  const rows=Array.from(tb.querySelectorAll("tr"));
  const asc=!(sortDir[col]); sortDir[col]=asc;
  rows.sort((a,b)=>{
    const ta=a.children[col].innerText.trim(), tbv=b.children[col].innerText.trim();
    if(num){const na=parseFloat(ta), nb=parseFloat(tbv); return asc?na-nb:nb-na;}
    return asc?ta.localeCompare(tbv):tbv.localeCompare(ta);
  });
  rows.forEach(r=>tb.appendChild(r));
}
function filterTable(){
  const q=document.getElementById("searchBox").value.toLowerCase();
  const rf=document.getElementById("riskFilter").value;
  document.querySelectorAll("#layerTable tbody tr").forEach(r=>{
    const txt=r.innerText.toLowerCase();
    const rk=r.getAttribute("data-risk");
    const okQ=!q||txt.includes(q);
    const okR=(rf==="ALL")||(rf==="HIGH_RISK"&&rk==="HIGH_RISK")||(rf==="WARN"&&(rk==="WARN"||rk==="HIGH_RISK"))||(rf==="PASS"&&rk==="PASS");
    r.style.display=(okQ&&okR)?"":"none";
  });
}
</script>
</body></html>`)
	return b.String()
}

// WriteHTML writes RenderHTML(rep) to path.
func WriteHTML(rep *Report, path string) error {
	return os.WriteFile(path, []byte(RenderHTML(rep)), 0o644)
}

func writeKPI(b *strings.Builder, label, val, cls string) {
	fmt.Fprintf(b, `<div class="card"><div class="kpi-label">%s</div><div class="kpi-val %s">%s</div></div>`+"\n",
		html.EscapeString(label), cls, html.EscapeString(val))
}

func riskClassForSQNR(sqnr float64) string {
	if sqnr < 15.0 {
		return "high"
	}
	if sqnr < 22.0 {
		return "warn"
	}
	return "pass"
}

func ternaryClass(cond bool, a, b string) string {
	if cond {
		return a
	}
	return b
}

func renderSQNRWaterfallSVG(layers []LayerMetrics) string {
	const W = 960.0
	const H = 220.0
	const padL, padR, padT, padB = 46.0, 18.0, 16.0, 28.0
	if len(layers) == 0 {
		return `<svg width="100%" height="60"><text x="10" y="30" fill="#94a3b8">No layers</text></svg>`
	}
	plotW := W - padL - padR
	plotH := H - padT - padB
	minY, maxY := 0.0, 45.0
	for _, l := range layers {
		v := math.Max(0, math.Min(60, l.SQNRdB))
		if v > maxY {
			maxY = math.Ceil(v/5.0) * 5.0
		}
	}
	yOf := func(v float64) float64 {
		c := math.Max(minY, math.Min(maxY, v))
		return padT + plotH*(1.0-(c-minY)/(maxY-minY))
	}

	var sb strings.Builder
	fmt.Fprintf(&sb, `<svg viewBox="0 0 %.0f %.0f" width="100%%" style="max-height:240px;display:block">`, W, H)
	// Threshold bands (15 dB HIGH_RISK, 22 dB WARN)
	fmt.Fprintf(&sb, `<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#f87171" stroke-dasharray="4 4" stroke-opacity="0.6"/>`, padL, yOf(15), W-padR, yOf(15))
	fmt.Fprintf(&sb, `<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#fbbf24" stroke-dasharray="4 4" stroke-opacity="0.6"/>`, padL, yOf(22), W-padR, yOf(22))
	for _, tick := range []float64{0, 15, 22, 30, maxY} {
		yy := yOf(tick)
		fmt.Fprintf(&sb, `<text x="%.1f" y="%.1f" text-anchor="end" fill="#94a3b8" font-size="10">%.0f</text>`, padL-6, yy+3, tick)
	}

	var pts []string
	n := len(layers)
	for i, l := range layers {
		x := padL + plotW*0.5
		if n > 1 {
			x = padL + plotW*(float64(i)/float64(n-1))
		}
		y := yOf(l.SQNRdB)
		pts = append(pts, fmt.Sprintf("%.1f,%.1f", x, y))
	}
	fmt.Fprintf(&sb, `<polyline fill="none" stroke="#38bdf8" stroke-width="2" points="%s"/>`, strings.Join(pts, " "))
	for i, l := range layers {
		x := padL + plotW*0.5
		if n > 1 {
			x = padL + plotW*(float64(i)/float64(n-1))
		}
		y := yOf(l.SQNRdB)
		col := "#34d399"
		if l.RiskLevel == "HIGH_RISK" {
			col = "#f87171"
		} else if l.RiskLevel == "WARN" {
			col = "#fbbf24"
		}
		fmt.Fprintf(&sb, `<circle cx="%.1f" cy="%.1f" r="3.2" fill="%s"><title>#%d %s (%s): SQNR %.2f dB, Cos %.4f</title></circle>`,
			x, y, col, l.OpIdx, html.EscapeString(l.Name), html.EscapeString(l.OpType), l.SQNRdB, l.CosineSim)
	}
	sb.WriteString(`</svg>`)
	return sb.String()
}

func renderLayerHistSVG(l LayerMetrics) string {
	const W = 264.0
	const H = 74.0
	n := len(l.FP32Hist)
	if n == 0 {
		return `<svg width="264" height="24"><text x="4" y="16" fill="#64748b" font-size="10">No histogram</text></svg>`
	}
	maxV := 1e-9
	for i := 0; i < n; i++ {
		if l.FP32Hist[i] > maxV {
			maxV = l.FP32Hist[i]
		}
		if i < len(l.INT8Hist) && l.INT8Hist[i] > maxV {
			maxV = l.INT8Hist[i]
		}
	}
	bw := W / float64(n)
	var sb strings.Builder
	fmt.Fprintf(&sb, `<svg viewBox="0 0 %.0f %.0f" width="100%%" style="display:block">`, W, H)
	for i := 0; i < n; i++ {
		x := float64(i) * bw
		hf := (l.FP32Hist[i] / maxV) * (H - 6)
		fmt.Fprintf(&sb, `<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="#38bdf8" fill-opacity="0.55"/>`,
			x, H-hf, math.Max(1, bw-1), hf)
		if i < len(l.INT8Hist) {
			hq := (l.INT8Hist[i] / maxV) * (H - 6)
			fmt.Fprintf(&sb, `<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="#fbbf24" fill-opacity="0.45"/>`,
				x+bw*0.25, H-hq, math.Max(1, bw*0.5), hq)
		}
	}
	sb.WriteString(`</svg>`)
	return sb.String()
}
