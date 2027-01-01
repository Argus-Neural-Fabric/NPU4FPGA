package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	tea "github.com/charmbracelet/bubbletea"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/calibprep"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/compat"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/config"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/coreclient"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/i18n"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/quantreport"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/tui"
)

type paramList []string

func (p *paramList) String() string {
	return strings.Join(*p, ",")
}

func (p *paramList) Set(val string) error {
	*p = append(*p, val)
	return nil
}

func extractSubcommand(args []string) (string, []string) {
	known := map[string]bool{
		"tui":      true,
		"web":      true,
		"version":  true,
		"compat":   true,
		"targets":  true,
		"inspect":  true,
		"quantize": true,
		"compile":  true,
		"analyze":  true,
		"verify":   true,
		"help":     true,
	}
	valueFlags := map[string]bool{
		"--lang":                 true,
		"-lang":                  true,
		"--locales-dir":          true,
		"-locales-dir":           true,
		"--core-bin":             true,
		"-core-bin":              true,
		"--onnx":                 true,
		"-onnx":                  true,
		"--out":                  true,
		"-out":                   true,
		"--sample":               true,
		"-sample":                true,
		"--calib":                true,
		"-calib":                 true,
		"--preset":               true,
		"-preset":                true,
		"--calib-preset":         true,
		"-calib-preset":          true,
		"--method":               true,
		"-method":                true,
		"--quant-method":         true,
		"-quant-method":          true,
		"--percentile":           true,
		"-percentile":            true,
		"--quant-percentile":     true,
		"-quant-percentile":      true,
		"--weight-method":        true,
		"-weight-method":         true,
		"--quant-weight-method":  true,
		"-quant-weight-method":   true,
		"--max-samples":          true,
		"-max-samples":           true,
		"--calib-max-samples":    true,
		"-calib-max-samples":     true,
		"--hist-bins":            true,
		"-hist-bins":             true,
		"--layer-override":       true,
		"-layer-override":        true,
		"--profile":              true,
		"-profile":               true,
		"--quant-profile":        true,
		"-quant-profile":         true,
		"--dump-outputs":         true,
		"-dump-outputs":          true,
		"--cache-dir":            true,
		"-cache-dir":             true,
		"--compare":              true,
		"-compare":               true,
		"--html":                 true,
		"-html":                  true,
		"--target":               true,
		"-target":                true,
		"--nms-threshold":        true,
		"-nms-threshold":         true,
		"--pipeline":             true,
		"-pipeline":              true,
		"--lut-prefetch":         true,
		"-lut-prefetch":          true,
		"--max-halo-overhead":    true,
		"-max-halo-overhead":     true,
		"--freq":                 true,
		"-freq":                  true,
		"--bundle":               true,
		"-bundle":                true,
		"--project":              true,
		"-project":               true,
		"--hw-manifest":          true,
		"-hw-manifest":           true,
		"--param":                true,
		"-param":                 true,
		"--threads":              true,
		"-threads":               true,
		"--ooc-mem-mb":           true,
		"-ooc-mem-mb":            true,
	}

	var flagArgs []string
	i := 0
	for i < len(args) {
		a := args[i]
		if a == "-h" || a == "--help" {
			return "help", args
		}
		if a == "-v" || a == "--version" {
			return "version", args
		}
		if strings.HasPrefix(a, "-") {
			flagArgs = append(flagArgs, a)
			if valueFlags[a] && i+1 < len(args) {
				i++
				flagArgs = append(flagArgs, args[i])
			}
			i++
			continue
		}
		if known[a] {
			flagArgs = append(flagArgs, args[i+1:]...)
			return a, flagArgs
		}
		flagArgs = append(flagArgs, args[i+1:]...)
		return a, flagArgs
	}
	return "tui", flagArgs
}

func parseParamOverrides(raw []string) (map[string]any, error) {
	out := make(map[string]any, len(raw))
	for _, kv := range raw {
		idx := strings.IndexByte(kv, '=')
		if idx <= 0 {
			return nil, fmt.Errorf("expected --param key=value, got %q", kv)
		}
		k := strings.TrimSpace(kv[:idx])
		v := strings.TrimSpace(kv[idx+1:])
		out[k] = v
	}
	return out, nil
}

func printCompatReport(loc *i18n.Bundle, rep compat.Report) {
	fmt.Printf("anf v%s (git=%s, %s, %s)\n", rep.FrontendVersion, rep.GitCommit, rep.Platform, rep.GoVersion)
	if rep.CoreBin != "" {
		fmt.Printf("anf-cc v%s (schema=v%d, bundle=v%d) @ %s\n", rep.CoreVersion, rep.CoreSchema, rep.BundleSchema, rep.CoreBin)
	}
	fmt.Printf("HW ABI range: %s | Overall: %s\n", rep.HWAbiRange, rep.Overall)
	fmt.Println(strings.Repeat("-", 72))
	for _, item := range rep.Items {
		tag := fmt.Sprintf("[%s]", item.Status)
		if item.Overridden {
			tag = "[WARN*]"
		}
		fmt.Printf("%-8s %-28s actual=%-20s expected=%s\n", tag, loc.T(item.TitleKey), item.Actual, item.Expected)
		if item.SuggestionKey != "" && item.Status != compat.StatusPass {
			fmt.Printf("         -> %s: %s\n", loc.T("compat.hint_prefix"), loc.T(item.SuggestionKey))
		}
	}
}

func main() {
	sub, args := extractSubcommand(os.Args[1:])

	fs := flag.NewFlagSet("anf "+sub, flag.ContinueOnError)
	lang := fs.String("lang", "", "Locale code (zh-CN, en-US, etc.)")
	localesDir := fs.String("locales-dir", "", "External JSON locales override dir")
	coreBin := fs.String("core-bin", "", "Path to anf-cc executable")
	onnxPath := fs.String("onnx", "", "Input ONNX model path")
	outDir := fs.String("out", "", "Output bundle or quantize directory")
	samplePath := fs.String("sample", "", "Optional calibration .npy/.npz/dir/list or image directory")
	calibPath := fs.String("calib", "", "Calibration dataset path (.npy/.npz/dir/list or image directory)")
	calibPreset := fs.String("preset", "auto", "Image calibration preset: auto|yolo|imagenet|raw-01|custom")
	calibPresetAlias := fs.String("calib-preset", "", "Alias for --preset")
	quantMethod := fs.String("method", "minmax", "Activation calibration method: minmax|percentile|entropy|mse")
	quantMethodAlias := fs.String("quant-method", "", "Alias for --method")
	quantPercentile := fs.Float64("percentile", 99.99, "Percentile clipping threshold in (50, 100]")
	quantPercentileAlias := fs.Float64("quant-percentile", 0, "Alias for --percentile")
	quantWeightMethod := fs.String("weight-method", "per_channel_minmax", "Weight quant method: per_channel_minmax|per_channel_mse")
	quantWeightMethodAlias := fs.String("quant-weight-method", "", "Alias for --weight-method")
	maxSamples := fs.Int("max-samples", 0, "Maximum calibration samples to load (0 = all)")
	maxSamplesAlias := fs.Int("calib-max-samples", 0, "Alias for --max-samples")
	histBins := fs.Int("hist-bins", 2048, "Histogram bins for PTQ calibration solvers")
	quantProfile := fs.String("quant-profile", "", "Frozen quant_profile.json from `anf quantize`")
	profileAlias := fs.String("profile", "", "Alias for --quant-profile")
	biasCorrection := fs.Bool("bias-correction", false, "Enable per-channel bias correction")
	enableCLE := fs.Bool("cle", false, "Enable cross-layer equalization (CLE)")
	sensitivityScan := fs.Bool("sensitivity", false, "Run per-layer isolation sensitivity scan")
	dumpOutputs := fs.String("dump-outputs", "", "Export dequantized & FP32 reference outputs (.npz)")
	cacheDir := fs.String("cache-dir", "", "Persistent incremental quantization cache directory")
	noCache := fs.Bool("no-cache", false, "Bypass incremental cache reads and force full recompute")
	htmlReportPath := fs.String("html", "", "Explicit output path for offline HTML report (default <out>/quant_report.html)")
	noHTML := fs.Bool("no-html", false, "Skip generating offline HTML report")
	asciiTUI := fs.Bool("ascii", false, "Use pure ASCII fallback for TUI borders and charts")
	compareReport := fs.String("compare", "", "Compare against baseline quant_report.json")
	var layerOverrides paramList
	fs.Var(&layerOverrides, "layer-override", "Per-layer override pattern:k=v,... (repeatable)")
	target := fs.String("target", "kv260", "Target backend ID")
	pipeline := fs.String("pipeline", "auto", "Pipeline: auto|classification|detection")
	singleBank := fs.Bool("single-bank", false, "Disable ACT_BANK1")
	noClearTail := fs.Bool("no-clear-tail", false, "Disable clear_tail pruning")
	noConcatFuse := fs.Bool("no-concat-fuse", false, "Disable Concat+Head fusion")
	noStripFuse := fs.Bool("no-strip-fuse", false, "Disable strip fusion")
	noWgtCache := fs.Bool("no-wgt-cache", false, "Disable weight ping/pong cache")
	noQuantFusion := fs.Bool("no-quant-fusion", false, "Disable equivalent rescale fusion")
	nmsThreshold := fs.Float64("nms-threshold", 0.10, "Shared confidence before NMS with --compact-heads (0 < p < 1)")
	compactHeads := fs.Bool("compact-heads", false, "Emit compact detection candidates")
	noOnchipChain := fs.Bool("no-onchip-chain", false, "Disable on-chip Add/Resize/Concat chaining")
	lutPrefetch := fs.String("lut-prefetch", "off", "LUT prefetch mode: off|k1|k2|auto")
	maxHalo := fs.Float64("max-halo-overhead", 0.18, "Max halo overhead")
	freq := fs.Float64("freq", 250.0, "PL clock MHz")
	verify := fs.Bool("verify", false, "Run VM verification after compile")
	bundleDir := fs.String("bundle", "", "Bundle directory for analyze/verify/compat")
	projectPath := fs.String("project", "", "Project directory, anf_compiler.proj.json, or .anfc.zip archive")
	hwManifest := fs.String("hw-manifest", "", "Hardware fingerprint manifest (.hw_manifest.json)")
	threadsFlag := fs.Int("threads", 0, "CPU worker threads for quantization (0=auto, 1..32)")
	noOOCFlag := fs.Bool("no-ooc", false, "Disable OOC multi-core parallelism for sensitivity/multi-sample/solver stages")
	oocMemMBFlag := fs.Int("ooc-mem-mb", 0, "OOC memory cap in MB (0=default 512, 64..8192)")
	ignoreCompat := fs.Bool("ignore-compat", false, "Override compatibility gates with loud warnings")
	asJSON := fs.Bool("json", false, "Print machine-readable JSON output")
	showVerFlag := fs.Bool("version", false, "Print version information")
	showVerShort := fs.Bool("v", false, "Print version information")
	var extraParams paramList
	fs.Var(&extraParams, "param", "Generic schema-driven parameter key=value (repeatable)")

	if err := fs.Parse(args); err != nil {
		os.Exit(2)
	}
	var threshold *float64
	visited := make(map[string]bool)
	fs.Visit(func(f *flag.Flag) {
		visited[f.Name] = true
		if f.Name == "nms-threshold" {
			threshold = nmsThreshold
		}
	})
	if *showVerFlag || *showVerShort {
		sub = "version"
	}

	cfgRes := config.LoadDefault()
	preferredLang := *lang
	if !visited["lang"] && cfgRes.Effective.Settings.Language != nil && *cfgRes.Effective.Settings.Language != "" {
		preferredLang = *cfgRes.Effective.Settings.Language
	}
	effIgnoreCompat := *ignoreCompat
	if !visited["ignore-compat"] && cfgRes.Effective.Settings.IgnoreCompatGate != nil {
		effIgnoreCompat = *cfgRes.Effective.Settings.IgnoreCompatGate
	}
	if sub != "tui" {
		for _, w := range cfgRes.Warnings {
			fmt.Fprintf(os.Stderr, "[config] %s\n", w)
		}
	}

	loc, err := i18n.NewBundle(*localesDir, preferredLang)
	if err != nil {
		fmt.Fprintf(os.Stderr, "i18n error: %v\n", err)
		os.Exit(1)
	}

	switch sub {
	case "help", "-h", "--help":
		fmt.Print(loc.T("cli.usage"))
		return
	case "web":
		fmt.Fprintln(os.Stderr, loc.T("cli.web_removed"))
		os.Exit(2)
	}

	ctx := context.Background()

	if sub == "version" {
		client, cerr := coreclient.NewClient(*coreBin)
		var schema *coreclient.SchemaDocument
		corePath := ""
		if cerr == nil {
			corePath = client.CoreBin
			schema, _ = client.GetTargets(ctx)
		}
		rep := compat.Analyze(compat.AnalyzeInput{
			CoreBin:      corePath,
			Schema:       schema,
			IgnoreCompat: effIgnoreCompat,
		})
		if *asJSON {
			printJSON(map[string]any{
				"frontend_version": compat.FrontendVersion,
				"git_commit":       compat.GitCommit,
				"build_date":       compat.BuildDate,
				"platform":         runtime.GOOS + "/" + runtime.GOARCH,
				"go_version":       runtime.Version(),
				"core_bin":         corePath,
				"core_schema":      schema,
				"compat":           rep,
			})
			return
		}
		fmt.Printf("anf v%s (git=%s, built=%s, %s/%s, %s)\n",
			compat.FrontendVersion, compat.GitCommit, compat.BuildDate,
			runtime.GOOS, runtime.GOARCH, runtime.Version())
		if schema != nil {
			fmt.Printf("anf-cc v%s (schema=v%d, bundle=v%d, hw_abi=%s) @ %s\n",
				schema.CoreVersion, schema.SchemaVersion, schema.BundleSchemaVersion, rep.HWAbiRange, corePath)
			fmt.Printf("Compatibility: %s\n", rep.Overall)
		} else {
			fmt.Printf("anf-cc: %s\n", loc.T("error.core_not_found"))
		}
		return
	}

	// Standalone offline report diff: `anf quantize --compare base.json target.json`
	if sub == "quantize" && *onnxPath == "" && *compareReport != "" && fs.NArg() >= 1 {
		baseRep, berr := quantreport.LoadReport(*compareReport)
		if berr != nil {
			fatal(loc, berr)
		}
		candPath := fs.Arg(0)
		candRep, cerr := quantreport.LoadReport(candPath)
		if cerr != nil {
			fatal(loc, cerr)
		}
		diffRep := quantreport.CompareReports(baseRep, candRep, filepath.Base(*compareReport), filepath.Base(candPath))
		if *asJSON {
			printJSON(diffRep)
		} else {
			fmt.Printf("Diff (%s -> %s): dOutputSQNR=%+.2f dB, dMeanSQNR=%+.2f dB, dMinSQNR=%+.2f dB, dHighRisk=%+d\n",
				diffRep.BaseLabel, diffRep.CurLabel,
				diffRep.DeltaOutputSQNR, diffRep.DeltaMeanSQNR, diffRep.DeltaMinSQNR, diffRep.DeltaHighRisk)
			for _, ld := range diffRep.Layers {
				if ld.DeltaSQNRdB != 0 || ld.BaseRisk != ld.CurRisk {
					fmt.Printf("  #%02d %-36s SQNR %+.2f dB (%.2f -> %.2f) [%s -> %s]\n",
						ld.OpIdx, ld.Name, ld.DeltaSQNRdB, ld.BaseSQNRdB, ld.CurSQNRdB, ld.BaseRisk, ld.CurRisk)
				}
			}
		}
		return
	}

	client, err := coreclient.NewClient(*coreBin)
	if err != nil {
		fmt.Fprintln(os.Stderr, loc.T("error.core_not_found"))
		os.Exit(1)
	}
	// Config < Env < CLI precedence for threads / OOC flags.
	if visited["threads"] {
		if *threadsFlag < 0 || *threadsFlag > 32 {
			fatal(loc, fmt.Errorf("--threads must be in [0, 32], got %d", *threadsFlag))
		}
		client.Threads = *threadsFlag
		client.ThreadsSet = *threadsFlag > 0
	} else if os.Getenv("ANF_THREADS") == "" && cfgRes.Effective.Settings.Threads != nil && *cfgRes.Effective.Settings.Threads > 0 {
		client.Threads = *cfgRes.Effective.Settings.Threads
		client.ThreadsSet = true
	}
	if visited["no-ooc"] {
		client.OOCDisabled = *noOOCFlag
		client.OOCSet = true
	} else if os.Getenv("ANF_OOC") == "" && cfgRes.Effective.Settings.OOCParallel != nil {
		client.OOCDisabled = !*cfgRes.Effective.Settings.OOCParallel
		client.OOCSet = true
	}
	if visited["ooc-mem-mb"] {
		if *oocMemMBFlag != 0 && (*oocMemMBFlag < 64 || *oocMemMBFlag > 8192) {
			fatal(loc, fmt.Errorf("--ooc-mem-mb must be 0 or in [64, 8192], got %d", *oocMemMBFlag))
		}
		client.OOCMemMB = *oocMemMBFlag
		client.OOCMemSet = *oocMemMBFlag > 0
	} else if os.Getenv("ANF_OOC_MEM_MB") == "" && cfgRes.Effective.Settings.OOCMemMB != nil && *cfgRes.Effective.Settings.OOCMemMB >= 64 {
		client.OOCMemMB = *cfgRes.Effective.Settings.OOCMemMB
		client.OOCMemSet = true
	}

	switch sub {
	case "targets":
		doc, err := client.GetTargets(ctx)
		if err != nil {
			fatal(loc, err)
		}
		printJSON(doc)

	case "compat":
		schema, err := client.GetTargets(ctx)
		if err != nil {
			fatal(loc, err)
		}
		rep := compat.Analyze(compat.AnalyzeInput{
			CoreBin:        client.CoreBin,
			Schema:         schema,
			BundleDir:      *bundleDir,
			HWManifestPath: *hwManifest,
			IgnoreCompat:   effIgnoreCompat,
		})
		if *asJSON {
			printJSON(rep)
		} else {
			printCompatReport(loc, rep)
		}
		if rep.HasFailure {
			os.Exit(2)
		}

	case "inspect":
		if *onnxPath == "" {
			fmt.Fprintln(os.Stderr, loc.T("error.missing_onnx"))
			os.Exit(1)
		}
		res, err := client.InspectModel(ctx, *onnxPath)
		if err != nil {
			fatal(loc, err)
		}
		printJSON(res)

	case "quantize":
		if *onnxPath == "" {
			fmt.Fprintln(os.Stderr, loc.T("error.missing_onnx"))
			os.Exit(1)
		}
		if *outDir == "" {
			fmt.Fprintln(os.Stderr, loc.T("error.missing_out"))
			os.Exit(1)
		}
		effCalib := *calibPath
		if effCalib == "" {
			effCalib = *samplePath
		}
		effMethod := *quantMethod
		if *quantMethodAlias != "" {
			effMethod = *quantMethodAlias
		} else if !visited["method"] && !visited["quant-method"] && cfgRes.Effective.Quantize.ActivationMethod != nil {
			effMethod = *cfgRes.Effective.Quantize.ActivationMethod
		}
		effPct := *quantPercentile
		if *quantPercentileAlias > 0 {
			effPct = *quantPercentileAlias
		} else if !visited["percentile"] && !visited["quant-percentile"] && cfgRes.Effective.Quantize.Percentile != nil {
			effPct = *cfgRes.Effective.Quantize.Percentile
		}
		effWMethod := *quantWeightMethod
		if *quantWeightMethodAlias != "" {
			effWMethod = *quantWeightMethodAlias
		} else if !visited["weight-method"] && !visited["quant-weight-method"] && cfgRes.Effective.Quantize.WeightMethod != nil {
			effWMethod = *cfgRes.Effective.Quantize.WeightMethod
		}
		effMax := *maxSamples
		if *maxSamplesAlias > 0 {
			effMax = *maxSamplesAlias
		} else if !visited["max-samples"] && !visited["calib-max-samples"] && cfgRes.Effective.Quantize.MaxSamples != nil {
			effMax = *cfgRes.Effective.Quantize.MaxSamples
		}
		effPreset := *calibPreset
		if *calibPresetAlias != "" {
			effPreset = *calibPresetAlias
		} else if !visited["calib-preset"] && !visited["preprocess"] && cfgRes.Effective.Quantize.ImagePreset != nil {
			effPreset = *cfgRes.Effective.Quantize.ImagePreset
		}
		effProfile := *quantProfile
		if effProfile == "" {
			effProfile = *profileAlias
		}

		// Inspect model first when calibration input might need Go-side image preprocessing
		preparedCalibPath := effCalib
		cleanupCalib := func() {}
		if effCalib != "" {
			inShape, suggPipe := inspectInputShape(ctx, client, *onnxPath)
			effPipeForPreset := *pipeline
			if effPipeForPreset == "" || effPipeForPreset == "auto" {
				effPipeForPreset = suggPipe
			}
			pcfg, perr := calibprep.ResolvePreset(effPreset, effPipeForPreset)
			if perr != nil {
				fatal(loc, perr)
			}
			prep, perr := calibprep.Prepare(effCalib, inShape, pcfg, effMax)
			if perr != nil {
				fatal(loc, perr)
			}
			cleanupCalib = prep.Cleanup
			preparedCalibPath = prep.Path
			if prep.Converted {
				fmt.Fprintf(os.Stderr, "[prep] converted %d calibration sample(s) (%s, preset=%s)\n",
					prep.SampleCount, prep.SourceKind, prep.PresetUsed)
			}
		}
		defer cleanupCalib()

		effCacheDir := *cacheDir
		if effCacheDir == "" {
			if absOut, aerr := filepath.Abs(*outDir); aerr == nil {
				effCacheDir = filepath.Join(filepath.Dir(absOut), ".anf_quant_cache")
			}
		}

		qreq := coreclient.QuantizeRequest{
			ONNXPath:        *onnxPath,
			OutDir:          *outDir,
			Pipeline:        *pipeline,
			CalibPath:       preparedCalibPath,
			Method:          effMethod,
			Percentile:      effPct,
			WeightMethod:    effWMethod,
			MaxSamples:      effMax,
			HistBins:        *histBins,
			ProfilePath:     effProfile,
			BiasCorrection:  *biasCorrection,
			CLE:             *enableCLE,
			Sensitivity:     *sensitivityScan,
			DumpOutputsPath: *dumpOutputs,
			CacheDir:        effCacheDir,
			NoCache:         *noCache,
			LayerOverrides:  []string(layerOverrides),
		}
		res, err := client.QuantizeStream(ctx, qreq, func(ev coreclient.CoreEvent) {
			if ev.Event == "progress" {
				if ev.Message != "" {
					fmt.Fprintf(os.Stderr, "[%3d%%] %s · %s\n", ev.Percent, loc.T(ev.I18nKey), ev.Message)
				} else {
					fmt.Fprintf(os.Stderr, "[%3d%%] %s\n", ev.Percent, loc.T(ev.I18nKey))
				}
			}
		})
		if err != nil {
			fatal(loc, err)
		}

		// Render offline single-file HTML report from quant_report.json
		repJSONPath := filepath.Join(*outDir, "quant_report.json")
		rep, rerr := quantreport.LoadReport(repJSONPath)
		htmlOutPath := *htmlReportPath
		if htmlOutPath == "" && !*noHTML {
			htmlOutPath = filepath.Join(*outDir, "quant_report.html")
		}
		if rerr == nil && htmlOutPath != "" && !*noHTML {
			if herr := quantreport.WriteHTML(rep, htmlOutPath); herr != nil {
				fmt.Fprintf(os.Stderr, "warning: failed to write HTML report: %v\n", herr)
			} else if res.Raw != nil {
				res.Raw["quant_report_html_path"] = htmlOutPath
			}
		}

		var diffRep *quantreport.DiffReport
		if *compareReport != "" && rerr == nil {
			baseRep, berr := quantreport.LoadReport(*compareReport)
			if berr != nil {
				fatal(loc, berr)
			}
			diffRep = quantreport.CompareReports(baseRep, rep, filepath.Base(*compareReport), filepath.Base(repJSONPath))
			if res.Raw != nil {
				res.Raw["diff"] = diffRep
			}
		}

		if *asJSON {
			printJSON(res.Raw)
		} else if rep != nil {
			fmt.Print(quantreport.FormatSummaryTable(rep, strings.HasPrefix(loc.Active(), "zh")))
			fmt.Printf("\nArtifacts:\n  profile: %s\n  json:    %s\n  md:      %s\n",
				filepath.Join(*outDir, "quant_profile.json"),
				repJSONPath,
				filepath.Join(*outDir, "quant_report.md"))
			if htmlOutPath != "" && !*noHTML {
				fmt.Printf("  html:    %s\n", htmlOutPath)
			}
			if rep.Summary.CacheStatus != "" && rep.Summary.CacheStatus != "disabled" {
				fmt.Printf("  cache:   %s (fp32_hit=%v, reused=%d/%d layers, dir=%s)\n",
					rep.Summary.CacheStatus, rep.Summary.CacheFP32Hit,
					rep.Summary.CacheReusedLayers, rep.Summary.TotalLayers, effCacheDir)
			}
			if diffRep != nil {
				fmt.Printf("\nDiff vs %s: dOutputSQNR=%+.2f dB, dMeanSQNR=%+.2f dB, dMinSQNR=%+.2f dB, dHighRisk=%+d\n",
					diffRep.BaseLabel, diffRep.DeltaOutputSQNR, diffRep.DeltaMeanSQNR, diffRep.DeltaMinSQNR, diffRep.DeltaHighRisk)
			}
		} else {
			printJSON(res.Raw)
		}

	case "analyze":
		if *bundleDir == "" {
			fmt.Fprintln(os.Stderr, loc.T("error.missing_out"))
			os.Exit(1)
		}
		res, err := client.AnalyzeBundle(ctx, *bundleDir, *freq)
		if err != nil {
			fatal(loc, err)
		}
		printJSON(res)

	case "verify":
		if *bundleDir == "" {
			fmt.Fprintln(os.Stderr, loc.T("error.missing_out"))
			os.Exit(1)
		}
		res, err := client.VerifyBundle(ctx, *bundleDir)
		if res != nil {
			printJSON(res)
		}
		if err != nil {
			os.Exit(2)
		}

	case "compile":
		if *onnxPath == "" {
			fmt.Fprintln(os.Stderr, loc.T("error.missing_onnx"))
			os.Exit(1)
		}
		if *outDir == "" {
			fmt.Fprintln(os.Stderr, loc.T("error.missing_out"))
			os.Exit(1)
		}
		schema, serr := client.GetTargets(ctx)
		if serr != nil {
			fatal(loc, serr)
		}
		rep := compat.Analyze(compat.AnalyzeInput{
			CoreBin:      client.CoreBin,
			Schema:       schema,
			IgnoreCompat: effIgnoreCompat,
		})
		if rep.HasFailure {
			printCompatReport(loc, rep)
			os.Exit(2)
		} else if rep.Overall == compat.StatusWarn {
			fmt.Fprintln(os.Stderr, "[COMPAT WARNING --ignore-compat] Proceeding despite core compatibility warnings.")
		}

		effCompileMax := *maxSamples
		if *maxSamplesAlias > 0 {
			effCompileMax = *maxSamplesAlias
		} else if !visited["max-samples"] && !visited["calib-max-samples"] && cfgRes.Effective.Quantize.MaxSamples != nil {
			effCompileMax = *cfgRes.Effective.Quantize.MaxSamples
		}
		effSample := *samplePath
		if effSample == "" {
			effSample = *calibPath
		}
		cleanupCompileCalib := func() {}
		if effSample != "" {
			inShape, suggPipe := inspectInputShape(ctx, client, *onnxPath)
			effPipeForPreset := *pipeline
			if effPipeForPreset == "" || effPipeForPreset == "auto" {
				effPipeForPreset = suggPipe
			}
			effPreset := *calibPreset
			if *calibPresetAlias != "" {
				effPreset = *calibPresetAlias
			} else if !visited["calib-preset"] && !visited["preprocess"] && cfgRes.Effective.Quantize.ImagePreset != nil {
				effPreset = *cfgRes.Effective.Quantize.ImagePreset
			}
			pcfg, perr := calibprep.ResolvePreset(effPreset, effPipeForPreset)
			if perr != nil {
				fatal(loc, perr)
			}
			prep, perr2 := calibprep.Prepare(effSample, inShape, pcfg, effCompileMax)
			if perr2 != nil {
				fatal(loc, perr2)
			}
			cleanupCompileCalib = prep.Cleanup
			effSample = prep.Path
		}
		defer cleanupCompileCalib()

		effCompileMethod := *quantMethod
		if *quantMethodAlias != "" {
			effCompileMethod = *quantMethodAlias
		} else if !visited["method"] && !visited["quant-method"] && cfgRes.Effective.Quantize.ActivationMethod != nil {
			effCompileMethod = *cfgRes.Effective.Quantize.ActivationMethod
		}
		effCompilePct := *quantPercentile
		if *quantPercentileAlias > 0 {
			effCompilePct = *quantPercentileAlias
		} else if !visited["percentile"] && !visited["quant-percentile"] && cfgRes.Effective.Quantize.Percentile != nil {
			effCompilePct = *cfgRes.Effective.Quantize.Percentile
		}
		effCompileWM := *quantWeightMethod
		if *quantWeightMethodAlias != "" {
			effCompileWM = *quantWeightMethodAlias
		} else if !visited["weight-method"] && !visited["quant-weight-method"] && cfgRes.Effective.Quantize.WeightMethod != nil {
			effCompileWM = *cfgRes.Effective.Quantize.WeightMethod
		}
		effCompileProf := *quantProfile
		if effCompileProf == "" {
			effCompileProf = *profileAlias
		}

		params := map[string]any{
			"pipeline":              *pipeline,
			"sample":                effSample,
			"quant_profile":         effCompileProf,
			"quant_method":          effCompileMethod,
			"quant_percentile":      effCompilePct,
			"quant_weight_method":   effCompileWM,
			"calib_max_samples":     effCompileMax,
			"quant_bias_correction": *biasCorrection,
			"quant_cle":             *enableCLE,
			"dual_bank":             !*singleBank,
			"opt_clear_tail":        !*noClearTail,
			"opt_concat_fuse":       !*noConcatFuse,
			"opt_strip_fuse":        !*noStripFuse,
			"opt_wgt_cache":         !*noWgtCache,
			"opt_quant_fusion":      !*noQuantFusion,
			"opt_onchip_chain":      !*noOnchipChain,
			"opt_lut_prefetch":      *lutPrefetch,
			"max_halo_overhead":     *maxHalo,
			"freq_mhz":              *freq,
			"verify":                *verify,
		}
		if *compactHeads {
			params["compact_heads"] = true
		}
		if threshold != nil {
			params["nms_threshold"] = *threshold
		}
		if len(layerOverrides) > 0 {
			params["layer_override"] = []string(layerOverrides)
		}
		overrides, perr := parseParamOverrides(extraParams)
		if perr != nil {
			fatal(loc, perr)
		}
		for k, v := range overrides {
			params[k] = v
		}
		var tgtSchema *coreclient.TargetSchema
		for i := range schema.Targets {
			if schema.Targets[i].ID == *target {
				tgtSchema = &schema.Targets[i]
				break
			}
		}
		req := coreclient.CompileRequest{
			Target:       *target,
			ONNXPath:     *onnxPath,
			OutDir:       *outDir,
			Params:       params,
			IgnoreCompat: effIgnoreCompat,
		}
		if _, verr := coreclient.BuildCompileArgsWithSchema(req, tgtSchema, effIgnoreCompat); verr != nil {
			fatal(loc, verr)
		}

		res, err := client.CompileStream(ctx, req, func(ev coreclient.CoreEvent) {
			if ev.Event == "progress" {
				fmt.Fprintf(os.Stderr, "[%3d%%] %s\n", ev.Percent, loc.T(ev.I18nKey))
			}
		})
		if err != nil {
			fatal(loc, err)
		}
		printJSON(res.Raw)

		case "tui":
		schema, err := client.GetTargets(ctx)
		if err != nil {
			fatal(loc, err)
		}
		rep := compat.Analyze(compat.AnalyzeInput{
			CoreBin:      client.CoreBin,
			Schema:       schema,
			IgnoreCompat: effIgnoreCompat,
		})
		if rep.HasFailure {
			printCompatReport(loc, rep)
			os.Exit(2)
		}
		model := tui.NewModel(client, schema, loc, *onnxPath, *outDir)
		// Apply layered persistent config BEFORE explicit CLI flags (Builtin < Global < Workspace < CLI).
		_ = model.ApplyPersistentConfig(cfgRes)
		if visited["target"] && schema != nil {
			for i, t := range schema.Targets {
				if t.ID == *target {
					model.Session.TargetIdx = i
					model.Session.ResetParamsFromSchema()
					break
				}
			}
		}
		if *pipeline != "auto" && *pipeline != "classification" && *pipeline != "detection" {
			fatal(loc, fmt.Errorf("unknown pipeline %q", *pipeline))
		}
		if threshold != nil && !(*threshold > 0 && *threshold < 1) {
			fatal(loc, fmt.Errorf("%s", loc.T("error.nms_threshold")))
		}
		if visited["pipeline"] || visited["compact-heads"] || threshold != nil {
			model.SetPipelineOptions(*pipeline, *compactHeads, threshold)
		}
		if visited["ignore-compat"] {
			model.SetIgnoreCompat(*ignoreCompat)
		}
		if visited["ascii"] {
			model.SetASCIIMode(*asciiTUI)
		}
		if visited["threads"] && *threadsFlag >= 0 && *threadsFlag <= 32 {
			model.Session.Threads = *threadsFlag
			client.Threads = *threadsFlag
		}
		if visited["no-ooc"] {
			model.Session.OOCParallel = !*noOOCFlag
			client.OOCDisabled = *noOOCFlag
		}
		if visited["ooc-mem-mb"] && (*oocMemMBFlag == 0 || (*oocMemMBFlag >= 64 && *oocMemMBFlag <= 8192)) {
			model.Session.OOCMemMB = *oocMemMBFlag
			client.OOCMemMB = *oocMemMBFlag
		}
		if *projectPath != "" {
			_ = model.OpenProjectPath(*projectPath)
		}
		p := tea.NewProgram(model, tea.WithAltScreen(), tea.WithMouseCellMotion())
		if _, err := p.Run(); err != nil {
			fatal(loc, err)
		}

	default:
		fmt.Print(loc.T("cli.usage"))
		os.Exit(1)
	}
}

func inspectInputShape(ctx context.Context, client *coreclient.Client, onnxPath string) ([]int64, string) {
	info, err := client.InspectModel(ctx, onnxPath)
	if err != nil {
		return nil, "auto"
	}
	sugg, _ := info["suggested_pipeline"].(string)
	inputs, _ := info["inputs"].([]any)
	if len(inputs) == 0 {
		return nil, sugg
	}
	in0, _ := inputs[0].(map[string]any)
	rawSh, _ := in0["shape"].([]any)
	shape := make([]int64, 0, len(rawSh))
	for _, d := range rawSh {
		if f, ok := d.(float64); ok {
			shape = append(shape, int64(f))
		}
	}
	return shape, sugg
}

func printJSON(v any) {
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	_ = enc.Encode(v)
}

func fatal(loc *i18n.Bundle, err error) {
	fmt.Fprintln(os.Stderr, loc.T("error.generic", map[string]any{"msg": err.Error()}))
	os.Exit(1)
}
