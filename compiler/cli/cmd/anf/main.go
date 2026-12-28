package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"runtime"
	"strings"

	tea "github.com/charmbracelet/bubbletea"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/compat"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/coreclient"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/i18n"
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
		"tui":     true,
		"web":     true,
		"version": true,
		"compat":  true,
		"targets": true,
		"inspect": true,
		"compile": true,
		"analyze": true,
		"verify":  true,
		"help":    true,
	}
	valueFlags := map[string]bool{
		"--lang":              true,
		"-lang":               true,
		"--locales-dir":       true,
		"-locales-dir":        true,
		"--core-bin":          true,
		"-core-bin":           true,
		"--onnx":              true,
		"-onnx":               true,
		"--out":               true,
		"-out":                true,
		"--sample":            true,
		"-sample":             true,
		"--target":            true,
		"-target":             true,
		"--nms-threshold":     true,
		"-nms-threshold":      true,
		"--pipeline":          true,
		"-pipeline":           true,
		"--lut-prefetch":      true,
		"-lut-prefetch":       true,
		"--max-halo-overhead": true,
		"-max-halo-overhead":  true,
		"--freq":              true,
		"-freq":               true,
		"--bundle":            true,
		"-bundle":             true,
		"--hw-manifest":       true,
		"-hw-manifest":        true,
		"--param":             true,
		"-param":              true,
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
	outDir := fs.String("out", "", "Output bundle directory")
	samplePath := fs.String("sample", "", "Optional float32 NCHW .npy sample")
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
	hwManifest := fs.String("hw-manifest", "", "Hardware fingerprint manifest (.hw_manifest.json)")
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
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "nms-threshold" {
			threshold = nmsThreshold
		}
	})
	if *showVerFlag || *showVerShort {
		sub = "version"
	}

	loc, err := i18n.NewBundle(*localesDir, *lang)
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
			IgnoreCompat: *ignoreCompat,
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

	client, err := coreclient.NewClient(*coreBin)
	if err != nil {
		fmt.Fprintln(os.Stderr, loc.T("error.core_not_found"))
		os.Exit(1)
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
			IgnoreCompat:   *ignoreCompat,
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
			IgnoreCompat: *ignoreCompat,
		})
		if rep.HasFailure {
			printCompatReport(loc, rep)
			os.Exit(2)
		} else if rep.Overall == compat.StatusWarn {
			fmt.Fprintln(os.Stderr, "[COMPAT WARNING --ignore-compat] Proceeding despite core compatibility warnings.")
		}

		params := map[string]any{
			"pipeline":          *pipeline,
			"sample":            *samplePath,
			"dual_bank":         !*singleBank,
			"opt_clear_tail":    !*noClearTail,
			"opt_concat_fuse":   !*noConcatFuse,
			"opt_strip_fuse":    !*noStripFuse,
			"opt_wgt_cache":     !*noWgtCache,
			"opt_quant_fusion":  !*noQuantFusion,
			"opt_onchip_chain":  !*noOnchipChain,
			"opt_lut_prefetch":  *lutPrefetch,
			"max_halo_overhead": *maxHalo,
			"freq_mhz":          *freq,
			"verify":            *verify,
		}
		if *compactHeads {
			params["compact_heads"] = true
		}
		if threshold != nil {
			params["nms_threshold"] = *threshold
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
			IgnoreCompat: *ignoreCompat,
		}
		if _, verr := coreclient.BuildCompileArgsWithSchema(req, tgtSchema, *ignoreCompat); verr != nil {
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
			IgnoreCompat: *ignoreCompat,
		})
		if rep.HasFailure {
			printCompatReport(loc, rep)
			os.Exit(2)
		}
		model := tui.NewModel(client, schema, loc, *onnxPath, *outDir)
		if *pipeline != "auto" && *pipeline != "classification" && *pipeline != "detection" {
			fatal(loc, fmt.Errorf("unknown pipeline %q", *pipeline))
		}
		if threshold != nil && !(*threshold > 0 && *threshold < 1) {
			fatal(loc, fmt.Errorf("%s", loc.T("error.nms_threshold")))
		}
		model.SetPipelineOptions(*pipeline, *compactHeads, threshold)
		model.SetIgnoreCompat(*ignoreCompat)
		p := tea.NewProgram(model, tea.WithAltScreen())
		if _, err := p.Run(); err != nil {
			fatal(loc, err)
		}

	default:
		fmt.Print(loc.T("cli.usage"))
		os.Exit(1)
	}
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
