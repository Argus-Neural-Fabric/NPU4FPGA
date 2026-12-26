package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"net/http"
	"os"
	"strings"

	tea "github.com/charmbracelet/bubbletea"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/coreclient"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/i18n"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/tui"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/web"
)

func extractSubcommand(args []string) (string, []string) {
	known := map[string]bool{
		"tui":     true,
		"web":     true,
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
		"--addr":              true,
		"-addr":               true,
		"--onnx":              true,
		"-onnx":               true,
		"--out":               true,
		"-out":                true,
		"--sample":            true,
		"-sample":             true,
		"--target":            true,
		"-target":             true,
		"--pipeline":          true,
		"-pipeline":           true,
		"--max-halo-overhead": true,
		"-max-halo-overhead":  true,
		"--lut-prefetch":      true,
		"-lut-prefetch":       true,
		"--freq":              true,
		"-freq":               true,
		"--bundle":            true,
		"-bundle":             true,
	}

	var flagArgs []string
	i := 0
	for i < len(args) {
		a := args[i]
		if a == "-h" || a == "--help" {
			return "help", args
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

func main() {
	sub, args := extractSubcommand(os.Args[1:])

	fs := flag.NewFlagSet("anf "+sub, flag.ContinueOnError)
	lang := fs.String("lang", "", "Locale code (zh-CN, en-US, etc.)")
	localesDir := fs.String("locales-dir", "", "External JSON locales override dir")
	coreBin := fs.String("core-bin", "", "Path to anf-cc executable")
	addr := fs.String("addr", "127.0.0.1:8080", "Web UI bind address")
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
	noOnchipChain := fs.Bool("no-onchip-chain", false, "Disable on-chip Add/Resize/Concat chaining")
	lutPrefetch := fs.String("lut-prefetch", "off", "LUT prefetch mode: off|k1|k2|auto")
	maxHalo := fs.Float64("max-halo-overhead", 0.18, "Max halo overhead")
	freq := fs.Float64("freq", 250.0, "PL clock MHz")
	verify := fs.Bool("verify", false, "Run VM verification after compile")
	bundleDir := fs.String("bundle", "", "Bundle directory for analyze/verify")

	if err := fs.Parse(args); err != nil {
		os.Exit(2)
	}

	loc, err := i18n.NewBundle(*localesDir, *lang)
	if err != nil {
		fmt.Fprintf(os.Stderr, "i18n error: %v\n", err)
		os.Exit(1)
	}

	if sub == "help" || sub == "-h" || sub == "--help" {
		fmt.Print(loc.T("cli.usage"))
		return
	}

	client, err := coreclient.NewClient(*coreBin)
	if err != nil {
		fmt.Fprintln(os.Stderr, loc.T("error.core_not_found"))
		os.Exit(1)
	}

	ctx := context.Background()
	switch sub {
	case "targets":
		doc, err := client.GetTargets(ctx)
		if err != nil {
			fatal(loc, err)
		}
		printJSON(doc)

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
		req := coreclient.CompileRequest{
			Target:   *target,
			ONNXPath: *onnxPath,
			OutDir:   *outDir,
			Params: map[string]any{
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
			},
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
		model := tui.NewModel(client, schema, loc, *onnxPath, *outDir)
		p := tea.NewProgram(model, tea.WithAltScreen())
		if _, err := p.Run(); err != nil {
			fatal(loc, err)
		}

	case "web":
		srv := web.NewServer(client, loc)
		port := "8080"
		if idx := strings.LastIndex(*addr, ":"); idx >= 0 && idx+1 < len(*addr) {
			port = (*addr)[idx+1:]
		}
		fmt.Printf("%s\n", loc.T("app.title"))
		fmt.Printf("%s\n", loc.T("label.ssh_hint", map[string]any{"port": port}))
		fmt.Printf("http://%s\n", *addr)
		if err := http.ListenAndServe(*addr, srv.Handler()); err != nil {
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
