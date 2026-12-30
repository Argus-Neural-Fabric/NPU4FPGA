package main

import (
	"reflect"
	"testing"
)

func TestExtractSubcommand(t *testing.T) {
	tests := []struct {
		name      string
		args      []string
		wantSub   string
		wantFlags []string
	}{
		{
			name:      "empty defaults to tui",
			args:      nil,
			wantSub:   "tui",
			wantFlags: nil,
		},
		{
			name:      "global flag before subcommand",
			args:      []string{"--lang", "zh-CN", "targets"},
			wantSub:   "targets",
			wantFlags: []string{"--lang", "zh-CN"},
		},
		{
			name:      "equals and space global flags before compile",
			args:      []string{"--lang=en-US", "--core-bin", "/x", "compile", "--onnx", "a.onnx"},
			wantSub:   "compile",
			wantFlags: []string{"--lang=en-US", "--core-bin", "/x", "--onnx", "a.onnx"},
		},
		{
			name:      "lut-prefetch value flag before and after compile",
			args:      []string{"--lut-prefetch", "auto", "compile", "--onnx", "a.onnx", "--no-onchip-chain"},
			wantSub:   "compile",
			wantFlags: []string{"--lut-prefetch", "auto", "--onnx", "a.onnx", "--no-onchip-chain"},
		},
		{
			name:      "version shortcut flag",
			args:      []string{"--version"},
			wantSub:   "version",
			wantFlags: []string{"--version"},
		},
		{
			name:      "compat subcommand with hw-manifest and ignore-compat",
			args:      []string{"compat", "--hw-manifest", "hw.json", "--ignore-compat"},
			wantSub:   "compat",
			wantFlags: []string{"--hw-manifest", "hw.json", "--ignore-compat"},
		},
		{
			name:      "web subcommand retained for migration notice",
			args:      []string{"web"},
			wantSub:   "web",
			wantFlags: nil,
		},
		{
			name:      "subcommand before global flag",
			args:      []string{"targets", "--lang", "zh-CN"},
			wantSub:   "targets",
			wantFlags: []string{"--lang", "zh-CN"},
		},
		{
			name:      "help flag before subcommand",
			args:      []string{"--help"},
			wantSub:   "help",
			wantFlags: []string{"--help"},
		},
		{
			name:      "short help flag before subcommand",
			args:      []string{"--lang", "en-US", "-h"},
			wantSub:   "help",
			wantFlags: []string{"--lang", "en-US", "-h"},
		},
		{
			name:      "unknown subcommand returned as-is",
			args:      []string{"badcmd", "--foo"},
			wantSub:   "badcmd",
			wantFlags: []string{"--foo"},
		},
		{
			name:      "quantize subcommand with calib method and override flags",
			args:      []string{"--method", "entropy", "quantize", "--onnx", "m.onnx", "--out", "qout", "--calib", "imgs/"},
			wantSub:   "quantize",
			wantFlags: []string{"--method", "entropy", "--onnx", "m.onnx", "--out", "qout", "--calib", "imgs/"},
		},
		{
			name:      "flags only defaults to tui",
			args:      []string{"--lang", "zh-CN", "--onnx", "m.onnx"},
			wantSub:   "tui",
			wantFlags: []string{"--lang", "zh-CN", "--onnx", "m.onnx"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			gotSub, gotFlags := extractSubcommand(tc.args)
			if gotSub != tc.wantSub {
				t.Fatalf("sub: got %q, want %q", gotSub, tc.wantSub)
			}
			if !reflect.DeepEqual(gotFlags, tc.wantFlags) {
				t.Fatalf("flags: got %#v, want %#v", gotFlags, tc.wantFlags)
			}
		})
	}
}
