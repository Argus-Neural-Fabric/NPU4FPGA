package i18n

import (
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"testing"
)

var placeholderRE = regexp.MustCompile(`\{[a-zA-Z0-9_]+\}`)

func TestLocaleKeyParityAndPlaceholders(t *testing.T) {
	b, err := NewBundle("", "zh-CN")
	if err != nil {
		t.Fatalf("NewBundle failed: %v", err)
	}
	zh := b.Catalog("zh-CN")
	en := b.Catalog("en-US")
	if len(zh) == 0 || len(en) == 0 {
		t.Fatalf("expected non-empty zh-CN (%d) and en-US (%d) catalogs", len(zh), len(en))
	}
	for k, zv := range zh {
		ev, ok := en[k]
		if !ok {
			t.Errorf("key %q present in zh-CN but missing in en-US", k)
			continue
		}
		zp := placeholderRE.FindAllString(zv, -1)
		ep := placeholderRE.FindAllString(ev, -1)
		sort.Strings(zp)
		sort.Strings(ep)
		if len(zp) != len(ep) {
			t.Errorf("placeholder mismatch for %q: zh=%v en=%v", k, zp, ep)
			continue
		}
		for i := range zp {
			if zp[i] != ep[i] {
				t.Errorf("placeholder mismatch for %q: zh=%v en=%v", k, zp, ep)
			}
		}
	}
	for k := range en {
		if _, ok := zh[k]; !ok {
			t.Errorf("key %q present in en-US but missing in zh-CN", k)
		}
	}
}

func TestExternalOverrideAndCycle(t *testing.T) {
	dir := t.TempDir()
	custom := `{"app.title": "ANF カスタム", "app.lang_name": "日本語"}`
	if err := os.WriteFile(filepath.Join(dir, "ja-JP.json"), []byte(custom), 0o644); err != nil {
		t.Fatal(err)
	}
	b, err := NewBundle(dir, "ja-JP")
	if err != nil {
		t.Fatal(err)
	}
	if b.Active() != "ja-JP" {
		t.Fatalf("expected active ja-JP, got %s", b.Active())
	}
	if got := b.T("app.title"); got != "ANF カスタム" {
		t.Fatalf("expected overridden title, got %q", got)
	}
	// Missing key falls back to en-US
	if got := b.T("tab.compile"); got != "Compile" {
		t.Fatalf("expected fallback Compile, got %q", got)
	}
	// Dynamic unknown schema key falls back to defaultLabel
	if got := b.TFallback("param.future.xyz", "Future Knob"); got != "Future Knob" {
		t.Fatalf("expected default label fallback, got %q", got)
	}
}
