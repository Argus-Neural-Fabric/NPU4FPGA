package i18n

import (
	"bytes"
	"encoding/json"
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

func TestNoDuplicateKeysInLocaleJSONFiles(t *testing.T) {
	localesDir := filepath.Join("..", "..", "locales")
	entries, err := os.ReadDir(localesDir)
	if err != nil {
		t.Fatalf("ReadDir(%s) failed: %v", localesDir, err)
	}
	checked := 0
	for _, entry := range entries {
		if entry.IsDir() || filepath.Ext(entry.Name()) != ".json" {
			continue
		}
		path := filepath.Join(localesDir, entry.Name())
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("ReadFile(%s) failed: %v", path, err)
		}
		data = bytes.TrimPrefix(data, []byte{0xEF, 0xBB, 0xBF})
		dec := json.NewDecoder(bytes.NewReader(data))
		tok, err := dec.Token()
		if err != nil || tok != json.Delim('{') {
			t.Fatalf("%s: expected top-level JSON object, got %v (err=%v)", entry.Name(), tok, err)
		}
		seen := make(map[string]bool)
		for dec.More() {
			kTok, err := dec.Token()
			if err != nil {
				t.Fatalf("%s: failed reading key token: %v", entry.Name(), err)
			}
			key, ok := kTok.(string)
			if !ok {
				t.Fatalf("%s: expected string key, got %T", entry.Name(), kTok)
			}
			if seen[key] {
				t.Errorf("%s: duplicate JSON key %q", entry.Name(), key)
			}
			seen[key] = true
			var skip json.RawMessage
			if err := dec.Decode(&skip); err != nil {
				t.Fatalf("%s: failed reading value for %q: %v", entry.Name(), key, err)
			}
		}
		checked++
	}
	if checked == 0 {
		t.Fatalf("no locale JSON files checked in %s", localesDir)
	}
}
