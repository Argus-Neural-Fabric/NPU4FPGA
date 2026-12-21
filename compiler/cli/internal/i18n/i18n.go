package i18n

import (
	"encoding/json"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/locales"
)

// Bundle holds loaded multi-language catalogs with runtime switching and external override support.
type Bundle struct {
	mu       sync.RWMutex
	active   string
	fallback string
	catalogs map[string]map[string]string
}

// NewBundle loads embedded locales and optionally overlays JSON files from externalDir.
func NewBundle(externalDir string, preferredLang string) (*Bundle, error) {
	b := &Bundle{
		active:   "zh-CN",
		fallback: "en-US",
		catalogs: make(map[string]map[string]string),
	}

	entries, err := fs.ReadDir(locales.FS, ".")
	if err != nil {
		return nil, err
	}
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".json") {
			continue
		}
		code := strings.TrimSuffix(e.Name(), ".json")
		raw, err := locales.FS.ReadFile(e.Name())
		if err != nil {
			return nil, err
		}
		if err := b.mergeCatalog(code, raw); err != nil {
			return nil, fmt.Errorf("embedded locale %s: %w", e.Name(), err)
		}
	}

	if externalDir != "" {
		if info, err := os.Stat(externalDir); err == nil && info.IsDir() {
			extEntries, err := os.ReadDir(externalDir)
			if err == nil {
				for _, e := range extEntries {
					if e.IsDir() || !strings.HasSuffix(e.Name(), ".json") {
						continue
					}
					code := strings.TrimSuffix(e.Name(), ".json")
					raw, err := os.ReadFile(filepath.Join(externalDir, e.Name()))
					if err != nil {
						return nil, err
					}
					if err := b.mergeCatalog(code, raw); err != nil {
						return nil, fmt.Errorf("external locale %s: %w", e.Name(), err)
					}
				}
			}
		}
	}

	if preferredLang == "" {
		preferredLang = DetectSystemLocale()
	}
	b.SetLocale(preferredLang)
	return b, nil
}

func (b *Bundle) mergeCatalog(code string, raw []byte) error {
	var dict map[string]string
	if err := json.Unmarshal(raw, &dict); err != nil {
		return err
	}
	if _, ok := b.catalogs[code]; !ok {
		b.catalogs[code] = make(map[string]string, len(dict))
	}
	for k, v := range dict {
		b.catalogs[code][k] = v
	}
	return nil
}

// DetectSystemLocale inspects ANF_LANG / LC_ALL / LANG and returns a default catalog code.
func DetectSystemLocale() string {
	for _, env := range []string{"ANF_LANG", "LC_ALL", "LANG"} {
		val := strings.ToLower(os.Getenv(env))
		if strings.HasPrefix(val, "zh") {
			return "zh-CN"
		}
		if strings.HasPrefix(val, "en") {
			return "en-US"
		}
	}
	return "zh-CN"
}

// Available returns sorted locale codes loaded in this bundle.
func (b *Bundle) Available() []string {
	b.mu.RLock()
	defer b.mu.RUnlock()
	out := make([]string, 0, len(b.catalogs))
	for k := range b.catalogs {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// Active returns the currently active locale code.
func (b *Bundle) Active() string {
	b.mu.RLock()
	defer b.mu.RUnlock()
	return b.active
}

// SetLocale switches the active locale (matching exact or language prefix).
func (b *Bundle) SetLocale(code string) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	if code == "" {
		return false
	}
	if _, ok := b.catalogs[code]; ok {
		b.active = code
		return true
	}
	lower := strings.ToLower(code)
	for k := range b.catalogs {
		kl := strings.ToLower(k)
		if kl == lower || strings.HasPrefix(kl, lower) || strings.HasPrefix(lower, strings.Split(kl, "-")[0]) {
			b.active = k
			return true
		}
	}
	return false
}

// CycleLocale advances to the next loaded locale code.
func (b *Bundle) CycleLocale() string {
	codes := b.Available()
	if len(codes) == 0 {
		return ""
	}
	cur := b.Active()
	for i, c := range codes {
		if c == cur {
			next := codes[(i+1)%len(codes)]
			b.SetLocale(next)
			return next
		}
	}
	b.SetLocale(codes[0])
	return codes[0]
}

// T resolves key using active -> fallback -> key.
func (b *Bundle) T(key string, vars ...map[string]any) string {
	return b.TFallback(key, key, vars...)
}

// TFallback resolves key using active -> fallback -> defaultLabel.
func (b *Bundle) TFallback(key, defaultLabel string, vars ...map[string]any) string {
	b.mu.RLock()
	var text string
	var ok bool
	if cat, exists := b.catalogs[b.active]; exists {
		text, ok = cat[key]
	}
	if !ok {
		if cat, exists := b.catalogs[b.fallback]; exists {
			text, ok = cat[key]
		}
	}
	b.mu.RUnlock()
	if !ok {
		text = defaultLabel
	}
	if len(vars) > 0 && vars[0] != nil {
		for k, v := range vars[0] {
			text = strings.ReplaceAll(text, "{"+k+"}", fmt.Sprint(v))
		}
	}
	return text
}

// Catalog returns a copy of the dictionary for code (or active if empty).
func (b *Bundle) Catalog(code string) map[string]string {
	b.mu.RLock()
	defer b.mu.RUnlock()
	if code == "" {
		code = b.active
	}
	src := b.catalogs[code]
	cp := make(map[string]string, len(src))
	for k, v := range src {
		cp[k] = v
	}
	return cp
}

// AllCatalogs returns copies of all loaded catalogs (used by Web UI).
func (b *Bundle) AllCatalogs() map[string]map[string]string {
	b.mu.RLock()
	defer b.mu.RUnlock()
	out := make(map[string]map[string]string, len(b.catalogs))
	for code, cat := range b.catalogs {
		cp := make(map[string]string, len(cat))
		for k, v := range cat {
			cp[k] = v
		}
		out[code] = cp
	}
	return out
}
