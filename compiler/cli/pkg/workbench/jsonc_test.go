package workbench

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestStripJSONC(t *testing.T) {
	input := append([]byte{0xEF, 0xBB, 0xBF}, []byte(`{
  // line comment
  "url": "https://example.com/a//b/*c*/",
  "quote": "hello \"//world\",",
  /* multi-line
     comment */
  "arr": [1, 2, 3,],
  "flag": true,
}`)...)
	stripped := StripJSONC(input)

	// Newline count must match original so JSON error line numbers stay aligned.
	if bytes.Count(stripped, []byte("\n")) != bytes.Count(input, []byte("\n")) {
		t.Fatalf("expected newline count preserved: in=%d out=%d",
			bytes.Count(input, []byte("\n")), bytes.Count(stripped, []byte("\n")))
	}

	var decoded struct {
		URL   string `json:"url"`
		Quote string `json:"quote"`
		Arr   []int  `json:"arr"`
		Flag  bool   `json:"flag"`
	}
	if err := json.Unmarshal(stripped, &decoded); err != nil {
		t.Fatalf("expected valid JSON after StripJSONC, got err=%v\nstripped:\n%s", err, string(stripped))
	}
	if decoded.URL != "https://example.com/a//b/*c*/" {
		t.Fatalf("string with comment tokens corrupted: %q", decoded.URL)
	}
	if decoded.Quote != `hello "//world",` {
		t.Fatalf("escaped quote string corrupted: %q", decoded.Quote)
	}
	if len(decoded.Arr) != 3 || !decoded.Flag {
		t.Fatalf("unexpected decoded values: %+v", decoded)
	}
}

func TestAtomicWriteFile(t *testing.T) {
	dir := t.TempDir()
	target := filepath.Join(dir, "sub", "cfg.json")

	if err := AtomicWriteFile(target, []byte(`{"v":1}`), 0o644); err != nil {
		t.Fatalf("initial write failed: %v", err)
	}
	if err := AtomicWriteFile(target, []byte(`{"v":2}`), 0o644); err != nil {
		t.Fatalf("overwrite failed: %v", err)
	}
	got, err := os.ReadFile(target)
	if err != nil {
		t.Fatalf("read back failed: %v", err)
	}
	if string(got) != `{"v":2}` {
		t.Fatalf("expected v2, got %q", string(got))
	}
}
