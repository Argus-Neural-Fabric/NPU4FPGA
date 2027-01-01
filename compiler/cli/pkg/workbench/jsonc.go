package workbench

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
)

// StripJSONC strips an optional UTF-8 BOM, // line comments, /* */ block comments, and trailing commas
// before '}' or ']' while preserving string literals and newline counts.
func StripJSONC(src []byte) []byte {
	src = bytes.TrimPrefix(src, []byte{0xEF, 0xBB, 0xBF})
	n := len(src)
	out := make([]byte, 0, n)

	inString := false
	escaped := false
	inLineComment := false
	inBlockComment := false

	for i := 0; i < n; i++ {
		c := src[i]

		if inLineComment {
			if c == '\n' {
				inLineComment = false
				out = append(out, c)
			} else if c == '\r' {
				out = append(out, c)
			}
			continue
		}

		if inBlockComment {
			if c == '*' && i+1 < n && src[i+1] == '/' {
				inBlockComment = false
				i++
				continue
			}
			if c == '\n' || c == '\r' {
				out = append(out, c)
			}
			continue
		}

		if inString {
			out = append(out, c)
			if escaped {
				escaped = false
			} else if c == '\\' {
				escaped = true
			} else if c == '"' {
				inString = false
			}
			continue
		}

		if c == '"' {
			inString = true
			out = append(out, c)
			continue
		}
		if c == '/' && i+1 < n && src[i+1] == '/' {
			inLineComment = true
			i++
			continue
		}
		if c == '/' && i+1 < n && src[i+1] == '*' {
			inBlockComment = true
			i++
			continue
		}
		out = append(out, c)
	}

	// Second pass: remove trailing commas before '}' or ']' outside strings.
	final := make([]byte, 0, len(out))
	inString = false
	escaped = false
	for i := 0; i < len(out); i++ {
		c := out[i]
		if inString {
			final = append(final, c)
			if escaped {
				escaped = false
			} else if c == '\\' {
				escaped = true
			} else if c == '"' {
				inString = false
			}
			continue
		}
		if c == '"' {
			inString = true
			final = append(final, c)
			continue
		}
		if c == ',' {
			j := i + 1
			for j < len(out) && (out[j] == ' ' || out[j] == '\t' || out[j] == '\n' || out[j] == '\r') {
				j++
			}
			if j < len(out) && (out[j] == '}' || out[j] == ']') {
				continue
			}
		}
		final = append(final, c)
	}
	return final
}

// AtomicWriteFile writes data to a sibling temporary file, syncs it, and replaces path safely.
func AtomicWriteFile(path string, data []byte, perm os.FileMode) error {
	abs, err := filepath.Abs(path)
	if err != nil {
		return err
	}
	dir := filepath.Dir(abs)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, "."+filepath.Base(abs)+".tmp.*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	cleanupTmp := true
	defer func() {
		if cleanupTmp {
			_ = os.Remove(tmpName)
		}
	}()

	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Chmod(perm); err != nil && runtime.GOOS != "windows" {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}

	if err := os.Rename(tmpName, abs); err != nil {
		// Windows may refuse Rename when target already exists; use a sibling backup swap.
		if _, statErr := os.Stat(abs); statErr == nil {
			backup := tmpName + ".bak"
			if berr := os.Rename(abs, backup); berr != nil {
				return fmt.Errorf("replace file %s: %w", abs, err)
			}
			if rerr := os.Rename(tmpName, abs); rerr != nil {
				_ = os.Rename(backup, abs)
				return fmt.Errorf("replace file %s: %w", abs, rerr)
			}
			_ = os.Remove(backup)
		} else {
			return fmt.Errorf("commit file %s: %w", abs, err)
		}
	}
	cleanupTmp = false
	return nil
}

// ResolveEditorCommand chooses a terminal/system editor from $VISUAL, $EDITOR, or OS defaults.
func ResolveEditorCommand() (string, []string) {
	for _, env := range []string{"VISUAL", "EDITOR"} {
		val := strings.TrimSpace(os.Getenv(env))
		if val == "" {
			continue
		}
		parts := splitCommandArgs(val)
		if len(parts) > 0 {
			return parts[0], parts[1:]
		}
	}
	if runtime.GOOS == "windows" {
		return "notepad", nil
	}
	for _, cand := range []string{"nano", "vi"} {
		if p, err := exec.LookPath(cand); err == nil {
			return p, nil
		}
	}
	return "", nil
}

func splitCommandArgs(s string) []string {
	var out []string
	var cur strings.Builder
	var quote rune
	flush := func() {
		if cur.Len() > 0 {
			out = append(out, cur.String())
			cur.Reset()
		}
	}
	for _, r := range s {
		if quote != 0 {
			if r == quote {
				quote = 0
			} else {
				cur.WriteRune(r)
			}
			continue
		}
		if r == '"' || r == '\'' {
			quote = r
			continue
		}
		if r == ' ' || r == '\t' {
			flush()
			continue
		}
		cur.WriteRune(r)
	}
	flush()
	return out
}
