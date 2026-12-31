package workbench

import (
	"fmt"
	"os"
	"path/filepath"
	"time"
)

// MakeStageDir creates a clean sibling staging directory next to targetDir.
// Call cleanup() in a defer to delete the staging directory if AtomicSwapDir was never committed.
func MakeStageDir(targetDir string) (stageDir string, cleanup func(), err error) {
	abs, err := filepath.Abs(targetDir)
	if err != nil {
		return "", func() {}, err
	}
	parent := filepath.Dir(abs)
	if err := os.MkdirAll(parent, 0o755); err != nil {
		return "", func() {}, err
	}
	base := filepath.Base(abs)
	stageDir = filepath.Join(parent, fmt.Sprintf(".%s.staging_%d_%d", base, os.Getpid(), time.Now().UnixNano()))
	if err := os.MkdirAll(stageDir, 0o755); err != nil {
		return "", func() {}, err
	}
	committed := false
	cleanup = func() {
		if !committed {
			_ = os.RemoveAll(stageDir)
		}
	}
	return stageDir, cleanup, nil
}

// AtomicSwapDir replaces targetDir with stageDir safely on both POSIX and Windows.
// If targetDir already exists, it is first moved to a sibling backup and restored on failure.
func AtomicSwapDir(stageDir, targetDir string) error {
	absTarget, err := filepath.Abs(targetDir)
	if err != nil {
		return err
	}
	absStage, err := filepath.Abs(stageDir)
	if err != nil {
		return err
	}
	if _, err := os.Stat(absStage); err != nil {
		return fmt.Errorf("staging dir missing: %w", err)
	}

	parent := filepath.Dir(absTarget)
	base := filepath.Base(absTarget)
	backup := filepath.Join(parent, fmt.Sprintf(".%s.prev_%d_%d", base, os.Getpid(), time.Now().UnixNano()))

	hadTarget := false
	if _, err := os.Stat(absTarget); err == nil {
		hadTarget = true
		if err := os.Rename(absTarget, backup); err != nil {
			return fmt.Errorf("backup existing target dir: %w", err)
		}
	}

	if err := os.Rename(absStage, absTarget); err != nil {
		if hadTarget {
			_ = os.Rename(backup, absTarget)
		}
		return fmt.Errorf("commit staging dir: %w", err)
	}

	if hadTarget {
		_ = os.RemoveAll(backup)
	}
	return nil
}
