package workbench

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"time"
)

func renameWithRetry(oldPath, newPath string) error {
	var lastErr error
	attempts := 1
	if runtime.GOOS == "windows" {
		attempts = 6
	}
	for i := 0; i < attempts; i++ {
		lastErr = os.Rename(oldPath, newPath)
		if lastErr == nil {
			return nil
		}
		if i+1 < attempts {
			time.Sleep(time.Duration(10*(i+1)) * time.Millisecond)
		}
	}
	return lastErr
}

// AtomicReplaceFile atomically replaces destPath with an existing temp file tmpPath
// on the same filesystem without reading the entire file into RAM.
func AtomicReplaceFile(tmpPath, destPath string, perm os.FileMode) error {
	absDest, err := filepath.Abs(destPath)
	if err != nil {
		return err
	}
	absTmp, err := filepath.Abs(tmpPath)
	if err != nil {
		return err
	}
	if perm != 0 {
		_ = os.Chmod(absTmp, perm)
	}
	if err := os.MkdirAll(filepath.Dir(absDest), 0o755); err != nil {
		return err
	}
	if err := renameWithRetry(absTmp, absDest); err != nil {
		if _, statErr := os.Stat(absDest); statErr == nil {
			backup := fmt.Sprintf("%s.prev_%d_%d", absDest, os.Getpid(), time.Now().UnixNano())
			if berr := renameWithRetry(absDest, backup); berr != nil {
				return fmt.Errorf("backup existing file %s: %w (rename err: %v)", absDest, berr, err)
			}
			if rerr := renameWithRetry(absTmp, absDest); rerr != nil {
				if rbErr := renameWithRetry(backup, absDest); rbErr != nil {
					return fmt.Errorf("replace file %s: %w (rollback failed; backup kept at %s: %v)", absDest, rerr, backup, rbErr)
				}
				return fmt.Errorf("replace file %s: %w", absDest, rerr)
			}
			_ = os.Remove(backup)
			return nil
		}
		return fmt.Errorf("commit file %s: %w", absDest, err)
	}
	return nil
}

// MakeStageDir creates a clean sibling staging directory next to targetDir.
// Call cleanup() in a defer to remove the staging directory if it was not moved away.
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
	cleanup = func() {
		_ = os.RemoveAll(stageDir)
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
		if err := renameWithRetry(absTarget, backup); err != nil {
			return fmt.Errorf("backup existing target dir: %w", err)
		}
	}

	if err := renameWithRetry(absStage, absTarget); err != nil {
		if hadTarget {
			if rbErr := renameWithRetry(backup, absTarget); rbErr != nil {
				return fmt.Errorf("commit staging dir: %w (rollback failed; backup kept at %s: %v)", err, backup, rbErr)
			}
		}
		return fmt.Errorf("commit staging dir: %w", err)
	}

	if hadTarget {
		_ = os.RemoveAll(backup)
	}
	return nil
}
