package project

import (
	"archive/zip"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/pkg/workbench"
)

const (
	maxArchiveEntries   = 10000
	maxArchiveBytes     = int64(2) << 30 // 2 GiB total extracted cap
	maxManifestRawBytes = int64(4) << 20 // 4 MiB manifest cap
)

// ErrDestNotEmptyNonProject is returned when extracting into an existing non-empty directory
// that does not contain an ANF compiler project manifest.
var ErrDestNotEmptyNonProject = errors.New("destination directory already exists and is not an ANF compiler project")

// ExportMode selects whether large assets (ONNX / calibration) are bundled in the archive.
type ExportMode int

const (
	// ExportLightweight bundles manifest, quant_profile.json, quant_report.json, and quant_report.html.
	ExportLightweight ExportMode = iota
	// ExportFullPortable additionally bundles the ONNX model and optional calibration asset.
	ExportFullPortable
)

// ExportOptions configures portable .anfc.zip archive generation.
type ExportOptions struct {
	Mode          ExportMode
	IncludeCalib  bool
	OutputZipPath string
}

// ExportSummary reports the archive location and file metrics.
type ExportSummary struct {
	ZipPath     string
	FileCount   int
	TotalBytes  int64
	IncludedONX bool
	IncludedCal bool
}

func cloneManifest(m *Manifest) Manifest {
	b, _ := json.Marshal(m)
	var cp Manifest
	_ = json.Unmarshal(b, &cp)
	if len(m.UnknownFields) > 0 {
		cp.UnknownFields = make(map[string]json.RawMessage, len(m.UnknownFields))
		for k, v := range m.UnknownFields {
			cp.UnknownFields[k] = v
		}
	}
	return cp
}

func addFileToZip(zw *zip.Writer, srcPath, zipEntry string, method uint16) (int64, error) {
	info, err := os.Lstat(srcPath)
	if err != nil {
		return 0, err
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return 0, fmt.Errorf("refusing to archive symlink: %s", srcPath)
	}
	fh, err := zip.FileInfoHeader(info)
	if err != nil {
		return 0, err
	}
	fh.Name = filepath.ToSlash(zipEntry)
	fh.Method = method
	w, err := zw.CreateHeader(fh)
	if err != nil {
		return 0, err
	}
	f, err := os.Open(srcPath)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	return io.Copy(w, f)
}

func addDirToZip(zw *zip.Writer, srcDir, zipPrefix string) (count int, total int64, err error) {
	err = filepath.WalkDir(srcDir, func(path string, d fs.DirEntry, werr error) error {
		if werr != nil {
			return werr
		}
		if d.Type()&os.ModeSymlink != 0 {
			return fmt.Errorf("refusing to archive symlink: %s", path)
		}
		if d.IsDir() {
			return nil
		}
		rel, rerr := filepath.Rel(srcDir, path)
		if rerr != nil {
			return rerr
		}
		n, aerr := addFileToZip(zw, path, filepath.ToSlash(filepath.Join(zipPrefix, rel)), zip.Deflate)
		if aerr != nil {
			return aerr
		}
		count++
		total += n
		return nil
	})
	return count, total, err
}

// ExportPackage writes a portable .anfc.zip archive atomically via streaming temp-file replace.
func ExportPackage(projectDir string, m *Manifest, opts ExportOptions) (ExportSummary, error) {
	var sum ExportSummary
	if m == nil {
		return sum, fmt.Errorf("manifest is nil")
	}
	if strings.TrimSpace(opts.OutputZipPath) == "" {
		return sum, fmt.Errorf("output archive path is empty")
	}
	absOut, err := filepath.Abs(opts.OutputZipPath)
	if err != nil {
		return sum, err
	}
	if err := os.MkdirAll(filepath.Dir(absOut), 0o755); err != nil {
		return sum, err
	}

	tmp, err := os.CreateTemp(filepath.Dir(absOut), "."+filepath.Base(absOut)+".tmp.*")
	if err != nil {
		return sum, err
	}
	tmpName := tmp.Name()
	cleanupTmp := true
	defer func() {
		if cleanupTmp {
			_ = os.Remove(tmpName)
		}
	}()

	zw := zip.NewWriter(tmp)
	exp := cloneManifest(m)
	if exp.ProjectSchemaVersion == 0 {
		exp.ProjectSchemaVersion = ProjectSchemaVersion
	}
	if strings.TrimSpace(exp.Tool) == "" {
		exp.Tool = ToolName
	}
	exp.UpdatedAt = time.Now().UTC().Format(time.RFC3339)

	// Always bundle existing quantization snapshot files inside quant_out/.
	packSnap := func(srcRef *string, shaRef *string, zipBase string) error {
		if strings.TrimSpace(*srcRef) == "" {
			return nil
		}
		resolved := ResolvePath(projectDir, *srcRef)
		if info, serr := os.Stat(resolved); serr != nil || info.IsDir() {
			return nil
		}
		entry := "quant_out/" + zipBase
		n, aerr := addFileToZip(zw, resolved, entry, zip.Deflate)
		if aerr != nil {
			return fmt.Errorf("bundle %s: %w", zipBase, aerr)
		}
		sum.FileCount++
		sum.TotalBytes += n
		*srcRef = entry
		if shaRef != nil {
			h, herr := FileSHA256(resolved)
			if herr != nil {
				return fmt.Errorf("hash %s: %w", zipBase, herr)
			}
			*shaRef = h
		}
		return nil
	}
	if err := packSnap(&exp.Quantize.Snapshot.ProfilePath, &exp.Quantize.Snapshot.ProfileSHA256, "quant_profile.json"); err != nil {
		_ = zw.Close()
		_ = tmp.Close()
		return sum, err
	}
	if err := packSnap(&exp.Quantize.Snapshot.ReportPath, &exp.Quantize.Snapshot.ReportSHA256, "quant_report.json"); err != nil {
		_ = zw.Close()
		_ = tmp.Close()
		return sum, err
	}
	if err := packSnap(&exp.Quantize.Snapshot.HTMLPath, nil, "quant_report.html"); err != nil {
		_ = zw.Close()
		_ = tmp.Close()
		return sum, err
	}
	exp.Quantize.OutDir = "quant_out"
	if exp.Compile.Params != nil {
		if exp.Quantize.Snapshot.ProfilePath != "" {
			if s, ok := exp.Compile.Params["quant_profile"].(string); ok && strings.TrimSpace(s) != "" {
				exp.Compile.Params["quant_profile"] = exp.Quantize.Snapshot.ProfilePath
			}
		}
	}

	// Hash ONNX model even in lightweight mode for cross-machine verification.
	if strings.TrimSpace(m.Model.Path) != "" {
		onnxResolved := ResolvePath(projectDir, m.Model.Path)
		if info, serr := os.Stat(onnxResolved); serr == nil && !info.IsDir() {
			if h, herr := FileSHA256(onnxResolved); herr == nil {
				exp.Model.SHA256 = h
			}
			if exp.Model.OriginalName == "" {
				exp.Model.OriginalName = filepath.Base(onnxResolved)
			}
		}
		if opts.Mode == ExportFullPortable {
			if info, serr := os.Stat(onnxResolved); serr == nil && !info.IsDir() {
				entry := "assets/" + filepath.Base(onnxResolved)
				n, aerr := addFileToZip(zw, onnxResolved, entry, zip.Store)
				if aerr != nil {
					_ = zw.Close()
					_ = tmp.Close()
					return sum, fmt.Errorf("bundle ONNX model: %w", aerr)
				}
				exp.Model.Path = entry
				sum.FileCount++
				sum.TotalBytes += n
				sum.IncludedONX = true
			} else if absOnnx, aerr := filepath.Abs(onnxResolved); aerr == nil {
				exp.Model.Path = filepath.ToSlash(absOnnx)
			} else {
				exp.Model.Path = filepath.ToSlash(onnxResolved)
			}
		} else {
			if absOnnx, aerr := filepath.Abs(onnxResolved); aerr == nil {
				exp.Model.Path = filepath.ToSlash(absOnnx)
			} else {
				exp.Model.Path = filepath.ToSlash(onnxResolved)
			}
		}
	}

	calibBundled := false
	if opts.Mode == ExportFullPortable && opts.IncludeCalib && strings.TrimSpace(m.Quantize.CalibPath) != "" {
		calibResolved := ResolvePath(projectDir, m.Quantize.CalibPath)
		if info, serr := os.Stat(calibResolved); serr == nil {
			if info.IsDir() {
				prefix := "assets/calib/" + filepath.Base(calibResolved)
				cnt, tot, derr := addDirToZip(zw, calibResolved, prefix)
				if derr != nil {
					_ = zw.Close()
					_ = tmp.Close()
					return sum, fmt.Errorf("bundle calibration dir: %w", derr)
				}
				exp.Quantize.CalibPath = prefix
				sum.FileCount += cnt
				sum.TotalBytes += tot
				sum.IncludedCal = true
				calibBundled = true
			} else {
				entry := "assets/calib/" + filepath.Base(calibResolved)
				n, aerr := addFileToZip(zw, calibResolved, entry, zip.Store)
				if aerr != nil {
					_ = zw.Close()
					_ = tmp.Close()
					return sum, fmt.Errorf("bundle calibration file: %w", aerr)
				}
				exp.Quantize.CalibPath = entry
				sum.FileCount++
				sum.TotalBytes += n
				sum.IncludedCal = true
				calibBundled = true
			}
			if exp.Compile.Params != nil {
				if s, ok := exp.Compile.Params["sample"].(string); ok && strings.TrimSpace(s) != "" {
					exp.Compile.Params["sample"] = exp.Quantize.CalibPath
				}
			}
		}
	}
	if !calibBundled {
		if strings.TrimSpace(m.Quantize.CalibPath) != "" {
			calibResolved := ResolvePath(projectDir, m.Quantize.CalibPath)
			if absCalib, aerr := filepath.Abs(calibResolved); aerr == nil {
				exp.Quantize.CalibPath = filepath.ToSlash(absCalib)
			} else {
				exp.Quantize.CalibPath = filepath.ToSlash(calibResolved)
			}
		}
		if exp.Compile.Params != nil {
			if s, ok := exp.Compile.Params["sample"].(string); ok && strings.TrimSpace(s) != "" {
				sampleResolved := ResolvePath(projectDir, s)
				if absSample, aerr := filepath.Abs(sampleResolved); aerr == nil {
					exp.Compile.Params["sample"] = filepath.ToSlash(absSample)
				} else {
					exp.Compile.Params["sample"] = filepath.ToSlash(sampleResolved)
				}
			}
		}
	}

	// Serialize anf_compiler.proj.json merging any preserved UnknownFields.
	baseBytes, err := json.Marshal(&exp)
	if err != nil {
		_ = zw.Close()
		_ = tmp.Close()
		return sum, err
	}
	var merged map[string]json.RawMessage
	if err := json.Unmarshal(baseBytes, &merged); err != nil {
		_ = zw.Close()
		_ = tmp.Close()
		return sum, err
	}
	for k, v := range exp.UnknownFields {
		if _, exists := merged[k]; !exists {
			merged[k] = v
		}
	}
	manifestBytes, err := json.MarshalIndent(merged, "", "  ")
	if err != nil {
		_ = zw.Close()
		_ = tmp.Close()
		return sum, err
	}
	manifestBytes = append(manifestBytes, '\n')
	mw, err := zw.Create(ManifestFileName)
	if err != nil {
		_ = zw.Close()
		_ = tmp.Close()
		return sum, err
	}
	if _, err := mw.Write(manifestBytes); err != nil {
		_ = zw.Close()
		_ = tmp.Close()
		return sum, err
	}
	sum.FileCount++
	sum.TotalBytes += int64(len(manifestBytes))

	if err := zw.Close(); err != nil {
		_ = tmp.Close()
		return sum, err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return sum, err
	}
	if err := tmp.Close(); err != nil {
		return sum, err
	}

	if err := workbench.AtomicReplaceFile(tmpName, absOut, 0o644); err != nil {
		return sum, err
	}
	cleanupTmp = false
	sum.ZipPath = absOut
	return sum, nil
}

// PeekArchiveManifest reads anf_compiler.proj.json from inside an .anfc.zip without extracting.
func PeekArchiveManifest(zipPath string) (*Manifest, error) {
	zr, err := zip.OpenReader(zipPath)
	if err != nil {
		return nil, err
	}
	defer zr.Close()
	for _, f := range zr.File {
		name := filepath.ToSlash(filepath.Clean(f.Name))
		if name == ManifestFileName {
			if f.Mode()&os.ModeSymlink != 0 {
				return nil, fmt.Errorf("unsafe symlink manifest entry in archive %s", zipPath)
			}
			rc, err := f.Open()
			if err != nil {
				return nil, err
			}
			defer rc.Close()
			raw, err := io.ReadAll(io.LimitReader(rc, maxManifestRawBytes+1))
			if err != nil {
				return nil, err
			}
			if int64(len(raw)) > maxManifestRawBytes {
				return nil, fmt.Errorf("archive manifest exceeds %d bytes limit", maxManifestRawBytes)
			}
			_, m, _, perr := parseManifestBytes("", raw)
			return m, perr
		}
	}
	return nil, fmt.Errorf("%s not found in archive %s", ManifestFileName, zipPath)
}

func validateArchiveEntryPath(rawName string) (string, error) {
	if rawName == "" {
		return "", fmt.Errorf("empty archive entry path")
	}
	// Reject leading slash/backslash, drive letters, and NTFS alternate data streams (':').
	if strings.HasPrefix(rawName, "/") || strings.HasPrefix(rawName, `\`) || strings.Contains(rawName, ":") {
		return "", fmt.Errorf("unsafe archive entry path: %q", rawName)
	}
	relName := filepath.FromSlash(rawName)
	if filepath.IsAbs(relName) || filepath.VolumeName(relName) != "" {
		return "", fmt.Errorf("unsafe archive entry path: %q", rawName)
	}
	cleaned := filepath.Clean(relName)
	if cleaned == ".." || strings.HasPrefix(cleaned, ".."+string(os.PathSeparator)) {
		return "", fmt.Errorf("unsafe archive entry path: %q", rawName)
	}
	return cleaned, nil
}

func copyFileAtomic(srcPath, dstPath string) error {
	if err := os.MkdirAll(filepath.Dir(dstPath), 0o755); err != nil {
		return err
	}
	in, err := os.Open(srcPath)
	if err != nil {
		return err
	}
	inClosed := false
	defer func() {
		if !inClosed {
			_ = in.Close()
		}
	}()
	tmp, err := os.CreateTemp(filepath.Dir(dstPath), "."+filepath.Base(dstPath)+".tmp.*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpName)
		}
	}()
	if _, err := io.Copy(tmp, in); err != nil {
		_ = tmp.Close()
		return err
	}
	inClosed = true
	if err := in.Close(); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := workbench.AtomicReplaceFile(tmpName, dstPath, 0o644); err != nil {
		return err
	}
	cleanup = false
	return nil
}

// ExtractPackage safely extracts an .anfc.zip archive into destDir with Zip Slip, symlink,
// ADS, and Zip Bomb protection.
//
// Safe existing-directory semantics:
//   - If destDir does not exist, stageDir is atomically moved into place.
//   - If destDir exists and is empty, stageDir replaces it safely.
//   - If destDir exists and is a non-empty NON-project directory, returns ErrDestNotEmptyNonProject.
//   - If destDir exists and IS a project directory, existing anf_compiler.proj.json is backed up
//     to .bak and ONLY entries contained in the archive are atomically replaced (preserving
//     bundle_out/, .anf_quant_cache/, .history/, and unrelated user files).
func ExtractPackage(zipPath, destDir string) error {
	zr, err := zip.OpenReader(zipPath)
	if err != nil {
		return err
	}
	defer zr.Close()

	if len(zr.File) > maxArchiveEntries {
		return fmt.Errorf("archive contains too many entries (%d > %d)", len(zr.File), maxArchiveEntries)
	}

	absDest, err := filepath.Abs(destDir)
	if err != nil {
		return err
	}

	// Check existing destination BEFORE doing expensive extraction work.
	destExists := false
	destIsExistingProj := false
	if info, serr := os.Stat(absDest); serr == nil {
		if !info.IsDir() {
			return fmt.Errorf("destination %s exists and is not a directory", absDest)
		}
		entries, rerr := os.ReadDir(absDest)
		if rerr != nil {
			return rerr
		}
		if len(entries) > 0 {
			destExists = true
			if _, ok := InspectExistingProject(absDest); ok {
				destIsExistingProj = true
			} else {
				return fmt.Errorf("%w: %s", ErrDestNotEmptyNonProject, absDest)
			}
		}
	}

	stageDir, cleanup, err := workbench.MakeStageDir(absDest)
	if err != nil {
		return err
	}
	defer cleanup()

	stageClean := filepath.Clean(stageDir)
	destPrefix := stageClean + string(os.PathSeparator)
	var totalExtracted int64

	for _, f := range zr.File {
		if f.Mode()&os.ModeSymlink != 0 {
			return fmt.Errorf("archive contains disallowed symlink entry: %q", f.Name)
		}
		relClean, verr := validateArchiveEntryPath(f.Name)
		if verr != nil {
			return verr
		}
		targetPath := filepath.Clean(filepath.Join(stageClean, relClean))
		if targetPath != stageClean && !strings.HasPrefix(targetPath, destPrefix) {
			return fmt.Errorf("archive entry escapes destination directory: %q", f.Name)
		}
		if f.FileInfo().IsDir() {
			if err := os.MkdirAll(targetPath, 0o755); err != nil {
				return err
			}
			continue
		}
		if err := os.MkdirAll(filepath.Dir(targetPath), 0o755); err != nil {
			return err
		}
		rc, err := f.Open()
		if err != nil {
			return err
		}
		out, err := os.OpenFile(targetPath, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o644)
		if err != nil {
			_ = rc.Close()
			return err
		}
		remain := maxArchiveBytes - totalExtracted
		if remain < 0 {
			remain = 0
		}
		n, cerr := io.Copy(out, io.LimitReader(rc, remain+1))
		_ = rc.Close()
		oerr := out.Close()
		if cerr != nil {
			return cerr
		}
		if oerr != nil {
			return oerr
		}
		totalExtracted += n
		if totalExtracted > maxArchiveBytes {
			return fmt.Errorf("archive extracted size exceeds %d bytes limit", maxArchiveBytes)
		}
	}

	if !destExists {
		return workbench.AtomicSwapDir(stageDir, absDest)
	}

	// Safe per-entry merge into existing project directory: NEVER RemoveAll(absDest)!
	if destIsExistingProj {
		manPath := filepath.Join(absDest, ManifestFileName)
		if data, rerr := os.ReadFile(manPath); rerr == nil {
			_ = workbench.AtomicWriteFile(manPath+".bak", data, 0o644)
		}
	}
	return filepath.WalkDir(stageDir, func(path string, d fs.DirEntry, werr error) error {
		if werr != nil {
			return werr
		}
		if path == stageDir {
			return nil
		}
		rel, rerr := filepath.Rel(stageDir, path)
		if rerr != nil {
			return rerr
		}
		dstPath := filepath.Join(absDest, rel)
		if d.IsDir() {
			return os.MkdirAll(dstPath, 0o755)
		}
		return copyFileAtomic(path, dstPath)
	})
}
