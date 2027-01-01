package project

import (
	"archive/zip"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/pkg/workbench"
)

// ExportMode selects whether large assets (ONNX / calibration) are bundled in the archive.
type ExportMode int

const (
	// ExportLightweight bundles manifest, quant_profile.json, quant_report.json, and quant_report.html.
	ExportLightweight ExportMode = iota
	// ExportFullPortable additionally bundles the ONNX model and optional calibration asset.
	ExportFullPortable
)

// ExportOptions configures portable .anfproj.zip archive generation.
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
	info, err := os.Stat(srcPath)
	if err != nil {
		return 0, err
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

// ExportPackage writes a portable .anfproj.zip archive atomically.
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
	packSnap := func(srcRef *string, shaRef *string, zipBase string) {
		if strings.TrimSpace(*srcRef) == "" {
			return
		}
		resolved := ResolvePath(projectDir, *srcRef)
		if info, serr := os.Stat(resolved); serr != nil || info.IsDir() {
			return
		}
		entry := "quant_out/" + zipBase
		n, aerr := addFileToZip(zw, resolved, entry, zip.Deflate)
		if aerr != nil {
			return
		}
		sum.FileCount++
		sum.TotalBytes += n
		*srcRef = entry
		if shaRef != nil {
			if h, herr := FileSHA256(resolved); herr == nil {
				*shaRef = h
			}
		}
	}
	packSnap(&exp.Quantize.Snapshot.ProfilePath, &exp.Quantize.Snapshot.ProfileSHA256, "quant_profile.json")
	packSnap(&exp.Quantize.Snapshot.ReportPath, &exp.Quantize.Snapshot.ReportSHA256, "quant_report.json")
	packSnap(&exp.Quantize.Snapshot.HTMLPath, nil, "quant_report.html")
	exp.Quantize.OutDir = "quant_out"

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
			if opts.Mode == ExportFullPortable {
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
			}
		}
	}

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
			}
		}
	}

	// Serialize anf_project.json merging any preserved UnknownFields.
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

	// Atomic replace destination archive.
	data, err := os.ReadFile(tmpName)
	if err != nil {
		return sum, err
	}
	_ = os.Remove(tmpName)
	cleanupTmp = false
	if err := workbench.AtomicWriteFile(absOut, data, 0o644); err != nil {
		return sum, err
	}
	sum.ZipPath = absOut
	return sum, nil
}

// PeekArchiveManifest reads anf_project.json from inside an .anfproj.zip without extracting.
func PeekArchiveManifest(zipPath string) (*Manifest, error) {
	zr, err := zip.OpenReader(zipPath)
	if err != nil {
		return nil, err
	}
	defer zr.Close()
	for _, f := range zr.File {
		name := filepath.ToSlash(filepath.Clean(f.Name))
		if name == ManifestFileName {
			rc, err := f.Open()
			if err != nil {
				return nil, err
			}
			defer rc.Close()
			raw, err := io.ReadAll(rc)
			if err != nil {
				return nil, err
			}
			_, m, _, perr := parseManifestBytes("", raw)
			return m, perr
		}
	}
	return nil, fmt.Errorf("%s not found in archive %s", ManifestFileName, zipPath)
}

// ExtractPackage safely extracts an .anfproj.zip archive into destDir with Zip Slip protection.
func ExtractPackage(zipPath, destDir string) error {
	zr, err := zip.OpenReader(zipPath)
	if err != nil {
		return err
	}
	defer zr.Close()

	absDest, err := filepath.Abs(destDir)
	if err != nil {
		return err
	}
	stageDir, cleanup, err := workbench.MakeStageDir(absDest)
	if err != nil {
		return err
	}
	defer cleanup()

	destPrefix := filepath.Clean(stageDir) + string(os.PathSeparator)

	for _, f := range zr.File {
		relName := filepath.FromSlash(f.Name)
		if filepath.IsAbs(relName) || strings.HasPrefix(relName, "..") {
			return fmt.Errorf("unsafe archive entry path: %q", f.Name)
		}
		targetPath := filepath.Clean(filepath.Join(stageDir, relName))
		if targetPath != filepath.Clean(stageDir) && !strings.HasPrefix(targetPath, destPrefix) {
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
		_, cerr := io.Copy(out, rc)
		_ = rc.Close()
		oerr := out.Close()
		if cerr != nil {
			return cerr
		}
		if oerr != nil {
			return oerr
		}
	}

	return workbench.AtomicSwapDir(stageDir, absDest)
}
