package calibprep

import (
	"archive/zip"
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// PreprocessConfig controls deterministic Go-side image-to-NCHW float32 conversion (zero CGO).
type PreprocessConfig struct {
	Preset     string     // auto, yolo, imagenet, raw-01, custom
	ResizeMode string     // bilinear, letterbox
	BGR        bool       // false = RGB, true = BGR
	Scale      float64    // e.g. 1.0/255.0
	Mean       [3]float64 // subtracted after Scale
	Std        [3]float64 // divided after Mean
	PadValue   uint8      // letterbox pad value (default 114)
}

// ResolvePreset returns a fully populated PreprocessConfig for a named preset and pipeline.
func ResolvePreset(preset, pipeline string) (PreprocessConfig, error) {
	p := strings.ToLower(strings.TrimSpace(preset))
	if p == "" || p == "auto" {
		if pipeline == "classification" {
			p = "imagenet"
		} else {
			p = "yolo"
		}
	}
	switch p {
	case "yolo":
		return PreprocessConfig{
			Preset:     "yolo",
			ResizeMode: "letterbox",
			BGR:        false,
			Scale:      1.0 / 255.0,
			Mean:       [3]float64{0, 0, 0},
			Std:        [3]float64{1, 1, 1},
			PadValue:   114,
		}, nil
	case "imagenet":
		return PreprocessConfig{
			Preset:     "imagenet",
			ResizeMode: "bilinear",
			BGR:        false,
			Scale:      1.0 / 255.0,
			Mean:       [3]float64{0.485, 0.456, 0.406},
			Std:        [3]float64{0.229, 0.224, 0.225},
			PadValue:   0,
		}, nil
	case "raw-01", "raw01", "01":
		return PreprocessConfig{
			Preset:     "raw-01",
			ResizeMode: "bilinear",
			BGR:        false,
			Scale:      1.0 / 255.0,
			Mean:       [3]float64{0, 0, 0},
			Std:        [3]float64{1, 1, 1},
			PadValue:   0,
		}, nil
	case "custom":
		return PreprocessConfig{
			Preset:     "custom",
			ResizeMode: "bilinear",
			BGR:        false,
			Scale:      1.0 / 255.0,
			Mean:       [3]float64{0, 0, 0},
			Std:        [3]float64{1, 1, 1},
			PadValue:   114,
		}, nil
	default:
		return PreprocessConfig{}, fmt.Errorf("unknown image preprocessing preset %q (expected auto|yolo|imagenet|raw-01|custom)", preset)
	}
}

// PreparedSource describes the tensor path ready for anf-cc and an optional cleanup callback.
type PreparedSource struct {
	Path        string
	Converted   bool
	SourceKind  string // passthrough, images_dir, image_file, image_list, npz_decompressed
	SampleCount int
	PresetUsed  string
	Cleanup     func()
}

func isImageExt(ext string) bool {
	switch strings.ToLower(ext) {
	case ".jpg", ".jpeg", ".png":
		return true
	default:
		return false
	}
}

const maxNPZDecompressBytes = int64(1) << 30 // 1 GiB cap

// Prepare inspects calibPath without cancellation context.
func Prepare(calibPath string, targetShape []int64, cfg PreprocessConfig, maxSamples int) (*PreparedSource, error) {
	return PrepareContext(context.Background(), calibPath, targetShape, cfg, maxSamples)
}

// PrepareContext inspects calibPath; if it points to images (single JPG/PNG, directory of images,
// or text list of image paths) or a DEFLATE-compressed .npz, it deterministically converts
// them into an uncompressed ZIP_STORED .npz for zero-dependency anf-cc, honoring ctx cancellation.
func PrepareContext(ctx context.Context, calibPath string, targetShape []int64, cfg PreprocessConfig, maxSamples int) (*PreparedSource, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if strings.TrimSpace(calibPath) == "" {
		return &PreparedSource{Path: "", SourceKind: "passthrough", Cleanup: func() {}}, nil
	}
	info, err := os.Stat(calibPath)
	if err != nil {
		return nil, err
	}

	// Case 1: compressed .npz -> unpack to ZIP_STORED temp .npz if needed
	if !info.IsDir() && strings.EqualFold(filepath.Ext(calibPath), ".npz") {
		needsUnpack, uerr := npzHasCompression(calibPath)
		if uerr != nil {
			return nil, uerr
		}
		if !needsUnpack {
			return &PreparedSource{Path: calibPath, SourceKind: "passthrough", Cleanup: func() {}}, nil
		}
		tmpFile, n, derr := decompressNPZToStored(ctx, calibPath, maxSamples)
		if derr != nil {
			return nil, derr
		}
		return &PreparedSource{
			Path:        tmpFile,
			Converted:   true,
			SourceKind:  "npz_decompressed",
			SampleCount: n,
			Cleanup:     func() { _ = os.Remove(tmpFile) },
		}, nil
	}

	// Collect image paths if input is image file, image directory, or text list of images
	var imgPaths []string
	sourceKind := ""
	if info.IsDir() {
		entries, rerr := os.ReadDir(calibPath)
		if rerr != nil {
			return nil, rerr
		}
		hasTensor := false
		for _, e := range entries {
			if e.IsDir() {
				continue
			}
			ext := strings.ToLower(filepath.Ext(e.Name()))
			if ext == ".npy" || ext == ".npz" {
				hasTensor = true
			} else if isImageExt(ext) {
				imgPaths = append(imgPaths, filepath.Join(calibPath, e.Name()))
			}
		}
		if hasTensor && len(imgPaths) == 0 {
			return &PreparedSource{Path: calibPath, SourceKind: "passthrough", Cleanup: func() {}}, nil
		}
		if len(imgPaths) == 0 {
			return &PreparedSource{Path: calibPath, SourceKind: "passthrough", Cleanup: func() {}}, nil
		}
		sort.Strings(imgPaths)
		sourceKind = "images_dir"
	} else if isImageExt(filepath.Ext(calibPath)) {
		imgPaths = []string{calibPath}
		sourceKind = "image_file"
	} else if ext := strings.ToLower(filepath.Ext(calibPath)); ext == ".txt" || ext == ".list" {
		lines, lerr := readNonEmptyLines(calibPath)
		if lerr != nil {
			return nil, lerr
		}
		allImages := len(lines) > 0
		baseDir := filepath.Dir(calibPath)
		for _, ln := range lines {
			if !isImageExt(filepath.Ext(ln)) {
				allImages = false
				break
			}
			p := ln
			if !filepath.IsAbs(p) {
				p = filepath.Join(baseDir, p)
			}
			imgPaths = append(imgPaths, p)
		}
		if !allImages {
			return &PreparedSource{Path: calibPath, SourceKind: "passthrough", Cleanup: func() {}}, nil
		}
		sourceKind = "image_list"
	} else {
		return &PreparedSource{Path: calibPath, SourceKind: "passthrough", Cleanup: func() {}}, nil
	}

	if len(targetShape) != 4 || targetShape[0] != 1 {
		return nil, fmt.Errorf("image calibration requires static [1,C,H,W] model input shape, got %v", targetShape)
	}
	c, h, w := int(targetShape[1]), int(targetShape[2]), int(targetShape[3])
	if h <= 0 || w <= 0 {
		return nil, fmt.Errorf("image calibration requires positive H,W dimensions, got %v", targetShape)
	}
	if c != 3 && c != 1 {
		return nil, fmt.Errorf("image calibration supports 1 or 3 input channels, model expects C=%d", c)
	}
	if maxSamples > 0 && len(imgPaths) > maxSamples {
		imgPaths = imgPaths[:maxSamples]
	}

	tmpF, err := os.CreateTemp("", "anf-calib-images-*.npz")
	if err != nil {
		return nil, err
	}
	tmpPath := tmpF.Name()
	zw := zip.NewWriter(tmpF)

	for idx, ip := range imgPaths {
		if err := ctx.Err(); err != nil {
			_ = zw.Close()
			_ = tmpF.Close()
			_ = os.Remove(tmpPath)
			return nil, err
		}
		tensor, perr := loadAndPreprocessImage(ip, c, h, w, cfg)
		if perr != nil {
			_ = zw.Close()
			_ = tmpF.Close()
			_ = os.Remove(tmpPath)
			return nil, fmt.Errorf("preprocess %s: %w", ip, perr)
		}
		npyBytes := encodeFloat32NPY([]int64{1, int64(c), int64(h), int64(w)}, tensor)
		entryName := fmt.Sprintf("img_%05d_%s.npy", idx, sanitizeZipStem(filepath.Base(ip)))
		hdr := &zip.FileHeader{
			Name:   entryName,
			Method: zip.Store,
		}
		wtr, cerr := zw.CreateHeader(hdr)
		if cerr != nil {
			_ = zw.Close()
			_ = tmpF.Close()
			_ = os.Remove(tmpPath)
			return nil, cerr
		}
		if _, werr := wtr.Write(npyBytes); werr != nil {
			_ = zw.Close()
			_ = tmpF.Close()
			_ = os.Remove(tmpPath)
			return nil, werr
		}
	}
	if err := zw.Close(); err != nil {
		_ = tmpF.Close()
		_ = os.Remove(tmpPath)
		return nil, err
	}
	if err := tmpF.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return nil, err
	}

	return &PreparedSource{
		Path:        tmpPath,
		Converted:   true,
		SourceKind:  sourceKind,
		SampleCount: len(imgPaths),
		PresetUsed:  cfg.Preset,
		Cleanup:     func() { _ = os.Remove(tmpPath) },
	}, nil
}

func sanitizeZipStem(name string) string {
	ext := filepath.Ext(name)
	stem := strings.TrimSuffix(name, ext)
	var b strings.Builder
	for _, r := range stem {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '_' || r == '-' {
			b.WriteRune(r)
		} else {
			b.WriteByte('_')
		}
	}
	if b.Len() == 0 {
		return "sample"
	}
	return b.String()
}

func readNonEmptyLines(path string) ([]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []string
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		t := strings.TrimSpace(sc.Text())
		if t == "" || strings.HasPrefix(t, "#") {
			continue
		}
		out = append(out, t)
	}
	return out, sc.Err()
}

func npzHasCompression(path string) (bool, error) {
	zr, err := zip.OpenReader(path)
	if err != nil {
		return false, err
	}
	defer zr.Close()
	for _, f := range zr.File {
		if strings.HasSuffix(strings.ToLower(f.Name), ".npy") && f.Method != zip.Store {
			return true, nil
		}
	}
	return false, nil
}

func decompressNPZToStored(ctx context.Context, path string, maxSamples int) (string, int, error) {
	zr, err := zip.OpenReader(path)
	if err != nil {
		return "", 0, err
	}
	defer zr.Close()

	files := make([]*zip.File, 0, len(zr.File))
	for _, f := range zr.File {
		if strings.HasSuffix(strings.ToLower(f.Name), ".npy") {
			files = append(files, f)
		}
	}
	sort.Slice(files, func(i, j int) bool { return files[i].Name < files[j].Name })
	if maxSamples > 0 && len(files) > maxSamples {
		files = files[:maxSamples]
	}

	tmpF, err := os.CreateTemp("", "anf-calib-stored-*.npz")
	if err != nil {
		return "", 0, err
	}
	tmpPath := tmpF.Name()
	zw := zip.NewWriter(tmpF)
	var totalBytes int64

	for _, f := range files {
		if err := ctx.Err(); err != nil {
			_ = zw.Close()
			_ = tmpF.Close()
			_ = os.Remove(tmpPath)
			return "", 0, err
		}
		rc, oerr := f.Open()
		if oerr != nil {
			_ = zw.Close()
			_ = tmpF.Close()
			_ = os.Remove(tmpPath)
			return "", 0, oerr
		}
		// Normalize extension to lowercase .npy so zero-dependency anf-cc always recognizes it.
		entryName := f.Name
		if len(entryName) >= 4 && strings.EqualFold(entryName[len(entryName)-4:], ".npy") {
			entryName = entryName[:len(entryName)-4] + ".npy"
		}
		wtr, herr := zw.CreateHeader(&zip.FileHeader{Name: entryName, Method: zip.Store})
		if herr != nil {
			_ = rc.Close()
			_ = zw.Close()
			_ = tmpF.Close()
			_ = os.Remove(tmpPath)
			return "", 0, herr
		}
		remain := maxNPZDecompressBytes - totalBytes
		if remain < 0 {
			remain = 0
		}
		n, cerr := io.Copy(wtr, io.LimitReader(rc, remain+1))
		_ = rc.Close()
		if cerr != nil {
			_ = zw.Close()
			_ = tmpF.Close()
			_ = os.Remove(tmpPath)
			return "", 0, cerr
		}
		totalBytes += n
		if totalBytes > maxNPZDecompressBytes {
			_ = zw.Close()
			_ = tmpF.Close()
			_ = os.Remove(tmpPath)
			return "", 0, fmt.Errorf("compressed .npz exceeds %d bytes safety cap", maxNPZDecompressBytes)
		}
	}
	if err := zw.Close(); err != nil {
		_ = tmpF.Close()
		_ = os.Remove(tmpPath)
		return "", 0, err
	}
	if err := tmpF.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return "", 0, err
	}
	return tmpPath, len(files), nil
}

func loadAndPreprocessImage(path string, dstC, dstH, dstW int, cfg PreprocessConfig) ([]float32, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		return nil, err
	}
	b := img.Bounds()
	srcW, srcH := b.Dx(), b.Dy()
	if srcW <= 0 || srcH <= 0 {
		return nil, fmt.Errorf("empty image dimensions %dx%d", srcW, srcH)
	}

	// Extract uint8 RGB buffer for fast deterministic bilinear/letterbox sampling
	srcRGB := make([]uint8, srcH*srcW*3)
	for y := 0; y < srcH; y++ {
		for x := 0; x < srcW; x++ {
			r, g, bl, _ := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
			off := (y*srcW + x) * 3
			srcRGB[off+0] = uint8(r >> 8)
			srcRGB[off+1] = uint8(g >> 8)
			srcRGB[off+2] = uint8(bl >> 8)
		}
	}

	// Compute resized RGB [dstH, dstW, 3]
	dstRGB := make([]float64, dstH*dstW*3)
	if cfg.ResizeMode == "letterbox" {
		pad := float64(cfg.PadValue)
		for i := range dstRGB {
			dstRGB[i] = pad
		}
		scale := math.Min(float64(dstW)/float64(srcW), float64(dstH)/float64(srcH))
		newW := int(math.Round(float64(srcW) * scale))
		newH := int(math.Round(float64(srcH) * scale))
		if newW < 1 {
			newW = 1
		}
		if newH < 1 {
			newH = 1
		}
		if newW > dstW {
			newW = dstW
		}
		if newH > dstH {
			newH = dstH
		}
		padX := (dstW - newW) / 2
		padY := (dstH - newH) / 2
		bilinearResizeRGB(srcRGB, srcW, srcH, dstRGB, dstW, newW, newH, padX, padY)
	} else {
		bilinearResizeRGB(srcRGB, srcW, srcH, dstRGB, dstW, dstW, dstH, 0, 0)
	}

	out := make([]float32, dstC*dstH*dstW)
	sc := cfg.Scale
	if sc == 0 {
		sc = 1.0 / 255.0
	}
	plane := dstH * dstW
	for y := 0; y < dstH; y++ {
		for x := 0; x < dstW; x++ {
			off := (y*dstW + x) * 3
			r := dstRGB[off+0]
			g := dstRGB[off+1]
			bl := dstRGB[off+2]
			if dstC == 1 {
				gray := (0.299*r + 0.587*g + 0.114*bl) * sc
				std0 := cfg.Std[0]
				if std0 == 0 {
					std0 = 1
				}
				out[y*dstW+x] = float32((gray - cfg.Mean[0]) / std0)
			} else {
				vals := [3]float64{r, g, bl}
				if cfg.BGR {
					vals = [3]float64{bl, g, r}
				}
				for ch := 0; ch < 3; ch++ {
					sd := cfg.Std[ch]
					if sd == 0 {
						sd = 1
					}
					v := (vals[ch]*sc - cfg.Mean[ch]) / sd
					out[ch*plane+y*dstW+x] = float32(v)
				}
			}
		}
	}
	return out, nil
}

func bilinearResizeRGB(src []uint8, srcW, srcH int, dst []float64, dstStrideW, newW, newH, offX, offY int) {
	sxRatio := float64(srcW) / float64(newW)
	syRatio := float64(srcH) / float64(newH)
	for y := 0; y < newH; y++ {
		sy := (float64(y)+0.5)*syRatio - 0.5
		if sy < 0 {
			sy = 0
		}
		if sy > float64(srcH-1) {
			sy = float64(srcH - 1)
		}
		y0 := int(math.Floor(sy))
		y1 := y0 + 1
		if y1 >= srcH {
			y1 = srcH - 1
		}
		wy := sy - float64(y0)
		for x := 0; x < newW; x++ {
			sx := (float64(x)+0.5)*sxRatio - 0.5
			if sx < 0 {
				sx = 0
			}
			if sx > float64(srcW-1) {
				sx = float64(srcW - 1)
			}
			x0 := int(math.Floor(sx))
			x1 := x0 + 1
			if x1 >= srcW {
				x1 = srcW - 1
			}
			wx := sx - float64(x0)

			o00 := (y0*srcW + x0) * 3
			o01 := (y0*srcW + x1) * 3
			o10 := (y1*srcW + x0) * 3
			o11 := (y1*srcW + x1) * 3
			doff := ((offY+y)*dstStrideW + (offX + x)) * 3
			for c := 0; c < 3; c++ {
				top := float64(src[o00+c])*(1-wx) + float64(src[o01+c])*wx
				bot := float64(src[o10+c])*(1-wx) + float64(src[o11+c])*wx
				dst[doff+c] = top*(1-wy) + bot*wy
			}
		}
	}
}

// encodeFloat32NPY serializes a float32 slice as a NumPy v1.0 .npy buffer (64-byte aligned header).
func encodeFloat32NPY(shape []int64, vals []float32) []byte {
	var sh strings.Builder
	for i, d := range shape {
		if i > 0 {
			sh.WriteString(", ")
		}
		sh.WriteString(fmt.Sprintf("%d", d))
	}
	if len(shape) == 1 {
		sh.WriteString(",")
	}
	hdr := fmt.Sprintf("{'descr': '<f4', 'fortran_order': False, 'shape': (%s), }", sh.String())
	prefix := 10
	rem := (prefix + len(hdr) + 1) % 64
	pad := 0
	if rem != 0 {
		pad = 64 - rem
	}
	hlen := len(hdr) + pad + 1

	var buf bytes.Buffer
	buf.Grow(prefix + hlen + len(vals)*4)
	buf.Write([]byte{0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0})
	_ = binary.Write(&buf, binary.LittleEndian, uint16(hlen))
	buf.WriteString(hdr)
	for i := 0; i < pad; i++ {
		buf.WriteByte(' ')
	}
	buf.WriteByte('\n')
	for _, v := range vals {
		_ = binary.Write(&buf, binary.LittleEndian, math.Float32bits(v))
	}
	return buf.Bytes()
}
