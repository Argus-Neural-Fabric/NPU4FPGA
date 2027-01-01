package calibprep

import (
	"archive/zip"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"testing"
)

func TestPrepareImageDirectoryYOLOAndImageNet(t *testing.T) {
	tmp := t.TempDir()
	imgDir := filepath.Join(tmp, "imgs")
	if err := os.MkdirAll(imgDir, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"02.png", "01.png"} {
		im := image.NewRGBA(image.Rect(0, 0, 12, 8))
		for y := 0; y < 8; y++ {
			for x := 0; x < 12; x++ {
				im.Set(x, y, color.RGBA{R: 255, G: 128, B: 64, A: 255})
			}
		}
		f, err := os.Create(filepath.Join(imgDir, name))
		if err != nil {
			t.Fatal(err)
		}
		if err := png.Encode(f, im); err != nil {
			_ = f.Close()
			t.Fatal(err)
		}
		_ = f.Close()
	}

	cfg, err := ResolvePreset("yolo", "detection")
	if err != nil {
		t.Fatal(err)
	}
	prep, err := Prepare(imgDir, []int64{1, 3, 16, 16}, cfg, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer prep.Cleanup()
	if !prep.Converted || prep.SampleCount != 2 || prep.SourceKind != "images_dir" {
		t.Fatalf("unexpected prepared result: %+v", prep)
	}

	zr, err := zip.OpenReader(prep.Path)
	if err != nil {
		t.Fatal(err)
	}
	defer zr.Close()
	if len(zr.File) != 2 {
		t.Fatalf("expected 2 entries in npz, got %d", len(zr.File))
	}
	if zr.File[0].Method != zip.Store {
		t.Fatalf("expected ZIP_STORED entry, got method=%d", zr.File[0].Method)
	}
}
