package web

import (
	"archive/zip"
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"net/url"
	"path/filepath"
	"strings"
	"testing"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/coreclient"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/i18n"
)

func pbVarint(out *bytes.Buffer, v uint64) {
	for v >= 0x80 {
		out.WriteByte(byte(v) | 0x80)
		v >>= 7
	}
	out.WriteByte(byte(v))
}

func pbTag(out *bytes.Buffer, field uint64, wire uint64) {
	pbVarint(out, (field<<3)|wire)
}

func pbBytes(out *bytes.Buffer, field uint64, data []byte) {
	pbTag(out, field, 2)
	pbVarint(out, uint64(len(data)))
	out.Write(data)
}

func pbString(out *bytes.Buffer, field uint64, s string) {
	pbBytes(out, field, []byte(s))
}

func pbInt(out *bytes.Buffer, field uint64, v uint64) {
	pbTag(out, field, 0)
	pbVarint(out, v)
}

func makeValueInfo(name string, dims []int64) []byte {
	var shape bytes.Buffer
	for _, d := range dims {
		var dim bytes.Buffer
		pbInt(&dim, 1, uint64(d))
		pbBytes(&shape, 1, dim.Bytes())
	}
	var tt bytes.Buffer
	pbInt(&tt, 1, 1) // FLOAT
	pbBytes(&tt, 2, shape.Bytes())
	var tp bytes.Buffer
	pbBytes(&tp, 1, tt.Bytes())
	var vi bytes.Buffer
	pbString(&vi, 1, name)
	pbBytes(&vi, 2, tp.Bytes())
	return vi.Bytes()
}

func makeFloatTensor(name string, dims []int64, vals []float32) []byte {
	var t bytes.Buffer
	for _, d := range dims {
		pbInt(&t, 1, uint64(d))
	}
	pbInt(&t, 2, 1) // FLOAT
	pbString(&t, 8, name)
	raw := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
	}
	pbBytes(&t, 9, raw)
	return t.Bytes()
}

func makeIntsAttr(name string, vals []int64) []byte {
	var a bytes.Buffer
	pbString(&a, 1, name)
	for _, v := range vals {
		pbInt(&a, 8, uint64(v))
	}
	pbInt(&a, 20, 7) // AttributeProto.INTS
	return a.Bytes()
}

// buildMinimalConvONNX constructs a valid static 1x1 Conv ONNX ModelProto ([1,16,8,8] -> [1,16,8,8]).
func buildMinimalConvONNX() []byte {
	w := make([]float32, 16*16)
	for i := 0; i < 16; i++ {
		w[i*16+i] = 1.0
	}
	var node bytes.Buffer
	pbString(&node, 1, "x")
	pbString(&node, 1, "w")
	pbString(&node, 2, "y")
	pbString(&node, 3, "conv0")
	pbString(&node, 4, "Conv")
	pbBytes(&node, 5, makeIntsAttr("kernel_shape", []int64{1, 1}))
	pbBytes(&node, 5, makeIntsAttr("strides", []int64{1, 1}))
	pbBytes(&node, 5, makeIntsAttr("pads", []int64{0, 0, 0, 0}))

	var graph bytes.Buffer
	pbBytes(&graph, 1, node.Bytes())
	pbString(&graph, 2, "minimal_conv")
	pbBytes(&graph, 5, makeFloatTensor("w", []int64{16, 16, 1, 1}, w))
	pbBytes(&graph, 11, makeValueInfo("x", []int64{1, 16, 8, 8}))
	pbBytes(&graph, 12, makeValueInfo("y", []int64{1, 16, 8, 8}))

	var opset bytes.Buffer
	pbString(&opset, 1, "")
	pbInt(&opset, 2, 13)

	var model bytes.Buffer
	pbInt(&model, 1, 8)
	pbBytes(&model, 7, graph.Bytes())
	pbBytes(&model, 8, opset.Bytes())
	return model.Bytes()
}

func TestWebUIEndpoints(t *testing.T) {
	loc, err := i18n.NewBundle("", "zh-CN")
	if err != nil {
		t.Fatal(err)
	}
	bin, err := coreclient.DiscoverCoreBin(filepath.Join("..", "..", "..", "core", "build", "anf-cc.exe"))
	if err != nil {
		t.Skip("anf-cc.exe not present; skipping live web integration test")
	}
	srv := NewServer(&coreclient.Client{CoreBin: bin}, loc)
	h := srv.Handler()

	// 1. Offline UI served
	req := httptest.NewRequest(http.MethodGet, "/", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "ANF Compiler Workbench") {
		t.Fatalf("GET / failed: code=%d", rec.Code)
	}
	if strings.Contains(rec.Body.String(), "https://") || strings.Contains(rec.Body.String(), "http://") {
		t.Fatalf("Web UI HTML must not depend on external CDNs")
	}

	// 2. i18n endpoint + runtime switch
	req = httptest.NewRequest(http.MethodPost, "/api/i18n", bytes.NewBufferString(`{"lang":"en-US"}`))
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("POST /api/i18n failed: %d", rec.Code)
	}
	var i18nRes map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &i18nRes); err != nil || i18nRes["active"] != "en-US" {
		t.Fatalf("unexpected i18n response: %s", rec.Body.String())
	}

	// 3. Dynamic targets schema endpoint
	req = httptest.NewRequest(http.MethodGet, "/api/targets", nil)
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "kv260") {
		t.Fatalf("GET /api/targets failed: %d %s", rec.Code, rec.Body.String())
	}

	// 4. Self-contained upload -> inspect -> compile/stream -> zip download
	var mpBuf bytes.Buffer
	mw := multipart.NewWriter(&mpBuf)
	fw, err := mw.CreateFormFile("file", "minimal_conv.onnx")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := fw.Write(buildMinimalConvONNX()); err != nil {
		t.Fatal(err)
	}
	_ = mw.Close()

	req = httptest.NewRequest(http.MethodPost, "/api/upload", &mpBuf)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("POST /api/upload failed: %d %s", rec.Code, rec.Body.String())
	}
	var upRes struct {
		OK   bool   `json:"ok"`
		Path string `json:"path"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &upRes); err != nil || !upRes.OK || upRes.Path == "" {
		t.Fatalf("unexpected upload response: %s", rec.Body.String())
	}

	inspectBody, _ := json.Marshal(map[string]any{"onnx_path": upRes.Path})
	req = httptest.NewRequest(http.MethodPost, "/api/inspect", bytes.NewReader(inspectBody))
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"node_count":1`) {
		t.Fatalf("POST /api/inspect failed: %d %s", rec.Code, rec.Body.String())
	}

	outDir := filepath.Join(t.TempDir(), "bundle_out")
	compBody, _ := json.Marshal(coreclient.CompileRequest{
		Target:   "kv260",
		ONNXPath: upRes.Path,
		OutDir:   outDir,
		Params: map[string]any{
			"pipeline": "detection",
			"verify":   true,
			"freq_mhz": 250.0,
		},
	})
	req = httptest.NewRequest(http.MethodPost, "/api/compile/stream", bytes.NewReader(compBody))
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	sse := rec.Body.String()
	if rec.Code != http.StatusOK || !strings.Contains(sse, "event: progress") || !strings.Contains(sse, "event: result") {
		t.Fatalf("POST /api/compile/stream failed: %d %s", rec.Code, sse)
	}
	if !strings.Contains(sse, `"passed":true`) {
		t.Fatalf("expected VM verify passed=true in SSE result: %s", sse)
	}

	// Valid bundle download succeeds and contains manifest.json
	req = httptest.NewRequest(http.MethodGet, "/api/bundle/download?dir="+url.QueryEscape(outDir), nil)
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /api/bundle/download (valid) failed: %d %s", rec.Code, rec.Body.String())
	}
	zr, err := zip.NewReader(bytes.NewReader(rec.Body.Bytes()), int64(rec.Body.Len()))
	if err != nil {
		t.Fatalf("invalid zip returned: %v", err)
	}
	foundManifest := false
	for _, f := range zr.File {
		if f.Name == "manifest.json" {
			foundManifest = true
			break
		}
	}
	if !foundManifest {
		t.Fatalf("downloaded zip missing manifest.json")
	}

	// Non-bundle directory must be rejected with 400 Bad Request
	nonBundleDir := t.TempDir()
	req = httptest.NewRequest(http.MethodGet, "/api/bundle/download?dir="+url.QueryEscape(nonBundleDir), nil)
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for non-bundle dir download, got %d", rec.Code)
	}
}
