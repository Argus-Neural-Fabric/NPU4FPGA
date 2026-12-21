package web

import (
	"archive/zip"
	"context"
	"embed"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/coreclient"
	"github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/i18n"
)

//go:embed static/*
var staticFS embed.FS

// Server exposes the embedded offline Web UI and REST/SSE endpoints backed by anf-cc.
type Server struct {
	client    *coreclient.Client
	loc       *i18n.Bundle
	uploadDir string
}

// NewServer constructs a Web UI server.
func NewServer(client *coreclient.Client, loc *i18n.Bundle) *Server {
	upDir, err := os.MkdirTemp("", "anf-web-*")
	if err != nil {
		upDir = os.TempDir()
	}
	return &Server{
		client:    client,
		loc:       loc,
		uploadDir: upDir,
	}
}

// Handler returns the HTTP handler mux.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/api/i18n", s.handleI18n)
	mux.HandleFunc("/api/targets", s.handleTargets)
	mux.HandleFunc("/api/upload", s.handleUpload)
	mux.HandleFunc("/api/inspect", s.handleInspect)
	mux.HandleFunc("/api/compile", s.handleCompile)
	mux.HandleFunc("/api/compile/stream", s.handleCompileStream)
	mux.HandleFunc("/api/analyze", s.handleAnalyze)
	mux.HandleFunc("/api/verify", s.handleVerify)
	mux.HandleFunc("/api/bundle/download", s.handleDownloadZip)

	sub, err := fs.Sub(staticFS, "static")
	if err != nil {
		panic(err)
	}
	mux.Handle("/", http.FileServer(http.FS(sub)))
	return mux
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func (s *Server) handleI18n(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodPost {
		var body struct {
			Lang string `json:"lang"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": err.Error()})
			return
		}
		s.loc.SetLocale(body.Lang)
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"active":    s.loc.Active(),
		"available": s.loc.Available(),
		"catalogs":  s.loc.AllCatalogs(),
	})
}

func (s *Server) handleTargets(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), 15*time.Second)
	defer cancel()
	doc, err := s.client.GetTargets(ctx)
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]any{"ok": false, "error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, doc)
}

func (s *Server) handleUpload(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"ok": false, "error": "method not allowed"})
		return
	}
	if err := r.ParseMultipartForm(256 << 20); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": err.Error()})
		return
	}
	file, hdr, err := r.FormFile("file")
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": err.Error()})
		return
	}
	defer file.Close()

	base := filepath.Base(hdr.Filename)
	dst := filepath.Join(s.uploadDir, fmt.Sprintf("%d_%s", time.Now().UnixNano(), base))
	out, err := os.Create(dst)
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]any{"ok": false, "error": err.Error()})
		return
	}
	n, err := io.Copy(out, file)
	_ = out.Close()
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]any{"ok": false, "error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":   true,
		"name": base,
		"path": dst,
		"size": n,
	})
}

func (s *Server) handleInspect(w http.ResponseWriter, r *http.Request) {
	var body struct {
		ONNXPath string `json:"onnx_path"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil || body.ONNXPath == "" {
		writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": "onnx_path required"})
		return
	}
	res, err := s.client.InspectModel(r.Context(), body.ONNXPath)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleCompile(w http.ResponseWriter, r *http.Request) {
	var req coreclient.CompileRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": err.Error()})
		return
	}
	if req.OutDir == "" {
		req.OutDir = filepath.Join(s.uploadDir, fmt.Sprintf("bundle_%d", time.Now().UnixNano()))
	}
	res, err := s.client.CompileStream(r.Context(), req, nil)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, res.Raw)
}

func (s *Server) handleCompileStream(w http.ResponseWriter, r *http.Request) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		s.handleCompile(w, r)
		return
	}
	var req coreclient.CompileRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": err.Error()})
		return
	}
	if req.OutDir == "" {
		req.OutDir = filepath.Join(s.uploadDir, fmt.Sprintf("bundle_%d", time.Now().UnixNano()))
	}

	w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")

	sendSSE := func(eventName string, payload any) {
		b, _ := json.Marshal(payload)
		_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", eventName, b)
		flusher.Flush()
	}

	emittedErr := false
	_, err := s.client.CompileStream(r.Context(), req, func(ev coreclient.CoreEvent) {
		if ev.Event == "error" {
			emittedErr = true
		}
		sendSSE(ev.Event, ev.Raw)
	})
	if err != nil && !emittedErr {
		sendSSE("error", map[string]any{"ok": false, "message": err.Error()})
	}
}

func (s *Server) handleAnalyze(w http.ResponseWriter, r *http.Request) {
	bundleDir := r.URL.Query().Get("bundle")
	if r.Method == http.MethodPost {
		var body struct {
			BundleDir string  `json:"bundle_dir"`
			FreqMHz   float64 `json:"freq_mhz"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err == nil && body.BundleDir != "" {
			bundleDir = body.BundleDir
		}
	}
	if bundleDir == "" {
		writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": "bundle_dir required"})
		return
	}
	res, err := s.client.AnalyzeBundle(r.Context(), bundleDir, 250.0)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleVerify(w http.ResponseWriter, r *http.Request) {
	var body struct {
		BundleDir string `json:"bundle_dir"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil || body.BundleDir == "" {
		writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": "bundle_dir required"})
		return
	}
	res, err := s.client.VerifyBundle(r.Context(), body.BundleDir)
	if err != nil && res == nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleDownloadZip(w http.ResponseWriter, r *http.Request) {
	dir := r.URL.Query().Get("dir")
	if dir == "" {
		http.Error(w, "dir query required", http.StatusBadRequest)
		return
	}
	st, err := os.Stat(dir)
	if err != nil || !st.IsDir() {
		http.Error(w, "bundle dir not found", http.StatusNotFound)
		return
	}
	manifestPath := filepath.Join(dir, "manifest.json")
	mst, err := os.Stat(manifestPath)
	if err != nil || !mst.Mode().IsRegular() {
		http.Error(w, "directory is not a valid ANF bundle (missing manifest.json)", http.StatusBadRequest)
		return
	}
	name := filepath.Base(filepath.Clean(dir))
	if name == "." || name == "" || name == string(filepath.Separator) {
		name = "anf_bundle"
	}
	w.Header().Set("Content-Type", "application/zip")
	w.Header().Set("Content-Disposition", fmt.Sprintf(`attachment; filename="%s.zip"`, strings.ReplaceAll(name, `"`, "")))

	zw := zip.NewWriter(w)
	defer zw.Close()

	entries, err := os.ReadDir(dir)
	if err != nil {
		return
	}
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		f, err := os.Open(filepath.Join(dir, e.Name()))
		if err != nil {
			continue
		}
		zwf, err := zw.Create(e.Name())
		if err == nil {
			_, _ = io.Copy(zwf, f)
		}
		_ = f.Close()
	}
}
