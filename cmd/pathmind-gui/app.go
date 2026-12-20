//go:build windows

package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"time"

	"github.com/wailsapp/wails/v2/pkg/runtime"

	"pathmind/internal/db"
	"pathmind/internal/model"
	"pathmind/internal/scanner"
	"pathmind/internal/search"
	"pathmind/internal/watcher"
)

// action is a serialized UI/background request handled by the event loop.
type action int

const (
	actShow action = iota
	actHide
	actToggle
	actRescan
	actQuit
)

// SearchResult is one row shown in the overlay.
type SearchResult struct {
	Path   string  `json:"path"`
	Name   string  `json:"name"`
	Dir    string  `json:"dir"`
	Score  float32 `json:"score"`
	Source string  `json:"source"`
}

// StatusInfo is pushed to the frontend as the "pathmind:status" event.
type StatusInfo struct {
	Scanning bool   `json:"scanning"`
	Indexed  int    `json:"indexed"`
	Model    bool   `json:"model"`
	Message  string `json:"message"`
}

// App is the Wails-bound application object. It owns the database, embedder,
// background watcher, system tray and global hotkey.
type App struct {
	ctx      context.Context
	db       *db.DB
	emb      *model.Embedder
	searcher *search.Searcher

	visible bool // only touched by the event-loop goroutine

	actions chan action

	scanning    atomic.Int32
	watchCancel context.CancelFunc
}

// NewApp creates the application object and opens the database / loads the
// model up front (before wails.Run), so the binding methods below can never
// observe a half-initialized state.
func NewApp() *App {
	a := &App{actions: make(chan action, 16)}
	a.db = openDBBestEffort()
	a.emb = loadModelBestEffort()
	if a.db != nil {
		a.searcher = search.New(a.db, a.emb)
	}
	return a
}

// ---- bindings invoked from the frontend (JavaScript) ----

// Search runs the hybrid FTS + tags + semantic search and returns up to 30 rows.
func (a *App) Search(query string) ([]SearchResult, error) {
	q := strings.TrimSpace(query)
	if q == "" || a.searcher == nil {
		return nil, nil
	}
	results, err := a.searcher.Search(q, search.Options{Limit: 30})
	if err != nil {
		return nil, err
	}
	out := make([]SearchResult, 0, len(results))
	for _, r := range results {
		out = append(out, SearchResult{
			Path:   r.Path,
			Name:   filepath.Base(r.Path),
			Dir:    filepath.Dir(r.Path),
			Score:  r.Score,
			Source: r.Source,
		})
	}
	return out, nil
}

// OpenPath opens a file with its default Windows application and hides the overlay.
func (a *App) OpenPath(path string) error {
	path = strings.TrimSpace(path)
	if path == "" {
		return nil
	}
	a.enqueue(actHide)
	return openWithDefaultApp(path)
}

// ShowOverlay asks the event loop to show the search window.
func (a *App) ShowOverlay() { a.enqueue(actShow) }

// HideOverlay asks the event loop to hide the search window.
func (a *App) HideOverlay() { a.enqueue(actHide) }

// ToggleOverlay asks the event loop to toggle the search window.
func (a *App) ToggleOverlay() { a.enqueue(actToggle) }

// Rescan asks the event loop to re-index the personal folders.
func (a *App) Rescan() { a.enqueue(actRescan) }

// Status returns the current index/model state.
func (a *App) Status() StatusInfo {
	return a.buildStatus(a.scanning.Load() == 1)
}

// TriggerHotkey is called by the global-hotkey window proc (message-loop thread).
func (a *App) TriggerHotkey() { a.enqueue(actToggle) }

// ---- lifecycle ----

func (a *App) startup(ctx context.Context) {
	a.ctx = ctx

	a.startWatcher()
	a.startTray()
	go a.eventLoop()

	// First run: populate the index if it is empty, otherwise report status.
	if a.db != nil {
		if n, err := a.db.CountFiles(); err == nil && n == 0 {
			a.startScan()
		} else {
			a.emitStatus(a.buildStatus(false))
		}
	}

	go func() {
		if err := runHotkeyListener(a.TriggerHotkey); err != nil {
			log.Printf("pathmind: global hotkey unavailable: %v", err)
		}
	}()
}

func (a *App) shutdown(_ context.Context) {
	if a.watchCancel != nil {
		a.watchCancel()
	}
	trayQuit()
	if a.db != nil {
		_ = a.db.Close()
	}
}

func (a *App) enqueue(act action) {
	select {
	case a.actions <- act:
	default:
	}
}

// eventLoop serializes all overlay/window actions on one goroutine so Wails
// runtime calls never run concurrently.
func (a *App) eventLoop() {
	for act := range a.actions {
		switch act {
		case actShow:
			a.doShow()
		case actHide:
			a.doHide()
		case actToggle:
			if a.visible {
				a.doHide()
			} else {
				a.doShow()
			}
		case actRescan:
			a.startScan()
		case actQuit:
			a.doQuit()
			return
		}
	}
}

func (a *App) doShow() {
	a.visible = true
	runtime.WindowSetAlwaysOnTop(a.ctx, true)
	runtime.WindowCenter(a.ctx)
	runtime.WindowShow(a.ctx)
	runtime.WindowExecJS(a.ctx, "window.pathmindShow && window.pathmindShow();")
}

func (a *App) doHide() {
	a.visible = false
	runtime.WindowHide(a.ctx)
}

func (a *App) doQuit() {
	runtime.Quit(a.ctx)
}

// startScan indexes (or incrementally refreshes) the personal folders in the
// background. Concurrent calls are ignored while a scan is running.
func (a *App) startScan() {
	if a.db == nil {
		return
	}
	if a.scanning.Swap(1) == 1 {
		return
	}
	a.emitStatus(a.buildStatus(true))
	systraySetTooltip("pathmind — indexing…")
	go func() {
		defer a.scanning.Store(0)
		var last time.Time
		opts := scanner.Options{
			Embedder: a.emb,
			Progress: func(_ string, indexed, _ int) {
				if time.Since(last) > 400*time.Millisecond {
					last = time.Now()
					systraySetTooltip(fmt.Sprintf("pathmind — %d indexed", indexed))
				}
			},
		}
		stats, err := scanner.Scan(context.Background(), a.db, opts)
		if err != nil {
			log.Printf("pathmind: scan error: %v", err)
		}
		a.emitStatus(a.buildStatus(false))
		systraySetTooltip(fmt.Sprintf("pathmind — %d files indexed", stats.Indexed))
	}()
}

// startWatcher runs the background Downloads watcher (indexes new files and
// learns move habits). Failures are non-fatal.
func (a *App) startWatcher() {
	if a.db == nil {
		return
	}
	w, err := watcher.New(a.db, a.emb, watcher.Options{
		Log: func(format string, args ...any) {
			log.Printf("pathmind watch: "+format, args...)
		},
	})
	if err != nil {
		log.Printf("pathmind: watcher unavailable: %v", err)
		return
	}
	ctx, cancel := context.WithCancel(context.Background())
	a.watchCancel = cancel
	go func() {
		if err := w.Run(ctx); err != nil && ctx.Err() == nil {
			log.Printf("pathmind: watcher stopped: %v", err)
		}
	}()
}

func (a *App) buildStatus(scanning bool) StatusInfo {
	n := 0
	if a.db != nil {
		if c, err := a.db.CountFiles(); err == nil {
			n = c
		}
	}
	msg := fmt.Sprintf("%d files indexed", n)
	switch {
	case scanning:
		msg = "Indexing your files…"
	case n == 0:
		msg = "No files indexed yet — use Rescan from the tray icon."
	case a.emb == nil:
		msg = fmt.Sprintf("%d files indexed (FTS only)", n)
	}
	return StatusInfo{Scanning: scanning, Indexed: n, Model: a.emb != nil, Message: msg}
}

func (a *App) emitStatus(s StatusInfo) {
	if a.ctx != nil {
		runtime.EventsEmit(a.ctx, "pathmind:status", s)
	}
}

// ---- helpers ----

func openDBBestEffort() *db.DB {
	d, err := db.Open("")
	if err != nil {
		log.Printf("pathmind: could not open database: %v", err)
		return nil
	}
	return d
}

func looksLikeModelDir(dir string) bool {
	st1, err1 := os.Stat(filepath.Join(dir, "model_quantized.onnx"))
	st2, err2 := os.Stat(filepath.Join(dir, "vocab.txt"))
	return err1 == nil && !st1.IsDir() && err2 == nil && !st2.IsDir()
}

// modelCandidates mirrors the CLI's model lookup so the bundled models/ folder
// next to pathmind.exe is found first.
func modelCandidates() []string {
	var c []string
	if env := os.Getenv("PATHMIND_MODEL_DIR"); env != "" {
		c = append(c, env)
	}
	if cwd, err := os.Getwd(); err == nil {
		c = append(c, filepath.Join(cwd, "models"))
	}
	if exe, err := os.Executable(); err == nil {
		d := filepath.Dir(exe)
		c = append(c,
			filepath.Join(d, "models"),
			filepath.Join(d, "..", "models"),
			filepath.Join(d, "..", "..", "models"),
			filepath.Join(d, "..", "share", "pathmind", "models"),
		)
	}
	if home, err := os.UserHomeDir(); err == nil {
		c = append(c,
			filepath.Join(home, ".local", "share", "pathmind", "models"),
			filepath.Join(home, ".cache", "pathmind", "models"),
		)
	}
	return c
}

func loadModelBestEffort() *model.Embedder {
	for _, dir := range modelCandidates() {
		if !looksLikeModelDir(dir) {
			continue
		}
		emb, err := model.LoadEmbedder(dir)
		if err != nil {
			log.Printf("pathmind: model load failed (%s): %v", dir, err)
			continue
		}
		return emb
	}
	return nil
}

// openWithDefaultApp opens a path with its registered default application.
func openWithDefaultApp(path string) error {
	// url.dll,FileProtocolHandler opens files (and URLs) with the default app.
	if err := exec.Command("rundll32", "url.dll,FileProtocolHandler", path).Start(); err == nil {
		return nil
	}
	// Fallback: explorer.exe also honors the default association.
	if err := exec.Command("explorer.exe", path).Start(); err != nil {
		return fmt.Errorf("open %s: %w", path, err)
	}
	return nil
}
