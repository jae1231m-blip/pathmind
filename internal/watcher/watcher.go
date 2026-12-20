package watcher

import (
	"context"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/fsnotify/fsnotify"

	"pathmind/internal/db"
	"pathmind/internal/model"
	"pathmind/internal/scanner"
)

// Options configures the Downloads watcher.
type Options struct {
	Home      string
	Downloads string
	Debounce  time.Duration
	MoveWait  time.Duration
	Log       func(format string, args ...any)
}

type pendingMove struct {
	from string
	at   time.Time
}

// Watcher observes Downloads (and likely destination directories) for new files
// and user moves, indexing new content and recording move habits.
type Watcher struct {
	db       *db.DB
	emb      *model.Embedder
	home     string
	download string
	debounce time.Duration
	moveWait time.Duration
	logf     func(format string, args ...any)
	fsw      *fsnotify.Watcher

	mu        sync.Mutex
	watched   map[string]bool
	pending   map[string]pendingMove
	timers    map[string]*time.Timer
	indexMu   sync.Mutex
	closed    bool
	closeOnce sync.Once
}

// New creates a watcher and registers initial fsnotify watches.
func New(d *db.DB, emb *model.Embedder, opts Options) (*Watcher, error) {
	dl := opts.Downloads
	if dl == "" {
		h, err := os.UserHomeDir()
		if err != nil {
			return nil, err
		}
		dl = filepath.Join(h, "Downloads")
	}
	var err error
	dl, err = filepath.Abs(dl)
	if err != nil {
		return nil, err
	}
	home := opts.Home
	if home == "" {
		// When watching a custom Downloads path, treat its parent as the home
		// root so moves into sibling directories are observed too.
		if filepath.Base(dl) == "Downloads" {
			home = filepath.Dir(dl)
		} else {
			h, err := os.UserHomeDir()
			if err != nil {
				return nil, err
			}
			home = h
		}
	}
	home, err = filepath.Abs(home)
	if err != nil {
		return nil, err
	}
	if st, err := os.Stat(dl); err != nil {
		return nil, fmt.Errorf("downloads dir %s: %w", dl, err)
	} else if !st.IsDir() {
		return nil, fmt.Errorf("downloads path is not a directory: %s", dl)
	}
	if opts.Debounce <= 0 {
		opts.Debounce = 900 * time.Millisecond
	}
	if opts.MoveWait <= 0 {
		opts.MoveWait = 5 * time.Second
	}
	if opts.Log == nil {
		opts.Log = func(format string, args ...any) {}
	}
	fsw, err := fsnotify.NewWatcher()
	if err != nil {
		return nil, err
	}
	w := &Watcher{
		db:       d,
		emb:      emb,
		home:     home,
		download: dl,
		debounce: opts.Debounce,
		moveWait: opts.MoveWait,
		logf:     opts.Log,
		fsw:      fsw,
		watched:  make(map[string]bool),
		pending:  make(map[string]pendingMove),
		timers:   make(map[string]*time.Timer),
	}
	// Watch Downloads recursively (full depth).
	if err := w.addTree(dl, -1); err != nil {
		w.Close()
		return nil, err
	}
	// Watch the home root and the main personal folders (bounded depth) so
	// moves out of Downloads into e.g. Documents/Projects are observed without
	// adding watches across huge top-level code repositories. Skip hidden and
	// heavy dev directories.
	w.addDir(home)
	entries, err := os.ReadDir(home)
	if err == nil {
		for _, de := range entries {
			if !de.IsDir() {
				continue
			}
			if scanner.ShouldSkipDir(de.Name()) || !scanner.IsDefaultHomeDir(de.Name()) {
				continue
			}
			p := filepath.Join(home, de.Name())
			if p == dl {
				continue
			}
			_ = w.addTree(p, 2)
		}
	}
	return w, nil
}

// shouldIgnorePath reports whether path is a hidden file/directory or lies
// inside a hidden/heavy dev directory relative to the watched roots.
func (w *Watcher) shouldIgnorePath(path string) bool {
	if scanner.ShouldSkipFile(filepath.Base(path)) {
		return true
	}
	for _, root := range []string{w.download, w.home} {
		if !isUnder(path, root) {
			continue
		}
		rel, err := filepath.Rel(root, path)
		if err != nil || rel == "." {
			continue
		}
		parts := strings.Split(rel, string(filepath.Separator))
		for i, part := range parts {
			if scanner.ShouldSkipFile(part) {
				return true
			}
			if i < len(parts)-1 && scanner.ShouldSkipDir(part) {
				return true
			}
		}
	}
	return false
}

// WatchDirCount returns how many directories currently have fsnotify watches.
func (w *Watcher) WatchDirCount() int {
	w.mu.Lock()
	defer w.mu.Unlock()
	return len(w.watched)
}

func (w *Watcher) addDir(dir string) error {
	dir = filepath.Clean(dir)
	w.mu.Lock()
	if w.watched[dir] {
		w.mu.Unlock()
		return nil
	}
	w.mu.Unlock()
	if err := w.fsw.Add(dir); err != nil {
		return err
	}
	w.mu.Lock()
	w.watched[dir] = true
	w.mu.Unlock()
	return nil
}

func (w *Watcher) addTree(root string, maxDepth int) error {
	root = filepath.Clean(root)
	return filepath.WalkDir(root, func(path string, de fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if !de.IsDir() {
			return nil
		}
		if path != root && scanner.ShouldSkipDir(de.Name()) {
			return fs.SkipDir
		}
		if maxDepth >= 0 {
			rel, rerr := filepath.Rel(root, path)
			if rerr != nil {
				return nil
			}
			if rel != "." {
				depth := len(strings.Split(rel, string(filepath.Separator)))
				if depth > maxDepth {
					return fs.SkipDir
				}
			}
		}
		_ = w.addDir(path)
		return nil
	})
}

func (w *Watcher) isUnderDownloads(path string) bool {
	return isUnder(path, w.download)
}

func isUnder(path, dir string) bool {
	rel, err := filepath.Rel(dir, path)
	if err != nil {
		return false
	}
	if rel == "." {
		return true
	}
	return rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) && !filepath.IsAbs(rel)
}

// Run blocks processing fsnotify events until ctx is cancelled or Close is called.
func (w *Watcher) Run(ctx context.Context) error {
	for {
		select {
		case <-ctx.Done():
			return nil
		case ev, ok := <-w.fsw.Events:
			if !ok {
				return nil
			}
			w.handleEvent(ctx, ev)
		case err, ok := <-w.fsw.Errors:
			if !ok {
				return nil
			}
			w.logf("watcher error: %v", err)
		}
	}
}

// Close releases watches and pending debounce timers.
func (w *Watcher) Close() error {
	var err error
	w.closeOnce.Do(func() {
		w.mu.Lock()
		w.closed = true
		for k, t := range w.timers {
			t.Stop()
			delete(w.timers, k)
		}
		w.mu.Unlock()
		err = w.fsw.Close()
	})
	return err
}

func (w *Watcher) handleEvent(ctx context.Context, ev fsnotify.Event) {
	path := filepath.Clean(ev.Name)
	if path == "" || path == "." {
		return
	}
	base := filepath.Base(path)
	if w.shouldIgnorePath(path) {
		// Ignore all events for hidden files/dirs (e.g. .part, .crdownload,
		// hidden repos/configs) and anything under pruned heavy dev dirs.
		return
	}
	switch {
	case ev.Op&fsnotify.Create != 0:
		if st, err := os.Stat(path); err == nil && st.IsDir() {
			if scanner.ShouldSkipDir(base) {
				return
			}
			// Do not start watching unrelated top-level home directories
			// (only the main personal folders are in the scanner's default scope).
			if filepath.Dir(path) == w.home && !w.isUnderDownloads(path) && !scanner.IsDefaultHomeDir(base) {
				return
			}
			if w.isUnderDownloads(path) {
				_ = w.addTree(path, -1)
			} else {
				_ = w.addTree(path, 1)
			}
			return
		}
		w.handleCreate(ctx, path)
	case ev.Op&fsnotify.Write != 0:
		if w.isUnderDownloads(path) {
			w.scheduleIndex(ctx, path)
		}
	case ev.Op&fsnotify.Rename != 0:
		if w.isUnderDownloads(path) {
			w.recordDeparture(base, path)
		}
	}
}

func (w *Watcher) recordDeparture(base, from string) {
	now := time.Now()
	w.mu.Lock()
	if w.closed {
		w.mu.Unlock()
		return
	}
	key := base + "\x00" + from
	w.pending[key] = pendingMove{from: from, at: now}
	w.mu.Unlock()
	// Expire stale departures that never produced a destination event.
	time.AfterFunc(w.moveWait, func() {
		w.mu.Lock()
		if p, ok := w.pending[key]; ok && p.at.Equal(now) {
			delete(w.pending, key)
		}
		w.mu.Unlock()
	})
}

func (w *Watcher) takeDeparture(base, to string) (string, bool) {
	now := time.Now()
	w.mu.Lock()
	defer w.mu.Unlock()
	prefix := base + "\x00"
	var bestKey string
	var best pendingMove
	found := false
	for k, p := range w.pending {
		if !strings.HasPrefix(k, prefix) {
			continue
		}
		if p.from == to {
			continue
		}
		if now.Sub(p.at) > w.moveWait {
			delete(w.pending, k)
			continue
		}
		if !found || p.at.After(best.at) {
			bestKey, best, found = k, p, true
		}
	}
	if found {
		delete(w.pending, bestKey)
		return best.from, true
	}
	return "", false
}

func (w *Watcher) handleCreate(ctx context.Context, path string) {
	base := filepath.Base(path)
	if from, ok := w.takeDeparture(base, path); ok {
		sameDir := filepath.Dir(from) == filepath.Dir(path)
		if !sameDir {
			if err := w.db.RecordMove(base, from, path); err != nil {
				w.logf("record move failed: %v", err)
			} else {
				w.logf("learned move: %s -> %s", from, path)
			}
		}
		if err := w.db.MoveFile(from, path); err != nil {
			w.logf("update moved file path failed: %v", err)
		}
		if !sameDir {
			w.scheduleIndex(ctx, path)
		} else if w.isUnderDownloads(path) {
			w.scheduleIndex(ctx, path)
		}
		return
	}
	if w.isUnderDownloads(path) {
		w.scheduleIndex(ctx, path)
	}
}

func (w *Watcher) scheduleIndex(ctx context.Context, path string) {
	path = filepath.Clean(path)
	w.mu.Lock()
	if w.closed {
		w.mu.Unlock()
		return
	}
	if t, ok := w.timers[path]; ok {
		t.Stop()
	}
	var timer *time.Timer
	timer = time.AfterFunc(w.debounce, func() {
		w.mu.Lock()
		if cur, ok := w.timers[path]; ok && cur == timer {
			delete(w.timers, path)
		}
		closed := w.closed
		w.mu.Unlock()
		if closed {
			return
		}
		w.indexPath(ctx, path)
	})
	w.timers[path] = timer
	w.mu.Unlock()
}

func (w *Watcher) indexPath(ctx context.Context, path string) {
	w.indexMu.Lock()
	defer w.indexMu.Unlock()
	if err := ctx.Err(); err != nil {
		return
	}
	if w.shouldIgnorePath(path) {
		return
	}
	info, err := os.Stat(path)
	if err != nil || !info.Mode().IsRegular() || info.Size() == 0 {
		return
	}
	indexed, err := scanner.IndexFile(ctx, w.db, w.emb, path, false)
	if err != nil {
		w.logf("index %s failed: %v", path, err)
		return
	}
	if indexed {
		w.logf("indexed new file: %s", path)
	}
}
