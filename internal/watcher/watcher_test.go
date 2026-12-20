package watcher_test

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"pathmind/internal/db"
	"pathmind/internal/watcher"
)

func waitFor(t *testing.T, timeout time.Duration, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

func TestWatcherIndexesAndLearnsMoves(t *testing.T) {
	home := t.TempDir()
	downloads := filepath.Join(home, "Downloads")
	documents := filepath.Join(home, "Documents")
	if err := os.MkdirAll(downloads, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(documents, 0o755); err != nil {
		t.Fatal(err)
	}
	d, err := db.Open(filepath.Join(t.TempDir(), "watch.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()

	w, err := watcher.New(d, nil, watcher.Options{
		Home:      home,
		Downloads: downloads,
		Debounce:  100 * time.Millisecond,
		MoveWait:  5 * time.Second,
	})
	if err != nil {
		t.Fatalf("watcher.New: %v", err)
	}
	defer w.Close()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- w.Run(ctx) }()

	src := filepath.Join(downloads, "report.txt")
	if err := os.WriteFile(src, []byte("hello watcher report content\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	waitFor(t, 8*time.Second, "new file indexed", func() bool {
		f, err := d.GetByPath(src)
		return err == nil && f != nil
	})

	dst := filepath.Join(documents, "report.txt")
	if err := os.Rename(src, dst); err != nil {
		t.Fatal(err)
	}
	waitFor(t, 8*time.Second, "move recorded", func() bool {
		moves, err := d.RecentMoves(10)
		return err == nil && len(moves) == 1
	})
	moves, _ := d.RecentMoves(10)
	if moves[0].FromPath != src || moves[0].ToPath != dst || moves[0].FileName != "report.txt" {
		t.Fatalf("move = %+v", moves[0])
	}
	if f, _ := d.GetByPath(src); f != nil {
		t.Errorf("old path still indexed")
	}
	if f, _ := d.GetByPath(dst); f == nil {
		t.Errorf("new path not indexed after move")
	}

	cancel()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("Run returned error: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("watcher did not stop after cancel")
	}
}

func TestWatcherSkipsHiddenHeavyAndUnrelatedDirs(t *testing.T) {
	home := t.TempDir()
	downloads := filepath.Join(home, "Downloads")
	desktop := filepath.Join(home, "Desktop")
	for _, dir := range []string{
		downloads,
		desktop,
		filepath.Join(downloads, ".hidden", "deep"),
		filepath.Join(downloads, "node_modules", "pkg"),
		filepath.Join(home, "BitNet", "sub"),
		filepath.Join(home, ".config"),
		filepath.Join(home, "Projects"),
	} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	d, err := db.Open(filepath.Join(t.TempDir(), "watch-hidden.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	w, err := watcher.New(d, nil, watcher.Options{
		Home:      home,
		Downloads: downloads,
		Debounce:  50 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("watcher.New: %v", err)
	}
	defer w.Close()
	// Watches should be limited to home, Downloads, and Desktop (not hidden,
	// node_modules, BitNet, Projects, or hidden nested dirs).
	if got := w.WatchDirCount(); got != 3 {
		t.Fatalf("WatchDirCount = %d, want 3 (home, Downloads, Desktop)", got)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- w.Run(ctx) }()

	ignored := []string{
		filepath.Join(downloads, ".part"),
		filepath.Join(downloads, ".hidden", "created.txt"),
		filepath.Join(downloads, "node_modules", "pkg", "new.js"),
		filepath.Join(downloads, "build", "out.txt"),
		filepath.Join(home, "Projects", "new.go"),
	}
	for _, p := range ignored {
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte("ignored content\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	time.Sleep(350 * time.Millisecond)
	for _, p := range ignored {
		if f, err := d.GetByPath(p); err != nil || f != nil {
			t.Errorf("ignored file %s was indexed: rec=%v err=%v", p, f, err)
		}
	}

	// A normal Downloads file must still be indexed.
	okFile := filepath.Join(downloads, "ok.txt")
	if err := os.WriteFile(okFile, []byte("normal content\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	waitFor(t, 5*time.Second, "normal file indexed", func() bool {
		f, err := d.GetByPath(okFile)
		return err == nil && f != nil
	})

	cancel()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("Run returned error: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("watcher did not stop after cancel")
	}
}
