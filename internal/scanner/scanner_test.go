package scanner_test

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"pathmind/internal/db"
	"pathmind/internal/scanner"
)

func writeTestFile(t *testing.T, root, rel, content string) string {
	t.Helper()
	p := filepath.Join(root, rel)
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestDefaultHomeScopeAndHiddenFiltering(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)

	indexed := []string{
		"notes.txt",
		"AGENTS.md",
		"Desktop/plan.txt",
		"Documents/report.md",
		"Documents/sub/deep.txt",
		"Downloads/file.txt",
		"Pictures/pic.png",
		"Videos/v.mp4",
		"Music/song.mp3",
	}
	for _, rel := range indexed {
		content := "personal file content\n"
		if filepath.Ext(rel) == ".png" {
			content = "\x89PNG\r\n\x1a\n\x00binary"
		}
		writeTestFile(t, home, rel, content)
	}

	skipped := []string{
		".bashrc",
		".secret",
		"Documents/.hidden/secret.txt",
		"Documents/sub/.hidden-note.txt",
		"Documents/node_modules/x.js",
		"Documents/target/x.rs",
		"Documents/dist/x.js",
		"Documents/build/x.js",
		"Documents/BitNet/model.txt",
		"Documents/3rdparty/lib.c",
		"Downloads/node_modules/y.js",
		"Desktop/.git/config",
		"BitNet/model.txt",
		"3rdparty/lib.c",
		"Projects/code.go",
		"android1/file.txt",
		"Public/.keep",
	}
	for _, rel := range skipped {
		writeTestFile(t, home, rel, "should not be indexed\n")
	}

	d, err := db.Open(filepath.Join(t.TempDir(), "scope.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()

	stats, err := scanner.Scan(context.Background(), d, scanner.Options{})
	if err != nil {
		t.Fatalf("scan default home: %v", err)
	}
	if stats.Visited != len(indexed) || stats.Indexed != len(indexed) {
		t.Fatalf("stats = %+v, want %d visited/indexed", stats, len(indexed))
	}
	if stats.Text != 6 || stats.Binary != 3 {
		t.Errorf("text/binary = %d/%d, want 6/3", stats.Text, stats.Binary)
	}

	for _, rel := range indexed {
		p := filepath.Join(home, rel)
		if rec, err := d.GetByPath(p); err != nil || rec == nil {
			t.Errorf("expected %s indexed, got rec=%v err=%v", rel, rec, err)
		}
	}
	for _, rel := range skipped {
		p := filepath.Join(home, rel)
		if rec, err := d.GetByPath(p); err != nil || rec != nil {
			t.Errorf("expected %s skipped, got rec=%v err=%v", rel, rec, err)
		}
	}

	if scanner.ShouldSkipDir("Target") != true || scanner.ShouldSkipDir("Build") != true || scanner.ShouldSkipDir("BitNet") != true {
		t.Errorf("heavy dir matching should be case-insensitive")
	}
	if scanner.ShouldSkipFile(".hidden") != true || scanner.ShouldSkipFile("visible") != false {
		t.Errorf("hidden file matching incorrect")
	}
	if !scanner.IsDefaultHomeDir("Documents") || scanner.IsDefaultHomeDir("Projects") {
		t.Errorf("default home dir classification incorrect")
	}
}

func TestExplicitRootStillSkipsHiddenAndHeavyDirs(t *testing.T) {
	root := t.TempDir()
	writeTestFile(t, root, "keep.txt", "keep\n")
	writeTestFile(t, root, "Project/src/main.go", "package main\n")
	for _, rel := range []string{
		".hidden.txt",
		".hidden/secret.txt",
		"Project/target/x.rs",
		"Project/dist/a.js",
		"Project/build/a.js",
		"Project/node_modules/a.js",
		"Project/3rdparty/lib.c",
		"Project/BitNet/model.txt",
	} {
		writeTestFile(t, root, rel, "skip\n")
	}

	d, err := db.Open(filepath.Join(t.TempDir(), "explicit.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()

	stats, err := scanner.Scan(context.Background(), d, scanner.Options{Root: root})
	if err != nil {
		t.Fatalf("scan explicit root: %v", err)
	}
	if stats.Visited != 2 || stats.Indexed != 2 {
		t.Fatalf("stats = %+v, want 2 visited/indexed", stats)
	}
	for _, rel := range []string{"keep.txt", "Project/src/main.go"} {
		if rec, _ := d.GetByPath(filepath.Join(root, rel)); rec == nil {
			t.Errorf("expected %s indexed", rel)
		}
	}
	if rec, _ := d.GetByPath(filepath.Join(root, "Project/target/x.rs")); rec != nil {
		t.Errorf("heavy dev file unexpectedly indexed")
	}
}
