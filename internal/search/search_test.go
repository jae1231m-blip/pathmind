package search_test

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"pathmind/internal/db"
	"pathmind/internal/model"
	"pathmind/internal/scanner"
	"pathmind/internal/search"
)

func setupIndexed(t *testing.T) (*db.DB, string) {
	t.Helper()
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, "docs"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(root, ".git"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(root, "node_modules", "pkg"), 0o755); err != nil {
		t.Fatal(err)
	}
	write := func(rel, content string) {
		p := filepath.Join(root, rel)
		if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("docs/taxes.txt", "Quarterly financial report invoice spreadsheet for Q4 taxes\n")
	write("docs/main.go", "package main\nfunc main() { println(\"hello\") }\n")
	write("docs/notes.md", "# Meeting notes\nDiscussed project deadlines and roadmap.\n")
	write(".git/secret.txt", "hidden repository data\n")
	write("node_modules/pkg/index.js", "module.exports = function() {}\n")
	write("picture.png", "\x89PNG\r\n\x1a\n\x00\x00\x00binary")

	d, err := db.Open(filepath.Join(t.TempDir(), "test.db"))
	if err != nil {
		t.Fatalf("open db: %v", err)
	}
	t.Cleanup(func() { d.Close() })

	stats, err := scanner.Scan(context.Background(), d, scanner.Options{Root: root})
	if err != nil {
		t.Fatalf("scan: %v", err)
	}
	if stats.Visited != 4 || stats.Indexed != 4 {
		t.Fatalf("scan stats = %+v, want 4 visited/indexed (hidden dirs and node_modules skipped)", stats)
	}
	if stats.Text != 3 || stats.Binary != 1 {
		t.Errorf("scan text/binary = %d/%d, want 3/1", stats.Text, stats.Binary)
	}
	return d, root
}

func TestFTSAndScannerFiltering(t *testing.T) {
	d, _ := setupIndexed(t)
	s := search.New(d, nil)
	res, err := s.Search("invoice taxes", search.Options{NoSemantic: true})
	if err != nil {
		t.Fatal(err)
	}
	if len(res) == 0 || filepath.Base(res[0].Path) != "taxes.txt" {
		t.Fatalf("results = %+v, want taxes.txt first", res)
	}
	for _, r := range res {
		base := filepath.Base(r.Path)
		if base == "secret.txt" || base == "index.js" {
			t.Fatalf("skipped dir file was indexed: %s", r.Path)
		}
	}
	// FTS query with punctuation must not trigger syntax errors.
	if _, err := s.Search("taxes: Q4 (invoice)!", search.Options{NoSemantic: true}); err != nil {
		t.Fatalf("punctuation query: %v", err)
	}
}

func TestTagsAndReembed(t *testing.T) {
	d, root := setupIndexed(t)
	s := search.New(d, nil)
	path := filepath.Join(root, "docs", "notes.md")
	if err := s.Tag(path, "project", "roadmap and deadline planning"); err != nil {
		t.Fatalf("tag: %v", err)
	}
	tags, err := d.ListTags(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(tags) != 1 || tags[0].Tag != "project" || tags[0].Description != "roadmap and deadline planning" {
		t.Fatalf("tags = %+v", tags)
	}
	res, err := s.Search("roadmap", search.Options{NoSemantic: true, TagOnly: true})
	if err != nil {
		t.Fatal(err)
	}
	if len(res) == 0 || res[0].Path != path {
		t.Fatalf("tag-only results = %+v, want %s", res, path)
	}
	if err := d.RemoveTag(path, "project"); err != nil {
		t.Fatal(err)
	}
	if tags, _ := d.ListTags(path); len(tags) != 0 {
		t.Fatalf("tags after remove = %+v", tags)
	}
}

func TestMoveUpdatesPathAndHabits(t *testing.T) {
	d, root := setupIndexed(t)
	from := filepath.Join(root, "docs", "taxes.txt")
	to := filepath.Join(root, "docs", "moved-taxes.txt")
	if err := os.Rename(from, to); err != nil {
		t.Fatal(err)
	}
	if err := d.MoveFile(from, to); err != nil {
		t.Fatal(err)
	}
	if f, _ := d.GetByPath(from); f != nil {
		t.Fatalf("old path still indexed")
	}
	if f, _ := d.GetByPath(to); f == nil {
		t.Fatalf("new path not indexed after move")
	}
	if err := d.RecordMove("moved-taxes.txt", from, to); err != nil {
		t.Fatal(err)
	}
	habits, err := d.Habits()
	if err != nil {
		t.Fatal(err)
	}
	if len(habits) != 1 || habits[0].Ext != "txt" || habits[0].DestDir != filepath.Dir(to) {
		t.Fatalf("habits = %+v", habits)
	}
	// FTS index must follow the moved path.
	res, err := search.New(d, nil).Search("moved-taxes", search.Options{NoSemantic: true})
	if err != nil {
		t.Fatal(err)
	}
	if len(res) == 0 || res[0].Path != to {
		t.Fatalf("search after move = %+v", res)
	}
}

func TestSemanticHybridSearch(t *testing.T) {
	// Load the model only if present; tests still validate FTS elsewhere.
	if _, err := os.Stat("../../models/model_quantized.onnx"); err != nil {
		t.Skip("bundled model not present")
	}
	emb, err := model.LoadEmbedder("../../models")
	if err != nil {
		t.Fatalf("load model: %v", err)
	}
	d, root := setupIndexed(t)
	// Re-scan with embedder to generate vectors.
	if _, err := scanner.Scan(context.Background(), d, scanner.Options{Root: root, Embedder: emb, Force: true}); err != nil {
		t.Fatalf("embedding scan: %v", err)
	}
	s := search.New(d, emb)
	res, err := s.Search("financial tax invoice", search.Options{SemanticOnly: true, Limit: 3})
	if err != nil {
		t.Fatal(err)
	}
	if len(res) == 0 || filepath.Base(res[0].Path) != "taxes.txt" {
		t.Fatalf("semantic results = %+v, want taxes.txt first", res)
	}
}

func TestArabicSearchVariantsAndContent(t *testing.T) {
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, "docs"), 0o755); err != nil {
		t.Fatal(err)
	}
	files := map[string]string{
		"docs/أحمد_تقرير.txt": "هذا تقرير مالي للربع الرابع\n",
		"docs/مدرسة.txt":      "مدرسة الطلاب في المدينة\n",
		"docs/مستشفى.txt":     "مستشفى المدينة الجديد\n",
		"docs/سلام.txt":       "السَّلَامُ عَلَيْكُمْ وَرَحْمَةُ اللَّهِ\n",
		"docs/english.txt":    "quarterly invoice report\n",
	}
	for rel, content := range files {
		if err := os.WriteFile(filepath.Join(root, rel), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	d, err := db.Open(filepath.Join(t.TempDir(), "arabic.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	if _, err := scanner.Scan(context.Background(), d, scanner.Options{Root: root}); err != nil {
		t.Fatalf("scan: %v", err)
	}
	s := search.New(d, nil)
	cases := []struct {
		query string
		want  string
	}{
		{"احمد", "أحمد_تقرير.txt"},    // alef hamza above in filename
		{"التقرير", "أحمد_تقرير.txt"}, // query with article, content without
		{"تقرير", "أحمد_تقرير.txt"},   // query without article, filename with
		{"مدرسه", "مدرسة.txt"},        // taa marbuta in filename
		{"مستشفي", "مستشفى.txt"},      // alef maqsura in filename
		{"السلام", "سلام.txt"},        // vocalized content normalized at index
		{"سلام", "سلام.txt"},
		{"المدينة", "مدرسة.txt"}, // matches multiple, check present
	}
	for _, tc := range cases {
		res, err := s.Search(tc.query, search.Options{NoSemantic: true})
		if err != nil {
			t.Fatalf("search %q: %v", tc.query, err)
		}
		if len(res) == 0 {
			t.Errorf("search %q returned no results", tc.query)
			continue
		}
		found := false
		for _, r := range res {
			if filepath.Base(r.Path) == tc.want {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("search %q results = %+v, want basename %q", tc.query, res, tc.want)
		}
		if tc.want != "مدرسة.txt" || tc.query == "مدرسه" {
			if filepath.Base(res[0].Path) != tc.want {
				t.Errorf("search %q top = %q, want %q", tc.query, filepath.Base(res[0].Path), tc.want)
			}
		}
	}

	// Arabic tags/descriptions use the same normalization/variant expansion.
	path := filepath.Join(root, "docs", "أحمد_تقرير.txt")
	if err := s.Tag(path, "مالية", "تقرير الربع الرابع"); err != nil {
		t.Fatalf("tag: %v", err)
	}
	res, err := s.Search("ماليه", search.Options{NoSemantic: true, TagOnly: true})
	if err != nil {
		t.Fatal(err)
	}
	if len(res) == 0 || res[0].Path != path {
		t.Fatalf("Arabic tag search results = %+v, want %s", res, path)
	}
}
