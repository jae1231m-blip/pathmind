package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"time"

	"pathmind/internal/db"
	"pathmind/internal/model"
	"pathmind/internal/scanner"
	"pathmind/internal/search"
	"pathmind/internal/watcher"
)

// version is overridden at build time with -ldflags "-X main.version=...".
var version = "0.1.0"

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintf(os.Stderr, "pathmind: %v\n", err)
		os.Exit(1)
	}
}

func usage() string {
	return `pathmind — local file search with FTS5 + MiniLM semantic embeddings (pure Go)

Usage:
  pathmind scan   [flags]                     Index personal folders + top-level files in $HOME (or --root)
  pathmind search [flags] <query...>          Print matching raw paths (one per line)
  pathmind watch  [flags]                     Watch Downloads, index new files, learn moves
  pathmind tag    <path> <tag> [description]  Add a tag/description to a file
  pathmind tag list <path>                    List tags for a file
  pathmind tag remove <path> <tag>            Remove a tag
  pathmind tag search <query...>              Search files by tag/description

Common flags: --db <path>  --model <dir>  (env: PATHMIND_DB, PATHMIND_MODEL_DIR)
Run "pathmind <command> -h" for command-specific flags.
`
}

func run(args []string) error {
	if len(args) == 0 {
		fmt.Fprint(os.Stderr, usage())
		return nil
	}
	switch args[0] {
	case "-h", "--help", "help":
		fmt.Print(usage())
		return nil
	case "version", "-v", "--version":
		fmt.Println("pathmind", version)
		return nil
	case "scan":
		return cmdScan(args[1:])
	case "search":
		return cmdSearch(args[1:])
	case "watch":
		return cmdWatch(args[1:])
	case "tag", "tags":
		return cmdTag(args[1:])
	default:
		fmt.Fprint(os.Stderr, usage())
		return fmt.Errorf("unknown command %q", args[0])
	}
}

func openDB(path string) (*db.DB, error) {
	if path == "" {
		path = os.Getenv("PATHMIND_DB")
	}
	return db.Open(path)
}

func fileExists(p string) bool {
	st, err := os.Stat(p)
	return err == nil && !st.IsDir()
}

func looksLikeModelDir(dir string) bool {
	return fileExists(filepath.Join(dir, "model_quantized.onnx")) && fileExists(filepath.Join(dir, "vocab.txt"))
}

// resolveModelDir finds the bundled model directory.
func resolveModelDir(flagVal string) (string, error) {
	var candidates []string
	if flagVal != "" {
		candidates = append(candidates, flagVal)
	}
	if env := os.Getenv("PATHMIND_MODEL_DIR"); env != "" {
		candidates = append(candidates, env)
	}
	if cwd, err := os.Getwd(); err == nil {
		candidates = append(candidates, filepath.Join(cwd, "models"))
	}
	if exe, err := os.Executable(); err == nil {
		exeDir := filepath.Dir(exe)
		candidates = append(candidates,
			filepath.Join(exeDir, "models"),
			filepath.Join(exeDir, "..", "models"),
			filepath.Join(exeDir, "..", "..", "models"),
			// Standard prefix layout: <prefix>/bin/pathmind + <prefix>/share/pathmind/models.
			filepath.Join(exeDir, "..", "share", "pathmind", "models"),
		)
	}
	if home, err := os.UserHomeDir(); err == nil {
		candidates = append(candidates,
			filepath.Join(home, ".local", "share", "pathmind", "models"),
			filepath.Join(home, ".cache", "pathmind", "models"),
		)
	}
	for _, c := range candidates {
		if looksLikeModelDir(c) {
			abs, err := filepath.Abs(c)
			if err == nil {
				return abs, nil
			}
			return c, nil
		}
	}
	return "", errors.New("model directory not found (looked for model_quantized.onnx + vocab.txt; use --model or PATHMIND_MODEL_DIR)")
}

// loadEmbedder loads the model if possible. In required=false mode it logs a
// warning to stderr and returns nil so FTS-only commands still work.
func loadEmbedder(modelFlag string, force bool, quiet bool) (*model.Embedder, error) {
	dir, err := resolveModelDir(modelFlag)
	if err != nil {
		if force {
			return nil, err
		}
		if !quiet {
			fmt.Fprintf(os.Stderr, "pathmind: warning: %v; continuing without semantic embeddings\n", err)
		}
		return nil, nil
	}
	emb, err := model.LoadEmbedder(dir)
	if err != nil {
		if force {
			return nil, fmt.Errorf("load model from %s: %w", dir, err)
		}
		if !quiet {
			fmt.Fprintf(os.Stderr, "pathmind: warning: load model failed (%v); continuing without semantic embeddings\n", err)
		}
		return nil, nil
	}
	return emb, nil
}

func cmdScan(args []string) error {
	fs := flag.NewFlagSet("scan", flag.ContinueOnError)
	var (
		root     = fs.String("root", "", "directory to scan (default: Desktop/Documents/Downloads/Pictures/Videos/Music/Public/Templates + top-level files in $HOME)")
		dbPath   = fs.String("db", "", "database path")
		modelDir = fs.String("model", "", "model directory")
		noEmbed  = fs.Bool("no-embed", false, "skip semantic embedding generation")
		force    = fs.Bool("force", false, "reindex files even when unchanged")
		quiet    = fs.Bool("quiet", false, "suppress progress output")
	)
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "Usage: pathmind scan [flags]")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return err
	}
	d, err := openDB(*dbPath)
	if err != nil {
		return err
	}
	defer d.Close()
	var emb *model.Embedder
	if !*noEmbed {
		emb, err = loadEmbedder(*modelDir, false, *quiet)
		if err != nil {
			return err
		}
	}
	var lastProgress time.Time
	opts := scanner.Options{
		Root:     *root,
		Embedder: emb,
		Force:    *force,
	}
	if !*quiet {
		opts.Progress = func(path string, indexed, visited int) {
			if time.Since(lastProgress) < 500*time.Millisecond && indexed > 1 {
				return
			}
			lastProgress = time.Now()
			fmt.Fprintf(os.Stderr, "pathmind: indexing... %d done / %d visited (%s)\n", indexed, visited, filepath.Base(path))
		}
	}
	stats, err := scanner.Scan(context.Background(), d, opts)
	if err != nil {
		return err
	}
	fmt.Printf("scanned %d files: indexed %d, skipped %d, text %d, binary %d, embedded %d, errors %d in %s\n",
		stats.Visited, stats.Indexed, stats.Skipped, stats.Text, stats.Binary, stats.Embedded, stats.Errors, stats.Duration.Round(time.Millisecond))
	return nil
}

func cmdSearch(args []string) error {
	fs := flag.NewFlagSet("search", flag.ContinueOnError)
	var (
		dbPath       = fs.String("db", "", "database path")
		modelDir     = fs.String("model", "", "model directory")
		limit        = fs.Int("limit", 30, "maximum number of results")
		noSemantic   = fs.Bool("no-semantic", false, "disable semantic ranking (FTS/tags only)")
		semanticOnly = fs.Bool("semantic-only", false, "use only semantic vector search")
		tagOnly      = fs.Bool("tag-only", false, "search only user tags/descriptions")
		asJSON       = fs.Bool("json", false, "output JSON objects instead of raw paths")
		quiet        = fs.Bool("quiet", false, "suppress warnings")
	)
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "Usage: pathmind search [flags] <query...>")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return err
	}
	query := strings.TrimSpace(strings.Join(fs.Args(), " "))
	if query == "" {
		return errors.New("search requires a query")
	}
	d, err := openDB(*dbPath)
	if err != nil {
		return err
	}
	defer d.Close()
	var emb *model.Embedder
	if !*noSemantic && !*tagOnly {
		emb, err = loadEmbedder(*modelDir, *semanticOnly, *quiet)
		if err != nil {
			return err
		}
		if emb == nil && *semanticOnly {
			return errors.New("semantic search requested but model is unavailable")
		}
	}
	s := search.New(d, emb)
	results, err := s.Search(query, search.Options{
		Limit:        *limit,
		NoSemantic:   *noSemantic,
		SemanticOnly: *semanticOnly,
		TagOnly:      *tagOnly,
	})
	if err != nil {
		return err
	}
	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(results)
	}
	for _, r := range results {
		fmt.Println(r.Path)
	}
	return nil
}

func cmdWatch(args []string) error {
	fs := flag.NewFlagSet("watch", flag.ContinueOnError)
	var (
		dbPath    = fs.String("db", "", "database path")
		modelDir  = fs.String("model", "", "model directory")
		downloads = fs.String("downloads", "", "Downloads directory to watch (default: ~/Downloads)")
		noEmbed   = fs.Bool("no-embed", false, "skip semantic embedding for new files")
		quiet     = fs.Bool("quiet", false, "suppress event logs")
	)
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "Usage: pathmind watch [flags]")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return err
	}
	d, err := openDB(*dbPath)
	if err != nil {
		return err
	}
	defer d.Close()
	var emb *model.Embedder
	if !*noEmbed {
		emb, err = loadEmbedder(*modelDir, false, *quiet)
		if err != nil {
			return err
		}
	}
	logf := func(format string, a ...any) {
		if *quiet {
			return
		}
		fmt.Fprintf(os.Stderr, "pathmind watch: "+format+"\n", a...)
	}
	w, err := watcher.New(d, emb, watcher.Options{
		Downloads: *downloads,
		Log:       logf,
	})
	if err != nil {
		return err
	}
	defer w.Close()
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	dl := *downloads
	if dl == "" {
		if home, herr := os.UserHomeDir(); herr == nil {
			dl = filepath.Join(home, "Downloads")
		}
	}
	logf("watching %s (%d directories); Ctrl+C to stop", dl, w.WatchDirCount())
	return w.Run(ctx)
}

func cmdTag(args []string) error {
	if len(args) == 0 {
		return errors.New("usage: pathmind tag <path> <tag> [description] | tag list <path> | tag remove <path> <tag> | tag search <query>")
	}
	// Support both "tag add ..." / "tag list ..." and bare "tag <path> <tag>".
	sub := args[0]
	switch sub {
	case "add", "set":
		return tagAdd(args[1:])
	case "remove", "rm", "delete":
		return tagRemove(args[1:])
	case "list", "ls":
		return tagList(args[1:])
	case "search", "find":
		return tagSearch(args[1:])
	default:
		return tagAdd(args)
	}
}

func tagAdd(args []string) error {
	fs := flag.NewFlagSet("tag", flag.ContinueOnError)
	var (
		dbPath   = fs.String("db", "", "database path")
		modelDir = fs.String("model", "", "model directory")
		noEmbed  = fs.Bool("no-embed", false, "do not refresh semantic embedding after tagging")
		quiet    = fs.Bool("quiet", false, "suppress warnings")
	)
	if err := fs.Parse(args); err != nil {
		return err
	}
	rest := fs.Args()
	if len(rest) < 2 {
		return errors.New("usage: pathmind tag <path> <tag> [description...]")
	}
	path, tag := rest[0], rest[1]
	desc := strings.Join(rest[2:], " ")
	d, err := openDB(*dbPath)
	if err != nil {
		return err
	}
	defer d.Close()
	var emb *model.Embedder
	if !*noEmbed {
		emb, err = loadEmbedder(*modelDir, false, *quiet)
		if err != nil {
			return err
		}
	}
	s := search.New(d, emb)
	if err := s.Tag(path, tag, desc); err != nil {
		return err
	}
	abs, _ := search.NormalizePath(path)
	fmt.Printf("tagged %s with %q\n", abs, tag)
	return nil
}

func tagRemove(args []string) error {
	fs := flag.NewFlagSet("tag remove", flag.ContinueOnError)
	dbPath := fs.String("db", "", "database path")
	if err := fs.Parse(args); err != nil {
		return err
	}
	rest := fs.Args()
	if len(rest) < 2 {
		return errors.New("usage: pathmind tag remove <path> <tag>")
	}
	abs, err := search.NormalizePath(rest[0])
	if err != nil {
		return err
	}
	d, err := openDB(*dbPath)
	if err != nil {
		return err
	}
	defer d.Close()
	if err := d.RemoveTag(abs, rest[1]); err != nil {
		return err
	}
	fmt.Printf("removed tag %q from %s\n", rest[1], abs)
	return nil
}

func tagList(args []string) error {
	fs := flag.NewFlagSet("tag list", flag.ContinueOnError)
	dbPath := fs.String("db", "", "database path")
	if err := fs.Parse(args); err != nil {
		return err
	}
	rest := fs.Args()
	if len(rest) < 1 {
		return errors.New("usage: pathmind tag list <path>")
	}
	abs, err := search.NormalizePath(rest[0])
	if err != nil {
		return err
	}
	d, err := openDB(*dbPath)
	if err != nil {
		return err
	}
	defer d.Close()
	tags, err := d.ListTags(abs)
	if err != nil {
		return err
	}
	for _, t := range tags {
		if t.Description != "" {
			fmt.Printf("%s\t%s\n", t.Tag, t.Description)
		} else {
			fmt.Println(t.Tag)
		}
	}
	return nil
}

func tagSearch(args []string) error {
	fs := flag.NewFlagSet("tag search", flag.ContinueOnError)
	var (
		dbPath = fs.String("db", "", "database path")
		limit  = fs.Int("limit", 50, "maximum results")
	)
	if err := fs.Parse(args); err != nil {
		return err
	}
	query := strings.TrimSpace(strings.Join(fs.Args(), " "))
	if query == "" {
		return errors.New("usage: pathmind tag search <query...>")
	}
	d, err := openDB(*dbPath)
	if err != nil {
		return err
	}
	defer d.Close()
	match := search.BuildFTSTerms(query)
	hits, err := d.SearchTags(match, *limit)
	if err != nil {
		return err
	}
	seen := map[string]bool{}
	for _, h := range hits {
		if seen[h.Path] {
			continue
		}
		seen[h.Path] = true
		fmt.Println(h.Path)
	}
	return nil
}
