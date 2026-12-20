package scanner

import (
	"context"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"pathmind/internal/db"
	"pathmind/internal/model"
	"pathmind/internal/textnorm"
)

// SnippetBytes is how many leading bytes are read from text/code files.
const SnippetBytes = 512

// FileEmbedMaxTokens bounds embedding cost for indexed files.
const FileEmbedMaxTokens = 64

// Options configures a home scan.
type Options struct {
	Root     string
	Embedder *model.Embedder
	Force    bool // reindex files even when size/mtime/embedding are unchanged
	Progress func(path string, indexed, visited int)
}

// Stats summarizes a scan/index run.
type Stats struct {
	Visited  int
	Indexed  int
	Skipped  int
	Text     int
	Binary   int
	Embedded int
	Errors   int
	Duration time.Duration
}

var skipDirNames = map[string]bool{
	"node_modules":     true,
	"vendor":           true,
	"__pycache__":      true,
	"bower_components": true,
	"venv":             true,
	"site-packages":    true,
	"target":           true,
	"dist":             true,
	"build":            true,
	"out":              true,
	"coverage":         true,
	"3rdparty":         true,
	"third_party":      true,
	"bitnet":           true,
}

// ShouldSkipFile reports whether a file name is hidden (starts with ".").
func ShouldSkipFile(name string) bool {
	return strings.HasPrefix(name, ".")
}

// ShouldSkipDir reports whether a directory name should be pruned: all hidden
// directories plus common heavy dependency/build output directories.
func ShouldSkipDir(name string) bool {
	if ShouldSkipFile(name) {
		return true
	}
	return skipDirNames[strings.ToLower(name)]
}

var defaultHomeDirs = map[string]bool{
	"desktop":   true,
	"documents": true,
	"downloads": true,
	"pictures":  true,
	"videos":    true,
	"music":     true,
	"public":    true,
	"templates": true,
}

// IsDefaultHomeDir reports whether name is one of the main user folders
// scanned by default when scanning $HOME (Desktop, Documents, Downloads,
// Pictures, Videos, Music, Public, Templates).
func IsDefaultHomeDir(name string) bool {
	return defaultHomeDirs[strings.ToLower(name)]
}

var textExts = map[string]bool{
	"txt": true, "text": true, "md": true, "markdown": true, "rst": true, "adoc": true, "org": true,
	"log": true, "csv": true, "tsv": true, "json": true, "jsonl": true, "ndjson": true,
	"yaml": true, "yml": true, "toml": true, "xml": true, "ini": true, "cfg": true, "conf": true,
	"env": true, "properties": true, "go": true, "mod": true, "sum": true, "py": true, "pyi": true,
	"js": true, "jsx": true, "mjs": true, "cjs": true, "ts": true, "tsx": true, "java": true,
	"kt": true, "kts": true, "scala": true, "c": true, "h": true, "cc": true, "cpp": true,
	"cxx": true, "hpp": true, "hh": true, "cs": true, "rs": true, "rb": true, "php": true,
	"pl": true, "pm": true, "lua": true, "sh": true, "bash": true, "zsh": true, "fish": true,
	"ps1": true, "bat": true, "cmd": true, "sql": true, "graphql": true, "gql": true,
	"html": true, "htm": true, "xhtml": true, "svg": true, "css": true, "scss": true, "sass": true,
	"less": true, "vue": true, "svelte": true, "tex": true, "bib": true, "proto": true,
	"cmake": true, "mk": true, "makefile": true, "dockerfile": true, "gitignore": true,
	"service": true, "desktop": true, "vim": true, "el": true, "clj": true, "cljs": true,
	"ex": true, "exs": true, "erl": true, "hrl": true, "hs": true, "ml": true, "mli": true,
	"dart": true, "swift": true, "m": true, "mm": true, "r": true, "jl": true, "zig": true,
	"nim": true, "v": true, "asm": true, "s": true, "awk": true, "diff": true, "patch": true,
	"nix": true, "tf": true, "hcl": true, "lock": true, "gitconfig": true, "zshrc": true,
	"bashrc": true, "profile": true, "editorconfig": true, "license": true, "readme": true,
}

var textNames = map[string]bool{
	"makefile": true, "dockerfile": true, "readme": true, "license": true, "changelog": true,
	"justfile": true, "rakefile": true, "gemfile": true, "procfile": true, "vagrantfile": true,
	"cmakelists.txt": true, ".bashrc": true, ".zshrc": true, ".profile": true,
	".bash_profile": true, ".gitconfig": true, ".vimrc": true, ".inputrc": true,
}

var binaryExts = map[string]bool{
	"png": true, "jpg": true, "jpeg": true, "gif": true, "bmp": true, "webp": true, "ico": true,
	"tif": true, "tiff": true, "psd": true, "heic": true, "mp3": true, "mp4": true, "mkv": true,
	"avi": true, "mov": true, "webm": true, "flac": true, "wav": true, "ogg": true, "opus": true,
	"zip": true, "tar": true, "gz": true, "bz2": true, "xz": true, "zst": true, "7z": true,
	"rar": true, "jar": true, "war": true, "apk": true, "exe": true, "dll": true, "so": true,
	"dylib": true, "o": true, "a": true, "class": true, "pyc": true, "pdf": true, "doc": true,
	"docx": true, "xls": true, "xlsx": true, "ppt": true, "pptx": true, "odt": true, "ods": true,
	"epub": true, "mobi": true, "ttf": true, "otf": true, "woff": true, "woff2": true, "db": true,
	"sqlite": true, "sqlite3": true, "bin": true, "iso": true, "img": true, "dmg": true,
	"deb": true, "rpm": true, "pkg": true, "msi": true, "wasm": true, "onnx": true, "pt": true,
	"pth": true, "safetensors": true, "ckpt": true, "gguf": true, "out": true, "obj": true,
}

// Scan walks opts.Root recursively and indexes files into d. With the default
// root (empty) or when Root is the user's home directory, it scans only the
// main personal folders (Desktop, Documents, Downloads, Pictures, Videos,
// Music, Public, Templates) plus top-level non-hidden files in home. Hidden
// files/directories and heavy dev directories are always pruned; an explicit
// Root elsewhere is walked recursively with those same filters.
func Scan(ctx context.Context, d *db.DB, opts Options) (Stats, error) {
	start := time.Now()
	var stats Stats

	home := ""
	if h, err := os.UserHomeDir(); err == nil {
		if absHome, aerr := filepath.Abs(h); aerr == nil {
			home = absHome
		}
	}
	root := opts.Root
	if root == "" {
		if home == "" {
			_, herr := os.UserHomeDir()
			return stats, fmt.Errorf("resolve home dir: %w", herr)
		}
		root = home
	}
	root, err := filepath.Abs(root)
	if err != nil {
		return stats, err
	}
	if _, err := os.Stat(root); err != nil {
		return stats, fmt.Errorf("scan root: %w", err)
	}

	processFile := func(path string, de fs.DirEntry) {
		stats.Visited++
		indexed, skipped, err := indexPath(ctx, d, opts.Embedder, path, de, opts.Force)
		if err != nil {
			stats.Errors++
			return
		}
		if skipped {
			stats.Skipped++
		}
		if indexed {
			stats.Indexed++
			if rec, _ := d.GetByPath(path); rec != nil {
				if rec.IsText {
					stats.Text++
				} else {
					stats.Binary++
				}
				if rec.Embedding != nil {
					stats.Embedded++
				}
			}
		}
		if opts.Progress != nil && (stats.Indexed%25 == 0 || stats.Indexed == 1) {
			opts.Progress(path, stats.Indexed, stats.Visited)
		}
	}

	walkTree := func(start string) error {
		return filepath.WalkDir(start, func(path string, de fs.DirEntry, walkErr error) error {
			if err := ctx.Err(); err != nil {
				return err
			}
			if walkErr != nil {
				stats.Errors++
				if de != nil && de.IsDir() {
					return fs.SkipDir
				}
				return nil
			}
			if de.IsDir() {
				if path != start && ShouldSkipDir(de.Name()) {
					return fs.SkipDir
				}
				return nil
			}
			if ShouldSkipFile(de.Name()) || !de.Type().IsRegular() {
				return nil
			}
			processFile(path, de)
			return nil
		})
	}

	if home != "" && root == home {
		entries, rerr := os.ReadDir(root)
		if rerr != nil {
			stats.Duration = time.Since(start)
			return stats, fmt.Errorf("scan home: %w", rerr)
		}
		for _, de := range entries {
			if err := ctx.Err(); err != nil {
				stats.Duration = time.Since(start)
				return stats, err
			}
			name := de.Name()
			if ShouldSkipFile(name) {
				continue
			}
			full := filepath.Join(root, name)
			if de.IsDir() {
				if !IsDefaultHomeDir(name) || ShouldSkipDir(name) {
					continue
				}
				if werr := walkTree(full); werr != nil {
					stats.Duration = time.Since(start)
					return stats, werr
				}
				continue
			}
			if !de.Type().IsRegular() {
				continue
			}
			processFile(full, de)
		}
	} else if werr := walkTree(root); werr != nil {
		stats.Duration = time.Since(start)
		return stats, werr
	}
	stats.Duration = time.Since(start)
	return stats, nil
}

// IndexFile indexes or refreshes a single file path (used by the watcher).
// Returns indexed=true if a record was written.
func IndexFile(ctx context.Context, d *db.DB, emb *model.Embedder, path string, force bool) (bool, error) {
	path = filepath.Clean(path)
	if ShouldSkipFile(filepath.Base(path)) {
		return false, nil
	}
	info, err := os.Stat(path)
	if err != nil {
		return false, err
	}
	if !info.Mode().IsRegular() {
		return false, nil
	}
	de := fs.FileInfoToDirEntry(info)
	indexed, _, err := indexPath(ctx, d, emb, path, de, force)
	if err != nil {
		return false, err
	}
	return indexed, nil
}

func indexPath(ctx context.Context, d *db.DB, emb *model.Embedder, path string, de fs.DirEntry, force bool) (indexed bool, skipped bool, err error) {
	info, err := de.Info()
	if err != nil {
		return false, false, err
	}
	modTime := info.ModTime().Unix()
	existing, err := d.GetByPath(path)
	if err != nil {
		return false, false, err
	}
	if existing != nil && !force && existing.Size == info.Size() && existing.ModTime == modTime {
		// Re-embed previously unembedded text files if an embedder is now available.
		if emb == nil || !existing.IsText || existing.Embedding != nil {
			return false, true, nil
		}
	}

	name := filepath.Base(path)
	ext := strings.ToLower(strings.TrimPrefix(filepath.Ext(name), "."))
	extForClass := ext
	if extForClass == "" && strings.HasPrefix(name, ".") && len(name) > 1 {
		extForClass = strings.ToLower(name[1:])
	}
	isText := false
	content := ""

	switch {
	case textNames[strings.ToLower(name)] || textExts[extForClass]:
		data, rerr := readHead(path, SnippetBytes)
		if rerr == nil {
			isText = true
			content = cleanSnippet(data)
		} else {
			return false, false, nil // unreadable; count as error? skip silently
		}
	case binaryExts[ext]:
		// Metadata-only index for binaries.
	case info.Size() > 0 && info.Size() <= 256*1024:
		data, rerr := readHead(path, SnippetBytes)
		if rerr == nil && looksText(data) {
			isText = true
			content = cleanSnippet(data)
		}
	}

	f := &db.File{
		Path:      path,
		Name:      name,
		Dir:       filepath.Dir(path),
		Ext:       ext,
		Size:      info.Size(),
		ModTime:   modTime,
		IsText:    isText,
		Content:   content,
		IndexedAt: time.Now().Unix(),
	}
	if emb != nil && isText {
		if err := ctx.Err(); err != nil {
			return false, false, err
		}
		text := model.BuildFileText(path, name, content, nil)
		vec, eerr := emb.EmbedLimited(text, FileEmbedMaxTokens)
		if eerr == nil {
			f.Embedding = model.EncodeVector(vec)
			f.EmbedModel = model.EmbedModelName
		}
	}
	if _, err := d.UpsertFile(f); err != nil {
		return false, false, err
	}
	return true, false, nil
}

func readHead(path string, n int64) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	buf := make([]byte, n)
	m, err := io.ReadFull(f, buf)
	if err != nil && err != io.EOF && err != io.ErrUnexpectedEOF {
		return nil, err
	}
	return buf[:m], nil
}

// cleanSnippet trims an incomplete trailing UTF-8 rune and normalizes controls.
func cleanSnippet(data []byte) string {
	for len(data) > 0 && !utf8.Valid(data) {
		_, size := utf8.DecodeLastRune(data)
		if size <= 1 {
			break
		}
		data = data[:len(data)-1]
	}
	s := strings.ToValidUTF8(string(data), " ")
	var b strings.Builder
	b.Grow(len(s))
	for _, r := range s {
		if r == 0 {
			continue
		}
		if r == '\n' || r == '\r' || r == '\t' {
			b.WriteByte(' ')
			continue
		}
		if unicode.IsControl(r) {
			continue
		}
		b.WriteRune(r)
	}
	// Store indexed content with canonical Arabic letters/marks removed so
	// FTS5's unicode61 tokenizer does not split words at tashkeel and so
	// spelling variants match even without query expansion.
	return textnorm.NormalizeArabic(strings.TrimSpace(b.String()))
}

func looksText(data []byte) bool {
	if len(data) == 0 {
		return false
	}
	for _, b := range data {
		if b == 0 {
			return false
		}
	}
	// Trim a possibly incomplete trailing UTF-8 rune from the 512-byte cut.
	for len(data) > 0 && !utf8.Valid(data) {
		_, size := utf8.DecodeLastRune(data)
		if size <= 1 {
			return false
		}
		data = data[:len(data)-1]
	}
	if !utf8.Valid(data) {
		return false
	}
	total, printable := 0, 0
	for _, r := range string(data) {
		total++
		if unicode.IsPrint(r) || r == '\n' || r == '\r' || r == '\t' {
			printable++
		}
	}
	if total == 0 {
		return false
	}
	if printable*100 < total*85 {
		return false
	}
	return true
}
