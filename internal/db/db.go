package db

import (
	"database/sql"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	_ "modernc.org/sqlite"
)

// File is one indexed filesystem entry.
type File struct {
	ID         int64
	Path       string
	Name       string
	Dir        string
	Ext        string
	Size       int64
	ModTime    int64
	IsText     bool
	Content    string
	Embedding  []byte
	EmbedModel string
	IndexedAt  int64
}

// FileHit is a search result with a relevance score.
type FileHit struct {
	File
	Rank float32
}

// Tag is a user annotation attached to an indexed file.
type Tag struct {
	FileID      int64
	Path        string
	Tag         string
	Description string
	CreatedAt   int64
}

// Move records a file relocation observed by the watcher.
type Move struct {
	ID       int64
	FileName string
	FromPath string
	ToPath   string
	MovedAt  int64
}

// HabitStat aggregates move history by file extension and destination directory.
type HabitStat struct {
	Ext     string
	DestDir string
	Count   int
}

// DB wraps the SQLite connection.
type DB struct {
	sql  *sql.DB
	Path string
}

// DefaultPath returns the default database path under XDG data dir.
func DefaultPath() (string, error) {
	if p := os.Getenv("PATHMIND_DB"); p != "" {
		return p, nil
	}
	base := os.Getenv("XDG_DATA_HOME")
	if base == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", err
		}
		base = filepath.Join(home, ".local", "share")
	}
	return filepath.Join(base, "pathmind", "pathmind.db"), nil
}

// Open opens/creates the database and initializes the schema.
func Open(path string) (*DB, error) {
	if path == "" {
		p, err := DefaultPath()
		if err != nil {
			return nil, err
		}
		path = p
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, fmt.Errorf("create db dir: %w", err)
	}
	dsn := "file:" + path + "?_pragma=busy_timeout(5000)&_pragma=journal_mode(WAL)&_pragma=synchronous(NORMAL)&_pragma=foreign_keys(ON)"
	sqldb, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("open sqlite: %w", err)
	}
	// One writer connection avoids SQLITE_BUSY churn inside a single process.
	sqldb.SetMaxOpenConns(1)
	d := &DB{sql: sqldb, Path: path}
	if err := d.init(); err != nil {
		sqldb.Close()
		return nil, err
	}
	return d, nil
}

// Close closes the underlying database.
func (d *DB) Close() error {
	if d == nil || d.sql == nil {
		return nil
	}
	return d.sql.Close()
}

// Raw exposes the underlying *sql.DB for advanced callers/tests.
func (d *DB) Raw() *sql.DB { return d.sql }

const schema = `
CREATE TABLE IF NOT EXISTS files (
	id INTEGER PRIMARY KEY AUTOINCREMENT,
	path TEXT NOT NULL UNIQUE,
	name TEXT NOT NULL,
	dir TEXT NOT NULL,
	ext TEXT NOT NULL DEFAULT '',
	size INTEGER NOT NULL DEFAULT 0,
	mod_time INTEGER NOT NULL DEFAULT 0,
	is_text INTEGER NOT NULL DEFAULT 0,
	content TEXT NOT NULL DEFAULT '',
	embedding BLOB,
	embed_model TEXT NOT NULL DEFAULT '',
	indexed_at INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_files_dir ON files(dir);
CREATE INDEX IF NOT EXISTS idx_files_ext ON files(ext);

CREATE VIRTUAL TABLE IF NOT EXISTS files_fts USING fts5(
	path, name, content,
	content='files', content_rowid='id',
	tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS files_ai AFTER INSERT ON files BEGIN
	INSERT INTO files_fts(rowid, path, name, content) VALUES (new.id, new.path, new.name, new.content);
END;
CREATE TRIGGER IF NOT EXISTS files_ad AFTER DELETE ON files BEGIN
	INSERT INTO files_fts(files_fts, rowid, path, name, content) VALUES('delete', old.id, old.path, old.name, old.content);
END;
CREATE TRIGGER IF NOT EXISTS files_au AFTER UPDATE ON files BEGIN
	INSERT INTO files_fts(files_fts, rowid, path, name, content) VALUES('delete', old.id, old.path, old.name, old.content);
	INSERT INTO files_fts(rowid, path, name, content) VALUES (new.id, new.path, new.name, new.content);
END;

CREATE TABLE IF NOT EXISTS tags (
	id INTEGER PRIMARY KEY AUTOINCREMENT,
	file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
	tag TEXT NOT NULL,
	description TEXT NOT NULL DEFAULT '',
	created_at INTEGER NOT NULL DEFAULT 0,
	UNIQUE(file_id, tag)
);
CREATE INDEX IF NOT EXISTS idx_tags_file ON tags(file_id);
CREATE INDEX IF NOT EXISTS idx_tags_tag ON tags(tag);

CREATE VIRTUAL TABLE IF NOT EXISTS tags_fts USING fts5(
	tag, description,
	content='tags', content_rowid='id',
	tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS tags_ai AFTER INSERT ON tags BEGIN
	INSERT INTO tags_fts(rowid, tag, description) VALUES (new.id, new.tag, new.description);
END;
CREATE TRIGGER IF NOT EXISTS tags_ad AFTER DELETE ON tags BEGIN
	INSERT INTO tags_fts(tags_fts, rowid, tag, description) VALUES('delete', old.id, old.tag, old.description);
END;
CREATE TRIGGER IF NOT EXISTS tags_au AFTER UPDATE ON tags BEGIN
	INSERT INTO tags_fts(tags_fts, rowid, tag, description) VALUES('delete', old.id, old.tag, old.description);
	INSERT INTO tags_fts(rowid, tag, description) VALUES (new.id, new.tag, new.description);
END;

CREATE TABLE IF NOT EXISTS moves (
	id INTEGER PRIMARY KEY AUTOINCREMENT,
	file_name TEXT NOT NULL,
	from_path TEXT NOT NULL,
	to_path TEXT NOT NULL,
	moved_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_moves_name ON moves(file_name);
CREATE INDEX IF NOT EXISTS idx_moves_time ON moves(moved_at);
`

func (d *DB) init() error {
	if _, err := d.sql.Exec(schema); err != nil {
		return fmt.Errorf("init schema: %w", err)
	}
	return nil
}

// UpsertFile inserts or updates a file record. A nil Embedding preserves any
// existing embedding; a non-nil Embedding replaces it. Returns the row id.
func (d *DB) UpsertFile(f *File) (int64, error) {
	if f.Path == "" {
		return 0, errors.New("UpsertFile: empty path")
	}
	if f.IndexedAt == 0 {
		f.IndexedAt = time.Now().Unix()
	}
	if f.Name == "" {
		f.Name = filepath.Base(f.Path)
	}
	if f.Dir == "" {
		f.Dir = filepath.Dir(f.Path)
	}
	if f.Ext == "" {
		f.Ext = strings.ToLower(strings.TrimPrefix(filepath.Ext(f.Name), "."))
	}
	var emb any
	if f.Embedding != nil {
		emb = f.Embedding
	}
	res, err := d.sql.Exec(`
INSERT INTO files(path,name,dir,ext,size,mod_time,is_text,content,embedding,embed_model,indexed_at)
VALUES(?,?,?,?,?,?,?,?,?,?,?)
ON CONFLICT(path) DO UPDATE SET
	name=excluded.name,
	dir=excluded.dir,
	ext=excluded.ext,
	size=excluded.size,
	mod_time=excluded.mod_time,
	is_text=excluded.is_text,
	content=excluded.content,
	embedding=CASE WHEN excluded.embedding IS NOT NULL THEN excluded.embedding WHEN excluded.is_text=0 THEN NULL ELSE files.embedding END,
	embed_model=CASE WHEN excluded.embedding IS NOT NULL THEN excluded.embed_model WHEN excluded.is_text=0 THEN '' ELSE files.embed_model END,
	indexed_at=excluded.indexed_at
`, f.Path, f.Name, f.Dir, f.Ext, f.Size, f.ModTime, boolInt(f.IsText), f.Content, emb, f.EmbedModel, f.IndexedAt)
	if err != nil {
		return 0, fmt.Errorf("upsert file: %w", err)
	}
	id, _ := res.LastInsertId()
	if f.ID == 0 && id > 0 {
		// LastInsertId is not reliable for ON CONFLICT DO UPDATE; fetch it.
		if existing, err := d.GetByPath(f.Path); err == nil && existing != nil {
			f.ID = existing.ID
			return existing.ID, nil
		}
	}
	if f.ID != 0 {
		return f.ID, nil
	}
	return id, nil
}

func boolInt(b bool) int {
	if b {
		return 1
	}
	return 0
}

const fileCols = `id,path,name,dir,ext,size,mod_time,is_text,content,COALESCE(embedding,X''),embed_model,indexed_at`

func scanFileRow(sc interface{ Scan(...any) error }) (*File, error) {
	f := &File{}
	var isText int
	var content sql.NullString
	var embModel sql.NullString
	if err := sc.Scan(&f.ID, &f.Path, &f.Name, &f.Dir, &f.Ext, &f.Size, &f.ModTime, &isText, &content, &f.Embedding, &embModel, &f.IndexedAt); err != nil {
		return nil, err
	}
	f.IsText = isText != 0
	f.Content = content.String
	f.EmbedModel = embModel.String
	if len(f.Embedding) == 0 {
		f.Embedding = nil
	}
	return f, nil
}

// GetByPath returns the file record or (nil, nil) if not indexed.
func (d *DB) GetByPath(path string) (*File, error) {
	row := d.sql.QueryRow(`SELECT `+fileCols+` FROM files WHERE path = ?`, path)
	f, err := scanFileRow(row)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return f, nil
}

// EnsureFile returns the file id for path, inserting a minimal record from stat if absent.
func (d *DB) EnsureFile(path string) (int64, error) {
	if existing, err := d.GetByPath(path); err != nil {
		return 0, err
	} else if existing != nil {
		return existing.ID, nil
	}
	f := &File{Path: path, Name: filepath.Base(path), Dir: filepath.Dir(path)}
	f.Ext = strings.ToLower(strings.TrimPrefix(filepath.Ext(f.Name), "."))
	if st, err := os.Stat(path); err == nil && !st.IsDir() {
		f.Size = st.Size()
		f.ModTime = st.ModTime().Unix()
	}
	return d.UpsertFile(f)
}

// UpdateEmbedding stores a new embedding blob and model tag for a file id.
func (d *DB) UpdateEmbedding(id int64, emb []byte, model string) error {
	_, err := d.sql.Exec(`UPDATE files SET embedding=?, embed_model=?, indexed_at=? WHERE id=?`,
		emb, model, time.Now().Unix(), id)
	return err
}

// DeleteFile removes a file record (tags cascade, FTS trigger cleans up).
func (d *DB) DeleteFile(path string) error {
	_, err := d.sql.Exec(`DELETE FROM files WHERE path = ?`, path)
	return err
}

// MoveFile updates an indexed path after a filesystem move, preserving file id/tags.
func (d *DB) MoveFile(from, to string) error {
	if from == to {
		return nil
	}
	tx, err := d.sql.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	var id int64
	err = tx.QueryRow(`SELECT id FROM files WHERE path=?`, from).Scan(&id)
	if errors.Is(err, sql.ErrNoRows) {
		return nil
	}
	if err != nil {
		return err
	}
	if _, err := tx.Exec(`DELETE FROM files WHERE path=? AND path<>?`, to, from); err != nil {
		return err
	}
	name := filepath.Base(to)
	dir := filepath.Dir(to)
	ext := strings.ToLower(strings.TrimPrefix(filepath.Ext(name), "."))
	if _, err := tx.Exec(`UPDATE files SET path=?, name=?, dir=?, ext=? WHERE id=?`, to, name, dir, ext, id); err != nil {
		return err
	}
	return tx.Commit()
}

// CountFiles returns the number of indexed file rows.
func (d *DB) CountFiles() (int, error) {
	var n int
	err := d.sql.QueryRow(`SELECT COUNT(*) FROM files`).Scan(&n)
	return n, err
}

// SearchFTS runs an FTS5 MATCH query over files (path, name, content).
func (d *DB) SearchFTS(match string, limit int) ([]FileHit, error) {
	if strings.TrimSpace(match) == "" {
		return nil, nil
	}
	if limit <= 0 {
		limit = 50
	}
	rows, err := d.sql.Query(`
SELECT f.id,f.path,f.name,f.dir,f.ext,f.size,f.mod_time,f.is_text,f.content,COALESCE(f.embedding,X''),f.embed_model,f.indexed_at,
       bm25(files_fts, 2.0, 4.0, 1.0) AS rank
FROM files_fts JOIN files f ON f.id = files_fts.rowid
WHERE files_fts MATCH ?
ORDER BY rank
LIMIT ?`, match, limit)
	if err != nil {
		return nil, fmt.Errorf("fts search: %w", err)
	}
	defer rows.Close()
	var out []FileHit
	for rows.Next() {
		h := FileHit{}
		var isText int
		var content, embModel sql.NullString
		if err := rows.Scan(&h.ID, &h.Path, &h.Name, &h.Dir, &h.Ext, &h.Size, &h.ModTime, &isText, &content, &h.Embedding, &embModel, &h.IndexedAt, &h.Rank); err != nil {
			return nil, err
		}
		h.IsText = isText != 0
		h.Content = content.String
		h.EmbedModel = embModel.String
		if len(h.Embedding) == 0 {
			h.Embedding = nil
		}
		out = append(out, h)
	}
	return out, rows.Err()
}

// FileEmbedding is a lightweight row used for semantic ranking.
type FileEmbedding struct {
	ID        int64
	Path      string
	Name      string
	Dir       string
	Embedding []byte
}

// AllEmbeddings returns all files that have a stored embedding.
func (d *DB) AllEmbeddings() ([]FileEmbedding, error) {
	rows, err := d.sql.Query(`SELECT id, path, name, dir, embedding FROM files WHERE embedding IS NOT NULL AND length(embedding) > 0`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []FileEmbedding
	for rows.Next() {
		var e FileEmbedding
		if err := rows.Scan(&e.ID, &e.Path, &e.Name, &e.Dir, &e.Embedding); err != nil {
			return nil, err
		}
		out = append(out, e)
	}
	return out, rows.Err()
}

// AddTag attaches/replaces a tag + description on a path (indexing it if needed).
func (d *DB) AddTag(path, tag, desc string) error {
	path = filepath.Clean(path)
	tag = strings.TrimSpace(tag)
	if tag == "" {
		return errors.New("empty tag")
	}
	id, err := d.EnsureFile(path)
	if err != nil {
		return err
	}
	_, err = d.sql.Exec(`
INSERT INTO tags(file_id, tag, description, created_at) VALUES(?,?,?,?)
ON CONFLICT(file_id, tag) DO UPDATE SET description=excluded.description, created_at=excluded.created_at`,
		id, tag, strings.TrimSpace(desc), time.Now().Unix())
	if err != nil {
		return fmt.Errorf("add tag: %w", err)
	}
	return nil
}

// RemoveTag deletes a tag from a path.
func (d *DB) RemoveTag(path, tag string) error {
	path = filepath.Clean(path)
	f, err := d.GetByPath(path)
	if err != nil || f == nil {
		return err
	}
	_, err = d.sql.Exec(`DELETE FROM tags WHERE file_id=? AND tag=?`, f.ID, strings.TrimSpace(tag))
	return err
}

// ListTags returns tags for a path.
func (d *DB) ListTags(path string) ([]Tag, error) {
	path = filepath.Clean(path)
	rows, err := d.sql.Query(`
SELECT t.file_id, f.path, t.tag, t.description, t.created_at
FROM tags t JOIN files f ON f.id=t.file_id
WHERE f.path=? ORDER BY t.tag`, path)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Tag
	for rows.Next() {
		var t Tag
		if err := rows.Scan(&t.FileID, &t.Path, &t.Tag, &t.Description, &t.CreatedAt); err != nil {
			return nil, err
		}
		out = append(out, t)
	}
	return out, rows.Err()
}

// SearchTags performs an FTS5 search over tag names and descriptions.
func (d *DB) SearchTags(match string, limit int) ([]FileHit, error) {
	if strings.TrimSpace(match) == "" {
		return nil, nil
	}
	if limit <= 0 {
		limit = 50
	}
	rows, err := d.sql.Query(`
SELECT f.id,f.path,f.name,f.dir,f.ext,f.size,f.mod_time,f.is_text,f.content,COALESCE(f.embedding,X''),f.embed_model,f.indexed_at,
       bm25(tags_fts, 4.0, 2.0) AS rank
FROM tags_fts
JOIN tags t ON t.id = tags_fts.rowid
JOIN files f ON f.id = t.file_id
WHERE tags_fts MATCH ?
ORDER BY rank
LIMIT ?`, match, limit)
	if err != nil {
		return nil, fmt.Errorf("tag search: %w", err)
	}
	defer rows.Close()
	var out []FileHit
	for rows.Next() {
		h := FileHit{}
		var isText int
		var content, embModel sql.NullString
		if err := rows.Scan(&h.ID, &h.Path, &h.Name, &h.Dir, &h.Ext, &h.Size, &h.ModTime, &isText, &content, &h.Embedding, &embModel, &h.IndexedAt, &h.Rank); err != nil {
			return nil, err
		}
		h.IsText = isText != 0
		h.Content = content.String
		h.EmbedModel = embModel.String
		if len(h.Embedding) == 0 {
			h.Embedding = nil
		}
		out = append(out, h)
	}
	return out, rows.Err()
}

// RecordMove appends a move event to the feedback-loop history.
func (d *DB) RecordMove(fileName, from, to string) error {
	_, err := d.sql.Exec(`INSERT INTO moves(file_name, from_path, to_path, moved_at) VALUES(?,?,?,?)`,
		fileName, from, to, time.Now().Unix())
	return err
}

// RecentMoves returns the newest move records.
func (d *DB) RecentMoves(limit int) ([]Move, error) {
	if limit <= 0 {
		limit = 100
	}
	rows, err := d.sql.Query(`SELECT id,file_name,from_path,to_path,moved_at FROM moves ORDER BY moved_at DESC, id DESC LIMIT ?`, limit)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Move
	for rows.Next() {
		var m Move
		if err := rows.Scan(&m.ID, &m.FileName, &m.FromPath, &m.ToPath, &m.MovedAt); err != nil {
			return nil, err
		}
		out = append(out, m)
	}
	return out, rows.Err()
}

// Habits aggregates move history into extension -> destination directory counts.
func (d *DB) Habits() ([]HabitStat, error) {
	moves, err := d.RecentMoves(2000)
	if err != nil {
		return nil, err
	}
	type key struct{ ext, dir string }
	counts := map[key]int{}
	for _, m := range moves {
		ext := strings.ToLower(strings.TrimPrefix(filepath.Ext(m.FileName), "."))
		dir := filepath.Dir(m.ToPath)
		counts[key{ext, dir}]++
	}
	out := make([]HabitStat, 0, len(counts))
	for k, c := range counts {
		out = append(out, HabitStat{Ext: k.ext, DestDir: k.dir, Count: c})
	}
	// Sort by count desc, then ext/dir for determinism.
	for i := 0; i < len(out); i++ {
		for j := i + 1; j < len(out); j++ {
			if out[j].Count > out[i].Count ||
				(out[j].Count == out[i].Count && (out[j].Ext < out[i].Ext ||
					(out[j].Ext == out[i].Ext && out[j].DestDir < out[i].DestDir))) {
				out[i], out[j] = out[j], out[i]
			}
		}
	}
	return out, nil
}
