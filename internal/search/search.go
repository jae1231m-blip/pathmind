package search

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"pathmind/internal/db"
	"pathmind/internal/model"
	"pathmind/internal/textnorm"
)

// EmbedModelName identifies embeddings produced by the bundled MiniLM model.
const EmbedModelName = model.EmbedModelName

// Options controls hybrid search behavior.
type Options struct {
	Limit        int
	NoSemantic   bool
	SemanticOnly bool
	TagOnly      bool
}

// Result is one ranked file path.
type Result struct {
	Path   string
	Score  float32
	Source string
}

// Searcher combines FTS5, tag FTS5 and semantic vector ranking.
type Searcher struct {
	DB       *db.DB
	Embedder *model.Embedder
}

func New(d *db.DB, e *model.Embedder) *Searcher {
	return &Searcher{DB: d, Embedder: e}
}

// BuildFTSTerms converts a free-form query into a safe FTS5 prefix OR query.
// Arabic queries are normalized/expanded (alef, ya, taa marbuta, attached
// prefixes) via textnorm, while Latin queries keep plain prefix matching.
func BuildFTSTerms(query string) string {
	return textnorm.QuoteFTSTerms(textnorm.FTSQueryTerms(query, 128))
}

// Search ranks files for query. A nil Embedder transparently degrades to FTS/tags.
func (s *Searcher) Search(query string, opts Options) ([]Result, error) {
	query = strings.TrimSpace(query)
	if opts.Limit <= 0 {
		opts.Limit = 50
	}
	if query == "" {
		return nil, nil
	}
	if opts.SemanticOnly && (opts.NoSemantic || s.Embedder == nil) {
		return nil, errors.New("semantic search requested but embedder is unavailable")
	}
	scores := map[string]*Result{}
	addScore := func(path string, delta float32, source string) {
		path = filepath.Clean(path)
		r, ok := scores[path]
		if !ok {
			r = &Result{Path: path}
			scores[path] = r
		}
		r.Score += delta
		if r.Source == "" {
			r.Source = source
		}
	}

	hasArabic := textnorm.ContainsArabic(query)
	match := BuildFTSTerms(query)
	// FTS5 files (unless semantic-only / tag-only).
	if match != "" && !opts.SemanticOnly && !opts.TagOnly {
		hits, err := s.DB.SearchFTS(match, opts.Limit*4+20)
		if err != nil {
			return nil, err
		}
		for _, h := range hits {
			bm := float32(-h.Rank)
			if bm < 0 {
				bm = 0
			}
			if bm > 12 {
				bm = 12
			}
			// Strong FTS component; exact path substring further boosts below.
			addScore(h.Path, 1.0+bm*0.25, "fts")
		}
	}
	// Tag FTS (always considered when query has terms, or exclusively with TagOnly).
	if match != "" && !opts.SemanticOnly {
		hits, err := s.DB.SearchTags(match, opts.Limit*4+20)
		if err != nil {
			return nil, err
		}
		for _, h := range hits {
			bm := float32(-h.Rank)
			if bm < 0 {
				bm = 0
			}
			if bm > 12 {
				bm = 12
			}
			addScore(h.Path, 1.2+bm*0.1, "tag")
		}
		if opts.TagOnly {
			if len(scores) == 0 {
				return nil, nil
			}
		}
	} else if opts.TagOnly {
		return nil, nil
	}

	// Semantic vector search. The bundled MiniLM model is English-centric, so
	// hybrid Arabic queries rely on FTS/tags (which have Unicode/Arabic
	// normalization); semantic-only mode still uses the vector index as asked.
	skipSemantic := hasArabic && !opts.SemanticOnly
	if !opts.NoSemantic && !opts.TagOnly && s.Embedder != nil && !skipSemantic {
		qvec, err := s.Embedder.Embed(query)
		if err != nil {
			if opts.SemanticOnly {
				return nil, fmt.Errorf("embed query: %w", err)
			}
		} else {
			all, err := s.DB.AllEmbeddings()
			if err != nil {
				return nil, err
			}
			type semHit struct {
				path string
				cos  float32
			}
			sem := make([]semHit, 0, len(all))
			for _, fe := range all {
				v := model.DecodeVector(fe.Embedding)
				if len(v) != len(qvec) {
					continue
				}
				c := model.Cosine(qvec, v)
				sem = append(sem, semHit{path: fe.Path, cos: c})
			}
			if opts.SemanticOnly {
				for _, h := range sem {
					if h.cos > 0.05 {
						addScore(h.path, h.cos, "semantic")
					}
				}
			} else {
				for _, h := range sem {
					// Only admit reasonably related vectors into a hybrid result set.
					if h.cos >= 0.22 {
						addScore(h.path, h.cos*1.5, "semantic")
					}
				}
			}
		}
	}

	// Exact filename/substring match boost (Arabic-normalized so "احمد"
	// boosts "أحمد.pdf" too).
	lq := textnorm.NormalizeArabic(strings.ToLower(query))
	for p := range scores {
		base := textnorm.NormalizeArabic(strings.ToLower(filepath.Base(p)))
		if strings.Contains(base, lq) {
			scores[p].Score += 0.6
		}
	}

	// Learned move-habit feedback boost.
	habits, err := s.DB.Habits()
	if err == nil && len(habits) > 0 {
		type key struct{ ext, dir string }
		counts := map[key]int{}
		maxByExt := map[string]int{}
		for _, h := range habits {
			k := key{h.Ext, h.DestDir}
			counts[k] += h.Count
			if counts[k] > maxByExt[h.Ext] {
				maxByExt[h.Ext] = counts[k]
			}
		}
		for p := range scores {
			ext := strings.ToLower(strings.TrimPrefix(filepath.Ext(p), "."))
			dir := filepath.Dir(p)
			if c := counts[key{ext, dir}]; c > 0 && maxByExt[ext] > 0 {
				scores[p].Score += 0.15 * float32(c) / float32(maxByExt[ext])
				if scores[p].Source == "" || scores[p].Source == "semantic" {
					scores[p].Source = "habit"
				}
			}
		}
	}

	out := make([]Result, 0, len(scores))
	for _, r := range scores {
		out = append(out, *r)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Score == out[j].Score {
			return out[i].Path < out[j].Path
		}
		return out[i].Score > out[j].Score
	})
	if len(out) > opts.Limit {
		out = out[:opts.Limit]
	}
	return out, nil
}

// Tag adds a tag/description to a path and refreshes its semantic embedding
// so the annotation is discoverable by natural-language search too.
func (s *Searcher) Tag(path, tag, desc string) error {
	abs, err := NormalizePath(path)
	if err != nil {
		return err
	}
	if err := s.DB.AddTag(abs, tag, desc); err != nil {
		return err
	}
	if s.Embedder != nil {
		f, err := s.DB.GetByPath(abs)
		if err == nil && f != nil {
			tags, _ := s.DB.ListTags(abs)
			var tagTexts []string
			for _, t := range tags {
				tagTexts = append(tagTexts, t.Tag+" "+t.Description)
			}
			text := model.BuildFileText(f.Path, f.Name, f.Content, tagTexts)
			if vec, err := s.Embedder.Embed(text); err == nil {
				_ = s.DB.UpdateEmbedding(f.ID, model.EncodeVector(vec), EmbedModelName)
			}
		}
	}
	return nil
}

// NormalizePath returns a cleaned absolute path, preferring symlink-resolved paths when possible.
func NormalizePath(path string) (string, error) {
	if path == "~" || strings.HasPrefix(path, "~/") {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", err
		}
		path = filepath.Join(home, strings.TrimPrefix(path, "~"))
	}
	abs, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	abs = filepath.Clean(abs)
	if resolved, err := filepath.EvalSymlinks(abs); err == nil {
		return resolved, nil
	}
	return abs, nil
}
