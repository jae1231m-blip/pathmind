package model

import (
	"encoding/binary"
	"fmt"
	"math"
	"path/filepath"
	"strings"
	"unicode"
)

const EmbeddingDim = 384

// EmbedModelName identifies embeddings produced by the bundled MiniLM model.
const EmbedModelName = "all-MiniLM-L6-v2-int8"

// Embedder wraps the ONNX MiniLM program and tokenizer.
type Embedder struct {
	Prog   *Program
	Tok    *Tokenizer
	MaxLen int
	Dim    int
}

// LoadEmbedder loads model_quantized.onnx and vocab.txt from modelDir.
func LoadEmbedder(modelDir string) (*Embedder, error) {
	modelPath := filepath.Join(modelDir, "model_quantized.onnx")
	vocabPath := filepath.Join(modelDir, "vocab.txt")
	prog, err := LoadProgram(modelPath)
	if err != nil {
		return nil, err
	}
	tok, err := LoadTokenizer(vocabPath)
	if err != nil {
		return nil, err
	}
	return &Embedder{Prog: prog, Tok: tok, MaxLen: 128, Dim: EmbeddingDim}, nil
}

// Embed returns the L2-normalized mean-pooled sentence embedding for text.
func (e *Embedder) Embed(text string) ([]float32, error) {
	ids := e.Tok.Tokenize(text, e.MaxLen)
	return e.EmbedIDs(ids)
}

// EmbedLimited tokenizes text with a custom max token length and embeds it.
func (e *Embedder) EmbedLimited(text string, maxLen int) ([]float32, error) {
	ids := e.Tok.Tokenize(text, maxLen)
	return e.EmbedIDs(ids)
}

// EmbedIDs runs the transformer on token IDs and returns the pooled, normalized embedding.
func (e *Embedder) EmbedIDs(ids []int64) ([]float32, error) {
	seq := len(ids)
	if seq == 0 {
		return nil, fmt.Errorf("empty token sequence")
	}
	mask := make([]int64, seq)
	for i := range mask {
		mask[i] = 1
	}
	zeros := make([]int64, seq)
	outs, err := e.Prog.Eval(map[string]*Tensor{
		"input_ids":      NewI64([]int{1, seq}, ids),
		"attention_mask": NewI64([]int{1, seq}, mask),
		"token_type_ids": NewI64([]int{1, seq}, zeros),
	})
	if err != nil {
		return nil, err
	}
	h := outs["last_hidden_state"]
	if h == nil || h.DType != Float32 || len(h.Shape) != 3 {
		return nil, fmt.Errorf("model output last_hidden_state missing/invalid")
	}
	dim := h.Shape[2]
	if dim != e.Dim {
		return nil, fmt.Errorf("unexpected embedding dim %d (want %d)", dim, e.Dim)
	}
	vec := make([]float32, dim)
	// Mean pooling over all non-padding tokens (here all tokens are valid).
	for t := 0; t < seq; t++ {
		row := h.F32[t*dim : (t+1)*dim]
		for j := 0; j < dim; j++ {
			vec[j] += row[j]
		}
	}
	inv := float32(1) / float32(seq)
	var sumSq float64
	for j := range vec {
		vec[j] *= inv
		sumSq += float64(vec[j]) * float64(vec[j])
	}
	norm := float32(math.Sqrt(sumSq))
	if norm > 0 {
		invN := 1 / norm
		for j := range vec {
			vec[j] *= invN
		}
	}
	return vec, nil
}

// Cosine returns the cosine similarity of two equal-length vectors.
func Cosine(a, b []float32) float32 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	var dot, na, nb float32
	for i := 0; i < n; i++ {
		dot += a[i] * b[i]
		na += a[i] * a[i]
		nb += b[i] * b[i]
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / float32(math.Sqrt(float64(na)*float64(nb)))
}

// EncodeVector serializes a float32 vector as little-endian bytes.
func EncodeVector(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(x))
	}
	return b
}

// DecodeVector deserializes little-endian float32 bytes.
func DecodeVector(b []byte) []float32 {
	n := len(b) / 4
	v := make([]float32, n)
	for i := 0; i < n; i++ {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return v
}

// BuildFileText assembles the text that is embedded for a file: path/name
// words, snippet content and any user tags/descriptions.
func BuildFileText(path, name, content string, tags []string) string {
	var b strings.Builder
	appendWords := func(s string) {
		for _, r := range s {
			if unicode.IsLetter(r) || unicode.IsDigit(r) || r == '#' || r == '+' {
				b.WriteRune(r)
			} else {
				b.WriteByte(' ')
			}
		}
		b.WriteByte(' ')
	}
	appendWords(filepath.ToSlash(path))
	if name != "" && !strings.Contains(path, name) {
		appendWords(name)
	}
	for _, c := range content {
		if c == '\x00' {
			continue
		}
		if unicode.IsControl(c) {
			b.WriteByte(' ')
			continue
		}
		b.WriteRune(c)
	}
	for _, t := range tags {
		b.WriteByte(' ')
		appendWords(t)
	}
	return b.String()
}
