package model

import (
	"math"
	"testing"
)

func TestReferenceEmbedding(t *testing.T) {
	emb, err := LoadEmbedder("../../models")
	if err != nil {
		t.Fatalf("load embedder: %v", err)
	}
	// Reference values from onnxruntime on the same model/text.
	want := []float32{0.04560710, 0.07220549, 0.05118055, 0.07992543, 0.03233077}
	v1, err := emb.Embed("The quick brown fox jumps over the lazy dog.")
	if err != nil {
		t.Fatalf("embed v1: %v", err)
	}
	if len(v1) != EmbeddingDim {
		t.Fatalf("embedding dim = %d, want %d", len(v1), EmbeddingDim)
	}
	for i, w := range want {
		if d := math.Abs(float64(v1[i] - w)); d > 1e-4 {
			t.Errorf("dim %d = %.8f, want %.8f (diff %.2e)", i, v1[i], w, d)
		}
	}
	norm := float32(0)
	for _, x := range v1 {
		norm += x * x
	}
	if math.Abs(float64(norm)-1) > 1e-4 {
		t.Errorf("norm^2 = %f, want 1", norm)
	}

	v2, err := emb.Embed("A fast brown fox leaps over a lazy dog.")
	if err != nil {
		t.Fatalf("embed v2: %v", err)
	}
	v3, err := emb.Embed("Quarterly financial report invoice spreadsheet")
	if err != nil {
		t.Fatalf("embed v3: %v", err)
	}
	if sim := Cosine(v1, v2); sim < 0.9 {
		t.Errorf("cos(fox1, fox2) = %.4f, want > 0.9", sim)
	}
	if sim := Cosine(v1, v3); math.Abs(float64(sim)) > 0.05 {
		t.Errorf("cos(fox, finance) = %.4f, want near 0", sim)
	}
	ids := emb.Tok.Tokenize("Hello, WORLD! hello", 128)
	if len(ids) != 7 { // [CLS] hello , world ! hello [SEP]
		t.Errorf("token ids = %v (len %d), want 7 tokens", ids, len(ids))
	}
}

func TestEncodeVectorRoundTrip(t *testing.T) {
	in := []float32{0.5, -0.25, 0.125}
	out := DecodeVector(EncodeVector(in))
	if len(out) != len(in) {
		t.Fatalf("len = %d, want %d", len(out), len(in))
	}
	for i := range in {
		if out[i] != in[i] {
			t.Errorf("dim %d = %v, want %v", i, out[i], in[i])
		}
	}
}
