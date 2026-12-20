package textnorm

import (
	"slices"
	"testing"
)

func TestNormalizeArabic(t *testing.T) {
	cases := map[string]string{
		"أحمد":                    "احمد",
		"إبراهيم":                 "ابراهيم",
		"آمال":                    "امال",
		"ٱلْكِتَاب":               "الكتاب",
		"مُدَرِّسَة":              "مدرسه",
		"مستشفى":                  "مستشفي",
		"مؤسسة":                   "موسسه",
		"رئيس":                    "رييس",
		"مدرسة":                   "مدرسه",
		"سـلام":                   "سلام",
		"report 2026":             "report 2026",
		"العدد ١٢٣":               "العدد 123",
	}
	for in, want := range cases {
		if got := NormalizeArabic(in); got != want {
			t.Errorf("NormalizeArabic(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestContainsArabic(t *testing.T) {
	if !ContainsArabic("تقرير_2026.txt") {
		t.Error("expected Arabic detection for تقرير_2026.txt")
	}
	if ContainsArabic("/home/user/report_2026.txt") {
		t.Error("unexpected Arabic detection for ASCII path")
	}
}

func TestLetterVariants(t *testing.T) {
	got := LetterVariants("مدرسه", 32)
	for _, want := range []string{"مدرسه", "مدرسة"} {
		if !slices.Contains(got, want) {
			t.Errorf("variants of مدرسه missing %q: %v", want, got)
		}
	}
	got = LetterVariants("احمد", 32)
	for _, want := range []string{"احمد", "أحمد", "إحمد", "آحمد"} {
		if !slices.Contains(got, want) {
			t.Errorf("variants of احمد missing %q: %v", want, got)
		}
	}
}

func TestFTSQueryTermsArabic(t *testing.T) {
	terms := FTSQueryTerms("التقرير", 128)
	for _, want := range []string{"التقرير", "تقرير"} {
		if !slices.Contains(terms, want) {
			t.Errorf("terms missing %q: %v", want, terms)
		}
	}
	// Prefix forms should be present for un-prefixed queries.
	terms = FTSQueryTerms("كتاب", 128)
	if !slices.Contains(terms, "الكتاب") || !slices.Contains(terms, "والكتاب") {
		t.Errorf("terms for كتاب missing prefixed forms: %v", terms)
	}
	// Multi-word queries keep terms from every word and stay bounded.
	terms = FTSQueryTerms("تقرير مالي", 64)
	if len(terms) > 64 {
		t.Errorf("len(terms) = %d, want <= 64", len(terms))
	}
	hasFirst, hasSecond := false, false
	for _, term := range terms {
		if term == "تقرير" || term == "التقرير" {
			hasFirst = true
		}
		if term == "مالي" || term == "المالي" {
			hasSecond = true
		}
	}
	if !hasFirst || !hasSecond {
		t.Errorf("multi-word terms missing a word: %v", terms)
	}
	// English stays a simple lowercase token.
	if got := FTSQueryTerms("Invoice", 32); !slices.Equal(got, []string{"invoice"}) {
		t.Errorf("English terms = %v, want [invoice]", got)
	}
}

func TestQuoteFTSTerms(t *testing.T) {
	got := QuoteFTSTerms([]string{"تقرير", `a"b`})
	want := `"تقرير"* OR "a""b"*`
	if got != want {
		t.Errorf("QuoteFTSTerms = %q, want %q", got, want)
	}
	if QuoteFTSTerms(nil) != "" {
		t.Error("expected empty query for nil terms")
	}
}
