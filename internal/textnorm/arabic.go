// Package textnorm provides lightweight, dependency-free Unicode
// normalization helpers used to make Arabic search forgiving without changing
// user-visible paths.
package textnorm

import (
	"strings"
	"unicode"
)

// IsArabic reports whether r belongs to an Arabic script block.
func IsArabic(r rune) bool {
	switch {
	case r >= 0x0600 && r <= 0x06FF,
		r >= 0x0750 && r <= 0x077F,
		r >= 0x08A0 && r <= 0x08FF,
		r >= 0xFB50 && r <= 0xFDFF,
		r >= 0xFE70 && r <= 0xFEFF:
		return true
	}
	return false
}

// ContainsArabic reports whether s contains any Arabic-script rune.
func ContainsArabic(s string) bool {
	for _, r := range s {
		if IsArabic(r) {
			return true
		}
	}
	return false
}

// isIgnorableMark reports Arabic harakat (tashkeel), Quranic annotation marks,
// and tatweel. These are removed before tokenization/indexing because FTS5's
// unicode61 tokenizer otherwise splits words at vocalization marks.
func isIgnorableMark(r rune) bool {
	switch {
	case r == 0x0640: // tatweel / kashida
		return true
	case r >= 0x0610 && r <= 0x061A,
		r >= 0x064B && r <= 0x065F,
		r == 0x0670,
		r >= 0x06D6 && r <= 0x06ED:
		return true
	}
	return unicode.Is(unicode.Mn, r) && IsArabic(r)
}

// NormalizeArabic canonicalizes Arabic text:
//   - strips tashkeel/tatweel
//   - unifies alef forms (أ إ آ ٱ) to ا
//   - unifies alef maqsura ى and hamza-on-ya ئ to ي
//   - unifies taa marbuta ة to ه
//   - unifies hamza-on-waw ؤ to و
//   - maps Persian ک/ی to ك/ي
//   - converts Arabic-Indic digits to ASCII digits
//
// Other scripts are left untouched.
func NormalizeArabic(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	changed := false
	for _, r := range s {
		if isIgnorableMark(r) {
			changed = true
			continue
		}
		n := r
		switch r {
		case 'أ', 'إ', 'آ', 'ٱ': // أ إ آ ٱ
			n = 'ا'
		case 'ى', 'ئ', 'ی': // ى ئ Persian yeh
			n = 'ي'
		case 'ة': // ة
			n = 'ه'
		case 'ؤ': // ؤ
			n = 'و'
		case 'ک': // Persian kaf
			n = 'ك'
		default:
			switch {
			case r >= '٠' && r <= '٩': // ٠..٩
				n = '0' + (r - '٠')
			case r >= '۰' && r <= '۹': // ۰..۹
				n = '0' + (r - '۰')
			}
		}
		if n != r {
			changed = true
		}
		b.WriteRune(n)
	}
	if !changed {
		return s
	}
	return b.String()
}

// IsArabicPrefix reports whether s begins with a common Arabic clitic/prefix.
// It is used to expand queries so that e.g. "تقرير" also finds "التقرير".
func IsArabicPrefix(s string) bool {
	return stripPrefix(s) != s
}

var arabicPrefixes = []string{
	"وال", "بال", "فال", "كال", "لل", "ال", "و", "ف", "ب", "ل", "ك",
}

// stripPrefix removes the longest matching Arabic prefix from a normalized
// token. It returns the input unchanged if none applies or the remainder
// would be too short to be meaningful.
func stripPrefix(s string) string {
	rs := []rune(s)
	if len(rs) < 3 {
		return s
	}
	for _, p := range arabicPrefixes {
		pr := []rune(p)
		if len(rs) <= len(pr)+1 {
			continue
		}
		if string(rs[:len(pr)]) == p {
			rest := string(rs[len(pr):])
			// Do not strip single-letter clitics from very short words.
			if len(pr) == 1 && len([]rune(rest)) < 3 {
				continue
			}
			return rest
		}
	}
	return s
}

// letterChoices returns the original letter forms an indexed token may use
// for a normalized rune. The normalized rune is always first.
func letterChoices(r rune, first bool) []rune {
	switch r {
	case 'ا':
		if first {
			return []rune{'ا', 'أ', 'إ', 'آ', 'ٱ'}
		}
		return []rune{'ا', 'أ', 'إ', 'آ'}
	case 'ي':
		return []rune{'ي', 'ى', 'ئ'}
	case 'ه':
		return []rune{'ه', 'ة'}
	case 'و':
		return []rune{'و', 'ؤ'}
	default:
		return []rune{r}
	}
}

// LetterVariants expands a normalized token into likely original spelling
// variants (canonical first), capped at max results (0 means default 32).
func LetterVariants(normalizedToken string, max int) []string {
	if max <= 0 {
		max = 32
	}
	out := []string{""}
	first := true
	for _, r := range normalizedToken {
		choices := letterChoices(r, first)
		first = false
		if len(choices) == 1 {
			for i := range out {
				out[i] += string(r)
			}
			continue
		}
		next := make([]string, 0, len(out)*len(choices))
		for _, prefix := range out {
			for _, c := range choices {
				if len(next) >= max {
					break
				}
				next = append(next, prefix+string(c))
			}
			if len(next) >= max {
				break
			}
		}
		out = next
	}
	return out
}

// FTSQueryTerms converts a free-form query (English, Arabic or mixed) into a
// list of FTS5 prefix terms. Arabic words are normalized and expanded with
// alef/ya/taa-marbuta/hamza variants plus common attached prefixes, so normal
// unvocalized queries match stored text regardless of those spelling choices.
func FTSQueryTerms(query string, maxTerms int) []string {
	if maxTerms <= 0 {
		maxTerms = 128
	}
	// Normalize and lowercase, then split on non-letter/digit/underscore.
	// Arabic diacritics are removed by NormalizeArabic before splitting so
	// vocalized queries remain single tokens.
	normQuery := strings.ToLower(NormalizeArabic(query))
	var tokens []string
	var cur []rune
	flush := func() {
		if len(cur) > 0 {
			tokens = append(tokens, string(cur))
			cur = cur[:0]
		}
	}
	for _, r := range normQuery {
		if unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_' {
			cur = append(cur, r)
		} else {
			flush()
		}
	}
	flush()
	if len(tokens) == 0 {
		return nil
	}
	// Share the term budget across query words so one heavily variant word
	// cannot crowd out the others.
	perToken := maxTerms / len(tokens)
	if perToken < 16 {
		perToken = 16
	}
	seen := make(map[string]bool, maxTerms*2)
	terms := make([]string, 0, maxTerms)
	for _, tok := range tokens {
		if len(terms) >= maxTerms {
			break
		}
		localCount := 0
		localSeen := make(map[string]bool, 32)
		addLocal := func(s string) bool {
			if len(terms) >= maxTerms || localCount >= perToken {
				return false
			}
			if s == "" || len([]rune(s)) > 64 || localSeen[s] {
				return true
			}
			localSeen[s] = true
			if !seen[s] {
				seen[s] = true
				terms = append(terms, s)
			}
			localCount++
			return len(terms) < maxTerms && localCount < perToken
		}
		if !ContainsArabic(tok) {
			addLocal(tok)
			continue
		}
		// Stems: the token itself plus forms with common Arabic prefixes
		// removed (handles query "التقرير" matching stored "تقرير").
		stems := []string{tok}
		if stripped := stripPrefix(tok); stripped != tok {
			stems = append(stems, stripped)
			if stripped2 := stripPrefix(stripped); stripped2 != stripped {
				stems = append(stems, stripped2)
			}
		}
		var variants []string
		for _, stem := range stems {
			variants = append(variants, LetterVariants(stem, 16)...)
		}
		// Base orthographic variants first (most important).
		for _, v := range variants {
			if !addLocal(v) {
				break
			}
		}
		// Attached prefixes: allow query "كتاب" to match "الكتاب", "والكتاب",
		// "بالكتاب", etc., including when the base has letter variants.
		prefixes := []string{"ال", "وال", "بال", "فال", "كال", "لل", "و", "ف", "ب", "ل", "ك"}
		for _, p := range prefixes {
			for _, v := range variants {
				if len([]rune(v)) > 58 {
					continue
				}
				if !addLocal(p + v) {
					prefixes = nil
					break
				}
			}
			if prefixes == nil || len(terms) >= maxTerms {
				break
			}
		}
	}
	return terms
}

// QuoteFTSTerms builds an FTS5 OR query from terms, quoting each term and
// appending * for prefix matching.
func QuoteFTSTerms(terms []string) string {
	if len(terms) == 0 {
		return ""
	}
	quoted := make([]string, 0, len(terms))
	for _, t := range terms {
		quoted = append(quoted, `"`+strings.ReplaceAll(t, `"`, `""`)+`"*`)
	}
	return strings.Join(quoted, " OR ")
}
