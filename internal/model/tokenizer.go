package model

import (
	"bufio"
	"fmt"
	"os"
	"strings"
	"unicode"
)

// Tokenizer implements the BERT uncased WordPiece tokenizer used by
// all-MiniLM-L6-v2 (matching models/vocab.txt and tokenizer_config.json).
type Tokenizer struct {
	vocab       map[string]int64
	CLS, SEP    int64
	PAD, UNK    int64
	MaxLen      int
}

func LoadTokenizer(vocabPath string) (*Tokenizer, error) {
	f, err := os.Open(vocabPath)
	if err != nil {
		return nil, fmt.Errorf("open vocab: %w", err)
	}
	defer f.Close()
	vocab := make(map[string]int64, 30522)
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 1024*1024)
	var id int64
	for sc.Scan() {
		line := strings.TrimRight(sc.Text(), "\r")
		vocab[line] = id
		id++
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("read vocab: %w", err)
	}
	if len(vocab) == 0 {
		return nil, fmt.Errorf("empty vocab: %s", vocabPath)
	}
	t := &Tokenizer{
		vocab:  vocab,
		CLS:    vocab["[CLS]"],
		SEP:    vocab["[SEP]"],
		PAD:    vocab["[PAD]"],
		UNK:    vocab["[UNK]"],
		MaxLen: 128,
	}
	if _, ok := vocab["[CLS]"]; !ok {
		return nil, fmt.Errorf("vocab missing [CLS]")
	}
	return t, nil
}

// Tokenize returns BERT input IDs including [CLS] and [SEP], truncated to maxLen.
func (t *Tokenizer) Tokenize(text string, maxLen int) []int64 {
	if maxLen <= 0 {
		maxLen = t.MaxLen
	}
	if maxLen < 2 {
		maxLen = 2
	}
	basic := basicTokenize(text)
	pieces := make([]int64, 0, 32)
	for _, word := range basic {
		sub := t.wordpiece(word)
		if len(sub) == 0 {
			pieces = append(pieces, t.UNK)
		} else {
			pieces = append(pieces, sub...)
		}
		if len(pieces) >= maxLen-2 {
			pieces = pieces[:maxLen-2]
			break
		}
	}
	ids := make([]int64, 0, len(pieces)+2)
	ids = append(ids, t.CLS)
	ids = append(ids, pieces...)
	ids = append(ids, t.SEP)
	return ids
}

func (t *Tokenizer) wordpiece(word string) []int64 {
	const maxChars = 100
	chars := []rune(word)
	if len(chars) > maxChars {
		return []int64{t.UNK}
	}
	var out []int64
	start := 0
	for start < len(chars) {
		end := len(chars)
		found := false
		var foundID int64
		for start < end {
			sub := string(chars[start:end])
			if start > 0 {
				sub = "##" + sub
			}
			if id, ok := t.vocab[sub]; ok {
				found = true
				foundID = id
				break
			}
			end--
		}
		if !found {
			return []int64{t.UNK}
		}
		out = append(out, foundID)
		start = end
	}
	return out
}

func basicTokenize(text string) []string {
	// Clean text: drop control chars, normalize whitespace, lowercase, strip
	// accents, surround CJK characters with spaces, split punctuation.
	var b strings.Builder
	b.Grow(len(text))
	for _, r := range text {
		if r == 0 || r == 0xFFFD {
			continue
		}
		if r == '\t' || r == '\n' || r == '\r' {
			b.WriteRune(' ')
			continue
		}
		if unicode.IsControl(r) {
			continue
		}
		if unicode.IsSpace(r) || r == 0x00A0 || r == 0x3000 {
			b.WriteRune(' ')
			continue
		}
		r = unicode.ToLower(r)
		r = stripAccent(r)
		if isChinese(r) {
			b.WriteRune(' ')
			b.WriteRune(r)
			b.WriteRune(' ')
			continue
		}
		if isPunctuation(r) {
			b.WriteRune(' ')
			b.WriteRune(r)
			b.WriteRune(' ')
			continue
		}
		b.WriteRune(r)
	}
	return strings.Fields(b.String())
}

func isPunctuation(r rune) bool {
	if (r >= 33 && r <= 47) || (r >= 58 && r <= 64) || (r >= 91 && r <= 96) || (r >= 123 && r <= 126) {
		return true
	}
	return unicode.IsPunct(r)
}

func isChinese(r rune) bool {
	return (r >= 0x4E00 && r <= 0x9FFF) ||
		(r >= 0x3400 && r <= 0x4DBF) ||
		(r >= 0x20000 && r <= 0x2A6DF) ||
		(r >= 0x2A700 && r <= 0x2B73F) ||
		(r >= 0x2B740 && r <= 0x2B81F) ||
		(r >= 0x2B820 && r <= 0x2CEAF) ||
		(r >= 0xF900 && r <= 0xFAFF) ||
		(r >= 0x2F800 && r <= 0x2FA1F)
}

var accentMap = map[rune]rune{
	'à': 'a', 'á': 'a', 'â': 'a', 'ã': 'a', 'ä': 'a', 'å': 'a', 'ā': 'a', 'ă': 'a', 'ą': 'a',
	'ç': 'c', 'ć': 'c', 'ĉ': 'c', 'ċ': 'c', 'č': 'c',
	'ď': 'd', 'đ': 'd',
	'è': 'e', 'é': 'e', 'ê': 'e', 'ë': 'e', 'ē': 'e', 'ĕ': 'e', 'ė': 'e', 'ę': 'e', 'ě': 'e',
	'ĝ': 'g', 'ğ': 'g', 'ġ': 'g', 'ģ': 'g',
	'ĥ': 'h', 'ħ': 'h',
	'ì': 'i', 'í': 'i', 'î': 'i', 'ï': 'i', 'ĩ': 'i', 'ī': 'i', 'ĭ': 'i', 'į': 'i', 'ı': 'i',
	'ĵ': 'j', 'ķ': 'k',
	'ĺ': 'l', 'ļ': 'l', 'ľ': 'l', 'ŀ': 'l', 'ł': 'l',
	'ñ': 'n', 'ń': 'n', 'ņ': 'n', 'ň': 'n',
	'ò': 'o', 'ó': 'o', 'ô': 'o', 'õ': 'o', 'ö': 'o', 'ø': 'o', 'ō': 'o', 'ŏ': 'o', 'ő': 'o',
	'ŕ': 'r', 'ŗ': 'r', 'ř': 'r',
	'ś': 's', 'ŝ': 's', 'ş': 's', 'š': 's',
	'ţ': 't', 'ť': 't', 'ŧ': 't',
	'ù': 'u', 'ú': 'u', 'û': 'u', 'ü': 'u', 'ũ': 'u', 'ū': 'u', 'ŭ': 'u', 'ů': 'u', 'ű': 'u', 'ų': 'u',
	'ŵ': 'w',
	'ý': 'y', 'ÿ': 'y', 'ŷ': 'y',
	'ź': 'z', 'ż': 'z', 'ž': 'z',
}

func stripAccent(r rune) rune {
	if m, ok := accentMap[r]; ok {
		return m
	}
	return r
}
