package designtokens

import (
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"testing"
)

const srcDir = "../../gwc_assets/src"
const tokensFile = "tokens.css"

type cssFile struct {
	name  string
	lines []string // comments blanked, exempt lines blanked
	raw   string
}

var (
	comment   = regexp.MustCompile(`(?s)/\*.*?\*/`)
	defRe     = regexp.MustCompile(`(--[a-zA-Z0-9-]+)\s*:`)
	useRe     = regexp.MustCompile(`var\(\s*(--[a-zA-Z0-9-]+)`)
	hexRe     = regexp.MustCompile(`#[0-9a-fA-F]{3,8}\b`)
	fnColorRe = regexp.MustCompile(`\b(rgba?|hsla?|hwb|lab|lch|oklab|oklch)\(`)
	namedRe   = regexp.MustCompile(`:\s*(white|black)\s*[;}]|[\s,(](white|black)\s*[),;]`)
	declRe    = regexp.MustCompile(`([a-zA-Z-]+)\s*:\s*([^;{}]+)`)
	selectorZ = regexp.MustCompile(`^-?[0-9]+$`)
	rawPx     = regexp.MustCompile(`(^|[\s(,])[1-9][0-9.]*px\b`)
	rawTime   = regexp.MustCompile(`(^|[\s,(])[0-9.]+m?s\b`)
	weightNum = regexp.MustCompile(`^[1-9]00$|^[1-9][0-9]{2}$`)
)

func load(t *testing.T) []cssFile {
	t.Helper()
	paths, err := filepath.Glob(filepath.Join(srcDir, "*.css"))
	if err != nil || len(paths) == 0 {
		t.Fatalf("no CSS under %s: %v", srcDir, err)
	}
	var out []cssFile
	for _, p := range paths {
		raw, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		text := strings.ReplaceAll(string(raw), "\r\n", "\n")
		lines := strings.Split(text, "\n")
		for i, l := range lines {
			if strings.Contains(l, "token-exempt") {
				lines[i] = ""
			}
		}
		// Blank comments but keep line numbers.
		joined := comment.ReplaceAllStringFunc(strings.Join(lines, "\n"), func(c string) string {
			return strings.Repeat("\n", strings.Count(c, "\n"))
		})
		out = append(out, cssFile{name: filepath.Base(p), lines: strings.Split(joined, "\n"), raw: text})
	}
	return out
}

type violation struct {
	file string
	line int
	msg  string
}

func (v violation) String() string { return v.file + ":" + strconv.Itoa(v.line) + ": " + v.msg }

// check applies the feature-CSS rules to one declaration.
func check(prop, value string) string {
	prop, value = strings.ToLower(strings.TrimSpace(prop)), strings.TrimSpace(value)
	if strings.HasPrefix(prop, "--") {
		return "" // local custom properties are checked where they are used
	}
	switch prop {
	case "font-size":
		if !strings.HasPrefix(value, "var(--text-") && !regexp.MustCompile(`^[0-9.]+(em|rem|%)$|^(inherit|initial|smaller|larger)$|^clamp\(([0-9.]+(rem|em|vw|%)[, ]*)+\)$`).MatchString(value) {
			return "font-size " + value + ": use var(--text-*) or a relative size"
		}
	case "font-weight":
		if weightNum.MatchString(value) {
			return "font-weight " + value + ": use var(--weight-*)"
		}
	case "font":
		for _, part := range strings.Fields(value) {
			head := strings.SplitN(part, "/", 2)[0]
			if weightNum.MatchString(head) {
				return "font shorthand weight " + head + ": use var(--weight-*)"
			}
			if rawPx.MatchString(" " + head) {
				return "font shorthand size " + head + ": use var(--text-*)"
			}
		}
	case "border-radius", "border-start-start-radius", "border-start-end-radius", "border-end-start-radius", "border-end-end-radius":
		if rawPx.MatchString(" " + value) {
			return prop + " " + value + ": use var(--r-*)"
		}
	case "transition", "transition-duration":
		if rawTime.MatchString(" " + value) {
			return prop + " " + value + ": use the motion tokens var(--t-*)"
		}
	case "z-index":
		if selectorZ.MatchString(value) {
			if n, _ := strconv.Atoi(value); n > 3 || n < -1 {
				return "z-index " + value + ": use a var(--z-*) layer (raw values only for local 0–3 stacking)"
			}
		}
	}
	return ""
}

// TestFeatureCSSUsesTokens is the rule set from doc.go.
func TestFeatureCSSUsesTokens(t *testing.T) {
	var bad []violation
	for _, f := range load(t) {
		if f.name == tokensFile {
			continue
		}
		for i, line := range f.lines {
			n := i + 1
			if hexRe.MatchString(line) || fnColorRe.MatchString(line) || namedRe.MatchString(line) {
				bad = append(bad, violation{f.name, n, "raw color: use a semantic token or color-mix() of one: " + strings.TrimSpace(line)})
			}
			if strings.Contains(line, "var(--ref-") {
				bad = append(bad, violation{f.name, n, "reference token outside tokens.css: use the semantic token"})
			}
			for _, m := range declRe.FindAllStringSubmatch(line, -1) {
				if msg := check(m[1], m[2]); msg != "" {
					bad = append(bad, violation{f.name, n, msg})
				}
			}
		}
	}
	for _, v := range bad {
		t.Error(v)
	}
}

// TestEveryVarIsDefined catches typos and stale token names.
func TestEveryVarIsDefined(t *testing.T) {
	files := load(t)
	defined := map[string]bool{}
	for _, f := range files {
		for _, m := range defRe.FindAllStringSubmatch(strings.Join(f.lines, "\n"), -1) {
			defined[m[1]] = true
		}
	}
	var missing []string
	for _, f := range files {
		for i, line := range f.lines {
			for _, m := range useRe.FindAllStringSubmatch(line, -1) {
				if !defined[m[1]] {
					missing = append(missing, f.name+":"+strconv.Itoa(i+1)+": "+m[1]+" is not defined")
				}
			}
		}
	}
	sort.Strings(missing)
	for _, m := range missing {
		t.Error(m)
	}
}

// TestTokensDefineEveryThemeAwareColor keeps tokens.css itself honest:
// reference tokens are plain values, and the semantic layer defines both
// themes through light-dark() rather than duplicated theme blocks.
func TestTokensFileShape(t *testing.T) {
	var tokens cssFile
	for _, f := range load(t) {
		if f.name == tokensFile {
			tokens = f
		}
	}
	if tokens.name == "" {
		t.Fatal("tokens.css missing")
	}
	body := strings.Join(tokens.lines, "\n")
	for _, want := range []string{`:root { color-scheme: light dark; }`, `:root[data-theme="dark"]`, `:root[data-theme="light"]`} {
		if !strings.Contains(body, want) {
			t.Errorf("tokens.css lacks %s", want)
		}
	}
	if strings.Contains(body, "prefers-color-scheme") {
		t.Error("themes switch through color-scheme + light-dark(), not duplicated media-query blocks")
	}
	for _, name := range []string{"--bg", "--surface", "--text", "--accent", "--danger", "--text-base", "--weight-semibold", "--r-md", "--space-4", "--z-modal", "--t-med"} {
		if !regexp.MustCompile(`(?m)^\s*` + regexp.QuoteMeta(name) + `\s*:`).MatchString(body) {
			t.Errorf("tokens.css does not define %s", name)
		}
	}
}

// TestPagesLoadTokensFirst: every page shell loads tokens.css before app.css.
func TestPagesLoadTokensFirst(t *testing.T) {
	for _, p := range []string{"../../gwc_assets/src/index.html", "../remote/assets/index.html"} {
		raw, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		html := string(raw)
		ti, ai := strings.Index(html, `href="/tokens.css"`), strings.Index(html, `href="/app.css"`)
		if ti < 0 || ai < 0 || ti > ai {
			t.Errorf("%s must load /tokens.css before /app.css", p)
		}
	}
}

// The checker itself: it must flag what it claims to.
func TestRuleExamples(t *testing.T) {
	flagged := map[[2]string]bool{
		{"font-size", "14px"}:                                              true,
		{"font-size", "var(--text-md)"}:                                    false,
		{"font-size", "0.88em"}:                                            false,
		{"font-weight", "650"}:                                             true,
		{"font-weight", "var(--weight-strong)"}:                            false,
		{"font", "600 12px/1 var(--font)"}:                                 true,
		{"font", "var(--weight-semibold) var(--text-xs)/18px var(--font)"}: false,
		{"border-radius", "10px"}:                                          true,
		{"border-radius", "50%"}:                                           false,
		{"border-radius", "0 var(--r-sm) var(--r-sm) 0"}:                   false,
		{"z-index", "900"}:                                                 true,
		{"z-index", "2"}:                                                   false,
		{"z-index", "var(--z-toast)"}:                                      false,
		{"transition", "opacity 200ms ease"}:                               true,
		{"transition", "transform var(--t-fast) var(--ease-out)"}:          false,
		{"transition-duration", "0.3s"}:                                    true,
		{"transition-duration", "var(--t-instant)"}:                        false,
	}
	for in, want := range flagged {
		if got := check(in[0], in[1]) != ""; got != want {
			t.Errorf("check(%q, %q) flagged=%v, want %v", in[0], in[1], got, want)
		}
	}
	for _, s := range []string{"color: #fff;", "background: rgba(0,0,0,.4);", "color: white;"} {
		if !(hexRe.MatchString(s) || fnColorRe.MatchString(s) || namedRe.MatchString(s)) {
			t.Errorf("raw color not caught: %s", s)
		}
	}
	if fnColorRe.MatchString("color-mix(in srgb, var(--accent) 30%, transparent)") {
		t.Error("color-mix of a token must be allowed")
	}
}
