package designtokens

import (
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// The rest of the design language: spacing, sizes, borders, focus, shadows,
// filters, text rhythm, opacity, offsets and breakpoints. Keyframes keep
// literal motion shapes and are exempt from these (not from the color rules).

var (
	anyPx     = regexp.MustCompile(`(^|[^\w.#-])-?[0-9]*\.?[0-9]*[1-9][0-9]*px\b`)
	translate = regexp.MustCompile(`translate[XY3d]*\([^)]*[0-9]px`)
	mediaPx   = regexp.MustCompile(`@media[^{]*`)
	mediaNum  = regexp.MustCompile(`([0-9]+)px`)
	fullDecl  = regexp.MustCompile(`(?:^|[{;\s])(-{0,2}[a-zA-Z][a-zA-Z0-9-]*)\s*:\s*([^;{}]+)`)

	spaceOrSize = regexp.MustCompile(`^(padding|margin|gap|row-gap|column-gap|inset|top|bottom|left|right|width|height|min-width|max-width|min-height|max-height|flex-basis|inline-size|block-size|grid-template-columns|grid-template-rows|grid-auto-columns|grid-auto-rows)(-.*)?$`)
	borderish   = regexp.MustCompile(`^(border|outline)(-(top|bottom|left|right|block|inline)(-(start|end))?)?(-width)?$|^outline-offset$`)
)

// Breakpoints cannot be custom properties (CSS has no var() in @media);
// these are the documented ones (docs/design-tokens.md).
var breakpoints = map[string]bool{"640": true, "720": true, "860": true, "1100": true}

// checkLanguage applies the full-language rules to one declaration outside keyframes.
func checkLanguage(prop, value string) string {
	prop, value = strings.ToLower(strings.TrimSpace(prop)), strings.TrimSpace(value)
	if strings.HasPrefix(prop, "--") {
		return ""
	}
	bare := regexp.MustCompile(`var\([^()]*(\([^()]*\))?[^()]*\)`).ReplaceAllString(value, "")
	switch {
	case spaceOrSize.MatchString(prop):
		if anyPx.MatchString(" " + bare) {
			return prop + " " + value + ": use var(--space-*) or a component dimension token"
		}
	case borderish.MatchString(prop):
		if anyPx.MatchString(" " + bare) {
			return prop + " " + value + ": use var(--border*) / var(--focus-*)"
		}
	case strings.HasPrefix(prop, "background") || strings.HasPrefix(prop, "mask") || strings.HasPrefix(prop, "-webkit-mask") ||
		prop == "text-decoration-thickness" || prop == "text-underline-offset":
		if anyPx.MatchString(" " + bare) {
			return prop + " " + value + ": use a token (--canvas*, --underline-*, --select-arrow-*, --border-width*)"
		}
	case prop == "box-shadow" || prop == "text-shadow" || prop == "filter" || prop == "backdrop-filter" || prop == "-webkit-backdrop-filter":
		if anyPx.MatchString(" " + bare) {
			return prop + " " + value + ": use var(--shadow-*) / var(--ring-*) / var(--glow-*) / var(--glass*) / var(--blur-*)"
		}
	case prop == "line-height":
		if !strings.HasPrefix(value, "var(--leading-") && value != "normal" && value != "inherit" && value != "0" {
			return "line-height " + value + ": use var(--leading-*)"
		}
	case prop == "letter-spacing":
		if !strings.HasPrefix(value, "var(--tracking-") && value != "0" && value != "normal" && value != "inherit" {
			return "letter-spacing " + value + ": use var(--tracking-*)"
		}
	case prop == "opacity":
		if !strings.HasPrefix(value, "var(--opacity-") && value != "0" && value != "1" {
			return "opacity " + value + ": use var(--opacity-*)"
		}
	case prop == "transform":
		if translate.MatchString(bare) {
			return "transform " + value + ": offsets use var(--space-*) / var(--lift*)"
		}
	case prop == "font":
		parts := strings.Fields(value)
		for _, part := range parts {
			if i := strings.Index(part, "/"); i >= 0 {
				if lh := part[i+1:]; lh != "" && !strings.HasPrefix(lh, "var(--leading-") && lh != "normal" {
					return "font shorthand line-height " + lh + ": use var(--leading-*)"
				}
			}
		}
	}
	return ""
}

// keyframeLines marks the lines that are inside @keyframes blocks.
func keyframeLines(lines []string) []bool {
	in := make([]bool, len(lines))
	depth, inside := 0, false
	for i, l := range lines {
		if strings.Contains(l, "@keyframes") {
			inside, depth = true, 0
		}
		if inside {
			in[i] = true
			depth += strings.Count(l, "{") - strings.Count(l, "}")
			if depth <= 0 && strings.Contains(l, "}") {
				inside = false
			}
		}
	}
	return in
}

// declarations parses whole declarations (they may span lines) outside
// @keyframes, with comments and exempt lines already blanked by load.
func declarations(f cssFile) []struct {
	line        int
	prop, value string
} {
	text := strings.Join(f.lines, "\n")
	kf := keyframeLines(f.lines)
	var out []struct {
		line        int
		prop, value string
	}
	for _, m := range fullDecl.FindAllStringSubmatchIndex(text, -1) {
		line := strings.Count(text[:m[0]], "\n")
		if kf[line] {
			continue
		}
		out = append(out, struct {
			line        int
			prop, value string
		}{line + 1, text[m[2]:m[3]], strings.Join(strings.Fields(text[m[4]:m[5]]), " ")})
	}
	return out
}

func TestWholeDesignLanguageUsesTokens(t *testing.T) {
	for _, f := range load(t) {
		if f.name == tokensFile {
			continue
		}
		for i, line := range f.lines {
			if m := mediaPx.FindString(line); m != "" {
				for _, n := range mediaNum.FindAllStringSubmatch(m, -1) {
					if !breakpoints[n[1]] {
						t.Error(f.name + ":" + strconv.Itoa(i+1) + ": breakpoint " + n[1] + "px is not one of the documented breakpoints (640/720/860/1100)")
					}
				}
			}
		}
		for _, d := range declarations(f) {
			where := f.name + ":" + strconv.Itoa(d.line) + ": "
			if strings.HasPrefix(d.prop, "--") {
				t.Error(where + "custom property " + d.prop + " defined outside tokens.css: every design value lives in tokens.css")
				continue
			}
			if msg := checkLanguage(d.prop, d.value); msg != "" {
				t.Error(where + msg)
			}
		}
	}
}

func TestLanguageRuleExamples(t *testing.T) {
	cases := map[[2]string]bool{
		{"padding", "10px 12px"}:                           true,
		{"padding", "var(--space-5) var(--space-6)"}:       false,
		{"margin", "0 auto"}:                               false,
		{"inset-block-end", "calc(100% + 4px)"}:            true,
		{"inset-block-end", "calc(100% + var(--space-2))"}: false,
		{"width", "min(360px, calc(100vw - 32px))"}:        true,
		{"width", "min(var(--popover-w), 100%)"}:           false,
		{"max-width", "92%"}:                               false,
		{"border", "1px solid var(--line)"}:                true,
		{"border", "var(--border)"}:                        false,
		{"border", "0"}:                                    false,
		{"background", "radial-gradient(900px 500px at 0 0, var(--bg-glow-1), transparent)"}: true,
		{"background", "var(--canvas)"}:                                    false,
		{"text-underline-offset", "3px"}:                                   true,
		{"outline-offset", "2px"}:                                          true,
		{"box-shadow", "0 4px 14px var(--shadow-ink)"}:                     true,
		{"box-shadow", "var(--shadow-1), var(--ring-soft)"}:                false,
		{"backdrop-filter", "blur(16px)"}:                                  true,
		{"backdrop-filter", "var(--glass)"}:                                false,
		{"line-height", "1.5"}:                                             true,
		{"line-height", "var(--leading-normal)"}:                           false,
		{"letter-spacing", "0.06em"}:                                       true,
		{"letter-spacing", "0"}:                                            false,
		{"opacity", "0.5"}:                                                 true,
		{"opacity", "1"}:                                                   false,
		{"transform", "translateY(-2px)"}:                                  true,
		{"transform", "translateY(var(--lift-sm)) scale(1.05)"}:            false,
		{"font", "var(--weight-semibold) var(--text-xs)/18px var(--font)"}: true,
		{"font", "var(--text-sm)/var(--leading-relaxed) var(--mono)"}:      false,
	}
	for in, want := range cases {
		if got := checkLanguage(in[0], in[1]) != ""; got != want {
			t.Errorf("checkLanguage(%q, %q) flagged=%v, want %v", in[0], in[1], got, want)
		}
	}
}
