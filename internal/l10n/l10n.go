// Package l10n holds Inkling Studio's translation catalogs as embedded JSON.
//
// It is pure Go (no syscall/js, DOM or UI imports) so catalog integrity can be
// unit-tested natively. The GoWebComponents frontend converts these catalogs
// into an i18n.Bundle at startup.
//
// Catalog file format (locales/<code>.json):
//
//	{
//	  "namespace": {
//	    "key": "Plain text with {named} placeholders",
//	    "countKey": {"plural": "n", "one": "{n} item", "other": "{n} items"}
//	  }
//	}
package l10n

import (
	"embed"
	"encoding/json"
	"fmt"
	"path"
	"sort"
	"strings"
)

//go:embed locales/*.json
var files embed.FS

// SourceLocale is the authoritative catalog every other locale must mirror.
const SourceLocale = "en"

// Locale describes one shipped UI language.
type Locale struct {
	Code       string // BCP 47 code, e.g. "en", "ar"
	NativeName string // name shown in the language picker, in that language
	RTL        bool
}

// Locales lists every shipped UI language in picker order.
var Locales = []Locale{
	{Code: "en", NativeName: "English"},
	{Code: "es", NativeName: "Español"},
	{Code: "de", NativeName: "Deutsch"},
	{Code: "ja", NativeName: "日本語"},
	{Code: "ar", NativeName: "العربية", RTL: true},
}

// Codes returns the shipped locale codes in picker order.
func Codes() []string {
	out := make([]string, 0, len(Locales))
	for _, l := range Locales {
		out = append(out, l.Code)
	}
	return out
}

// Entry is one message: plain text, or a plural set keyed by CLDR category.
type Entry struct {
	Text      string
	PluralArg string
	Plural    map[string]string // "zero" | "one" | "two" | "few" | "many" | "other"
}

// UnmarshalJSON accepts either a string or a {"plural": "...", "<category>": "..."} object.
func (e *Entry) UnmarshalJSON(raw []byte) error {
	var text string
	if err := json.Unmarshal(raw, &text); err == nil {
		e.Text = text
		return nil
	}
	var obj map[string]string
	if err := json.Unmarshal(raw, &obj); err != nil {
		return fmt.Errorf("message must be a string or plural object: %w", err)
	}
	e.PluralArg = obj["plural"]
	delete(obj, "plural")
	e.Plural = obj
	if e.PluralArg == "" || e.Plural["other"] == "" {
		return fmt.Errorf("plural message needs \"plural\" and \"other\" fields")
	}
	return nil
}

// Catalog maps namespace -> key -> entry.
type Catalog map[string]map[string]Entry

// Load parses the embedded catalog for one locale.
func Load(code string) (Catalog, error) {
	raw, err := files.ReadFile(path.Join("locales", code+".json"))
	if err != nil {
		return nil, fmt.Errorf("l10n: no catalog for %q: %w", code, err)
	}
	var cat Catalog
	if err := json.Unmarshal(raw, &cat); err != nil {
		return nil, fmt.Errorf("l10n: %s.json: %w", code, err)
	}
	return cat, nil
}

// MustLoadAll parses every shipped catalog, panicking on malformed embedded data
// (which is a build-time defect guarded by the package tests).
func MustLoadAll() map[string]Catalog {
	out := make(map[string]Catalog, len(Locales))
	for _, l := range Locales {
		cat, err := Load(l.Code)
		if err != nil {
			panic(err)
		}
		out[l.Code] = cat
	}
	return out
}

// Keys returns every "namespace.key" in a catalog, sorted.
func (c Catalog) Keys() []string {
	var out []string
	for ns, entries := range c {
		for k := range entries {
			out = append(out, ns+"."+k)
		}
	}
	sort.Strings(out)
	return out
}

// Lookup returns the entry for a "namespace.key" path.
func (c Catalog) Lookup(full string) (Entry, bool) {
	ns, key, ok := strings.Cut(full, ".")
	if !ok {
		return Entry{}, false
	}
	e, ok := c[ns][key]
	return e, ok
}

// Placeholders returns the sorted set of {name} placeholders used by an entry.
func (e Entry) Placeholders() []string {
	set := map[string]bool{}
	collect := func(s string) {
		for {
			open := strings.IndexByte(s, '{')
			if open < 0 {
				return
			}
			closeIdx := strings.IndexByte(s[open:], '}')
			if closeIdx < 0 {
				return
			}
			if name := s[open+1 : open+closeIdx]; name != "" {
				set[name] = true
			}
			s = s[open+closeIdx+1:]
		}
	}
	collect(e.Text)
	for _, v := range e.Plural {
		collect(v)
	}
	out := make([]string, 0, len(set))
	for k := range set {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}
