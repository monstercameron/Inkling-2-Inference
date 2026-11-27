package l10n

import (
	"reflect"
	"strings"
	"testing"
)

func TestEveryLocaleLoads(t *testing.T) {
	for _, l := range Locales {
		if _, err := Load(l.Code); err != nil {
			t.Fatalf("%s: %v", l.Code, err)
		}
	}
}

func TestLocalesMirrorSourceKeysAndPlaceholders(t *testing.T) {
	src, err := Load(SourceLocale)
	if err != nil {
		t.Fatal(err)
	}
	srcKeys := src.Keys()
	if len(srcKeys) < 200 {
		t.Fatalf("source catalog unexpectedly small: %d keys", len(srcKeys))
	}
	for _, l := range Locales {
		if l.Code == SourceLocale {
			continue
		}
		cat, err := Load(l.Code)
		if err != nil {
			t.Fatal(err)
		}
		have := map[string]bool{}
		for _, k := range cat.Keys() {
			have[k] = true
		}
		for _, k := range srcKeys {
			if !have[k] {
				t.Errorf("%s: missing %s", l.Code, k)
				continue
			}
			delete(have, k)
			se, _ := src.Lookup(k)
			le, _ := cat.Lookup(k)
			if (se.PluralArg != "") != (le.PluralArg != "") {
				t.Errorf("%s: %s plural/plain mismatch with source", l.Code, k)
			}
			if se.PluralArg != "" && se.PluralArg != le.PluralArg {
				t.Errorf("%s: %s plural argument %q, source uses %q", l.Code, k, le.PluralArg, se.PluralArg)
			}
			if !reflect.DeepEqual(se.Placeholders(), le.Placeholders()) {
				t.Errorf("%s: %s placeholders %v, source has %v", l.Code, k, le.Placeholders(), se.Placeholders())
			}
			if le.PluralArg == "" && strings.TrimSpace(le.Text) == "" {
				t.Errorf("%s: %s is empty", l.Code, k)
			}
		}
		for k := range have {
			t.Errorf("%s: extra key %s not in source catalog", l.Code, k)
		}
	}
}

func TestPluralEntriesHaveOther(t *testing.T) {
	for code, cat := range MustLoadAll() {
		for _, k := range cat.Keys() {
			e, _ := cat.Lookup(k)
			if e.PluralArg != "" && e.Plural["other"] == "" {
				t.Errorf("%s: %s plural lacks an \"other\" form", code, k)
			}
		}
	}
}

func TestLocaleMetadata(t *testing.T) {
	seen := map[string]bool{}
	for _, l := range Locales {
		if seen[l.Code] || l.NativeName == "" {
			t.Errorf("bad locale entry %+v", l)
		}
		seen[l.Code] = true
	}
	if !seen[SourceLocale] {
		t.Fatal("source locale not shipped")
	}
}
