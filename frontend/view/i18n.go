package view

import (
	"strings"
	"sync"
	"time"

	"github.com/monstercameron/GoWebComponents/v8/i18n"

	"inkling-studio/internal/l10n"
)

// MissingMarker prefixes untranslated keys so they are visible in the UI and
// detectable in tests instead of silently rendering an empty string.
const MissingMarker = "⟦missing:"

var (
	bundleOnce sync.Once
	bundle     *i18n.Bundle
)

// Bundle returns the shared message bundle built from the embedded catalogs.
func Bundle() *i18n.Bundle {
	bundleOnce.Do(func() {
		bundle = i18n.NewBundle(i18n.BundleOptions{
			DefaultLocale:  l10n.SourceLocale,
			FallbackLocale: l10n.SourceLocale,
			OnMissing: func(locale, ns, key string) string {
				return MissingMarker + ns + "." + key + "⟧"
			},
		})
		for code, cat := range l10n.MustLoadAll() {
			out := i18n.Catalog{}
			for ns, entries := range cat {
				nsCat := i18n.NamespaceCatalog{}
				for key, e := range entries {
					msg := i18n.Message{Text: e.Text}
					if e.PluralArg != "" {
						msg.PluralArg = e.PluralArg
						msg.Plural = map[i18n.PluralCategory]string{}
						for cat, text := range e.Plural {
							msg.Plural[i18n.PluralCategory(cat)] = text
						}
					}
					nsCat[key] = msg
				}
				out[ns] = nsCat
			}
			bundle.Register(code, out)
		}
	})
	return bundle
}

// Args are named interpolation arguments for a message.
type Args = i18n.Arguments

// Text is a deferred, locale-independent piece of UI copy: either a catalog key
// with arguments (preferred) or raw text that did not originate in the UI
// (server errors, model output, file names).
type Txt struct {
	Key  string
	Args Args
	Raw  string
}

// Msg builds a catalog-backed Text.
func Msg(key string, args ...Args) Txt {
	t := Txt{Key: key}
	if len(args) > 0 {
		t.Args = args[0]
	}
	return t
}

// RawText wraps text that must be shown verbatim.
func RawText(s string) Txt { return Txt{Raw: s} }

// IsZero reports whether the text is empty.
func (t Txt) IsZero() bool { return t.Key == "" && t.Raw == "" }

// Tr is a thin translator over the active i18n runtime.
type Loc struct{ rt i18n.Runtime }

// UseTr returns the translator for the current component's locale.
func UseTr() Loc { return Loc{rt: i18n.UseI18n()} }

// Locale returns the active locale code.
func (t Loc) Locale() string { return t.rt.Locale() }

// Dir returns "ltr" or "rtl" for the active locale.
func (t Loc) Dir() string { return string(t.rt.Direction()) }

// T translates a "namespace.key" path.
func (t Loc) T(full string, args ...Args) string {
	ns, key, ok := strings.Cut(full, ".")
	if !ok {
		return MissingMarker + full + "⟧"
	}
	// Fractional numbers are formatted for the active locale ("1,3" in German);
	// integers pass through unchanged so plural selection still works.
	if len(args) > 0 {
		formatted := make([]Args, len(args))
		for i, a := range args {
			out := make(Args, len(a))
			for k, v := range a {
				if f, isFloat := v.(float64); isFloat {
					out[k] = t.Num(f, 1)
				} else {
					out[k] = v
				}
			}
			formatted[i] = out
		}
		args = formatted
	}
	return t.rt.T(ns, key, args...)
}

// Text resolves a deferred Text.
func (t Loc) Text(v Txt) string {
	if v.Key != "" {
		if v.Args != nil {
			return t.T(v.Key, v.Args)
		}
		return t.T(v.Key)
	}
	return v.Raw
}

// Num formats a number with at most maxFrac fraction digits for the active locale.
func (t Loc) Num(v float64, maxFrac int) string {
	return t.rt.FormatNumber(v, i18n.NumberOptions{MaximumFractionDigits: maxFrac})
}

// Int formats an integer for the active locale.
func (t Loc) Int(v int) string { return t.Num(float64(v), 0) }

// Ago formats a timestamp relative to now ("3 minutes ago") for the active locale.
func (t Loc) Ago(unixMilli int64, now time.Time) string {
	if unixMilli <= 0 {
		return ""
	}
	return i18n.FormatRelativeTime(t.Locale(), time.UnixMilli(unixMilli), now)
}
