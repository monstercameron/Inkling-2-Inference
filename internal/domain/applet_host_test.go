package domain

import (
	"strings"
	"testing"
)

func TestInjectIntoHeadKeepsDoctypeFirst(t *testing.T) {
	cases := map[string]string{
		"<!doctype html><html><head><title>x</title></head><body>a</body></html>": "<!doctype html><html><head>KIT<title>",
		"<!DOCTYPE html><html lang=\"en\"><body>a</body></html>":                  "<!DOCTYPE html><html lang=\"en\">KIT<body>",
		"<!doctype html><body>a</body>":                                           "<!doctype html>KIT<body>",
		"<div>fragment</div>":                                                     "KIT<div>",
	}
	for in, prefix := range cases {
		if got := injectIntoHead(in, "KIT"); !strings.HasPrefix(got, prefix) {
			t.Errorf("injectIntoHead(%q) = %q, want prefix %q", in, got, prefix)
		}
	}
}

func TestAppletDocsCarryHostKit(t *testing.T) {
	for name, doc := range map[string]string{
		"snippet": BuildAppletSrcDoc("<button>hi</button>", "applet"),
		"full":    BuildAppletSrcDoc("<!doctype html><html><head></head><body style=\"min-height:100vh\">x</body></html>", "applet"),
		"chart":   BuildAppletSrcDoc(`{"type":"bar","data":{"labels":["a"],"datasets":[{"label":"s","data":[1]}]}}`, "chart"),
	} {
		if !strings.Contains(doc, `id="inkling-host"`) || !strings.Contains(doc, "type: 'size'") {
			t.Errorf("%s: no host kit", name)
		}
		if strings.HasPrefix(strings.ToLower(strings.TrimSpace(doc)), "<!doctype") == false && name != "snippet" {
			t.Errorf("%s: doctype is no longer first", name)
		}
		if strings.Contains(doc, "#0b1726") {
			t.Errorf("%s: hard-coded dark background survives", name)
		}
	}
}
