package view

import (
	"strings"
	"testing"

	"github.com/monstercameron/GoWebComponents/v8/ui"
)

func TestAppletCardToolbarAndFrame(t *testing.T) {
	for _, loc := range []string{"en", "ja", "ar"} {
		out := renderIn(t, loc, func() ui.Node {
			return ui.CreateElement(AppletCard, appletProps{Lang: "applet", Raw: "<p>hi</p>", OnCopy: func(string) bool { return true }})
		})
		for _, want := range []string{`class="applet"`, `id="applet-`, "applet-run", "applet-reload", "applet-full", `sandbox="allow-scripts"`, `class="applet-body"`} {
			if !strings.Contains(out, want) {
				t.Fatalf("%s: applet card missing %q:\n%s", loc, want, out)
			}
		}
		if strings.Contains(out, "md.") {
			t.Fatalf("%s: untranslated key in applet card:\n%s", loc, out)
		}
	}
	out := renderIn(t, "en", func() ui.Node {
		return ui.CreateElement(AppletCard, appletProps{Lang: "applet", Raw: "<p>hi</p>", OnCopy: func(string) bool { return true }})
	})
	if !strings.Contains(out, `aria-label="Stop"`) || strings.Contains(out, "applet-stopped") {
		t.Fatalf("a new applet starts running:\n%s", out)
	}
}

func TestAppletCardChartAndStoppedCard(t *testing.T) {
	out := renderIn(t, "en", func() ui.Node {
		return ui.CreateElement(AppletCard, appletProps{Lang: "chart", Raw: `{"type":"bar","data":[1,2]}`, OnCopy: func(string) bool { return true }})
	})
	if !strings.Contains(out, "Chart") && !strings.Contains(out, "chart") {
		t.Fatalf("chart card lost its title:\n%s", out)
	}
	stopped := renderIn(t, "en", func() ui.Node {
		return ui.CreateElement(appletStopped, appletStoppedProps{Title: "App", Icon: "apps", OnRun: func() {}})
	})
	for _, want := range []string{"applet-stopped", "App stopped", "applet-rerun", ">Run<", `role="status"`} {
		if !strings.Contains(stopped, want) {
			t.Fatalf("stopped card missing %q:\n%s", want, stopped)
		}
	}
	// With no full-screen bridge installed (native tests) the toggle is a no-op.
	domToggleFullscreen("applet-x")
}
