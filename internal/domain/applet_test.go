package domain

import (
	"strings"
	"testing"
)

func TestParseAppletPresetJSONAndBuildSrcDocBridge(t *testing.T) {
	md := "Here is your Windows volume slider:\n\n```applet-preset\n{\"preset\":\"slider\",\"title\":\"Windows Volume\",\"min\":0,\"max\":100,\"action\":\"win_vol_set\",\"readAction\":\"win_vol_get\"}\n```"
	blocks := ParseMarkdown(md)
	if len(blocks) != 2 {
		t.Fatalf("expected 2 blocks, got %d", len(blocks))
	}
	b := blocks[1]
	if b.Kind != BlockAppletPreset || b.PresetName != "slider" {
		t.Fatalf("expected BlockAppletPreset 'slider', got kind=%d name=%q", b.Kind, b.PresetName)
	}
	if !strings.Contains(b.PresetArgs, `"win_vol_set"`) {
		t.Fatalf("expected PresetArgs JSON, got %q", b.PresetArgs)
	}

	doc := BuildAppletSrcDocWithConfig(`<div id="x">ok</div>`, "applet", b.PresetArgs)
	for _, want := range []string{
		"window.__INKLING_CONFIG__",
		`"win_vol_set"`,
		"window.inklingAction",
		"window.inklingNotify",
		"window.inklingState",
		"--surface:",
		"--accent:",
	} {
		if !strings.Contains(doc, want) {
			t.Errorf("srcdoc missing %q", want)
		}
	}

	// Ensure </script> inside config JSON is escaped safely.
	xssDoc := BuildAppletSrcDocWithConfig(`<div>safe</div>`, "applet", `{"title":"</script><img src=x>"}`)
	if strings.Contains(xssDoc, `"</script>`) {
		t.Fatal("unescaped </script> leaked into applet srcdoc")
	}
}

func TestBuildSkillsIncludesControllableAppletsSkill(t *testing.T) {
	skills := BuildSkills(ComposerOptions{AppsEnabled: true}, false, false, false, false, false, false, false, false, false)
	found := false
	for _, s := range skills {
		if s.Name == "controllable_applets_and_automation" {
			found = true
			if !strings.Contains(s.Instructions, "applet_action_register") || !strings.Contains(s.Instructions, "win_set_volume") {
				t.Errorf("automation skill missing key instructions: %s", s.Instructions)
			}
		}
	}
	if !found {
		t.Fatal("expected controllable_applets_and_automation skill when AppsEnabled=true")
	}
}
