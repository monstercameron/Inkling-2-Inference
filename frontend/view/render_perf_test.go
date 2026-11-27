package view

import (
	"testing"

	"github.com/monstercameron/GoWebComponents/v8/ui"
)

// BenchmarkShellMarkup uses the same localized fixtures as the accessibility audit.
func BenchmarkShellMarkup(b *testing.B) {
	measure := func(name string, render func() ui.Node) {
		b.Run(name, func(b *testing.B) {
			spec := probeProps{Locale: "en", Render: render}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := ui.RenderToString(ui.CreateElement(localeRoot, spec)); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
	for _, variant := range []string{"empty-asleep", "chat", "deck", "browser-console"} {
		p := fixtureShell(variant)
		measure(variant, func() ui.Node { return ui.CreateElement(Shell, p) })
	}
	for _, tab := range SettingsTabs {
		p := fixtureSettings(tab.ID)
		measure("settings-"+tab.ID, func() ui.Node { return ui.CreateElement(SettingsBody, p) })
	}
	for _, screen := range []string{ScreenChats, ScreenChat, ScreenSettings, ScreenPair} {
		p := MobileProps{Screen: screen, Chat: fixtureShell("chat").Chat}
		measure("mobile-"+screen, func() ui.Node { return ui.CreateElement(MobileApp, p) })
	}
}
