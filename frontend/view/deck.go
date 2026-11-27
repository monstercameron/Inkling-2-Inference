package view

import (
	. "github.com/monstercameron/GoWebComponents/v8/html/shorthand"
	"github.com/monstercameron/GoWebComponents/v8/ui"

	"inkling-studio/internal/domain"
)

// Deck renders the control deck (runtime telemetry, endpoints, voice, search).
// All of its handlers are unconditional, so hook order is stable.
func Deck(p DeckProps) ui.Node {
	tr := UseTr()
	st, rt, m := p.Status, p.Runtime, p.Model
	host := pick(rt.Mode == "desktop", tr.T("deck.hostDesktop"), tr.T("deck.hostWeb"))
	lan := rt.BackendLANs
	if len(lan) == 0 {
		lan = st.LANURLs
	}
	url := func(label string) func(string) ui.Node {
		return func(u string) ui.Node { return Fragment(Dt(label), Dd(Code(Dir("ltr"), u))) }
	}
	stateText := func(s string) string { return tr.T("voice.state." + stateKey(s)) }

	return Div(ClassStr("deck"),
		Div(ClassStr("deck-head"),
			Div(H2(tr.T("deck.title")), P(ClassStr("muted"), tr.T("deck.subtitle"))),
			Button(ClassStr("btn btn-ghost"), Type("button"), OnClick(p.OnBack), Icon("back", "flip-rtl"), Span(tr.T("deck.back"))),
		),
		Div(ClassStr("deck-grid"),
			Section(ClassStr("card deck-card stagger-0"), AriaLabelledBy("deck-runtime"),
				Div(ClassStr("card-head"), Span(ClassStr("card-icon"), Icon("cpu")), H3(ID("deck-runtime"), tr.T("deck.runtime")),
					Span(ClassStr(ClassNames("model-chip", "state-"+m.State)), Span(ClassStr("status-dot"), AriaHidden(true)), Span(modelLabel(tr, m)))),
				ui.If(m.State == ModelLoading, func() ui.Node { return LoadBar(tr, m) }),
				Dl(ClassStr("kv-list"),
					Dt(tr.T("deck.host")), Dd(host),
					ui.If(m.HasGPU, func() ui.Node {
						return Fragment(Dt(tr.T("deck.vram")), Dd(tr.T("model.gpuShort", Args{"used": tr.Num(m.GPUUsedGiB, 1), "total": tr.Num(m.GPUTotalGiB, 0)})))
					}),
					Dt(tr.T("deck.api")), Dd(Code(Dir("ltr"), rt.BackendURL+"/v1")),
					Dt(tr.T("deck.mcp")), Dd(Code(Dir("ltr"), rt.MCPURL)),
					Map(rt.LANURLs, url(tr.T("deck.lanWeb"))),
					Map(lan, url(tr.T("deck.lanApi"))),
				),
				Div(ClassStr("row"),
					Button(ClassStr("btn btn-primary btn-sm"), Type("button"), Disabled(p.Busy || m.State == ModelLoaded || m.State == ModelLoading), OnClick(p.OnLoadModel), Icon("power"), Span(tr.T("model.wake"))),
					Button(ClassStr("btn btn-sm"), Type("button"), Disabled(p.Busy || m.State == ModelUnloaded), OnClick(p.OnUnloadModel), Span(tr.T("model.unload"))),
				),
			),
			Section(ClassStr("card deck-card stagger-1"), AriaLabelledBy("deck-voice"),
				Div(ClassStr("card-head"), Span(ClassStr("card-icon"), Icon("wave")), H3(ID("deck-voice"), tr.T("deck.voice"))),
				Dl(ClassStr("kv-list"),
					Dt(tr.T("voice.stt")), Dd(stateText(st.Voice.STT.State)),
					Dt(tr.T("voice.tts")), Dd(Span(stateText(st.Voice.TTS.State)), If(st.Voice.TTS.Engine != "", Span(ClassStr("muted"), " · "+tr.T("engines."+engineKey(st.Voice.TTS.Engine))))),
					Dt(tr.T("voice.wake")), Dd(st.Voice.Wake.WakeWord),
				),
				Div(ClassStr("row"),
					Button(ClassStr("btn btn-sm"), Type("button"), Disabled(p.Busy), OnClick(p.OnWarmSTT), tr.T("voice.warmSTT")),
					Button(ClassStr("btn btn-sm"), Type("button"), Disabled(p.Busy), OnClick(p.OnWarmTTS), tr.T("voice.warmTTS")),
					Button(ClassStr("btn btn-sm btn-ghost"), Type("button"), Disabled(p.Busy), OnClick(p.OnUnloadVoice), tr.T("voice.unload")),
				),
			),
			Section(ClassStr("card deck-card stagger-2 span-2"), AriaLabelledBy("deck-search"),
				Div(ClassStr("card-head"), Span(ClassStr("card-icon"), Icon("search")), H3(ID("deck-search"), tr.T("deck.quickSearch")),
					If(st.Search.Provider != "", Span(ClassStr("badge"), tr.T("search.providers."+st.Search.Provider)))),
				Form(ClassStr("search-form"), Role("search"), OnSubmit(func(e ui.Event) { e.PreventDefault(); p.OnRunSearch() }),
					Label(For("deck-query"), ClassStr("sr-only"), tr.T("deck.queryLabel")),
					Input(ID("deck-query"), ClassStr("input"), Type("search"), Value(p.SearchQuery), Placeholder(tr.T("deck.queryPlaceholder")),
						OnInput(func(e ui.Event) { p.OnSearchInput(e.GetValue()) })),
					Button(ClassStr("btn btn-primary btn-sm"), Type("submit"), Disabled(p.SearchBusy), AriaBusy(p.SearchBusy),
						Icon(pick(p.SearchBusy, "spinner", "search"), When(p.SearchBusy, "spin")),
						Span(pick(p.SearchBusy, tr.T("deck.searching"), tr.T("deck.search")))),
				),
				ui.If(len(p.SearchHits) > 0, func() ui.Node {
					return Ol(ClassStr("hits"), Role("list"), AriaLabel(tr.T("deck.results")),
						MapKeyed(p.SearchHits, func(h domain.SearchHit) any { return h.URL }, func(h domain.SearchHit) ui.Node {
							return Li(ClassStr("hit"),
								A(Href(h.URL), Target("_blank"), Rel("noopener noreferrer"), Strong(h.Title), Icon("external", "link-icon"), VisuallyHidden(tr.T("common.opensNewTab"))),
								P(ClassStr("muted"), h.Snippet))
						}))
				}),
			),
		),
	)
}
