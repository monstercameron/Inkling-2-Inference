package view

import (
	"github.com/monstercameron/GoWebComponents/v8/ui"

	"inkling-studio/internal/domain"
)

// Model states reported by the backend.
const (
	ModelLoaded   = "loaded"
	ModelLoading  = "loading"
	ModelUnloaded = "unloaded"
	ModelError    = "error"
	ModelChecking = "checking"
)

// ThreadVM is a conversation row in the sidebar.
type ThreadVM struct {
	ID        string
	Title     string
	UpdatedAt int64
	Running   bool
	Active    bool
	Archived  bool
}

// ToastVM is a transient notification, optionally with one action (e.g. Undo).
type ToastVM struct {
	ID          string
	Tone        string // "info" | "success" | "error"
	Title       Txt
	Message     Txt
	ActionLabel Txt
	OnAction    func()
}

// VoiceVM mirrors the voice controller's reactive state with locale-free copy.
type VoiceVM struct {
	Phase            string // "idle" | "connecting" | "recording" | "finishing"
	Label            Txt
	Detail           Txt
	ElapsedSec       int
	CooldownActive   bool
	CooldownProgress float64
	CooldownImminent bool
	AudioDucked      bool
	WakeMode         string // "off" | "armed" | "paused" | "triggered" | "hearing"
	SpeakingMsgID    string
	SpeakingDucked   bool
}

// ModelVM summarises backend model state for the header, empty state and dialogs.
type ModelVM struct {
	State        string
	Stage        string   // backend-provided load stage (shown verbatim)
	Percent      *float64 // load progress 0..100
	GPUUsedGiB   float64
	GPUTotalGiB  float64
	HasGPU       bool
	Error        string
	RAMAvailGiB  float64
	CommitGiB    float64
	HasSystemRAM bool
}

// HeaderProps drive the top bar.
type HeaderProps struct {
	Title           string
	SidebarOpen     bool
	View            string // "chat" | "deck"
	BrowserOpen     bool
	Busy            Txt
	Model           ModelVM
	OnToggleSidebar func()
	OnShowChat      func()
	OnShowDeck      func()
	OnToggleBrowser func()
	OnLoadModel     func()
	OnOpenSettings  func()
}

// SidebarProps drive the conversation list.
type SidebarProps struct {
	Open           bool
	Threads        []ThreadVM
	Archived       []ThreadVM
	ArchivedOpen   bool
	Filter         string
	RenamingID     string
	RenameText     string
	Now            int64
	OnNewThread    func()
	OnSelect       func(id string)
	OnStartRename  func(id string)
	OnRenameInput  func(v string)
	OnRenameCommit func()
	OnRenameCancel func()
	OnMove         func(id string, delta int)
	OnArchive      func(id string)
	OnRestore      func(id string)
	OnDelete       func(id string)
	OnToggleArch   func()
	OnFilter       func(v string)
	OnClose        func()
}

// ChatProps drive the transcript and empty state.
type ChatProps struct {
	Turns        []domain.RenderTurn // tool rounds collapsed by domain.GroupMessagesForRender
	Running      bool
	Model        ModelVM
	Voice        VoiceVM
	TTSAvailable bool
	Greeting     string // "morning" | "afternoon" | "evening"
	OnQuickStart func(prompt string)
	OnLoadModel  func()
	OnCopy       CopyFunc
	OnRetry      func(id string)
	OnFork       func(id string)
	OnSpeak      func(id string)
	LoadPreset   func(name string, done func(html string, err error))
	// ThreadID keys the transcript: a thread switch remounts it, so its
	// window, measurements and scroll restoration start fresh.
	ThreadID string
	// Anchor is where the reader last was in this thread (restored on open
	// unless it says they were following the end).
	Anchor domain.ScrollAnchor
	// OnAnchor reports the reader's position as they scroll.
	OnAnchor func(domain.ScrollAnchor)
}

// ComposerProps drive the prompt editor and its toolbars.
type ComposerProps struct {
	Text           string
	Attachments    []domain.Attachment
	Running        bool
	Options        domain.ComposerOptions
	MCPToolCount   int
	TTSAvailable   bool
	STTAvailable   bool
	WakeAvailable  bool
	WakeWord       string
	Engines        []string
	ActiveEngine   string
	Voices         []string
	ActiveVoice    string
	Voice          VoiceVM
	ModelState     string
	OnInput        func(v string)
	OnSubmit       func()
	OnStop         func()
	OnHistory      func(delta int) bool // returns true when history was applied
	OnAttach       func()
	OnRemoveAttach func(id string)
	OnOptions      func(next domain.ComposerOptions)
	OnEngine       func(engine string)
	OnVoice        func(voice string)
	OnMic          func()
	OnWake         func()
	OnCancelVoice  func()
}

// Preferences are client-only presentation choices.
type Preferences struct {
	Locale string // BCP 47 code
	Theme  string // "system" | "dark" | "light"
	Motion string // "system" | "reduce"
}

// SettingsProps drive the settings dialog.
// CopyFunc copies text and reports whether it reached the clipboard; views
// show "Copied" feedback only on success.
type CopyFunc func(text string) bool

type SettingsProps struct {
	Open     bool
	Tab      string
	Prefs    Preferences
	Model    ModelVM
	Status   domain.StudioStatus
	Draft    domain.Settings
	Dirty    bool
	MCPText  string
	Memories []domain.MemoryItem
	Busy     bool
	// Error is shown inside the dialog: the app shell behind it is inert.
	Error           Txt
	OnDismissError  func()
	OnClose         func()
	OnTab           func(tab string)
	OnPrefs         func(next Preferences)
	OnDraftChange   func(next domain.Settings)
	OnMCPTextChange func(v string)
	OnSave          func()
	OnLoadModel     func()
	OnUnloadModel   func()
	OnWarmSTT       func()
	OnWarmTTS       func()
	OnUnloadVoice   func()
	OnQuickVoice    func(engine, voice string)
	OnDeleteMemory  func(id string)
	OnReconnectMCP  func()
}

// BrowserProps drive the shared-browser side panel.
type BrowserProps struct {
	Open           bool
	State          domain.BrowserState
	URLInput       string
	ScreenshotRev  int
	ActiveTab      string // "page" | "dom" | "console"
	InspectorText  string
	ConsoleExpr    string
	AllowChatCtrl  bool
	OnClose        func()
	OnURLInput     func(v string)
	OnOpenURL      func()
	OnBack         func()
	OnReload       func()
	OnEndSession   func()
	OnToggleChat   func(v bool)
	OnSelectTab    func(tab string)
	OnConsoleInput   func(v string)
	OnRunConsole     func()
	OnViewportClick  func(x, y float64, button string, clickCount int)
	OnViewportScroll func(deltaY int)
	OnViewportKey    func(key string)
}

// DeckProps drive the control deck view.
type DeckProps struct {
	Model         ModelVM
	Status        domain.StudioStatus
	Runtime       domain.RuntimeInfo
	Busy          bool
	SearchQuery   string
	SearchHits    []domain.SearchHit
	SearchBusy    bool
	OnBack        func()
	OnLoadModel   func()
	OnUnloadModel func()
	OnWarmSTT     func()
	OnWarmTTS     func()
	OnUnloadVoice func()
	OnSearchInput func(v string)
	OnRunSearch   func()
}

// ShellProps assemble the whole application.
type ShellProps struct {
	Prefs          Preferences
	View           string // "chat" | "deck"
	Header         HeaderProps
	Sidebar        SidebarProps
	Chat           ChatProps
	Composer       ComposerProps
	Settings       SettingsProps
	Browser        BrowserProps
	Deck           DeckProps
	Error          Txt
	ErrorActionKey string // optional catalog key for the banner action
	OnErrorAction  func()
	OnDismissError func()
	Toasts         []ToastVM
	OnDismissToast func(id string)
	Announcer      ui.Node // live region owned by the app shell
}
