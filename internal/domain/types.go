// Package domain contains pure-Go business logic, state transitions, Markdown/chart
// parsing, agent prompt/tool rules, and voice/wake-gate DSP for Inkling Studio.
// It has zero browser, DOM, syscall/js, or GoWebComponents UI dependencies.
package domain

import (
	"encoding/json"
	"strings"
)

type GPUMemory struct {
	AllocatedGiB float64 `json:"allocated_gib"`
	ReservedGiB  float64 `json:"reserved_gib"`
	DedicatedGiB float64 `json:"dedicated_gib"`
	BudgetGiB    float64 `json:"budget_gib"`
}

type LoadProgress struct {
	Stage   string   `json:"stage"`
	Percent *float64 `json:"percent"`
}

type SystemMemory struct {
	PhysicalAvailableGiB float64 `json:"physical_available_gib"`
	CommitAvailableGiB   float64 `json:"commit_available_gib"`
}

type GenerationMetrics struct {
	TTFT             float64 `json:"time_to_first_token_seconds,omitempty"`
	TPS              float64 `json:"tokens_per_second,omitempty"`
	OverallTPS       float64 `json:"overall_tokens_per_second,omitempty"`
	CompletionTokens int     `json:"completion_tokens,omitempty"`
	PromptTokens     int     `json:"prompt_tokens,omitempty"`
	Compacted        bool    `json:"compacted,omitempty"`
	TTSRenderSeconds float64 `json:"tts_render_seconds,omitempty"`
	TTSEngine        string  `json:"tts_engine,omitempty"`
}

type LoadSettings struct {
	ModelPath           string  `json:"model_path"`
	ContextLength       int     `json:"context_length"`
	GPUMemoryFraction   float64 `json:"gpu_memory_fraction"`
	SpeculativeDecoding bool    `json:"speculative_decoding"`
	DraftModelPath      string  `json:"draft_model_path"`
	TurboMode           string  `json:"turbo_mode"`
}

type GenerationSettings struct {
	Temperature         float64 `json:"temperature"`
	TopP                float64 `json:"top_p"`
	MaxTokens           int     `json:"max_tokens"`
	ReasoningEffort     string  `json:"reasoning_effort"`
	ContextCompaction   bool    `json:"context_compaction"`
	CompactionThreshold float64 `json:"compaction_threshold"`
	CompactionKeepTurns int     `json:"compaction_keep_turns"`
	ToolRouting         *bool   `json:"tool_routing,omitempty"`
	StatsTracking       *bool   `json:"stats_tracking,omitempty"`
	ResponseFormat      string  `json:"response_format"`
	JSONSchema          string  `json:"json_schema"`
	SystemPrompt        string  `json:"system_prompt"`
}

type McpServerConfig struct {
	Name      string            `json:"name"`
	Transport string            `json:"transport"`
	Enabled   bool              `json:"enabled"`
	Command   *string           `json:"command,omitempty"`
	Args      []string          `json:"args,omitempty"`
	Env       map[string]string `json:"env,omitempty"`
	URL       *string           `json:"url,omitempty"`
	Headers   map[string]string `json:"headers,omitempty"`
}

type VoiceSettings struct {
	TTSEngine       string  `json:"tts_engine"`
	TTSModelPath    string  `json:"tts_model_path"`
	TTSSpeaker      string  `json:"tts_speaker"`
	TTSLanguage     string  `json:"tts_language"`
	TTSInstruct     string  `json:"tts_instruct"`
	MagpieVoice     string  `json:"magpie_voice"`
	MagpieLanguage  string  `json:"magpie_language"`
	MagpieSpeed     float64 `json:"magpie_speed"`
	KokoroVoice     string  `json:"kokoro_voice"`
	KokoroSpeed     float64 `json:"kokoro_speed"`
	STTModelPath    string  `json:"stt_model_path"`
	STTRightContext int     `json:"stt_right_context"`
	AutoSpeak       bool    `json:"auto_speak"`
	DialogMode      bool    `json:"dialog_mode"`
	ThinkingFillers bool    `json:"thinking_fillers"`
	AutoSendVoice   bool    `json:"auto_send_voice"`
	WakeEnabled     bool    `json:"wake_enabled"`
	WakeWord        string  `json:"wake_word"`
	WakeSensitivity float64 `json:"wake_sensitivity"`
}

type SearchSettings struct {
	Provider     string `json:"provider"`
	MaxResults   int    `json:"max_results"`
	SafeSearch   string `json:"safesearch"`
	TavilyAPIKey string `json:"tavily_api_key"`
	BraveAPIKey  string `json:"brave_api_key"`
	SearXNGURL   string `json:"searxng_url"`
}

type Settings struct {
	Load       LoadSettings       `json:"load"`
	Generation GenerationSettings `json:"generation"`
	McpServers []McpServerConfig  `json:"mcp_servers"`
	Voice      VoiceSettings      `json:"voice"`
	Search     SearchSettings     `json:"search"`
}

type EngineInfo struct {
	Available bool     `json:"available"`
	State     string   `json:"state"`
	Label     string   `json:"label"`
	Voice     string   `json:"voice"`
	Voices    []string `json:"voices"`
	Speed     float64  `json:"speed"`
}

type VoiceStatus struct {
	STT struct {
		Available bool    `json:"available"`
		State     string  `json:"state"`
		Error     *string `json:"error"`
	} `json:"stt"`
	TTS struct {
		Available bool                  `json:"available"`
		Engine    string                `json:"engine"`
		State     string                `json:"state"`
		Speaker   string                `json:"speaker"`
		Language  string                `json:"language"`
		Engines   map[string]EngineInfo `json:"engines"`
		Error     *string               `json:"error"`
	} `json:"tts"`
	Wake struct {
		Available   bool    `json:"available"`
		VADAvail    bool    `json:"vad_available"`
		Enabled     bool    `json:"enabled"`
		WakeWord    string  `json:"wake_word"`
		Sensitivity float64 `json:"sensitivity"`
	} `json:"wake"`
	ToolCount int `json:"tool_count"`
}

type McpServerState struct {
	Name      string  `json:"name"`
	Transport string  `json:"transport"`
	Enabled   bool    `json:"enabled"`
	Connected bool    `json:"connected"`
	ToolCount int     `json:"tool_count"`
	Error     *string `json:"error"`
}

type SearchStatus struct {
	Available  bool   `json:"available"`
	Provider   string `json:"provider"`
	MaxResults int    `json:"max_results"`
	SafeSearch string `json:"safesearch"`
	ToolCount  int    `json:"tool_count"`
}

type ToolCountBlock struct {
	ToolCount int `json:"tool_count"`
}

type ExtensionStatus struct {
	Available    bool   `json:"available"`
	ToolCount    int    `json:"tool_count"`
	SkillCount   int    `json:"skill_count"`
	ModelCount   int    `json:"model_count"`
	DefaultModel string `json:"default_model"`
	FeatureCount int    `json:"feature_count"`
}

type ModelMetadata struct {
	ID           string         `json:"id"`
	Label        string         `json:"label"`
	OwnedBy      string         `json:"owned_by"`
	Description  string         `json:"description"`
	Capabilities map[string]any `json:"capabilities"`
	Default      bool           `json:"default"`
	Source       string         `json:"source"`
}

type StudioStatus struct {
	State          string             `json:"state"`
	ActiveModel    string             `json:"active_model"`
	Error          *string            `json:"error"`
	Settings       *Settings          `json:"settings"`
	GPUMemory      *GPUMemory         `json:"gpu_memory"`
	LoadProgress   *LoadProgress      `json:"load_progress"`
	SystemMemory   *SystemMemory      `json:"system_memory"`
	LastGeneration *GenerationMetrics `json:"last_generation"`
	LANURLs        []string           `json:"lan_urls"`
	Voice          VoiceStatus        `json:"voice"`
	Search         SearchStatus       `json:"search"`
	Extensions     ExtensionStatus    `json:"extensions"`
	Models         []ModelMetadata    `json:"models"`
	MCP            struct {
		Servers   []McpServerState `json:"servers"`
		ToolCount int              `json:"tool_count"`
	} `json:"mcp"`
	FS      ToolCountBlock `json:"fs"`
	Notify  ToolCountBlock `json:"notify"`
	Applets ToolCountBlock `json:"applets"`
	Memory  ToolCountBlock `json:"memory"`
	Journal ToolCountBlock `json:"journal"`
	Notepad ToolCountBlock `json:"notepad"`
	Stats   ToolCountBlock `json:"stats"`
	Math    ToolCountBlock `json:"math"`
}

type RuntimeInfo struct {
	Mode        string   `json:"mode"`
	TrayActive  bool     `json:"tray_active"`
	BackendURL  string   `json:"backend_url"`
	MCPURL      string   `json:"mcp_url"`
	LANURLs     []string `json:"lan_urls"`
	BackendLANs []string `json:"backend_lan_urls"`
}

type MemoryItem struct {
	ID       string   `json:"id"`
	Category string   `json:"category"`
	Key      string   `json:"key"`
	Content  string   `json:"content"`
	Tags     []string `json:"tags"`
	DueAt    *string  `json:"due_at"`
	Done     bool     `json:"done"`
}

type SearchHit struct {
	Title   string `json:"title"`
	URL     string `json:"url"`
	Snippet string `json:"snippet"`
}

type BrowserState struct {
	Open    bool   `json:"open"`
	URL     string `json:"url"`
	Title   string `json:"title"`
	Width   int    `json:"width"`
	Height  int    `json:"height"`
	Message string `json:"message"`
}

type Attachment struct {
	ID      string `json:"id"`
	Kind    string `json:"kind"` // "image" | "data"
	Name    string `json:"name"`
	Ext     string `json:"ext,omitempty"`
	DataURL string `json:"data_url,omitempty"`
	Text    string `json:"text,omitempty"`
}

type ToolCallFn struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type ToolCall struct {
	ID       string     `json:"id"`
	Type     string     `json:"type"`
	Function ToolCallFn `json:"function"`
}

type ToolRunInfo struct {
	Name       string `json:"name"`
	State      string `json:"state"` // "running" | "done" | "error"
	DurationMs int64  `json:"duration_ms"`
	Summary    string `json:"summary"`
}

type ReminderMeta struct {
	ID           string  `json:"id,omitempty"`
	Title        string  `json:"title"`
	Message      string  `json:"message"`
	Context      string  `json:"context,omitempty"`
	ScheduledAt  string  `json:"scheduled_at,omitempty"`
	FiredAt      string  `json:"fired_at,omitempty"`
	DelaySeconds float64 `json:"delay_seconds,omitempty"`
}

type ChatMessage struct {
	ID          string             `json:"id"`
	Role        string             `json:"role"` // "user" | "assistant" | "tool"
	Content     string             `json:"content"`
	Images      []string           `json:"images,omitempty"`
	DataNames   []string           `json:"data_names,omitempty"`
	Reminder    *ReminderMeta      `json:"reminder,omitempty"`
	Reasoning   string             `json:"reasoning,omitempty"`
	ReasoningMs int64              `json:"reasoning_ms,omitempty"`
	ToolCalls   []ToolCall         `json:"tool_calls,omitempty"`
	ToolRuns    []ToolRunInfo      `json:"tool_runs,omitempty"`
	ToolCallID  string             `json:"tool_call_id,omitempty"`
	ToolName    string             `json:"tool_name,omitempty"`
	Metrics     *GenerationMetrics `json:"metrics,omitempty"`
	Error       bool               `json:"error,omitempty"`
}

type Thread struct {
	ID           string        `json:"id"`
	Title        string        `json:"title"`
	TitleCustom  bool          `json:"title_custom,omitempty"`
	TitleRefined bool          `json:"title_refined,omitempty"`
	Archived     bool          `json:"archived,omitempty"`
	CreatedAt    int64         `json:"created_at"`
	UpdatedAt    int64         `json:"updated_at"`
	Messages     []ChatMessage `json:"messages"`
}

type ToastNotification struct {
	ID      string
	Title   string
	Message string
}

type ComposerOptions struct {
	ReasoningEffort string
	BrowserEnabled  bool
	SearchEnabled   bool
	FSEnabled       bool
	AppsEnabled     bool
	MCPEnabled      bool
	AutoSpeak       bool
	DialogMode      bool
}

type SkillSpec struct {
	Name         string `json:"name"`
	Instructions string `json:"instructions"`
}

// MarshalThreads serializes threads cleanly for persistence.
func MarshalThreads(threads []Thread) string {
	raw, err := json.Marshal(threads)
	if err != nil {
		return "[]"
	}
	return string(raw)
}

// UnmarshalThreads loads threads from serialized JSON.
func UnmarshalThreads(raw string) []Thread {
	if strings.TrimSpace(raw) == "" {
		return nil
	}
	var threads []Thread
	if err := json.Unmarshal([]byte(raw), &threads); err != nil {
		return nil
	}
	return threads
}
