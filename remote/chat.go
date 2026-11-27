package main

import (
	"context"
	"crypto/rand"
	"embed"
	"errors"
	"fmt"
	"html/template"
	"io/fs"
	"log"
	"net/http"
	"net/http/httputil"
	"path/filepath"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"inkling-studio/internal/backend"
)

//go:embed assets
var assets embed.FS
var page = template.Must(template.ParseFS(assets, "assets/chat.html"))

const maxTurns = 20

type exchange struct{ Prompt, Reply string }
type chatView struct {
	Refresh                 int64
	Turns                   []exchange
	FormID, Status, Problem string
	Nonce                   string
	Busy, Retry             bool
}
type generateFunc func(context.Context, []message, func(string), func(string)) error
type chat struct {
	ctx      context.Context
	generate generateFunc
	mu       sync.Mutex
	view     chatView
	cancel   context.CancelFunc
}

func newChat(ctx context.Context, generate generateFunc) *chat {
	return &chat{ctx: ctx, generate: generate, view: chatView{FormID: rand.Text()}}
}

func privateApp(domain string, auth *phoneAuth, secure bool, chat *chat) http.Handler {
	static, err := fs.Sub(assets, "assets")
	if err != nil {
		panic(err)
	}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, r *http.Request) {
		if !signedIn(r, auth.sessionKey) {
			login(w, r, auth, secure)
			return
		}
		chat.show(w, r)
	})
	mux.HandleFunc("POST /login", func(w http.ResponseWriter, r *http.Request) { login(w, r, auth, secure) })
	for _, name := range []string{"app.css", "manifest.webmanifest", "icon-192.png", "icon-512.png"} {
		mux.Handle("GET /"+name, http.FileServerFS(static))
	}
	for _, action := range []string{"/send", "/stop", "/new", "/retry"} {
		mux.HandleFunc("POST "+action, func(w http.ResponseWriter, r *http.Request) {
			if !signedIn(r, auth.sessionKey) {
				http.Redirect(w, r, "/", http.StatusSeeOther)
				return
			}
			chat.change(w, r)
		})
	}
	origin := "https://" + domain
	if !secure {
		origin = "http://" + domain
	}
	root, err := backend.FindProjectRoot()
	if err != nil {
		panic(err)
	}
	for _, asset := range []string{"phone.wasm", "wasm_exec.js"} {
		mux.HandleFunc("GET /"+asset, func(w http.ResponseWriter, r *http.Request) {
			http.ServeFile(w, r, filepath.Join(root, "gwc_assets", "dist", asset))
		})
	}
	voice := &httputil.ReverseProxy{Rewrite: func(p *httputil.ProxyRequest) {
		p.Out.URL.Scheme, p.Out.URL.Host = "http", "127.0.0.1:8297"
		p.Out.Host = p.Out.URL.Host
		p.Out.Header.Set("Origin", "http://"+p.Out.Host)
		p.Out.Header.Del("Cookie")
	}}
	for _, path := range []string{"/api/voice/wake", "/api/voice/stt/realtime"} {
		mux.HandleFunc("GET "+path, func(w http.ResponseWriter, r *http.Request) {
			if r.Header.Get("Origin") != origin || !signedIn(r, auth.sessionKey) {
				http.Error(w, "Sign in to use voice.", http.StatusForbidden)
				return
			}
			if !strings.EqualFold(r.Header.Get("Upgrade"), "websocket") {
				http.Error(w, "WebSocket required.", http.StatusBadRequest)
				return
			}
			voice.ServeHTTP(w, r)
		})
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("Content-Security-Policy", "default-src 'none'; style-src 'self'; img-src 'self'; manifest-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'")
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("Referrer-Policy", "same-origin")
		if r.Host != domain {
			http.Error(w, "Unknown host.", http.StatusForbidden)
			return
		}
		if r.Method != http.MethodHead && r.Method != http.MethodGet && r.Header.Get("Origin") != origin {
			http.Error(w, "Open Inkling to send a message.", http.StatusForbidden)
			return
		}
		mux.ServeHTTP(w, r)
	})
}

func (c *chat) show(w http.ResponseWriter, r *http.Request) {
	c.mu.Lock()
	view := c.view
	view.Refresh = time.Now().UnixMilli()
	view.Nonce = rand.Text()
	view.Turns = append([]exchange(nil), c.view.Turns...)
	c.mu.Unlock()
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Content-Security-Policy", w.Header().Get("Content-Security-Policy")+"; script-src 'self' 'wasm-unsafe-eval' 'nonce-"+view.Nonce+"'; connect-src 'self'")
	if err := page.Execute(w, view); err != nil {
		log.Printf("render chat: %v", err)
	}
}

func (c *chat) change(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, 64<<10)
	if err := r.ParseForm(); err != nil {
		http.Error(w, "Message exceeds the request limit.", http.StatusBadRequest)
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	// A refreshed form, a double tap or a retry after losing signal must not
	// enqueue an identical generation or stop a newer one.
	if r.PostForm.Get("form") != c.view.FormID {
		http.Redirect(w, r, "/#latest", http.StatusSeeOther)
		return
	}
	switch r.URL.Path {
	case "/stop":
		if c.cancel != nil {
			c.view.Status = "Stopping…"
			c.cancel()
		}
	case "/new":
		if !c.view.Busy {
			c.view = chatView{FormID: rand.Text()}
		}
	case "/send", "/retry":
		if c.view.Busy {
			break
		}
		if r.URL.Path == "/retry" {
			if !c.view.Retry || len(c.view.Turns) == 0 {
				break
			}
			c.view.Turns[len(c.view.Turns)-1].Reply = ""
		} else {
			prompt := strings.TrimSpace(r.PostForm.Get("prompt"))
			if prompt == "" || utf8.RuneCountInString(prompt) > 8000 {
				http.Error(w, "Enter between 1 and 8,000 characters.", http.StatusBadRequest)
				return
			}
			c.view.Turns = append(c.view.Turns, exchange{Prompt: prompt})
			if len(c.view.Turns) > maxTurns {
				c.view.Turns = c.view.Turns[1:]
			}
		}
		c.start()
	}
	http.Redirect(w, r, "/#latest", http.StatusSeeOther)
}

// start is called with the lock held. A generation belongs to the
// conversation, so switching cell towers or reopening Chrome cannot cancel it.
func (c *chat) start() {
	ctx, cancel := context.WithTimeout(c.ctx, 15*time.Minute)
	c.cancel = cancel
	c.view.Busy, c.view.Retry = true, false
	c.view.Status, c.view.Problem, c.view.FormID = "Connecting to your laptop…", "", rand.Text()
	var messages []message
	for i, turn := range c.view.Turns {
		if i == len(c.view.Turns)-1 || turn.Reply != "" {
			messages = append(messages, message{"user", turn.Prompt})
		}
		if turn.Reply != "" {
			messages = append(messages, message{"assistant", turn.Reply})
		}
	}
	go func() {
		defer cancel()
		err := c.generate(ctx, messages, func(status string) {
			c.mu.Lock()
			defer c.mu.Unlock()
			c.view.Status = status
		}, func(text string) {
			c.mu.Lock()
			defer c.mu.Unlock()
			c.view.Status = "Inkling is writing…"
			c.view.Turns[len(c.view.Turns)-1].Reply += text
		})
		c.mu.Lock()
		defer c.mu.Unlock()
		c.view.Busy, c.cancel, c.view.Status = false, nil, ""
		c.view.FormID = rand.Text()
		if err != nil {
			c.view.Retry = true
			switch {
			case errors.Is(ctx.Err(), context.Canceled):
				c.view.Problem = "Reply stopped."
			case errors.Is(ctx.Err(), context.DeadlineExceeded):
				c.view.Problem = "The laptop took too long to reply. Try again."
			default:
				c.view.Problem = "The laptop couldn’t finish this reply. Check the model in Inkling Studio, then retry."
				log.Print(fmt.Errorf("remote chat: %w", err))
			}
		}
	}()
}
