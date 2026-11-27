// Package diagnostics records host operations in Studio's local diagnostics database.
package diagnostics

import (
	"bufio"
	"crypto/rand"
	"database/sql"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"sync"
	"syscall"
	"time"

	_ "modernc.org/sqlite"
)

//go:embed schema.sql
var schema string

type entry struct {
	when                                               int64
	level, component, event, message, source, function string
	line                                               int
	request, method, route, status, duration, kind     any
}

var sink struct {
	sync.RWMutex
	queue   chan entry
	minimum int
}

var severity = map[string]int{"DEBUG": 0, "INFO": 1, "WARNING": 2, "ERROR": 3}

// Start opens the database before serving traffic and drains pending events on shutdown.
func Start(root, component string) func() {
	path := os.Getenv("INKLING_DIAGNOSTICS_DB")
	if path == "" {
		path = filepath.Join(root, "logs", "diagnostics.db")
	}
	var db *sql.DB
	err := os.MkdirAll(filepath.Dir(path), 0700)
	if err == nil {
		db, err = sql.Open("sqlite", path)
	}
	if err == nil {
		db.SetMaxOpenConns(1)
		_, err = db.Exec("PRAGMA busy_timeout=3000; PRAGMA journal_mode=WAL;" + schema)
	}
	if err != nil {
		if db != nil {
			db.Close()
		}
		fallback("ERROR", component, "diagnostics.open_failed", "Cannot open the diagnostics database. Check directory permissions and disk space.")
		return func() {}
	}
	queue := make(chan entry, 2048)
	done := make(chan struct{})
	sink.Lock()
	sink.minimum = severity[strings.ToUpper(os.Getenv("INKLING_LOG_LEVEL"))]
	sink.queue = queue
	sink.Unlock()
	go func() {
		defer close(done)
		defer db.Close()
		for e := range queue {
			_, err := db.Exec(`INSERT INTO events(timestamp_ms,level,component,event,message,source,line,function,request_id,method,route,status,duration_ms,error_type,pid)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)`, e.when, e.level, e.component, e.event, e.message, e.source, e.line, e.function, e.request, e.method, e.route, e.status, e.duration, e.kind, os.Getpid())
			if err != nil {
				fallback(e.level, e.component, e.event, e.message)
			}
		}
	}()
	Emit("INFO", component, "host.started", "Host logging started.", nil)
	return func() {
		sink.Lock()
		sink.queue = nil
		close(queue)
		sink.Unlock()
		<-done
	}
}

func fallback(level, component, event, message string) {
	_ = json.NewEncoder(os.Stderr).Encode(map[string]string{"level": level, "component": component, "event": event, "message": message})
}

func persist(e entry) {
	sink.RLock()
	defer sink.RUnlock()
	if severity[e.level] < sink.minimum {
		return
	}
	if sink.queue != nil {
		select {
		case sink.queue <- e:
			return
		default:
		}
	}
	fallback(e.level, e.component, e.event, e.message)
}

func origin(level, component, event, message string) entry {
	pc, file, line, _ := runtime.Caller(2)
	name := ""
	if f := runtime.FuncForPC(pc); f != nil {
		name = f.Name()
	}
	return entry{when: time.Now().UnixMilli(), level: level, component: component, event: event, message: message,
		source: filepath.Base(file), function: name, line: line}
}

func (e *entry) describeError(err error) {
	if err == nil {
		return
	}
	for errors.Unwrap(err) != nil {
		err = errors.Unwrap(err)
	}
	e.kind = reflect.TypeOf(err).String()
	var code syscall.Errno
	if errors.As(err, &code) {
		e.message += fmt.Sprintf(" OS error %d: %s.", code, code.Error())
	}
}

func Emit(level, component, event, message string, err error) {
	e := origin(level, component, event, message)
	e.describeError(err)
	persist(e)
}

// RequestFailure links a transport failure to the same ID as the HTTP access event.
func RequestFailure(component, event, message string, r *http.Request, err error) {
	e := origin("ERROR", component, event, message)
	e.request = r.Header.Get("X-Request-ID")
	e.describeError(err)
	persist(e)
}

type response struct {
	http.ResponseWriter
	status int
}

func (w *response) Unwrap() http.ResponseWriter { return w.ResponseWriter }
func (w *response) WriteHeader(status int) {
	if status >= 200 && w.status == 0 {
		w.status = status
	}
	if ids := w.Header().Values("X-Request-ID"); len(ids) > 1 {
		w.Header().Set("X-Request-ID", ids[0])
	}
	w.ResponseWriter.WriteHeader(status)
}
func (w *response) Write(b []byte) (int, error) {
	if w.status == 0 {
		w.status = 200
	}
	return w.ResponseWriter.Write(b)
}
func (w *response) Flush() { _ = w.FlushError() }
func (w *response) FlushError() error {
	if w.status == 0 {
		w.status = 200
	}
	return http.NewResponseController(w.ResponseWriter).Flush()
}
func (w *response) Hijack() (net.Conn, *bufio.ReadWriter, error) {
	conn, rw, err := http.NewResponseController(w.ResponseWriter).Hijack()
	if err == nil {
		w.status = 101
	}
	return conn, rw, err
}

// Trace preserves proxy upgrades and streaming. Only known resource groups enter the log.
func Trace(component string, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		id := r.Header.Get("X-Request-ID")
		if raw, err := hex.DecodeString(id); err != nil || len(raw) != 16 || strings.ToLower(id) != id {
			var buf [16]byte
			rand.Read(buf[:])
			id = hex.EncodeToString(buf[:])
		}
		r.Header.Set("X-Request-ID", id)
		w.Header().Set("X-Request-ID", id)
		route := "/<resource>"
		for _, prefix := range []string{"/api/", "/v1/", "/gateway/", "/_gwc/"} {
			if strings.HasPrefix(r.URL.Path, prefix) {
				route = prefix + "*"
				break
			}
		}
		if r.URL.Path == "/" || r.URL.Path == "/mcp" {
			route = r.URL.Path
		}
		method := r.Method
		switch method {
		case "GET", "HEAD", "POST", "PUT", "DELETE", "PATCH", "OPTIONS":
		default:
			method = "OTHER"
		}
		out := &response{ResponseWriter: w}
		start := time.Now()
		defer func() {
			failure := recover()
			status := out.status
			if status == 0 {
				status = 200
				if r.Context().Err() != nil {
					status = 499
				}
			}
			level := "DEBUG"
			if failure != nil {
				status = 500
			}
			switch {
			case status >= 500:
				level = "ERROR"
			case status >= 400:
				level = "WARNING"
			case method != "GET":
				level = "INFO"
			}
			e := origin(level, component, "request.finished", fmt.Sprintf("%s %s finished with status %d.", method, route, status))
			e.request, e.method, e.route, e.status, e.duration = id, method, route, status, float64(time.Since(start).Microseconds())/1000
			persist(e)
			if failure != nil {
				panic(failure)
			}
		}()
		next.ServeHTTP(out, r)
	})
}

// Failure captures a host control action that has no synchronous UI error channel.
func Failure(component, action string, err error) {
	if err != nil && !errors.Is(err, http.ErrServerClosed) {
		e := origin("ERROR", component, action+".failed", "Could not complete "+action+". Inspect backend events and service status.")
		e.describeError(err)
		persist(e)
	}
}
