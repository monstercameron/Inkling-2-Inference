package main

import (
	"crypto/hmac"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"fmt"
	"html/template"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"
)

const sessionName = "inkling_session"

type phoneAuth struct {
	code, sessionKey string
	mu               sync.Mutex
	failures         int
	windowEnd        time.Time
}

func (a *phoneAuth) check(code string) int {
	a.mu.Lock()
	defer a.mu.Unlock()
	now := time.Now()
	if !now.Before(a.windowEnd) {
		a.failures = 0
		a.windowEnd = now.Add(time.Minute)
	}
	if a.failures >= 5 {
		return http.StatusTooManyRequests
	}
	if subtle.ConstantTimeCompare([]byte(code), []byte(a.code)) != 1 {
		a.failures++
		return http.StatusUnauthorized
	}
	a.failures = 0
	return http.StatusOK
}

func signSession(key, expiry string) string {
	mac := hmac.New(sha256.New, []byte(key))
	fmt.Fprint(mac, "inkling/phone/session/", expiry)
	return expiry + "." + base64.RawURLEncoding.EncodeToString(mac.Sum(nil))
}

func signedIn(r *http.Request, key string) bool {
	cookie, err := r.Cookie(sessionName)
	if err != nil {
		return false
	}
	expiry, _, ok := strings.Cut(cookie.Value, ".")
	end, err := strconv.ParseInt(expiry, 10, 64)
	return ok && err == nil && end > time.Now().Unix() &&
		hmac.Equal([]byte(cookie.Value), []byte(signSession(key, expiry)))
}

var loginPage = template.Must(template.ParseFS(assets, "assets/login.html"))

func login(w http.ResponseWriter, r *http.Request, auth *phoneAuth, secure bool) {
	var problem string
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	if r.Method == http.MethodPost {
		r.Body = http.MaxBytesReader(w, r.Body, 1024)
		if err := r.ParseForm(); err != nil {
			http.Error(w, "Invalid form.", http.StatusBadRequest)
			return
		}
		status := auth.check(r.PostForm.Get("code"))
		if status == http.StatusOK {
			end := time.Now().Add(30 * 24 * time.Hour)
			http.SetCookie(w, &http.Cookie{Name: sessionName, Value: signSession(auth.sessionKey, strconv.FormatInt(end.Unix(), 10)), Path: "/", Expires: end, HttpOnly: true, Secure: secure, SameSite: http.SameSiteStrictMode})
			http.Redirect(w, r, "/", http.StatusSeeOther)
			return
		}
		problem = "That code didn’t match. Check the code on your laptop."
		if status == http.StatusTooManyRequests {
			w.Header().Set("Retry-After", "60")
			problem = "Too many attempts. Try again in a minute."
		}
		w.WriteHeader(status)
	}
	_ = loginPage.Execute(w, problem)
}
