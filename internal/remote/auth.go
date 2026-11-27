package remote

import (
	"crypto/hmac"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	sessionCookie = "inkling_session"
	sessionTTL    = 30 * 24 * time.Hour
)

// Auth checks the laptop's 8-digit phone code and signs session cookies.
// Wrong codes are rate limited (five a minute) across every site.
type Auth struct {
	code, key string
	now       func() time.Time

	mu        sync.Mutex
	failures  int
	windowEnd time.Time
}

// NewAuth returns an Auth for the configured code and session signing key.
func NewAuth(code, sessionKey string) *Auth {
	return &Auth{code: code, key: sessionKey, now: time.Now}
}

// Check returns 200, 401 (wrong code) or 429 (too many attempts).
func (a *Auth) Check(code string) int {
	a.mu.Lock()
	defer a.mu.Unlock()
	now := a.now()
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

func (a *Auth) sign(expiry string) string {
	mac := hmac.New(sha256.New, []byte(a.key))
	fmt.Fprint(mac, "inkling/phone/session/", expiry)
	return expiry + "." + base64.RawURLEncoding.EncodeToString(mac.Sum(nil))
}

// SignedIn reports whether r carries an unexpired, correctly signed session.
func (a *Auth) SignedIn(r *http.Request) bool {
	c, err := r.Cookie(sessionCookie)
	if err != nil {
		return false
	}
	expiry, _, ok := strings.Cut(c.Value, ".")
	end, err := strconv.ParseInt(expiry, 10, 64)
	return ok && err == nil && end > a.now().Unix() && hmac.Equal([]byte(c.Value), []byte(a.sign(expiry)))
}

func setSession(w http.ResponseWriter, a *Auth, secure bool) {
	end := a.now().Add(sessionTTL)
	http.SetCookie(w, &http.Cookie{
		Name: sessionCookie, Value: a.sign(strconv.FormatInt(end.Unix(), 10)), Path: "/",
		Expires: end, HttpOnly: true, Secure: secure, SameSite: http.SameSiteStrictMode,
	})
}

func clearSession(w http.ResponseWriter, secure bool) {
	http.SetCookie(w, &http.Cookie{Name: sessionCookie, Value: "", Path: "/", MaxAge: -1,
		HttpOnly: true, Secure: secure, SameSite: http.SameSiteStrictMode})
}
