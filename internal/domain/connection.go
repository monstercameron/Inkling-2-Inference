package domain

import "time"

// ConnState is the remote app's view of its link to the laptop. The phone
// talks to an Inkling Remote gateway (on the laptop, reached over the LAN or
// a VPS tunnel), which in turn fronts the Studio inference server.
type ConnState string

const (
	// ConnChecking: the first probe has not answered yet.
	ConnChecking ConnState = "checking"
	// ConnSignedOut: the gateway answered but this phone has no valid session.
	ConnSignedOut ConnState = "signed-out"
	// ConnOnline: gateway and Studio server are both reachable.
	ConnOnline ConnState = "online"
	// ConnLaptopOffline: the gateway answered, but the Studio server is down.
	ConnLaptopOffline ConnState = "laptop-offline"
	// ConnUnreachable: the phone has a network, but the gateway did not answer
	// (laptop asleep, tunnel down, wrong network).
	ConnUnreachable ConnState = "unreachable"
	// ConnOffline: the phone itself reports no network.
	ConnOffline ConnState = "offline"
)

// GatewayHealth is the JSON body of the gateway's GET /gateway/health.
type GatewayHealth struct {
	SignedIn bool   `json:"signed_in"`
	Backend  bool   `json:"backend"`
	Version  string `json:"version,omitempty"`
}

// ConnProbe is the outcome of one health probe.
type ConnProbe struct {
	NetworkOnline bool // navigator.onLine
	Reached       bool // an HTTP response arrived from the gateway
	StatusCode    int
	Health        GatewayHealth
}

// ClassifyConnection maps a probe to a connection state.
func ClassifyConnection(p ConnProbe) ConnState {
	switch {
	case !p.NetworkOnline:
		return ConnOffline
	case !p.Reached || p.StatusCode >= 500 || p.StatusCode == 0:
		return ConnUnreachable
	case p.StatusCode == 401 || p.StatusCode == 403 || !p.Health.SignedIn:
		return ConnSignedOut
	case !p.Health.Backend:
		return ConnLaptopOffline
	default:
		return ConnOnline
	}
}

// CanChat reports whether a message can be sent in this state. A laptop
// whose Studio server is down can still be woken by the gateway, so only a
// missing link or session blocks sending.
func (s ConnState) CanChat() bool { return s == ConnOnline || s == ConnLaptopOffline }

// Retrying reports whether the app should keep probing on a backoff schedule.
func (s ConnState) Retrying() bool { return s == ConnUnreachable || s == ConnOffline }

const (
	reconnectBase = time.Second
	reconnectCap  = 30 * time.Second
)

// ReconnectDelay is the wait before retry number attempt (0-based): 1s, 2s,
// 4s … capped at 30s, spread by ±20% using jitter in [0,1) so many phones do
// not retry in lockstep.
func ReconnectDelay(attempt int, jitter float64) time.Duration {
	if attempt < 0 {
		attempt = 0
	}
	d := reconnectBase
	for i := 0; i < attempt && d < reconnectCap; i++ {
		d *= 2
	}
	if d > reconnectCap {
		d = reconnectCap
	}
	if jitter < 0 {
		jitter = 0
	} else if jitter >= 1 {
		jitter = 0.999
	}
	return time.Duration(float64(d) * (0.8 + 0.4*jitter))
}

// HealthPollInterval is how often a settled connection is re-checked.
func HealthPollInterval(s ConnState) time.Duration {
	switch s {
	case ConnOnline:
		return 15 * time.Second
	case ConnLaptopOffline:
		return 5 * time.Second
	case ConnSignedOut:
		return time.Minute
	default:
		return 10 * time.Second
	}
}

// ValidPairingCode reports whether s is the gateway's 8-digit phone code.
func ValidPairingCode(s string) bool {
	if len(s) != 8 {
		return false
	}
	for _, r := range s {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

// NormalizePairingCode keeps only the digits a person typed or pasted
// ("1234 5678", "1234-5678").
func NormalizePairingCode(s string) string {
	out := make([]rune, 0, 8)
	for _, r := range s {
		if r >= '0' && r <= '9' {
			out = append(out, r)
		}
	}
	return string(out)
}
