package domain

import (
	"testing"
	"time"
)

func TestClassifyConnection(t *testing.T) {
	ok := GatewayHealth{SignedIn: true, Backend: true}
	cases := []struct {
		name string
		p    ConnProbe
		want ConnState
	}{
		{"phone offline wins", ConnProbe{NetworkOnline: false, Reached: true, StatusCode: 200, Health: ok}, ConnOffline},
		{"no answer", ConnProbe{NetworkOnline: true}, ConnUnreachable},
		{"bad gateway", ConnProbe{NetworkOnline: true, Reached: true, StatusCode: 502}, ConnUnreachable},
		{"unauthorized", ConnProbe{NetworkOnline: true, Reached: true, StatusCode: 401}, ConnSignedOut},
		{"no session", ConnProbe{NetworkOnline: true, Reached: true, StatusCode: 200, Health: GatewayHealth{Backend: true}}, ConnSignedOut},
		{"studio down", ConnProbe{NetworkOnline: true, Reached: true, StatusCode: 200, Health: GatewayHealth{SignedIn: true}}, ConnLaptopOffline},
		{"online", ConnProbe{NetworkOnline: true, Reached: true, StatusCode: 200, Health: ok}, ConnOnline},
	}
	for _, c := range cases {
		if got := ClassifyConnection(c.p); got != c.want {
			t.Errorf("%s: got %s, want %s", c.name, got, c.want)
		}
	}
	if !ConnLaptopOffline.CanChat() || ConnSignedOut.CanChat() || ConnUnreachable.CanChat() {
		t.Error("CanChat mismatch")
	}
	if !ConnOffline.Retrying() || ConnOnline.Retrying() {
		t.Error("Retrying mismatch")
	}
}

func TestReconnectDelay(t *testing.T) {
	mid := 0.5 // no spread
	want := []time.Duration{time.Second, 2 * time.Second, 4 * time.Second, 8 * time.Second, 16 * time.Second, 30 * time.Second, 30 * time.Second}
	for i, w := range want {
		if got := ReconnectDelay(i, mid); got != w {
			t.Errorf("attempt %d: got %v, want %v", i, got, w)
		}
	}
	if lo, hi := ReconnectDelay(2, 0), ReconnectDelay(2, 0.99999); lo != 3200*time.Millisecond || hi < 4790*time.Millisecond || hi > 4800*time.Millisecond {
		t.Errorf("jitter bounds: %v..%v", lo, hi)
	}
	if ReconnectDelay(-3, mid) != time.Second || ReconnectDelay(1000, mid) != 30*time.Second {
		t.Error("clamping")
	}
}

func TestPairingCode(t *testing.T) {
	if n := NormalizePairingCode(" 1234-56 78 "); n != "12345678" || !ValidPairingCode(n) {
		t.Fatalf("normalize: %q", n)
	}
	for _, bad := range []string{"", "1234567", "123456789", "1234567a"} {
		if ValidPairingCode(bad) {
			t.Errorf("%q accepted", bad)
		}
	}
}

func TestHealthPollInterval(t *testing.T) {
	cases := []struct {
		state ConnState
		want  time.Duration
	}{
		{ConnOnline, 15 * time.Second},
		{ConnLaptopOffline, 5 * time.Second},
		{ConnSignedOut, time.Minute},
		{ConnChecking, 10 * time.Second},
		{ConnUnreachable, 10 * time.Second},
		{ConnOffline, 10 * time.Second},
	}
	for _, c := range cases {
		if got := HealthPollInterval(c.state); got != c.want {
			t.Errorf("HealthPollInterval(%q) = %v, want %v", c.state, got, c.want)
		}
	}
}
