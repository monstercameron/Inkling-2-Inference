//go:build !windows

package pyhost

import "context"

// Available reports whether in-process CPython hosting is supported on this platform.
func Available() bool { return false }

// ServerHandle represents an in-process Python server handle (unsupported on non-Windows).
type ServerHandle struct {
	Runtime RuntimeInfo
}

// Done returns a closed channel on unsupported platforms.
func (h *ServerHandle) Done() <-chan error {
	ch := make(chan error)
	close(ch)
	return ch
}

// Stop is a no-op on unsupported platforms.
func (h *ServerHandle) Stop(context.Context) error { return nil }

// StartServer returns ErrUnsupported on non-Windows platforms.
func StartServer(ServerConfig) (*ServerHandle, error) { return nil, ErrUnsupported }

// RunSnippet returns ErrUnsupported on non-Windows platforms.
func RunSnippet(string, string) error { return ErrUnsupported }

// MaybeRunSubcommand is a no-op on non-Windows platforms.
func MaybeRunSubcommand([]string) (int, bool) { return 0, false }

// Shutdown is a no-op on non-Windows platforms.
func Shutdown() {}
