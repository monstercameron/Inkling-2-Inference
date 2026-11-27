//go:build windows

package main

import (
	"os"
	"syscall"

	"golang.org/x/sys/windows"
)

const attachParentProcess = ^uint32(0) // ATTACH_PARENT_PROCESS = (DWORD)-1

// attachParentConsoleIfNeeded attaches a -H=windowsgui binary to its parent
// terminal when run with --headless or --smoke-test from an interactive shell
// (without creating a new console window when launched from Explorer, and
// without clobbering redirected stdout/stderr pipes or files).
func attachParentConsoleIfNeeded() {
	if isStdHandleRedirected(windows.STD_OUTPUT_HANDLE) {
		return
	}
	k32 := windows.NewLazySystemDLL("kernel32.dll")
	attach := k32.NewProc("AttachConsole")
	r, _, _ := attach.Call(uintptr(attachParentProcess))
	if r == 0 {
		return
	}
	if out, err := os.OpenFile("CONOUT$", os.O_WRONLY, 0); err == nil {
		os.Stdout = out
		_ = windows.SetStdHandle(windows.STD_OUTPUT_HANDLE, windows.Handle(out.Fd()))
	}
	if errOut, err := os.OpenFile("CONOUT$", os.O_WRONLY, 0); err == nil {
		os.Stderr = errOut
		_ = windows.SetStdHandle(windows.STD_ERROR_HANDLE, windows.Handle(errOut.Fd()))
	}
}

func isStdHandleRedirected(stdHandle uint32) bool {
	h, err := windows.GetStdHandle(stdHandle)
	if err != nil || h == 0 || h == windows.InvalidHandle {
		return false
	}
	ft, err := windows.GetFileType(h)
	if err != nil {
		return false
	}
	// FILE_TYPE_PIPE (3) or FILE_TYPE_DISK (1) means output is redirected.
	return ft == syscall.FILE_TYPE_PIPE || ft == syscall.FILE_TYPE_DISK
}
