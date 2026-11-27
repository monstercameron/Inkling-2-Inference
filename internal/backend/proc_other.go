//go:build !windows

package backend

import "os/exec"

func configureDetachedProcess(cmd *exec.Cmd) {}
