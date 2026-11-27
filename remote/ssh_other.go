//go:build !windows

package main

import "os/exec"

func runSSH(cmd *exec.Cmd) error { return cmd.Run() }
