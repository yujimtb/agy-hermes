//go:build !windows

package main

import (
	"os"
	"os/exec"
	"syscall"
)

type procGuard struct {
	pgid int
}

func configureChildCmd(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
}

func attachChildGuard(pid int) (*procGuard, error) {
	return &procGuard{pgid: pid}, nil
}

func (g *procGuard) Close() {
	if g != nil && g.pgid > 0 {
		_ = syscall.Kill(-g.pgid, syscall.SIGKILL)
		g.pgid = 0
	}
}

func processWriteBytes(pid int) (uint64, bool) {
	// ponytail: Linux /proc/<pid>/io parser can be added if needed on Linux.
	return 0, false
}

func isProcessAlive(pid int) bool {
	if pid <= 0 {
		return false
	}
	return syscall.Kill(pid, 0) == nil
}

func tryFileLock(f *os.File) bool {
	return syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB) == nil
}

func unlockFile(f *os.File) {
	_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
}
