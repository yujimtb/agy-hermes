//go:build windows

package main

import (
	"fmt"
	"os"
	"os/exec"
	"syscall"
	"unsafe"
)

var (
	kernel32                    = syscall.NewLazyDLL("kernel32.dll")
	procCreateJobObjectW        = kernel32.NewProc("CreateJobObjectW")
	procSetInformationJobObject = kernel32.NewProc("SetInformationJobObject")
	procAssignProcessToJobObj   = kernel32.NewProc("AssignProcessToJobObject")
	procGetProcessIoCounters    = kernel32.NewProc("GetProcessIoCounters")
	procLockFileEx              = kernel32.NewProc("LockFileEx")
	procUnlockFileEx            = kernel32.NewProc("UnlockFileEx")
	procOpenProcess             = kernel32.NewProc("OpenProcess")
)

const (
	jobObjectExtendedLimitInformation = 9
	jobObjectLimitKillOnJobClose      = 0x00002000
	lockfileExclusiveLock             = 0x00000002
	lockfileFailImmediately           = 0x00000001
	processQueryLimitedInformation    = 0x1000
	processSetQuota                   = 0x0100
	processTerminate                  = 0x0001
	stillActive                       = 259
)

type ioCounters struct {
	ReadOperationCount  uint64
	WriteOperationCount uint64
	OtherOperationCount uint64
	ReadTransferCount   uint64
	WriteTransferCount  uint64
	OtherTransferCount  uint64
}

type jobObjectBasicLimitInfo struct {
	PerProcessUserTimeLimit int64
	PerJobUserTimeLimit     int64
	LimitFlags              uint32
	MinimumWorkingSetSize   uintptr
	MaximumWorkingSetSize   uintptr
	ActiveProcessLimit      uint32
	Affinity                uintptr
	PriorityClass           uint32
	SchedulingClass         uint32
}

type jobObjectExtendedLimitInfo struct {
	BasicLimitInformation jobObjectBasicLimitInfo
	IoInfo                ioCounters
	ProcessMemoryLimit    uintptr
	JobMemoryLimit        uintptr
	PeakProcessMemoryUsed uintptr
	PeakJobMemoryUsed     uintptr
}

type procGuard struct {
	job syscall.Handle
}

func configureChildCmd(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{
		HideWindow:    true,
		CreationFlags: 0x08000000, // CREATE_NO_WINDOW
	}
}

func attachChildGuard(pid int) (*procGuard, error) {
	job, _, err := procCreateJobObjectW.Call(0, 0)
	if job == 0 {
		return nil, fmt.Errorf("CreateJobObjectW: %w", err)
	}
	var info jobObjectExtendedLimitInfo
	info.BasicLimitInformation.LimitFlags = jobObjectLimitKillOnJobClose
	r, _, err := procSetInformationJobObject.Call(
		job,
		jobObjectExtendedLimitInformation,
		uintptr(unsafe.Pointer(&info)),
		unsafe.Sizeof(info),
	)
	if r == 0 {
		syscall.CloseHandle(syscall.Handle(job))
		return nil, fmt.Errorf("SetInformationJobObject: %w", err)
	}
	hProc, _, err := procOpenProcess.Call(
		processSetQuota|processTerminate|processQueryLimitedInformation,
		0,
		uintptr(pid),
	)
	if hProc == 0 {
		syscall.CloseHandle(syscall.Handle(job))
		return nil, fmt.Errorf("OpenProcess(%d): %w", pid, err)
	}
	defer syscall.CloseHandle(syscall.Handle(hProc))
	r, _, err = procAssignProcessToJobObj.Call(job, hProc)
	if r == 0 {
		syscall.CloseHandle(syscall.Handle(job))
		return nil, fmt.Errorf("AssignProcessToJobObject: %w", err)
	}
	return &procGuard{job: syscall.Handle(job)}, nil
}

func (g *procGuard) Close() {
	if g != nil && g.job != 0 {
		syscall.CloseHandle(g.job)
		g.job = 0
	}
}

// processWriteBytes returns total bytes written by pid via GetProcessIoCounters.
func processWriteBytes(pid int) (uint64, bool) {
	hProc, _, _ := procOpenProcess.Call(processQueryLimitedInformation, 0, uintptr(pid))
	if hProc == 0 {
		return 0, false
	}
	defer syscall.CloseHandle(syscall.Handle(hProc))
	var c ioCounters
	r, _, _ := procGetProcessIoCounters.Call(hProc, uintptr(unsafe.Pointer(&c)))
	if r == 0 {
		return 0, false
	}
	return c.WriteTransferCount, true
}

func isProcessAlive(pid int) bool {
	if pid <= 0 {
		return false
	}
	hProc, _, _ := procOpenProcess.Call(processQueryLimitedInformation, 0, uintptr(pid))
	if hProc == 0 {
		return false
	}
	defer syscall.CloseHandle(syscall.Handle(hProc))
	var code uint32
	if err := syscall.GetExitCodeProcess(syscall.Handle(hProc), &code); err != nil {
		return false
	}
	return code == stillActive
}

func tryFileLock(f *os.File) bool {
	var ov syscall.Overlapped
	r, _, _ := procLockFileEx.Call(
		f.Fd(),
		lockfileExclusiveLock|lockfileFailImmediately,
		0,
		1,
		0,
		uintptr(unsafe.Pointer(&ov)),
	)
	return r != 0
}

func unlockFile(f *os.File) {
	var ov syscall.Overlapped
	procUnlockFileEx.Call(f.Fd(), 0, 1, 0, uintptr(unsafe.Pointer(&ov)))
}
