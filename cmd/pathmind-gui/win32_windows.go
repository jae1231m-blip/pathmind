//go:build windows

package main

import (
	"errors"
	"fmt"
	"runtime"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"
)

// Win32 constants for the global-hotkey listener.
const (
	modControl       = 0x0002
	modShift         = 0x0004
	vkP              = 0x50 // 'P'
	pathmindHotkeyID = 0x270D

	wmHotkey  = 0x0312
	wmDestroy = 0x0002

	idcArrow = 32512
)

// wndclassexw mirrors Win32 WNDCLASSEXW (x64 layout).
type wndclassexw struct {
	cbSize        uint32
	style         uint32
	lpfnWndProc   uintptr
	cbClsExtra    int32
	cbWndExtra    int32
	hInstance     uintptr
	hIcon         uintptr
	hCursor       uintptr
	hbrBackground uintptr
	lpszMenuName  *uint16
	lpszClassName *uint16
	hIconSm       uintptr
}

// msgstruct mirrors Win32 MSG (x64 layout).
type msgstruct struct {
	hwnd     uintptr
	message  uint32
	wParam   uintptr
	lParam   uintptr
	time     uint32
	ptX      int32
	ptY      int32
	lPrivate uintptr
}

var (
	user32               = windows.NewLazySystemDLL("user32.dll")
	procRegisterClassEx  = user32.NewProc("RegisterClassExW")
	procCreateWindowEx   = user32.NewProc("CreateWindowExW")
	procRegisterHotKey   = user32.NewProc("RegisterHotKey")
	procUnregisterHotKey = user32.NewProc("UnregisterHotKey")
	procDefWindowProc    = user32.NewProc("DefWindowProcW")
	procGetMessage       = user32.NewProc("GetMessageW")
	procTranslateMessage = user32.NewProc("TranslateMessage")
	procDispatchMessage  = user32.NewProc("DispatchMessageW")
	procPostQuitMessage  = user32.NewProc("PostQuitMessage")
	procDestroyWindow    = user32.NewProc("DestroyWindow")
	procLoadCursor       = user32.NewProc("LoadCursorW")

	hotkeyToggle func()
)

// hookWndProc is the window procedure for the hidden hotkey window. It runs on
// the dedicated message-loop thread, so it only forwards the toggle (a channel
// send); all Wails/runtime work happens on another goroutine.
func hookWndProc(hwnd uintptr, msg uint32, wParam, lParam uintptr) uintptr {
	switch msg {
	case wmHotkey:
		if wParam == pathmindHotkeyID && hotkeyToggle != nil {
			hotkeyToggle()
		}
		return 0
	case wmDestroy:
		procPostQuitMessage.Call(0)
		return 0
	}
	r, _, _ := procDefWindowProc.Call(hwnd, uintptr(msg), wParam, lParam)
	return r
}

// runHotkeyListener registers the global hotkey (Ctrl+Shift+P) and blocks in a
// Win32 message loop, invoking onToggle for every press. It must run on its own
// locked OS thread (call it from a dedicated goroutine).
func runHotkeyListener(onToggle func()) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	hotkeyToggle = onToggle

	className, err := syscall.UTF16PtrFromString("pathmindGlobalHotkeyWindow")
	if err != nil {
		return err
	}
	windowName, err := syscall.UTF16PtrFromString("pathmind-hotkey")
	if err != nil {
		return err
	}

	var hInstance windows.Handle
	if err := windows.GetModuleHandleEx(0, nil, &hInstance); err != nil {
		hInstance = 0
	}

	wc := wndclassexw{
		cbSize:        uint32(unsafe.Sizeof(wndclassexw{})),
		lpfnWndProc:   windows.NewCallback(hookWndProc),
		hInstance:     uintptr(hInstance),
		lpszClassName: className,
	}
	if cursor, _, _ := procLoadCursor.Call(0, idcArrow); cursor != 0 {
		wc.hCursor = cursor
	}
	if atom, _, _ := procRegisterClassEx.Call(uintptr(unsafe.Pointer(&wc))); atom == 0 {
		return errors.New("RegisterClassExW failed")
	}

	hwnd, _, err := procCreateWindowEx.Call(
		0,
		uintptr(unsafe.Pointer(className)),
		uintptr(unsafe.Pointer(windowName)),
		0, // no WS_VISIBLE: the window stays hidden
		0, 0, 0, 0,
		0,
		0,
		uintptr(hInstance),
		0,
	)
	if hwnd == 0 {
		return fmt.Errorf("CreateWindowExW failed: %w", err)
	}

	if r, _, err := procRegisterHotKey.Call(hwnd, pathmindHotkeyID, modControl|modShift, vkP); r == 0 {
		procDestroyWindow.Call(hwnd)
		return fmt.Errorf("RegisterHotKey failed: %w", err)
	}

	var msg msgstruct
	for {
		r, _, _ := procGetMessage.Call(uintptr(unsafe.Pointer(&msg)), 0, 0, 0)
		if int32(r) <= 0 {
			break
		}
		procTranslateMessage.Call(uintptr(unsafe.Pointer(&msg)))
		procDispatchMessage.Call(uintptr(unsafe.Pointer(&msg)))
	}

	procUnregisterHotKey.Call(hwnd, pathmindHotkeyID)
	procDestroyWindow.Call(hwnd)
	return nil
}
