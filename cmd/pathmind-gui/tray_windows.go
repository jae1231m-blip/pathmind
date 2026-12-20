//go:build windows

package main

import (
	"sync/atomic"

	"github.com/getlantern/systray"
)

var trayReady atomic.Bool

// startTray installs the system-tray icon and menu (Open Search / Rescan /
// Quit). systray.Run blocks, so it runs in its own goroutine.
func (a *App) startTray() {
	go func() {
		systray.Run(func() {
			systray.SetIcon(trayIconICO)
			systray.SetTooltip("pathmind — press Ctrl+Shift+P to search")
			trayReady.Store(true)

			openItem := systray.AddMenuItem("Open Search", "Show the search overlay")
			rescanItem := systray.AddMenuItem("Rescan", "Re-index your personal folders")
			systray.AddSeparator()
			quitItem := systray.AddMenuItem("Quit", "Exit pathmind")

			go func() {
				for {
					select {
					case <-openItem.ClickedCh:
						a.enqueue(actShow)
					case <-rescanItem.ClickedCh:
						a.enqueue(actRescan)
					case <-quitItem.ClickedCh:
						a.enqueue(actQuit)
					}
				}
			}()
		}, func() {
			trayReady.Store(false)
		})
	}()
}

// systraySetTooltip updates the tray tooltip once the tray is initialized.
func systraySetTooltip(tooltip string) {
	if trayReady.Load() {
		systray.SetTooltip(tooltip)
	}
}

// trayQuit stops the systray message loop.
func trayQuit() {
	if trayReady.Load() {
		systray.Quit()
	}
}
