//go:build windows

package main

import (
	"context"
	"embed"
	"log"

	"github.com/wailsapp/wails/v2"
	"github.com/wailsapp/wails/v2/pkg/options"
	woptions "github.com/wailsapp/wails/v2/pkg/options/windows"
	"github.com/wailsapp/wails/v2/pkg/runtime"
)

// frontendAssets holds the overlay HTML/CSS/JS served to the webview.
//
//go:embed all:frontend
var frontendAssets embed.FS

// trayIconICO is the system-tray icon (multi-size Windows .ico).
//
//go:embed assets/icon.ico
var trayIconICO []byte

func main() {
	app := NewApp()
	err := wails.Run(&options.App{
		Title:         "pathmind",
		Width:         760,
		Height:        540,
		MinWidth:      560,
		MinHeight:     320,
		DisableResize: true,
		Frameless:     true,
		StartHidden:   true,
		// Closing the window hides it instead of quitting; the tray icon and the
		// global hotkey keep the app alive in the background.
		HideWindowOnClose: true,
		AlwaysOnTop:       true,
		Assets:            frontendAssets,
		Bind:              []interface{}{app},
		// A second double-click of pathmind.exe focuses the existing instance
		// instead of starting a second tray icon / hotkey.
		SingleInstanceLock: &options.SingleInstanceLock{
			UniqueId: "pathmind-desktop-overlay",
			OnSecondInstanceLaunch: func(options.SecondInstanceData) {
				app.enqueue(actShow)
			},
		},
		Windows: &woptions.Options{
			WebviewIsTransparent: true,
			WindowIsTranslucent:  true,
			Theme:                woptions.Dark,
		},
		OnStartup:  app.startup,
		OnShutdown: app.shutdown,
		OnDomReady: func(ctx context.Context) {
			// Center once so the first show is already positioned.
			runtime.WindowCenter(ctx)
		},
	})
	if err != nil {
		log.Fatal(err)
	}
}
