//go:build !windows

package main

import (
	"fmt"
	"os"
)

func main() {
	fmt.Fprintln(os.Stderr, "pathmind-gui: the desktop overlay (system tray + global hotkey + search window) is Windows-only.")
	fmt.Fprintln(os.Stderr, "On this platform use the pathmind CLI: pathmind scan / search / watch / tag.")
	os.Exit(1)
}
