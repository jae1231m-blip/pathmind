GO ?= go
BIN_DIR ?= bin
DIST_DIR ?= dist
MODEL_DIR ?= models
PREFIX ?= $(HOME)/.local
VERSION ?= $(shell git describe --tags --always --dirty 2>/dev/null || echo 0.1.0)

# CLI binaries (cmd/pathmind).
LINUX_BIN := $(BIN_DIR)/pathmind
WINDOWS_BIN := $(BIN_DIR)/pathmind.exe
# Windows desktop app (cmd/pathmind-gui): system tray + global hotkey + overlay.
GUI_BIN := $(BIN_DIR)/pathmind-gui.exe

# Release artifacts in dist/.
DIST_LINUX_BIN := $(DIST_DIR)/pathmind-linux-amd64
DIST_LINUX_TARBALL := $(DIST_DIR)/pathmind-linux-amd64.tar.gz
DIST_GUI_EXE := $(DIST_DIR)/pathmind.exe
DIST_WINDOWS_ZIP := $(DIST_DIR)/pathmind-windows-amd64.zip
DIST_CHECKSUMS := $(DIST_DIR)/SHA256SUMS

# Everything is pure Go (modernc.org/sqlite + pure-Go ONNX runtime + Wails +
# systray), so CGO is disabled and cross-compiling from Linux needs no
# mingw-w64 toolchain.
# CLI: console subsystem so stdout/stderr work in a terminal.
LDFLAGS := -s -w -X main.version=$(VERSION)
WINDOWS_LDFLAGS := -s -w -X main.version=$(VERSION)
# Desktop app: GUI subsystem so double-clicking does not flash a console.
GUI_LDFLAGS := -H=windowsgui -s -w

.PHONY: all build linux windows windows-gui build-all checksums test tidy clean run install

all: linux windows windows-gui

build: linux

linux:
	@mkdir -p $(BIN_DIR)
	CGO_ENABLED=0 GOOS=linux GOARCH=amd64 $(GO) build -trimpath -ldflags="$(LDFLAGS)" -o $(LINUX_BIN) ./cmd/pathmind
	@echo "built $(LINUX_BIN) ($(VERSION))"

windows:
	@mkdir -p $(BIN_DIR)
	CGO_ENABLED=0 GOOS=windows GOARCH=amd64 $(GO) build -trimpath -ldflags="$(WINDOWS_LDFLAGS)" -o $(WINDOWS_BIN) ./cmd/pathmind
	@echo "built $(WINDOWS_BIN) ($(VERSION))"

windows-gui:
	@mkdir -p $(BIN_DIR)
	CGO_ENABLED=0 GOOS=windows GOARCH=amd64 $(GO) build -trimpath -ldflags="$(GUI_LDFLAGS)" -o $(GUI_BIN) ./cmd/pathmind-gui
	@echo "built $(GUI_BIN)"

# Build every release binary into bin/, then package dist/ artifacts:
#   - dist/pathmind-linux-amd64            raw static Linux x86-64 CLI
#   - dist/pathmind-linux-amd64.tar.gz     portable Linux bundle (CLI + models + launcher + theme + installer)
#   - dist/pathmind.exe                    Windows desktop app (tray + hotkey + overlay)
#   - dist/pathmind-windows-amd64.zip      portable Windows bundle (GUI + CLI + models + README)
#   - dist/SHA256SUMS                      checksums
build-all: linux windows windows-gui
	@rm -rf $(DIST_DIR)
	@mkdir -p $(DIST_DIR)
	rm -rf "$(DIST_DIR)/.stage-linux" "$(DIST_DIR)/.stage-windows"
	cp $(LINUX_BIN) $(DIST_LINUX_BIN)
	@mkdir -p "$(DIST_DIR)/.stage-linux/pathmind-linux-amd64/models"
	cp $(DIST_LINUX_BIN) "$(DIST_DIR)/.stage-linux/pathmind-linux-amd64/pathmind"
	cp -R $(MODEL_DIR)/. "$(DIST_DIR)/.stage-linux/pathmind-linux-amd64/models/"
	cp scripts/rofi-search.sh scripts/pathmind.rasi scripts/install.sh README.md "$(DIST_DIR)/.stage-linux/pathmind-linux-amd64/"
	tar -C "$(DIST_DIR)/.stage-linux" -czf $(DIST_LINUX_TARBALL) pathmind-linux-amd64
	cp $(GUI_BIN) $(DIST_GUI_EXE)
	@mkdir -p "$(DIST_DIR)/.stage-windows/pathmind-windows-amd64/models"
	cp $(GUI_BIN) "$(DIST_DIR)/.stage-windows/pathmind-windows-amd64/pathmind.exe"
	cp $(WINDOWS_BIN) "$(DIST_DIR)/.stage-windows/pathmind-windows-amd64/pathmind-cli.exe"
	cp -R $(MODEL_DIR)/. "$(DIST_DIR)/.stage-windows/pathmind-windows-amd64/models/"
	cp scripts/README-windows.txt "$(DIST_DIR)/.stage-windows/pathmind-windows-amd64/README.txt"
	cd "$(DIST_DIR)/.stage-windows" && zip -qr9 -X "../pathmind-windows-amd64.zip" pathmind-windows-amd64
	rm -rf "$(DIST_DIR)/.stage-linux" "$(DIST_DIR)/.stage-windows"
	$(MAKE) checksums
	@echo "release artifacts:"
	@ls -lh $(DIST_LINUX_BIN) $(DIST_LINUX_TARBALL) $(DIST_GUI_EXE) $(DIST_WINDOWS_ZIP) $(DIST_CHECKSUMS)

checksums:
	@cd $(DIST_DIR) && sha256sum \
		pathmind-linux-amd64 \
		pathmind-linux-amd64.tar.gz \
		pathmind.exe \
		pathmind-windows-amd64.zip > SHA256SUMS

test:
	$(GO) test ./...

tidy:
	$(GO) mod tidy

clean:
	rm -rf $(BIN_DIR) $(DIST_DIR)

run: linux
	./$(LINUX_BIN) $(ARGS)

install: linux
	PREFIX="$(PREFIX)" ./scripts/install.sh
