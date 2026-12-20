# pathmind

`pathmind` is a fast, local file search engine written in pure Go. It combines SQLite FTS5 full-text search, semantic search with the INT8-quantized `all-MiniLM-L6-v2` ONNX model, user tags, and optional move-habit learning — with no Python, CGO, or external runtime dependencies.

- **Portable**: static Linux binary and standalone Windows executables; SQLite/FTS5, ONNX inference, the Wails webview bridge, and the system tray are all pure Go — no CGO, Python, or DLLs.
- **Windows desktop app**: double-click `pathmind.exe` and it runs silently in the system tray with a global **Ctrl+Shift+P** hotkey that toggles a sleek, dark translucent search overlay (built with Wails / WebView2) — no terminal needed.
- **Private**: indexes and searches locally. Nothing leaves your machine.
- **Smart scope**: scans only your main personal folders (`Desktop`, `Documents`, `Downloads`, `Pictures`, `Videos`, `Music`, `Public`, `Templates`) plus top-level files in your home directory; hidden files/directories and heavy dev folders (`node_modules`, `target`, `build`, `dist`, `BitNet`, etc.) are always skipped.
- **Arabic-aware**: normalizes Arabic text and letter variants for FTS and supports connected RTL Arabic in the rofi launcher and the Windows overlay.

## Quick install

Prebuilt binaries are attached to [Releases](../../releases); each release includes `SHA256SUMS`.

### Linux (x86-64)

**Requirements:** x86-64 Linux. The binary is statically linked and works across distributions without Go or a C toolchain. Optional: `rofi` (recommended), `fuzzel`, `wofi`, or `bemenu` for the launcher, plus `xdg-open`.

1. Download `pathmind-linux-amd64.tar.gz` (and optionally `SHA256SUMS`) from the latest release.
2. Verify (optional) and install:

```bash
sha256sum -c SHA256SUMS --ignore-missing
tar -xzf pathmind-linux-amd64.tar.gz
cd pathmind-linux-amd64
./install.sh
```

`install.sh` installs:

| Component | Default location |
| --- | --- |
| `pathmind` binary | `~/.local/bin/pathmind` |
| Bundled model files | `~/.local/share/pathmind/models/` |
| Launcher script (`pathmind-rofi`) | `~/.local/bin/pathmind-rofi` |
| Rofi theme | `~/.config/rofi/pathmind.rasi` |

Make sure `~/.local/bin` is on your `PATH` (`export PATH="$HOME/.local/bin:$PATH"`), then run:

```bash
pathmind scan                    # build the index (semantic embeddings included)
pathmind search "invoice"        # print matching paths, one per line
pathmind-rofi                    # optional dmenu-style launcher (bind it in your WM/Hyprland)
```

Installer options: `./install.sh --no-launcher` installs only the binary and model. `PREFIX`, `BIN_DIR`, `MODEL_DIR`, and `CONFIG_DIR` can be overridden, e.g. for a system-wide install:

```bash
sudo PREFIX=/usr/local ./install.sh --no-launcher
```

The tarball is also fully portable without installing: after extracting, run `./pathmind-linux-amd64/pathmind scan` — the binary finds `models/` next to itself.

### Windows (x86-64) — desktop app

**Requirements:** Windows 10/11 x64. The Microsoft Edge **WebView2** runtime is required for the search window and is already installed on Windows 10 (April 2021+) and Windows 11. No Go, PowerShell scripts, installer, or extra DLLs are needed.

1. Download `pathmind-windows-amd64.zip` from the latest release and extract it (e.g. with PowerShell):

```powershell
Expand-Archive -Path "$env:USERPROFILE\Downloads\pathmind-windows-amd64.zip" -DestinationPath "$env:LOCALAPPDATA\pathmind" -Force
```

2. **Double-click `pathmind.exe`** (in `%LOCALAPPDATA%\pathmind\pathmind-windows-amd64`). A magnifying-glass icon appears in the system tray (near the clock — check the "^" overflow if you don't see it). On first run it quietly indexes your personal folders; the tray tooltip shows progress.

3. Press **Ctrl+Shift+P** anywhere (or tray → *Open Search*) to open the search overlay, type your query, then use **↑/↓** to move, **Enter** to open the selected file, and **Esc** to close.

Keep `pathmind.exe`, `pathmind-cli.exe`, and the `models\` folder together — the whole folder is portable (move or copy it anywhere). The zip also contains a `README.txt` quick guide and `pathmind-cli.exe`, the classic command-line tool:

```powershell
cd "$env:LOCALAPPDATA\pathmind\pathmind-windows-amd64"
.\pathmind-cli.exe scan
.\pathmind-cli.exe search "invoice"
```

To run `pathmind-cli` from anywhere, add that folder to your user `PATH`. By default the database lives at `%USERPROFILE%\.local\share\pathmind\pathmind.db`. The rofi/fuzzel launcher and systemd watcher are Linux-only.

#### Windows desktop app details

- **System tray + background watcher** — `pathmind.exe` runs the Downloads watcher and move-habit learner in the background. Tray menu: *Open Search*, *Rescan*, *Quit*. Double-clicking `pathmind.exe` again just focuses the existing instance (single-instance lock).
- **Global hotkey** — **Ctrl+Shift+P** toggles the centered, always-on-top, dark translucent overlay (a hidden Win32 message window registers the hotkey; it works even when no pathmind window is focused).
- **Overlay** — a frameless, translucent Wails/WebView2 window styled after the rofi theme: live search-as-you-type against the hybrid FTS5 + semantic engine, keyboard navigation, and full connected RTL Arabic rendering.
- **First run** — if the index is empty, the app indexes your personal folders automatically; otherwise it starts ready. *Rescan* re-indexes on demand.
- The app is built with `CGO_ENABLED=0` and the Windows **GUI** subsystem, so double-clicking it never flashes a console window.

## Usage

```text
pathmind scan   [flags]                     Index personal folders + top-level files in $HOME (or --root DIR)
pathmind search [flags] <query...>          Print matching raw paths (one per line)
pathmind watch  [flags]                     Watch Downloads, index new files, learn moves
pathmind tag    <path> <tag> [description]  Add a tag/description to a file
pathmind tag list <path>                    List tags for a file
pathmind tag remove <path> <tag>            Remove a tag
pathmind tag search <query...>              Search files by tag/description
pathmind version                            Print the build version
```

Common options: `--db <path>` / `PATHMIND_DB`, `--model <dir>` / `PATHMIND_MODEL_DIR`. Run `pathmind <command> -h` for command-specific flags.

Examples:

```bash
pathmind scan --no-embed                  # fast metadata/FTS-only index
pathmind scan --root ~/Projects           # scan an explicit tree (same hidden/heavy filters apply)
pathmind search --limit 10 "tax invoice"
pathmind search --json "meeting notes"
pathmind search --no-semantic "report"    # FTS + tags only
pathmind search --semantic-only "quarterly budget"
pathmind tag ~/Documents/lease.pdf contract "Apartment lease 2026"
pathmind tag search contract
pathmind watch                            # keep ~/Downloads indexed and learn move habits
```

Data locations:

- Database: `$XDG_DATA_HOME/pathmind/pathmind.db` or `~/.local/share/pathmind/pathmind.db` (override with `--db`).
- Model: first match among `--model`, `PATHMIND_MODEL_DIR`, `./models`, next to the executable, `~/.local/share/pathmind/models`, `~/.cache/pathmind/models`.
- Without a model directory, FTS/tag search still works; semantic ranking is skipped with a warning.

### Linux launcher

`pathmind-rofi` (from `scripts/rofi-search.sh`) opens a wide, translucent rofi menu for querying the index and opens the chosen file with `xdg-open`. It auto-detects `rofi`, then `wofi`, `fuzzel`, and `bemenu`. When `~/.config/rofi/pathmind-colors.rasi` exists (generated by matugen on systems that use it), the theme palette follows the active wallpaper. Bind `~/.local/bin/pathmind-rofi` in your window manager to launch it.

## Building from source

**Requirements:** Go 1.27+ (see `go.mod`). Release packaging uses `tar`, `zip`, and `sha256sum`. No CGO, C compiler, or `mingw-w64` is required: SQLite/FTS5 (`modernc.org/sqlite`), filesystem watching (`fsnotify`), ONNX inference, the Wails/WebView2 bridge, and the system tray (`getlantern/systray`) are all pure Go, so the Linux and Windows binaries (including the desktop app) cross-compile from Linux with `CGO_ENABLED=0`.

```bash
make                 # build all three: Linux CLI, Windows CLI, Windows desktop app (into bin/)
make linux           # bin/pathmind (Linux CLI)
make windows         # bin/pathmind.exe (Windows CLI, console subsystem)
make windows-gui     # bin/pathmind-gui.exe (Windows desktop app, GUI subsystem)
make test            # go test ./...
make build-all       # build everything and package the dist/ release artifacts
make install         # build Linux binary and install it user-locally (same layout as install.sh)
make clean           # remove bin/ and dist/
```

Pass `VERSION=v1.0.0` to stamp the CLI build (`pathmind version`); by default it comes from `git describe`, or `0.1.0` outside a git checkout. The desktop app (`cmd/pathmind-gui`) has no version command.

`make build-all` produces:

| Artifact | Contents |
| --- | --- |
| `dist/pathmind-linux-amd64` | Raw static Linux x86-64 CLI binary |
| `dist/pathmind-linux-amd64.tar.gz` | Portable Linux bundle: CLI, `models/`, launcher, rofi theme, `install.sh`, `README.md` |
| `dist/pathmind.exe` | Windows desktop app (tray + global hotkey + overlay), GUI subsystem |
| `dist/pathmind-windows-amd64.zip` | Portable Windows bundle: `pathmind.exe` (desktop app), `pathmind-cli.exe`, `models/`, `README.txt` |
| `dist/SHA256SUMS` | SHA-256 checksums for the files above |

`bin/` and `dist/` are build outputs and are ignored by git.

## Releases (GitHub Actions)

Pushing a version tag runs `.github/workflows/release.yml`, which tests the code, cross-compiles every target on a single Ubuntu runner with `make build-all` (no Windows runner or `mingw-w64` needed), verifies the artifacts, and publishes them to a GitHub Release:

```bash
git tag v1.0.0
git push origin v1.0.0
```

The resulting release contains the Linux CLI binary and `.tar.gz` bundle, the Windows desktop app (`pathmind.exe`) and `.zip` bundle, and `SHA256SUMS`. macOS is intentionally not built or supported.

## How it works

- `internal/model` — pure-Go ONNX graph evaluator and BERT WordPiece tokenizer for the bundled MiniLM model; embeddings are mean-pooled and L2-normalized.
- `internal/db` — SQLite (WAL) schema with FTS5 tables, triggers, tags, moves, and learned move habits.
- `internal/scanner` — personal-folder home scope, hidden/heavy-directory pruning, content sniffing, and embedding generation.
- `internal/search` — hybrid BM25 + tag + semantic ranking with move-habit boosts and Arabic-aware query expansion.
- `internal/watcher` — recursive `~/Downloads` watcher that indexes new files and learns where moved files go.
- `internal/textnorm` — Arabic normalization (diacritics, alef/ya/taa-marbuta variants, digits, common prefixes).
- `cmd/pathmind` — CLI, model/database resolution, and subcommands.
- `cmd/pathmind-gui` — Windows desktop app: a Wails/WebView2 overlay (HTML/CSS/JS frontend in `cmd/pathmind-gui/frontend`), a `getlantern/systray` tray icon, a Win32 `RegisterHotKey` global hotkey, single-instance lock, and the background watcher/first-run scan. Windows-only files compile away on other platforms (a small stub keeps `go build ./...` working everywhere).

The ONNX model is INT8-quantized `all-MiniLM-L6-v2` (`models/model_quantized.onnx`, ~23 MB). A full first scan embeds text files and can take a while on slower CPUs; use `--no-embed` for an FTS-only index or let `pathmind watch` handle new files.
