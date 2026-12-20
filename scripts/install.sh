#!/usr/bin/env bash
# Install pathmind for the current user (or a custom PREFIX).
# Works both from a release archive (binary, models/, rofi-search.sh and
# pathmind.rasi alongside this script) and from a source checkout
# (bin/pathmind + scripts/).
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./install.sh [--no-launcher]

Install pathmind, its bundled model, and (by default) the rofi launcher/theme.

Environment overrides:
  PREFIX      installation prefix (default: $HOME/.local)
  BIN_DIR     binary directory (default: $PREFIX/bin)
  MODEL_DIR   model directory (default: $PREFIX/share/pathmind/models)
  CONFIG_DIR  config directory (default: ${XDG_CONFIG_HOME:-$HOME/.config})

Installed layout:
  $BIN_DIR/pathmind
  $MODEL_DIR/{model_quantized.onnx,vocab.txt,...}
  $BIN_DIR/pathmind-rofi            (unless --no-launcher)
  $CONFIG_DIR/rofi/pathmind.rasi    (unless --no-launcher)
EOF
}

install_launcher=1
for arg in "$@"; do
  case "$arg" in
    --no-launcher) install_launcher=0 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "install.sh: unknown option: $arg" >&2; usage >&2; exit 2 ;;
  esac
done

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# Release archive layout: pathmind, models/, rofi-search.sh and pathmind.rasi
# sit next to install.sh.
if [[ -f "$SCRIPT_DIR/pathmind" && -d "$SCRIPT_DIR/models" && -f "$SCRIPT_DIR/rofi-search.sh" && -f "$SCRIPT_DIR/pathmind.rasi" ]]; then
  SRC_BIN="$SCRIPT_DIR/pathmind"
  SRC_MODELS="$SCRIPT_DIR/models"
  SRC_LAUNCHER="$SCRIPT_DIR/rofi-search.sh"
  SRC_THEME="$SCRIPT_DIR/pathmind.rasi"
# Source checkout layout: bin/pathmind + scripts/rofi-search.sh.
elif [[ -f "$SCRIPT_DIR/../bin/pathmind" && -d "$SCRIPT_DIR/../models" && -f "$SCRIPT_DIR/rofi-search.sh" && -f "$SCRIPT_DIR/pathmind.rasi" ]]; then
  ROOT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
  SRC_BIN="$ROOT_DIR/bin/pathmind"
  SRC_MODELS="$ROOT_DIR/models"
  SRC_LAUNCHER="$SCRIPT_DIR/rofi-search.sh"
  SRC_THEME="$SCRIPT_DIR/pathmind.rasi"
else
  echo "install.sh: cannot find the pathmind binary/models (run 'make linux' first, or run from the extracted release archive)" >&2
  exit 1
fi

PREFIX="${PREFIX:-$HOME/.local}"
BIN_DIR="${BIN_DIR:-$PREFIX/bin}"
MODEL_DIR="${MODEL_DIR:-$PREFIX/share/pathmind/models}"
CONFIG_DIR="${CONFIG_DIR:-${XDG_CONFIG_HOME:-$HOME/.config}}"

install -d "$BIN_DIR"
install -m 0755 "$SRC_BIN" "$BIN_DIR/pathmind"

install -d "$MODEL_DIR"
for f in "$SRC_MODELS"/*; do
  [[ -f "$f" ]] || continue
  install -m 0644 "$f" "$MODEL_DIR/$(basename -- "$f")"
done

echo "installed pathmind:"
echo "  binary: $BIN_DIR/pathmind"
echo "  models: $MODEL_DIR"

if [[ "$install_launcher" -eq 1 ]]; then
  install -d "$CONFIG_DIR/rofi"
  install -m 0755 "$SRC_LAUNCHER" "$BIN_DIR/pathmind-rofi"
  install -m 0644 "$SRC_THEME" "$CONFIG_DIR/rofi/pathmind.rasi"
  echo "  launcher: $BIN_DIR/pathmind-rofi"
  echo "  theme: $CONFIG_DIR/rofi/pathmind.rasi"
fi

case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *)
    echo
    echo "Note: $BIN_DIR is not in your PATH. Add it, for example:"
    echo "  export PATH=\"$BIN_DIR:\$PATH\""
    ;;
esac

echo
echo "Next steps:"
echo "  pathmind scan"
echo "  pathmind search \"invoice\""
if [[ "$install_launcher" -eq 1 ]]; then
  echo "  pathmind-rofi          # dmenu-style launcher (requires rofi/fuzzel/wofi/bemenu)"
fi
