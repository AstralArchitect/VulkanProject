#!/usr/bin/env bash
set -euo pipefail

# Provisionne (ou recrée) la distrobox "vulkan" avec support NVIDIA,
# les dépendances de build Meson/Vulkan, les wrappers LSP pour VS Code sur l'host,
# la config .vscode/settings.json et builddir/compile_commands.json.

CONTAINER_NAME="vulkan"
IMAGE_NAME="ubuntu:latest"
SDK_DIR="${VULKAN_SDK_DIR:-$HOME/VulkanSDK/1.4.363.1}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
LOCAL_BIN="$HOME/.local/bin"

RECREATE=0
RUN_MESON=1

usage() {
    cat <<EOF
Usage : $(basename "$0") [OPTIONS]

Options :
  --recreate    Supprime et recrée la distrobox '$CONTAINER_NAME' avec --nvidia
  --no-meson    Ne régénère pas builddir/compile_commands.json
  -h, --help    Affiche cette aide
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --recreate)
            RECREATE=1
            shift
            ;;
        --no-meson)
            RUN_MESON=0
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Option inconnue : $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ -n "${CONTAINER_ID:-}" ]]; then
    echo "Erreur : lance ce script depuis l'host (hors de la distrobox)." >&2
    exit 1
fi

if [[ ! -f "$SDK_DIR/setup-env.sh" ]]; then
    echo "Erreur : Vulkan SDK introuvable dans '$SDK_DIR' (setup-env.sh absent)." >&2
    exit 1
fi

echo "==> 1. Vérification / création du conteneur '$CONTAINER_NAME' (--nvidia)..."
if [[ "$RECREATE" -eq 1 ]]; then
    if podman container exists "$CONTAINER_NAME" >/dev/null 2>&1; then
        distrobox rm --force "$CONTAINER_NAME"
    fi
    distrobox create --name "$CONTAINER_NAME" --image "$IMAGE_NAME" --nvidia --yes
elif ! podman container exists "$CONTAINER_NAME" >/dev/null 2>&1; then
    distrobox create --name "$CONTAINER_NAME" --image "$IMAGE_NAME" --nvidia --yes
else
    echo "    Conteneur '$CONTAINER_NAME' déjà présent (utilise --recreate pour le recréer)."
fi

echo "==> 2. Installation des paquets de build et LSP dans '$CONTAINER_NAME'..."
distrobox enter "$CONTAINER_NAME" -- bash -c '
    set -euo pipefail
    sudo apt-get update
    sudo apt-get install -y \
        build-essential \
        cmake \
        meson \
        ninja-build \
        pkg-config \
        clangd \
        clang-format \
        git \
        libx11-dev \
        libxrandr-dev \
        libxinerama-dev \
        libxcursor-dev \
        libxi-dev \
        libxkbcommon-dev \
        nlohmann-json3-dev \
        libvulkan-dev

    # Fedora host mounts nvidia_icd.x86_64.json pointing to /usr/lib64/libGLX_nvidia.so.0,
    # while Ubuntu distrobox mounts the library in /usr/lib/x86_64-linux-gnu/.
    if [ -e /usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0 ] && [ ! -e /usr/lib64/libGLX_nvidia.so.0 ]; then
        sudo mkdir -p /usr/lib64
        sudo ln -sf /usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0 /usr/lib64/libGLX_nvidia.so.0
    fi
'

echo "==> 3. Configuration de ~/.bashrc pour charger le SDK dans '$CONTAINER_NAME'..."
BASHRC_LINE="if [ \"\$CONTAINER_ID\" = \"$CONTAINER_NAME\" ]; then source \"$SDK_DIR/setup-env.sh\"; fi"
if ! grep -Fq "$SDK_DIR/setup-env.sh" "$HOME/.bashrc" 2>/dev/null; then
    printf '\n%s\n' "$BASHRC_LINE" >> "$HOME/.bashrc"
    echo "    Ajouté à ~/.bashrc."
else
    echo "    Déjà présent dans ~/.bashrc."
fi

echo "==> 4. Création des liens / wrappers LSP vers l'host dans '$LOCAL_BIN'..."
mkdir -p "$LOCAL_BIN"

cat > "$LOCAL_BIN/clangd-vulkan" <<EOF
#!/usr/bin/env bash
exec distrobox enter $CONTAINER_NAME -- bash -c 'source "$SDK_DIR/setup-env.sh" "" >/dev/null && exec /usr/bin/clangd "\$@"' _ "\$@"
EOF
chmod +x "$LOCAL_BIN/clangd-vulkan"

cat > "$LOCAL_BIN/slangd-vulkan" <<EOF
#!/usr/bin/env bash
exec distrobox enter $CONTAINER_NAME -- bash -c 'source "$SDK_DIR/setup-env.sh" "" >/dev/null && exec "\$VULKAN_SDK/bin/slangd" "\$@"' _ "\$@"
EOF
chmod +x "$LOCAL_BIN/slangd-vulkan"

distrobox enter "$CONTAINER_NAME" -- bash -c "
    distrobox-export --bin /usr/bin/clang-format --export-path '$LOCAL_BIN' >/dev/null 2>&1 || true
"

echo "==> 5. Mise à jour de .vscode/settings.json..."
mkdir -p "$PROJECT_DIR/.vscode"
python3 - "$PROJECT_DIR/.vscode/settings.json" "$LOCAL_BIN" <<'PY'
import json
import os
import sys

settings_path, local_bin = sys.argv[1], sys.argv[2]
data = {}
if os.path.exists(settings_path):
    try:
        with open(settings_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError:
        data = {}

for obsolete_key in (
    "C_Cpp.default.compileCommands",
    "C_Cpp.default.configurationProvider",
    "cmake.sourceDirectory",
):
    data.pop(obsolete_key, None)

data["clangd.path"] = f"{local_bin}/clangd-vulkan"
data["clangd.arguments"] = [
    "--compile-commands-dir=builddir",
    "--query-driver=/usr/bin/g++,/usr/bin/clang++",
]
data["slang.slangdLocation"] = f"{local_bin}/slangd-vulkan"
data["C_Cpp.intelliSenseEngine"] = "disabled"
data["mesonbuild.configureOnOpen"] = False

with open(settings_path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4)
    f.write("\n")
PY

if [[ "$RUN_MESON" -eq 1 ]]; then
    echo "==> 6. Génération de builddir/compile_commands.json dans '$CONTAINER_NAME'..."
    distrobox enter "$CONTAINER_NAME" -- bash -c "
        set -eo pipefail
        export PATH=\"/usr/local/bin:/usr/bin:/bin:\$PATH\"
        source '$SDK_DIR/setup-env.sh' '' >/dev/null
        set -u
        cd '$PROJECT_DIR'
        rm -rf builddir
        /usr/bin/meson setup builddir
    "
fi

echo "✅ Terminé ! Tu peux recharger la fenêtre VS Code (Ctrl+Shift+P -> Developer: Reload Window)."
