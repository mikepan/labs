#!/usr/bin/env bash
set -euo pipefail

SANDBOX="${SANDBOX:-blender-arm64}"
WORKSPACE="${WORKSPACE:-/tmp/blender-sbx-workspace}"
BASE_TEMPLATE="${BASE_TEMPLATE:-eval-base-harness:latest}"
TEMPLATE="${TEMPLATE:-eval-base-blender:5.3-preview}"

if ! sbx ls | awk 'NR > 1 {print $1}' | grep -qx "$SANDBOX"; then
  mkdir -p "$WORKSPACE"
  sbx create --name "$SANDBOX" --template "$BASE_TEMPLATE" shell "$WORKSPACE"
fi

# Setup needs package mirrors, the Blender download, PyPI, and the MCP source.
# These rules are sandbox-scoped and removed again when the script exits.
ALLOW_OUTPUT="$(sbx policy allow network --sandbox "$SANDBOX" \
  "deb.debian.org,security.debian.org,dhi.io,download.blender.org,pypi.org,files.pythonhosted.org,projects.blender.org")"
RULE_IDS="$(printf '%s\n' "$ALLOW_OUTPUT" | sed -n 's/^Added rule \([^ ]*\) .*/\1/p')"
cleanup_policy() {
  for rule_id in $RULE_IDS; do
    sbx policy rm network --sandbox "$SANDBOX" --id "$rule_id" --force >/dev/null 2>&1 || true
  done
}
trap cleanup_policy EXIT

sbx exec "$SANDBOX" bash -s <<'REMOTE'
set -euo pipefail

sudo -n apt-get update
sudo -n apt-get install -y --no-install-recommends \
  ca-certificates curl git xz-utils zip unzip \
  libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libxkbcommon0 libsm6 libice6 \
  libgl1 libegl1 libglx-mesa0 libgl1-mesa-dri libegl-mesa0 libvulkan1 mesa-vulkan-drivers \
  libgomp1 libpulse0 libasound2t64 libsndfile1 libopenal1

cd /tmp
curl -fL --retry 3 -o blender-arm64.tar.xz \
  https://download.blender.org/preview/linux_arm64/blender-5.3.0-linux-arm64-preview-build-1.tar.xz
echo "bdd3fc1619d8668ee0dd9a515433ce53e4f032fe3196b469fdb54f973500646e  blender-arm64.tar.xz" | sha256sum -c -
sudo -n tar -xJf blender-arm64.tar.xz -C /opt
sudo -n rm -rf /opt/blender
sudo -n mv /opt/blender-5.3.0-linux-arm64-preview-build-1 /opt/blender
rm blender-arm64.tar.xz

if [[ ! -d /tmp/blender_mcp/.git ]]; then
  git clone https://projects.blender.org/lab/blender_mcp.git /tmp/blender_mcp
fi
git -C /tmp/blender_mcp checkout dbbf836ad4b1025f14a2b3b504c43903f39e0b04

cd /tmp/blender_mcp/addon
rm -f /tmp/blender_mcp_addon.zip
zip -qr /tmp/blender_mcp_addon.zip blender_mcp_addon
/opt/blender/blender --background --command extension install-file -r user_default -e /tmp/blender_mcp_addon.zip

if [[ ! -x /home/agent/mcp-venv/bin/blender-mcp ]]; then
  python3 -m venv /home/agent/mcp-venv
  /home/agent/mcp-venv/bin/pip install --no-cache-dir /tmp/blender_mcp/mcp
fi

sudo -n tee /usr/local/bin/blender-mcp-bridge >/dev/null <<'WRAPPER'
#!/usr/bin/env bash
set -euo pipefail
export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
export GALLIUM_DRIVER="${GALLIUM_DRIVER:-llvmpipe}"
exec /opt/blender/blender --background -noaudio --gpu-backend opengl --online-mode \
  --command blender_mcp --host 0.0.0.0 --port "${BLENDER_MCP_PORT:-9876}"
WRAPPER
sudo -n chmod 755 /usr/local/bin/blender-mcp-bridge
sudo -n ln -sf /opt/blender/blender /usr/local/bin/blender
sudo -n ln -sf /home/agent/mcp-venv/bin/blender-mcp /usr/local/bin/blender-mcp

rm -rf /tmp/blender_mcp /tmp/blender_mcp_addon.zip
/opt/blender/blender --version | head -1
REMOTE

sbx stop "$SANDBOX"
sbx template save "$SANDBOX" "$TEMPLATE"

echo "Template saved: $TEMPLATE"
