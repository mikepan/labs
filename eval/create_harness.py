#!/usr/bin/env python3
"""
create_harness.py - Build and configure the evaluation agent sandbox on macOS using Docker Sandboxes (sbx).

Reads harnesses.json, provisions an isolated sandbox, installs all specified agent harnesses
(such as Pi and OpenCode CLI) and Blender, validates installations, records detected versions
into harnesses.json, and saves a reusable template snapshot.

Usage:
    python3 eval/create_harness.py
"""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from eval.common import setup_logger, run_cmd, load_harnesses_config
from eval.config import (
    DEFAULT_BUILDER_SANDBOX_NAME,
    DEFAULT_TEMPLATE_TAG,
    HARNESSES_CONFIG_FILE,
)
from eval.sandbox import SandboxClient

logger = setup_logger("create_harness")


def ensure_sbx_policy() -> None:
    """Ensure global network policy is initialized in sbx."""
    res = run_cmd("sbx", "policy", "init", "allow-all")
    if res.returncode == 0 and res.stdout.strip():
        logger.debug("[sbx policy] %s", res.stdout.strip())


def allow_builder_network(sandbox_name: str) -> None:
    """Allow the ephemeral builder sandbox to reach package registries."""
    res = run_cmd("sbx", "policy", "allow", "network", "--sandbox", sandbox_name, "**")
    if res.returncode != 0:
        logger.warning("Could not allow builder network access: %s", res.stderr.strip() or res.stdout.strip())


def remove_builder_network(sandbox_name: str) -> None:
    """Remove the builder's temporary network rule."""
    run_cmd(
        "sbx", "policy", "rm", "network", "--sandbox", sandbox_name,
        "--resource", "**", "--force",
    )


def save_harness_config(config: dict[str, Any], config_path: str = HARNESSES_CONFIG_FILE) -> None:
    """Write updated configuration back to JSON file."""
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)
        f.write("\n")
    logger.info("Updated %s with detected harness versions.", config_path)



def install_harness(
    sandbox: SandboxClient,
    harness_name: str,
    harness_info: dict[str, Any],
) -> str | None:
    """Install a specific harness in the sandbox and return its detected version."""
    norm_name = harness_name.lower().strip()
    logger.info("Installing harness: %s", harness_name)

    install_cmd = harness_info.get("install_cmd")
    version_cmd = harness_info.get("version_cmd")

    if not install_cmd:
        if "pi" in norm_name:
            install_cmd = "curl -fsSL https://pi.dev/install.sh | bash"
            version_cmd = "export PATH=$HOME/.local/bin:$HOME/.pi/agent/bin:/usr/local/bin:$PATH; pi --version"
        elif "opencode" in norm_name:
            install_cmd = (
                "curl -fsSL https://opencode.ai/install | bash && "
                "mkdir -p ~/.local/bin && ln -sf ~/.opencode/bin/opencode ~/.local/bin/opencode 2>/dev/null || true"
            )
            version_cmd = "export PATH=$HOME/.opencode/bin:$HOME/.local/bin:$PATH; opencode --version | sed -E 's/^opencode v//'"
        elif "freehand" in norm_name:
            install_cmd = (
                "sudo mkdir -p /opt/freehand && "
                "sudo python3 -m venv /opt/freehand/venv && "
                "sudo /opt/freehand/venv/bin/pip install --quiet freehand-ai && "
                "sudo ln -sf /opt/freehand/venv/bin/freehand /usr/local/bin/freehand"
            )
            version_cmd = "/opt/freehand/venv/bin/python -c 'import freehand; print(freehand.__version__)'"
        else:
            logger.warning("Unknown harness '%s' with no install_cmd specified. Skipping.", harness_name)
            return None

    if not version_cmd:
        version_cmd = f"export PATH=$HOME/.pi/agent/bin:$HOME/.pi/bin:$HOME/.opencode/bin:$HOME/.local/bin:/usr/local/bin:$PATH; {norm_name} --version"

    logger.debug("Executing install command: %s", install_cmd)
    code, stdout, stderr = sandbox.exec(install_cmd)
    if code != 0:
        logger.error("Error installing %s (code %d):\n%s\n%s", harness_name, code, stderr, stdout)
        return None

    if stdout:
        logger.debug("[install output] %s", stdout)

    logger.debug("Checking version via: %s", version_cmd)
    code, v_stdout, v_stderr = sandbox.exec(version_cmd)
    if code == 0 and v_stdout:
        version_str = v_stdout.splitlines()[-1].strip()
        logger.info("✓ %s successfully installed! Detected version: %s", harness_name, version_str)
        return version_str
    else:
        logger.warning("Could not determine version for %s: %s %s", harness_name, v_stderr, v_stdout)
        return None


def save_as_template(sandbox: SandboxClient, template_tag: str) -> bool:
    """Snapshot the sandbox image and save it as a reusable template."""
    logger.info("Stopping sandbox '%s' before snapshotting...", sandbox.name)
    sandbox.stop()

    logger.info("Saving sandbox '%s' snapshot to template tag '%s'...", sandbox.name, template_tag)
    res = subprocess.run(
        ["sbx", "template", "save", sandbox.name, template_tag],
        input="y\n",
        capture_output=True,
        text=True,
    )
    if res.returncode == 0:
        logger.info("✓ Successfully saved template: %s", template_tag)
        return True
    logger.warning("Failed to save template '%s': %s\n%s", template_tag, res.stderr, res.stdout)
    return False


def install_evaluation_dependencies(sandbox: SandboxClient) -> None:
    """Install core evaluation dependencies (git, python3, nodejs, openjdk, ktlint, langdetect, html5lib, etc.)."""
    logger.info("Installing base evaluation dependencies (git, python, nodejs, openjdk, ktlint, langdetect, etc.)...")

    setup_script = """
    set -e
    export DEBIAN_FRONTEND=noninteractive
    sudo apt-get update -qq && sudo apt-get install -y -qq git python3 python3-venv curl jq openjdk-21-jre-headless

    # Pi requires Node.js >= 22.19.0; Debian's nodejs package is too old.
    case "$(uname -m)" in
        aarch64) node_arch=linux-arm64 ;;
        x86_64)  node_arch=linux-x64 ;;
        *) echo "Unsupported architecture: $(uname -m)" >&2; exit 1 ;;
    esac
    node_version=v22.23.5
    curl -fsSL "https://nodejs.org/dist/${node_version}/node-${node_version}-${node_arch}.tar.gz" -o /tmp/node.tar.gz
    sudo tar -xzf /tmp/node.tar.gz -C /usr/local --strip-components=1
    rm -f /tmp/node.tar.gz
    node --version && npm --version

    # Install ktlint
    if ! command -v ktlint > /dev/null 2>&1; then
        sudo curl -sSL https://github.com/pinterest/ktlint/releases/download/1.5.0/ktlint -o /usr/local/bin/ktlint
        sudo chmod a+x /usr/local/bin/ktlint
    fi

    # Install uv and use it to install Python evaluation packages
    if ! command -v uv > /dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$PATH"
    fi
    sudo env "PATH=$PATH" uv pip install --system --break-system-packages --quiet langdetect html5lib beautifulsoup4 pillow numpy
    """

    code, stdout, stderr = sandbox.exec(setup_script)
    if code != 0:
        raise RuntimeError(f"Base evaluation dependency install failed (code {code}):\n{stderr}\n{stdout}")
    logger.info("✓ System evaluation tools, OpenJDK, ktlint, and Python packages installed.")

    # Validation
    val_cmd = 'git --version && python3 --version && java -version && ktlint --version && python3 -c "import langdetect, html5lib, PIL, numpy; print(\'✓ Evaluation Python modules validated (langdetect, html5lib, pillow, numpy).\')"'
    code, v_out, _ = sandbox.exec(val_cmd)
    if code != 0:
        raise RuntimeError(f"Base evaluation dependencies failed validation:\n{v_out}")
    for line in v_out.splitlines():
        logger.debug("Validation: %s", line)


def install_blender(sandbox: SandboxClient) -> None:
    """Install Blender 5.3 and the Blender MCP bridge into the base image."""
    logger.info("Installing Blender 5.3 and the Blender MCP bridge...")
    script = Path(__file__).resolve().parent / "blender" / "install.sh"
    if not sandbox.write_file("/tmp/install_blender.sh", script.read_text(encoding="utf-8")):
        raise RuntimeError("Could not upload the Blender install script")
    code, stdout, stderr = sandbox.exec("bash /tmp/install_blender.sh")
    if code != 0:
        raise RuntimeError(f"Blender install failed (code {code}):\n{stderr}\n{stdout}")
    version = stdout.splitlines()[-1].strip() if stdout else "unknown"
    logger.info("✓ Blender 5.3 and Blender MCP installed: %s", version)
    sandbox.exec("rm -f /tmp/install_blender.sh")


def main():
    ensure_sbx_policy()

    harnesses = load_harnesses_config()
    logger.info("Loaded %d harness(es) from %s:", len(harnesses), HARNESSES_CONFIG_FILE)
    for h in harnesses:
        logger.info("  - %s", h)

    # Create fresh builder sandbox with ephemeral empty workspace
    tmp_ws = tempfile.mkdtemp(prefix="sbx_builder_ws_")
    sandbox = SandboxClient(name=DEFAULT_BUILDER_SANDBOX_NAME)
    sandbox.remove()

    logger.info("Creating sandbox '%s' with isolated workspace: %s...", sandbox.name, tmp_ws)
    create_res = subprocess.run(
        ["sbx", "create", "--name", sandbox.name, "shell", tmp_ws],
        capture_output=True,
        text=True,
    )
    if create_res.returncode != 0:
        logger.error("Error creating sandbox:\n%s\n%s", create_res.stderr, create_res.stdout)
        shutil.rmtree(tmp_ws, ignore_errors=True)
        sys.exit(1)
    logger.info("✓ Sandbox '%s' created.", sandbox.name)
    allow_builder_network(sandbox.name)

    try:
        # 1. Install base evaluation dependencies
        install_evaluation_dependencies(sandbox)

        # 2. Install Blender and its MCP bridge
        install_blender(sandbox)

        # 3. Install each agent harness
        updated = False
        for h_name, h_info in harnesses.items():
            v = install_harness(sandbox, h_name, h_info)
            if v:
                h_info["version"] = v
                updated = True

        # 4. Save template snapshot
        save_as_template(sandbox, DEFAULT_TEMPLATE_TAG)

        # Save updated versions to JSON
        if updated:
            save_harness_config(harnesses)
    finally:
        # Always cleanup builder container and temp workspace
        remove_builder_network(sandbox.name)
        sandbox.remove()
        shutil.rmtree(tmp_ws, ignore_errors=True)

    logger.info("HARNESS CONFIGURATION COMPLETE. Base template ready: %s", DEFAULT_TEMPLATE_TAG)


if __name__ == "__main__":
    main()
