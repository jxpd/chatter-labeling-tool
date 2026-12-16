#!/usr/bin/env bash
# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SOURCE_DIR="${PACKAGE_DIR}/src"
PACKAGE_INIT="${SOURCE_DIR}/labeling_tool/__init__.py"
SPEC_PATH="${SCRIPT_DIR}/labeling_tool.spec"
ARCH_CHECK_PATH="${SCRIPT_DIR}/check_macos_arch_deps.py"

APP_NAME="${LABEL_TOOL_APP_NAME:-LabelingTool}"
BUNDLE_ID="${LABEL_TOOL_BUNDLE_ID:-org.labelingtool.app}"
INCLUDE_ML="${LABEL_TOOL_BUILD_INCLUDE_ML:-1}"
BUILD_DMG=1
ICON_PATH="${LABEL_TOOL_BUILD_ICON:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TARGET_ARCH="${LABEL_TOOL_BUILD_TARGET_ARCH:-auto}"
PYTHON_EXPLICIT=0
NO_ARGS=0

if [[ $# -eq 0 ]]; then
    NO_ARGS=1
fi

usage() {
    cat >&2 <<EOF
Usage: build_macos.sh [--core|--with-ml] [--no-dmg] [--icon PATH] [--python PYTHON] [--arch ARCH]

ARCH:
  auto        Use the current Python process architecture
  native      Use the native host architecture
  arm64       Build for Apple Silicon
  x86_64      Build for Intel Macs through Rosetta when available
  universal2  Combine arm64 and x86_64 when dependencies support both

Without arguments, the script presents the architectures detected on this host.
EOF
}

normalize_arch() {
    local arch="$1"
    case "${arch}" in
        amd64|AMD64|x64) echo "x86_64" ;;
        aarch64|arm64e) echo "arm64" ;;
        *) echo "${arch}" ;;
    esac
}

host_arch() {
    normalize_arch "$(uname -m)"
}

add_python_candidate() {
    local candidate="${1:-}"
    [[ -n "${candidate}" ]] || return 0

    if [[ "${candidate}" != */* ]]; then
        candidate="$(command -v "${candidate}" 2>/dev/null || true)"
    fi

    [[ -n "${candidate}" && -x "${candidate}" ]] || return 0

    local existing
    for existing in "${PYTHON_CANDIDATES[@]:-}"; do
        [[ "${existing}" == "${candidate}" ]] && return 0
    done
    PYTHON_CANDIDATES+=("${candidate}")
}

discover_python_candidates() {
    PYTHON_CANDIDATES=()

    if [[ "${PYTHON_EXPLICIT}" == "1" ]]; then
        add_python_candidate "${PYTHON_BIN}"
    fi

    add_python_candidate "${PACKAGE_DIR}/.venv-macos-x86_64/bin/python3"
    add_python_candidate "${PACKAGE_DIR}/.venv-macos-x86_64/bin/python"
    add_python_candidate "${PACKAGE_DIR}/.venv-macos-arm64/bin/python3"
    add_python_candidate "${PACKAGE_DIR}/.venv-macos-arm64/bin/python"
    add_python_candidate "${PACKAGE_DIR}/.venv/bin/python3"
    add_python_candidate "${PACKAGE_DIR}/.venv/bin/python"

    if [[ "${PYTHON_EXPLICIT}" != "1" ]]; then
        add_python_candidate "${PYTHON_BIN}"
    fi

    local found_python
    while IFS= read -r found_python; do
        add_python_candidate "${found_python}"
    done < <(type -P -a python3 2>/dev/null || true)

    local framework_python
    for framework_python in /Library/Frameworks/Python.framework/Versions/*/bin/python3; do
        add_python_candidate "${framework_python}"
    done

    add_python_candidate "/usr/local/bin/python3"
    add_python_candidate "/opt/homebrew/bin/python3"
    add_python_candidate "/usr/bin/python3"
}

python_runs_as_arch() {
    local python_bin="$1"
    local arch_name="$2"

    arch "-${arch_name}" "${python_bin}" - <<'PY' >/dev/null 2>&1
import platform
PY
}

python_has_pyinstaller() {
    local python_bin="$1"
    local arch_name="$2"

    arch "-${arch_name}" "${python_bin}" - <<'PY' >/dev/null 2>&1
import PyInstaller
PY
}

python_summary_for_arch() {
    local python_bin="$1"
    local arch_name="$2"

    arch "-${arch_name}" "${python_bin}" - <<'PY' 2>/dev/null
import platform
import sys
print(f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}, process: {platform.machine()}")
PY
}

find_python_for_arch() {
    local arch_name="$1"
    local candidate

    discover_python_candidates

    for candidate in "${PYTHON_CANDIDATES[@]}"; do
        if python_runs_as_arch "${candidate}" "${arch_name}" && python_has_pyinstaller "${candidate}" "${arch_name}"; then
            echo "${candidate}"
            return 0
        fi
    done

    for candidate in "${PYTHON_CANDIDATES[@]}"; do
        if python_runs_as_arch "${candidate}" "${arch_name}"; then
            echo "${candidate}"
            return 0
        fi
    done

    return 1
}

find_python_for_universal2() {
    local candidate

    discover_python_candidates

    for candidate in "${PYTHON_CANDIDATES[@]}"; do
        if python_runs_as_arch "${candidate}" "arm64" \
            && python_runs_as_arch "${candidate}" "x86_64" \
            && python_has_pyinstaller "${candidate}" "arm64"; then
            echo "${candidate}"
            return 0
        fi
    done

    for candidate in "${PYTHON_CANDIDATES[@]}"; do
        if python_runs_as_arch "${candidate}" "arm64" \
            && python_runs_as_arch "${candidate}" "x86_64"; then
            echo "${candidate}"
            return 0
        fi
    done

    return 1
}

add_arch_option() {
    local arch_name="$1"
    local python_bin="$2"
    local label="$3"

    [[ -n "${python_bin}" ]] || return 0

    local existing_arch
    for existing_arch in "${ARCH_OPTIONS[@]:-}"; do
        [[ "${existing_arch}" == "${arch_name}" ]] && return 0
    done

    ARCH_OPTIONS+=("${arch_name}")
    PYTHON_OPTIONS+=("${python_bin}")
    LABEL_OPTIONS+=("${label}")
}

interactive_arch_selection() {
    if [[ ! -t 0 || ! -t 1 ]]; then
        echo "No arguments were supplied and no interactive terminal is available." >&2
        echo "Specify an architecture, for example --arch arm64 or --arch x86_64." >&2
        exit 1
    fi

    ARCH_OPTIONS=()
    PYTHON_OPTIONS=()
    LABEL_OPTIONS=()

    local native_arch
    native_arch="$(host_arch)"

    local native_python
    native_python="$(find_python_for_arch "${native_arch}" || true)"
    add_arch_option "${native_arch}" "${native_python}" "${native_arch} (native host architecture)"

    local arm_python
    arm_python="$(find_python_for_arch "arm64" || true)"
    if [[ "${native_arch}" != "arm64" || "${arm_python}" != "${native_python}" ]]; then
        add_arch_option "arm64" "${arm_python}" "arm64 (Apple Silicon)"
    fi

    local intel_python
    intel_python="$(find_python_for_arch "x86_64" || true)"
    add_arch_option "x86_64" "${intel_python}" "x86_64 (Intel Mac, Rosetta)"

    local universal_python
    universal_python="$(find_python_for_universal2 || true)"
    add_arch_option "universal2" "${universal_python}" "universal2 (arm64 + x86_64)"

    if [[ "${#ARCH_OPTIONS[@]}" -eq 0 ]]; then
        echo "No suitable Python architecture was found on this host." >&2
        echo "Install a compatible Python and the build dependencies." >&2
        exit 1
    fi

    echo
    echo "Available macOS build architectures on this host:"
    echo

    local i
    for i in "${!ARCH_OPTIONS[@]}"; do
        local number=$((i + 1))
        local selected_arch="${ARCH_OPTIONS[$i]}"
        local selected_python="${PYTHON_OPTIONS[$i]}"
        local pyinstaller_note="PyInstaller not installed"

        if [[ "${selected_arch}" == "universal2" ]]; then
            if python_has_pyinstaller "${selected_python}" "arm64"; then
                pyinstaller_note="PyInstaller installed"
            fi
            printf "  %d) %s\n" "${number}" "${LABEL_OPTIONS[$i]}"
            printf "     Python: %s\n" "${selected_python}"
            printf "     Note: %s; every binary wheel must contain both slices.\n" "${pyinstaller_note}"
        else
            if python_has_pyinstaller "${selected_python}" "${selected_arch}"; then
                pyinstaller_note="PyInstaller installed"
            fi
            printf "  %d) %s\n" "${number}" "${LABEL_OPTIONS[$i]}"
            printf "     Python: %s\n" "${selected_python}"
            printf "     %s; %s\n" "$(python_summary_for_arch "${selected_python}" "${selected_arch}")" "${pyinstaller_note}"
        fi
    done

    echo
    read -r -p "Selection [1-${#ARCH_OPTIONS[@]}]: " selection

    if ! [[ "${selection}" =~ ^[0-9]+$ ]] \
        || (( selection < 1 || selection > ${#ARCH_OPTIONS[@]} )); then
        echo "Invalid selection: ${selection}" >&2
        exit 1
    fi

    local idx=$((selection - 1))
    TARGET_ARCH="${ARCH_OPTIONS[$idx]}"
    PYTHON_BIN="${PYTHON_OPTIONS[$idx]}"

    echo
    echo "Build selection: ${LABEL_OPTIONS[$idx]}"
    echo "Python: ${PYTHON_BIN}"
    echo
}

configure_python_launch() {
    local normalized_target
    normalized_target="$(normalize_arch "${TARGET_ARCH}")"

    if [[ "${normalized_target}" == "native" ]]; then
        normalized_target="$(host_arch)"
    fi

    case "${normalized_target}" in
        auto)
            PYTHON_LAUNCH=("${PYTHON_BIN}")
            TARGET_ARCH=""
            return 0
            ;;
        arm64|x86_64)
            if [[ "${PYTHON_EXPLICIT}" != "1" ]]; then
                local auto_python
                auto_python="$(find_python_for_arch "${normalized_target}" || true)"
                if [[ -n "${auto_python}" ]]; then
                    PYTHON_BIN="${auto_python}"
                elif ! python_runs_as_arch "${PYTHON_BIN}" "${normalized_target}"; then
                    echo "No Python installation was found for ${normalized_target}." >&2
                    exit 1
                fi
            elif ! python_runs_as_arch "${PYTHON_BIN}" "${normalized_target}"; then
                    echo "Python cannot run as ${normalized_target}: ${PYTHON_BIN}" >&2
                    exit 1
            fi
            PYTHON_LAUNCH=(arch "-${normalized_target}" "${PYTHON_BIN}")
            TARGET_ARCH="${normalized_target}"
            return 0
            ;;
        universal2)
            if ! python_runs_as_arch "${PYTHON_BIN}" "arm64" \
                || ! python_runs_as_arch "${PYTHON_BIN}" "x86_64"; then
                if [[ "${PYTHON_EXPLICIT}" == "1" ]]; then
                    echo "Python does not support universal2: ${PYTHON_BIN}" >&2
                    exit 1
                fi
                local universal_python
                universal_python="$(find_python_for_universal2 || true)"
                if [[ -z "${universal_python}" ]]; then
                    echo "No universal2-capable Python installation was found." >&2
                    exit 1
                fi
                PYTHON_BIN="${universal_python}"
            fi
            PYTHON_LAUNCH=("${PYTHON_BIN}")
            TARGET_ARCH="universal2"
            return 0
            ;;
        *)
            echo "Invalid architecture: ${TARGET_ARCH}" >&2
            usage
            exit 1
            ;;
    esac
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --core)
            INCLUDE_ML=0
            shift
            ;;
        --with-ml)
            INCLUDE_ML=1
            shift
            ;;
        --no-dmg)
            BUILD_DMG=0
            shift
            ;;
        --icon)
            ICON_PATH="${2:-}"
            shift 2
            ;;
        --python)
            PYTHON_BIN="${2:-python3}"
            PYTHON_EXPLICIT=1
            shift 2
            ;;
        --arch|--target-arch)
            TARGET_ARCH="${2:-auto}"
            shift 2
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage
            exit 1
            ;;
    esac
done

if [[ "${NO_ARGS}" == "1" ]]; then
    interactive_arch_selection
fi

configure_python_launch

export PYTHONPATH="${SOURCE_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

VERSION="$("${PYTHON_LAUNCH[@]}" - <<PY
from pathlib import Path
package_init = Path(r"${PACKAGE_INIT}")
namespace = {}
exec(package_init.read_text(encoding="utf-8"), namespace)
print(namespace.get("__version__", "0.0.0"))
PY
)"
ARTIFACT_VERSION="$("${PYTHON_LAUNCH[@]}" - <<PY
version = "${VERSION}"
year, month, day, sequence = (int(part) for part in version.split("."))
print(f"{year:04d}-{month:02d}-{day:02d}.{sequence:02d}")
PY
)"
ARCH_LABEL="${TARGET_ARCH}"
if [[ -z "${ARCH_LABEL}" ]]; then
    ARCH_LABEL="$("${PYTHON_LAUNCH[@]}" - <<'PY'
import platform
print(platform.machine() or "unknown")
PY
)"
fi

DIST_DIR="${SCRIPT_DIR}/dist/macos"
WORK_DIR="${SCRIPT_DIR}/build/macos"
APP_PATH="${DIST_DIR}/${APP_NAME}.app"
DMG_PATH="${DIST_DIR}/${APP_NAME}_${ARTIFACT_VERSION}_macos-${ARCH_LABEL}.dmg"

mkdir -p "${DIST_DIR}" "${WORK_DIR}"

export LABEL_TOOL_APP_NAME="${APP_NAME}"
export LABEL_TOOL_BUNDLE_ID="${BUNDLE_ID}"
export LABEL_TOOL_BUILD_INCLUDE_ML="${INCLUDE_ML}"
export LABEL_TOOL_BUILD_ICON="${ICON_PATH}"
export LABEL_TOOL_BUILD_TARGET_ARCH="${TARGET_ARCH}"

echo "Starting PyInstaller for architecture: ${TARGET_ARCH:-auto}"
echo "Python command: ${PYTHON_LAUNCH[*]}"

if ! "${PYTHON_LAUNCH[@]}" - <<'PY' >/dev/null 2>&1
import PyInstaller
PY
then
    echo "PyInstaller is not installed for this Python interpreter." >&2
    echo "Run 'uv sync --locked' in the project directory and select that interpreter with --python." >&2
    exit 1
fi

ARCH_CHECK_ARGS=(--arch "${TARGET_ARCH:-auto}")
if [[ "${INCLUDE_ML}" == "1" ]]; then
    ARCH_CHECK_ARGS+=(--with-ml)
fi

echo "Checking Python packages and binary architectures ..."
"${PYTHON_LAUNCH[@]}" "${ARCH_CHECK_PATH}" "${ARCH_CHECK_ARGS[@]}"

"${PYTHON_LAUNCH[@]}" -m PyInstaller \
    --noconfirm \
    --clean \
    --distpath "${DIST_DIR}" \
    --workpath "${WORK_DIR}" \
    "${SPEC_PATH}"

echo "PyInstaller build complete: ${APP_PATH}"

if [[ "${BUILD_DMG}" != "1" ]]; then
    exit 0
fi

STAGING_DIR="${WORK_DIR}/dmg_root"
rm -rf "${STAGING_DIR}"
mkdir -p "${STAGING_DIR}"
cp -R "${APP_PATH}" "${STAGING_DIR}/"
rm -f "${DMG_PATH}"

hdiutil create \
    -volname "${APP_NAME}" \
    -srcfolder "${STAGING_DIR}" \
    -ov \
    -format UDZO \
    "${DMG_PATH}"

echo "DMG created: ${DMG_PATH}"
