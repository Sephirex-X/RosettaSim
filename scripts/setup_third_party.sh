#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
THIRD_PARTY_ROOT="${REPO_ROOT}/third_party"
WAYMAX_PATCH="${REPO_ROOT}/scripts/patches/waymax_compat.patch"

TRAJTOK_URL="https://github.com/Thinklab-SJTU/TrajTok.git"
TRAJTOK_COMMIT="7a9bb997d304d8fc604061c8137b1e109c618696"
SCENARIO_DREAMER_URL="https://github.com/princeton-computational-imaging/scenario-dreamer.git"
SCENARIO_DREAMER_COMMIT="675423469766bf2fd8a6b569ef1869a6f1e76993"
WAYMAX_URL="https://github.com/waymo-research/waymax.git"
WAYMAX_SOURCE_COMMIT="48b33d71aac20a22db7d25f2d3220596899d944a"

INSTALL_WAYMAX=false
for argument in "$@"; do
    case "${argument}" in
        --with-waymax)
            INSTALL_WAYMAX=true
            ;;
        --help|-h)
            cat <<'EOF'
Usage: bash scripts/setup_third_party.sh [--with-waymax]

Installs the required TrajTok and ScenarioDreamer checkouts. Waymax is
optional and is installed from the public Waymo repository only when
--with-waymax is provided.
EOF
            exit 0
            ;;
        *)
            printf 'Unknown argument: %s\n' "${argument}" >&2
            exit 2
            ;;
    esac
done

checkout_repo() {
    local name="$1"
    local url="$2"
    local commit="$3"
    local destination="${THIRD_PARTY_ROOT}/${name}"

    if [[ -d "${destination}/.git" ]]; then
        if [[ "$(git -C "${destination}" rev-parse HEAD)" == "${commit}" ]]; then
            printf '%s is ready at %s\n' "${name}" "${commit}"
            return
        fi
        printf 'Existing checkout has the wrong revision: %s\n' "${destination}" >&2
        printf 'Move it aside and rerun this script.\n' >&2
        exit 1
    fi
    if [[ -e "${destination}" ]]; then
        printf 'Existing path is not a managed checkout: %s\n' "${destination}" >&2
        exit 1
    fi

    git clone "${url}" "${destination}"
    git -C "${destination}" checkout --detach "${commit}"
}

checkout_waymax() {
    local destination="${THIRD_PARTY_ROOT}/waymax"
    local source_marker="${destination}/.source_commit"
    local patch_marker="${destination}/.rosettasim_patch_sha256"
    local install_marker="${destination}/.rosettasim_pip_install"
    local patch_sha256
    patch_sha256="$(sha256sum "${WAYMAX_PATCH}" | awk '{print $1}')"
    if [[ -f "${source_marker}" && -f "${patch_marker}" ]] \
        && [[ "$(<"${source_marker}")" == "${WAYMAX_SOURCE_COMMIT}" ]] \
        && [[ "$(<"${patch_marker}")" == "${patch_sha256}" ]]; then
        if [[ ! -f "${install_marker}" ]]; then
            python -m pip install --editable "${destination}"
            printf '%s\n' 'installed' > "${install_marker}"
        fi
        printf 'waymax is ready at %s\n' "${WAYMAX_SOURCE_COMMIT}"
        return
    fi
    if [[ -e "${destination}" ]]; then
        printf 'Existing Waymax snapshot is unmanaged or has the wrong revision: %s\n' "${destination}" >&2
        exit 1
    fi

    local temporary
    temporary="$(mktemp -d)"
    trap 'rm -rf "${temporary}"' RETURN
    git clone --filter=blob:none --no-checkout "${WAYMAX_URL}" "${temporary}/waymax"
    git -C "${temporary}/waymax" checkout --detach "${WAYMAX_SOURCE_COMMIT}"
    git -C "${temporary}/waymax" apply "${WAYMAX_PATCH}"
    mv "${temporary}/waymax" "${destination}"
    printf '%s\n' "${WAYMAX_SOURCE_COMMIT}" > "${source_marker}"
    printf '%s\n' "${patch_sha256}" > "${patch_marker}"
    python -m pip install --editable "${destination}"
    printf '%s\n' 'installed' > "${install_marker}"
    trap - RETURN
    rm -rf "${temporary}"
}

mkdir -p "${THIRD_PARTY_ROOT}"
checkout_repo trajtok "${TRAJTOK_URL}" "${TRAJTOK_COMMIT}"
checkout_repo scenario_dreamer "${SCENARIO_DREAMER_URL}" "${SCENARIO_DREAMER_COMMIT}"
if [[ "${INSTALL_WAYMAX}" == true ]]; then
    checkout_waymax
else
    printf '%s\n' 'Skipping optional Waymax. Use --with-waymax to install it.'
fi
