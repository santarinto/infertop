#!/usr/bin/env bash
# Install or roll back a local infertop checkout under versioned directories.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source_dir="${INFERTOP_SOURCE_DIR:-$(cd -- "$script_dir/.." && pwd)}"
base_dir="${INFERTOP_DATA_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/infertop}"
versions_dir="${INFERTOP_VERSIONS_DIR:-$base_dir/versions}"
current_link="${INFERTOP_CURRENT_LINK:-$base_dir/current}"
bin_dir="${INFERTOP_BIN_DIR:-$HOME/bin}"
bin_link="${INFERTOP_BIN_LINK:-$bin_dir/infertop}"
history_file="${INFERTOP_HISTORY_FILE:-$base_dir/history}"
keep="${INFERTOP_KEEP:-3}"
python_bin="${PYTHON:-python3}"

usage() {
    echo "Usage: $0 [--rollback|--help]" >&2
}

switch_current() {
    local target="$1"
    local tmp="$current_link.next.$$"
    mkdir -p "$(dirname -- "$current_link")"
    ln -sfn "$target" "$tmp"
    mv -Tf "$tmp" "$current_link"
}

update_bin_link() {
    local tmp="$bin_link.next.$$"
    mkdir -p "$(dirname -- "$bin_link")"
    ln -sfn "$current_link/bin/infertop" "$tmp"
    mv -Tf "$tmp" "$bin_link"
}

read_history() {
    [[ -f "$history_file" ]] || return 0
    while IFS= read -r line; do
        [[ -n "$line" ]] && printf '%s\n' "$line"
    done < "$history_file"
}

write_history() {
    local tmp="$history_file.next.$$"
    mkdir -p "$(dirname -- "$history_file")"
    printf '%s\n' "$@" > "$tmp"
    mv -Tf "$tmp" "$history_file"
}

case "${1:-}" in
    --help|-h)
        usage
        exit 0
        ;;
    --rollback)
        [[ $# -le 1 ]] || { usage; exit 2; }
        [[ -L "$current_link" ]] || { echo "infertop: no current version to roll back" >&2; exit 1; }
        current_name=$(basename -- "$(readlink -f -- "$current_link")")
        previous=""
        if [[ -f "$history_file" ]]; then
            seen_current=0
            while IFS= read -r entry; do
                if [[ "$entry" == "$current_name" ]]; then
                    seen_current=1
                    continue
                fi
                if (( seen_current )) && [[ -d "$versions_dir/$entry" ]]; then
                    previous="$entry"
                    break
                fi
            done < "$history_file"
            if [[ -z "$previous" ]]; then
                while IFS= read -r entry; do
                    if [[ "$entry" != "$current_name" && -d "$versions_dir/$entry" ]]; then
                        previous="$entry"
                        break
                    fi
                done < "$history_file"
            fi
        fi
        if [[ -z "$previous" ]]; then
            for candidate in "$versions_dir"/*; do
                [[ -d "$candidate" ]] || continue
                entry=$(basename -- "$candidate")
                [[ "$entry" == "$current_name" ]] && continue
                previous="$entry"
                break
            done
        fi
        [[ -n "$previous" ]] || { echo "infertop: no previous version available" >&2; exit 1; }
        switch_current "$versions_dir/$previous"
        update_bin_link
        history_tmp="$history_file.next.$$"
        { printf '%s\n' "$previous"; read_history | grep -vxF -- "$previous" || true; } > "$history_tmp"
        mv -Tf "$history_tmp" "$history_file"
        echo "rolled back to $previous"
        exit 0
        ;;
    "")
        ;;
    *)
        usage
        exit 2
        ;;
esac

[[ -f "$source_dir/pyproject.toml" ]] || {
    echo "infertop: $source_dir is not an infertop checkout" >&2
    exit 1
}
if ! [[ "$keep" =~ ^[0-9]+$ ]] || (( keep < 1 )); then
    keep=3
fi

version=$("$python_bin" - "$source_dir/src/infertop/__init__.py" <<'PY'
import re
import sys
text = open(sys.argv[1], encoding="utf-8").read()
match = re.search(r'__version__\s*=\s*["\']([^"\']+)', text)
print(match.group(1) if match else "0.0.0")
PY
)
if short_sha=$(git -C "$source_dir" rev-parse --short HEAD 2>/dev/null); then
    :
else
    short_sha="nogit"
fi
name="${version}-${short_sha}"
target="$versions_dir/$name"
mkdir -p "$versions_dir" "$bin_dir" "$(dirname -- "$history_file")"

if [[ ! -x "$target/bin/infertop" ]]; then
    build_dir="$versions_dir/.build-$name-$$"
    cleanup() {
        if [[ -n "${build_dir:-}" ]]; then
            rm -rf -- "$build_dir"
        fi
    }
    trap cleanup EXIT
    rm -rf -- "$build_dir"
    "$python_bin" -m venv "$build_dir"
    "$build_dir/bin/python" -m pip install --disable-pip-version-check "$source_dir"
    if [[ -d "$target" ]]; then
        rm -rf -- "$target"
    fi
    mv -- "$build_dir" "$target"
    build_dir=""
    trap - EXIT
fi

switch_current "$target"
update_bin_link

entries=("$name")
if [[ -f "$history_file" ]]; then
    while IFS= read -r entry; do
        if [[ -n "$entry" && "$entry" != "$name" ]]; then
            entries+=("$entry")
        fi
    done < "$history_file"
fi
kept=()
for entry in "${entries[@]}"; do
    (( ${#kept[@]} >= keep )) && break
    if [[ -d "$versions_dir/$entry" ]]; then
        kept+=("$entry")
    fi
done
write_history "${kept[@]}"
for dir in "$versions_dir"/*; do
    [[ -d "$dir" ]] || continue
    base_name=$(basename -- "$dir")
    [[ "$base_name" == .build-* ]] && continue
    found=0
    for entry in "${kept[@]}"; do
        if [[ "$base_name" == "$entry" ]]; then
            found=1
            break
        fi
    done
    if (( ! found )); then
        rm -rf -- "$dir"
    fi
done

echo "installed $name -> $current_link"
