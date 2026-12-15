#!/usr/bin/env bash
set -eu
if [[ ${1:-} == --once ]]; then
    shift
    exec infertop --plain "$@"
fi
exec infertop "$@"
