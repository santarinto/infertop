#!/usr/bin/env bash
# q4sm adapter template: delegate scheduling unchanged. Only NEW jobs get the helper.
# Set Q4SM_GPU_RUNNER to the scheduler wrapper (for example ../gpu_run.sh).
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
: "${Q4SM_GPU_RUNNER:?set Q4SM_GPU_RUNNER to the scheduler wrapper path}"
case ${1:-} in
    status) shift; exec infertop --plain "$@" ;;
    watch) shift; exec infertop "$@" ;;
    start)
        (( $# >= 3 )) || { echo 'start RUN_ID COMMAND [ARGS...]' >&2; exit 2; }
        id=$2
        shift 2
        exec "$Q4SM_GPU_RUNNER" start "$id" bash -c '
            source "'"$here"'/progress.sh" || exit 2
            # The worker publishes final metadata after the writer exits.
            exec {beat}> >(python3 -B -m infertop.writer.progress --watch)
            "$@"
            rc=$?
            (printf "%d\n" "$rc" >&"$beat") || :
            exit "$rc"
        ' infertop "$@"
        ;;
    *) echo 'Usage: gpu_run.sh start RUN_ID COMMAND [ARGS...] | status [ID] | watch [ID]' >&2; exit 2 ;;
esac
