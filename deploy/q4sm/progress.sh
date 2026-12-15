# shellcheck shell=bash
# Source in bash on the run host. Only public stage IDs and numerical metrics.
q4sm_progress() {
    python3 -B -m infertop.writer.progress "$@"
}
export -f q4sm_progress
