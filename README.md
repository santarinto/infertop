# infertop

`infertop` is an htop-style TUI and CLI for monitoring long LLM inference benchmark runs and keeping a history of their measurements.

It watches a directory of run folders, shows live progress (`RUN / STAGE / STEP`, counters, ETA, GPU, engine log tail, live decode/prefill rates, planned matrix cells), and stores completed runs in SQLite so decode, prefill and speculative-acceptance numbers can be compared across models, quants, PLE variants, prompts and batching modes.

![infertop TUI screenshot placeholder](docs/screenshot.png)

> The screenshot placeholder is intentional; a real terminal capture will be added before the first release.

## Read-only guarantees

The monitor is strictly an observer:

- It never starts, stops, signals, locks or modifies a run. It does not import or execute run scripts.
- Files are opened with `O_RDONLY | O_NOFOLLOW | O_NONBLOCK`, checked to be regular files, and bounded reads/tails are used for large logs.
- Stage commands and arbitrary log text are sanitized before display; tail/projection lines are truncated and the current process command line has absolute paths reduced to basenames.
- The only subprocess used by the core is a fixed, read-only `nvidia-smi --query-gpu=...` call. `--no-gpu` disables it.
- The only network operation is the optional SSH transport configured by the user (`--ssh-host` / `ssh.host`); no data is sent anywhere else.
- History and q4opt writes (`infertop ingest`, `infertop import-q4opt`) only touch the configured storage database (SQLite or PostgreSQL). The optional progress writer (`python -m infertop.writer.progress`) is separate and opt-in for new jobs. The q4opt importer reads its source tree strictly read-only.

## Installation

`infertop` has no runtime dependencies outside the Python standard library (Python 3.11+).

```bash
pip install .
# optional PostgreSQL backend:
pip install ".[postgres]"
# or, for development (ruff + mypy):
pip install -e ".[dev]"
```

With `uv`:

```bash
uv pip install .
# development
uv pip install -e ".[dev]"
```

This installs the `infertop` console script and also enables `python -m infertop`. The optional `postgres` extra adds `psycopg[binary]` 3 (with libpq support for `pg_service.conf`) for the PostgreSQL history backend; SQLite remains the dependency-free default.

### Versioned local install

`deploy/install-local.sh` installs the current checkout as an immutable version under `~/.local/share/infertop/versions/<version>-<shortsha>/`, each with its own `python3 -m venv` and a regular (non-editable) `pip install .`:

```bash
./deploy/install-local.sh
which infertop
infertop --version
```

It atomically switches the `~/.local/share/infertop/current` symlink to the new version, points `~/bin/infertop` at `current/bin/infertop`, keeps the last `3` versions and removes older ones. To switch back to the previous version:

```bash
./deploy/install-local.sh --rollback
```

Defaults can be overridden with environment variables: `INFERTOP_SOURCE_DIR` (checkout to install, default repo root), `INFERTOP_DATA_DIR` (base data directory), `INFERTOP_VERSIONS_DIR`, `INFERTOP_CURRENT_LINK`, `INFERTOP_BIN_DIR`, `INFERTOP_BIN_LINK`, `INFERTOP_HISTORY_FILE`, `INFERTOP_KEEP` (default `3`), `INFERTOP_EXTRAS` (for example `postgres` to install `infertop[postgres]`), `INFERTOP_FORCE=1` (rebuild an already installed version) and `PYTHON` (Python interpreter used to create the venv). Reinstalling an already installed `<version>-<sha>` reuses that directory unless `INFERTOP_FORCE=1` is set.

## Quick start

Point the tool at a runs directory (a directory whose immediate children are run directories containing `meta.json`):

```bash
infertop --root ~/runs
infertop --root ~/runs --history --plain
infertop --root ~/runs --quality --plain
infertop ingest --root ~/runs --db ~/history.db
```

Or put the same values in `~/.config/infertop/config.toml` (see [Configuration](#configuration)).

## Modes

| Mode | Description |
|---|---|
| `infertop [RUN_ID]` | Live curses TUI. Without `RUN_ID` it follows the newest run. |
| `infertop --plain [RUN_ID]` | One plain-text snapshot (or a stream with `--follow`). |
| `infertop --json [RUN_ID]` | One JSON object describing the current snapshot. |
| `infertop --jsonl --follow [RUN_ID]` | JSON change stream (`snapshot`, `change`, `heartbeat`). |
| `infertop --history [--summary\|--detailed]` | History screen / table. Summary is the default. |
| `infertop --quality` | Accuracy (`eval`) table with per-dataset deltas and confidence intervals. |
| `infertop --history --json` | Machine-readable history snapshot (schema versioned in `history`). |
| `infertop ingest [RUN_ID] [--backfill]` | Archive finished runs into SQLite. `--backfill` re-reads everything and refreshes legacy/summary imports. |
| `infertop ingest --gate-b RUN_ID` | Import accuracy JSON artifacts from a run as an `eval` record. |
| `infertop ingest --manual JSON` | Record documented measurements without a raw run directory. |
| `infertop import-q4opt [--q4opt-dir PATH]` | Idempotently import nightly q4opt panel benchmarks from the read-only source tree (default: `<root>/q4opt`). |
| `infertop --q4opt` | q4opt summary screen sorted by decode (also `--plain`, `--json`; TUI page `6`). |
| `infertop hw init\|put\|import-tsv\|import-json\|query\|export` | Structured hardware microbenchmark facts (`hw_facts`) in PostgreSQL. |

The history screen uses one header line (`infertop · History · Summary` plus labelled state such as `Protocol: panel-engine_rc5-v1 · PLE: IQ4_NL · Filter: all quants`), a quant tree (`├─`/`└─`, ASCII `|-`/`` `- `` fallback) with the quant name only on the first bucket row, and an inverted status bar with highlighted contextual keys (only keys active on the current screen and summary/detailed mode are shown, e.g. `? Help`, `v View`, `t Protocol`, `e PLE` in summary). Summary merges imported q4opt panel results by default (`panel-engine_rc5-v1`), keeps START/NOW/Δ% isolated per protocol, shows VRAM when recorded (`experts in VRAM % · expert VRAM GiB`), and marks reduced-protocol rows with `~`; panel rows with one run show `START = NOW` and `Δ% = 0.0%`, and q4opt rows have no PLE field and are never hidden by the PLE filter. Use `t` in the TUI or `--summary-protocol NAME` to switch protocols. Model groups have a short model caption (`base model`, `fine-tune`, `via Maya`), a family line (`UD · Unsloth Dynamic`, `CYBER · sergiogmn`, `Maya · Maya-S24 / Maya-XS`, etc.), then the quant rows; Qwen4-35B-A3B also lists unmeasured `Q4_K_M`/`Q8_0` base placeholders with dashes. `COMPARISON` shows `decode / prefill` for llama.cpp, Strata and Maya on the same quant (decode prefers MTP/spec, else nospec; prefill is nospec) with `·` where no measurement exists. The reference row (the profile reference quant on `1gpu`, `PANEL`, current PLE) is marked `★` (ASCII `*`) and highlighted across the full table width with the soft `reference_bg` surface plus accent name; 16-color terminals use bold and `NO_COLOR` keeps bold + `★`. On narrow windows status-bar hints truncate from the tail while `? Help` stays visible; the full quant notation, column legend and symbols live in the help overlay.

Useful history flags: `--summary-ple iq4_nl\|bf16\|q8_0\|f16\|all`, `--summary-protocol NAME`, `--details`, `--base-only`, `--hide-synthetic`, `--protocol-series`, `--compare RUN_ID`, `--model`, `--quant`, `--ple`, `--mode`, `--kind`, `--source`, `--prompt-len`, `--prompt-min`, `--changed-only`, `--show-legacy`, `--help-legend`.

Common flags: `--local` (never forward via SSH), `--feed` (internal JSON feed), `--no-gpu`, `--width N` for `--plain`, `--lang en|ru`, `--theme catppuccin-mocha|tokyo-night`.

The layout adapts to terminal size (minimum 50×10; wide dashboard from 136×32, three-pane plan/tail view on very wide terminals). Every long list is reachable by scrolling.

## Keys

| Key | Action |
|---|---|
| `1`..`6` | Switch pages: overview, plan, tail, history, quality, q4opt |
| `←` / `→` | Previous/next page (when not in history-only mode) |
| `↑` / `↓`, `PgUp` / `PgDn`, `Home` | Scroll |
| `Tab` | History detailed view: toggle additional metrics (`ACCEPT`, `TTFT`, `VRAM`, `RSS`) |
| `i` | History detailed view: toggle run paths and protocol details |
| `s` | History detailed view: cycle sort column |
| `v` | History: switch summary / detailed |
| `e` | History summary: cycle PLE filter |
| `b` | History: toggle base-model quants only |
| `p` | History detailed view: cycle minimum prompt length (`0` / `2000` / `4096`) |
| `c` | History detailed view: changes only |
| `l` | History detailed view: show legacy/incompatible rows |
| `j` / `k` | Select a history row or series |
| `Enter` | Expand/collapse repeated measurements or a series |
| `?` / `h` | Help overlay with quant notation, columns and symbols |
| `Esc` | Close help overlay |
| `q` | Quit |

## q4opt panel results

`infertop import-q4opt` reads the nightly q4opt benchmark tree without modifying it. The default directory is `<root>/q4opt`; override it with `--q4opt-dir PATH`. Supported sources:

- `llama-quants/results/*.json` (excluding `*.responses.json`), with `llama_quants_summary.json` used for placement metadata;
- `quant-run/results/*.json` (raw per-prompt cells);
- `competitor/bench/panel_*.summary.json`;
- `competitor/glm-ds/bench/*.summary.json`;
- `llama-fresh/bench/summary_*.json` and `engine_rc5_panel_*.json`.

Each unique `(engine, model, quant, mode)` pair is stored as one `kind="q4opt"` record, keyed deterministically so repeated imports update nothing. Records carry engine/model/quant/mode, prefill and decode ratio-of-sums and prompt medians, accept, placement/VRAM when available (Maya competitor runs read expert residency and expert-pool VRAM from their raw bench JSON/engine logs), protocol (`panel-engine_rc5-v1`), the `reduced` flag (warmup 1 + measured 1 round), and the relative `source_path`. Raw cell formats are aggregated with the same task-type weighted ratio-of-sums formula as the source reports. `infertop --q4opt` (or TUI page `6`) shows the raw flat table sorted by decode ratio-of-sums; `~` marks reduced-protocol rows. The History Summary screen (page `4`) aggregates the same records by quant: engine_rc5 fills the DECODE/PREFILL/ACCEPT columns, llama.cpp and Maya comparisons use the same-quant q4opt records as `decode / prefill` pairs, and other models appear as their own groups below Qwen4.

## Hardware facts (`infertop hw`)

`infertop hw` stores structured hardware specifications and stand microbenchmark facts in the PostgreSQL `hw_facts` table (schema version 1). The schema is created/ensured idempotently by `infertop hw init` and by every `hw` command; `infertop migrate-storage`/PostgreSQL history initialization also ensures it. Each fact has `host`, `category`, normalized snake_case `metric`, `value DOUBLE PRECISION`, `unit`, `device`, nullable `payload_bytes`, `experiment_id`, `measured_at TIMESTAMPTZ`, `source_ref`, `caveat` and `extra JSONB` (for p50/p95/OLS intercept/footprint/commit and other per-run metadata). A natural unique key on `(host, experiment_id, category, metric, device, payload_bytes, measured_at)` with `NULLS NOT DISTINCT` makes upserts idempotent.

The commands require `storage = "postgres"` with `postgres_service` or `postgres_dsn` configured (or `--storage postgres --postgres-service NAME` / `--postgres-dsn DSN`):

```bash
infertop hw init
infertop hw put --host stand-a --category sm_compute --metric mma_f16_dep1 \
  --value 14.125 --unit cycles/op --device gpu0 --experiment EXP-005 \
  --measured-at 2026-12-17T07:00:02Z --source-ref benchmarks/exp-005/gpu0/summary.tsv
curl -s ... | infertop hw put   # or: infertop hw put - < fact.json
infertop hw import-tsv summary.tsv --host stand-a --experiment EXP-005 --device gpu0 \
  --measured-at 2026-12-17T07:00:02Z --source-ref benchmarks/exp-005/gpu0/summary.tsv \
  --commit ba3cd10 --caveat "Synthetic 1 warp / 1 SM."
infertop hw import-json facts.jsonl
infertop hw query --category sm_cache_dram --experiment EXP-005 --tsv
infertop hw query --host stand-a --metric 'pointer_chase*' --json
infertop hw export --format markdown > hw.md
infertop hw export --format json > hw.json
```

`query` filters by `--host`, `--category`, `--metric`, `--experiment` and `--device`; `--metric` is exact or supports `*`/`%` wildcards. Output is a human-readable table by default, or JSON array (`--json`) / TSV (`--tsv`) for scripts such as a roofline calculator. `export` produces a JSON summary (counts by category/experiment/host plus all facts) or a Markdown summary. `import-tsv` expects a microbenchmark `summary.tsv` with `category`, `series`, `variant`, `volume_name`, `volume_bytes`, `chain_length`, `verify_ok`, `series_slope_cycles_per_op`, `p50_cycles`, `p95_cycles`, `series_intercept_cycles`, footprint columns and `notes`; it skips rows with `verify_ok != 1` unless `--include-unverified`, maps `control`/`mma`/`ldmatrix` to `sm_compute` and `pointer_chase` to `sm_cache_dram` by default, and records all row columns plus `ols_intercept`/`footprint`/`commit` in `extra`. `import-json` accepts a JSON object, an array of objects, `{"facts": [...]}` or JSONL. `put` reads a single JSON fact from a file/stdin or builds one from flags.

## Run metadata (`meta.json`) for agents

The live monitor discovers immediate child folders of the configured `root` that contain a regular file `meta.json` (not a symlink). Use the folder name as the run ID (letters, digits, `_`, `.`, `-`, max 128 chars) and write:

```json
{
  "run_id": "<folder-name>",
  "status": "running",
  "start_ts": "2026-12-17T01:00:00Z",
  "exit_code": null,
  "pgid": 12345,
  "start_ticks": "123456",
  "boot_id": "<contents of /proc/sys/kernel/random/boot_id>",
  "cmd": ["bash", "/path/to/launcher.sh"]
}
```

`status` is one of `running`, `done`, `failed`, `stopped`. `pgid`/`start_ticks`/`boot_id` lock liveness checks to the actual leader process; use `null`/omit them for finished runs. `cmd` is an argv list (no shell string, no secrets). Write updates atomically (temporary file + rename), and set `status`/`exit_code` when the run ends. infertop never writes this file.

## Configuration

Configuration is loaded in this order (later wins): TOML file → `INFERTOP_*` environment variables → CLI flags.

Default config path: `~/.config/infertop/config.toml` (or `$XDG_CONFIG_HOME/infertop/config.toml`), overridable with `--config PATH` or `INFERTOP_CONFIG`.

```toml
# ~/.config/infertop/config.toml
profile = "generic"          # optional profile name
root = "~/runs"              # directory with run folders
db = "~/history.db"          # optional explicit SQLite history database
data_dir = "~/data/infertop" # persistent data base (default: ~/.local/share/infertop)
log_dir = "~/data/infertop/logs" # logs (default: data_dir/logs)
work_dir = "~/work"          # optional base directory allowed for run scripts
lang = "en"                  # "en" (default) or "ru"
theme = "catppuccin-mocha"   # "catppuccin-mocha" (default) or "tokyo-night"
storage = "sqlite"           # "sqlite" (default) or "postgres"

[postgres]
service = "infertop"         # libpq service from pg_service.conf; or use dsn = "host=... dbname=... user=..."
# dsn = "host=localhost port=5432 dbname=infertop user=infertop"

[ssh]
host = "bench-node"          # optional: forward to this SSH host when no local run exists
command = "infertop"         # remote command (exec is prepended automatically)
local_hostname = "bench-node" # optional: treat this hostname as local
```

Environment variables: `INFERTOP_CONFIG`, `INFERTOP_PROFILE`, `INFERTOP_ROOT`, `INFERTOP_DB`, `INFERTOP_DATA_DIR`, `INFERTOP_LOG_DIR`, `INFERTOP_WORK_DIR`, `INFERTOP_LANG`, `INFERTOP_STORAGE`, `INFERTOP_POSTGRES_DSN`, `INFERTOP_POSTGRES_SERVICE`, `INFERTOP_SSH_HOST`, `INFERTOP_SSH_COMMAND`, `INFERTOP_LOCAL_HOSTNAME`, and `INFERTOP_RUN_DIR` (for the opt-in writer).

CLI flags map directly: `--config`, `--profile`, `--root`, `--db` (alias `--history-db`), `--data-dir`, `--log-dir`, `--storage`, `--postgres-dsn`, `--postgres-service`, `--work-dir`, `--lang`, `--theme`, `--ssh-host`, `--ssh-command`.

### Data paths

`data_dir` defaults to `$XDG_DATA_HOME/infertop` (or `~/.local/share/infertop`) and `log_dir` defaults to `data_dir/logs`. The default SQLite history lives at `data_dir/history.db`; an explicit `db`/`--db` overrides it (the bundled q4sm profile keeps its legacy default database path unless `data_dir` is explicitly configured). Error logs go to `log_dir/error.log` (`INFERTOP_LOG` overrides the exact file). Installed code, venvs and the `current` symlink created by `deploy/install-local.sh` stay under the XDG data directory on their own. Run directories and launcher logs read by infertop are never written by the monitor; the opt-in writer only creates `progress.txt`/heartbeat files inside the run directory as requested by the launcher.

Storage backends:

- `storage = "sqlite"` (default): no external dependencies, schema version 2, read-only URI reads, transactional UPSERT.
- `storage = "postgres"`: requires the `postgres` extra (`psycopg` 3). The schema is one `runs` table with `payload JSONB` and the same `run_id` / `meta_mtime_ns` UPSERT semantics. Configure either a libpq service name (`service = "infertop"` in `~/.pg_service.conf`) or a DSN; never put passwords in `config.toml` — use `~/.pgpass` (mode 600) or `PGPASSWORD` from the environment. Keep the host identical everywhere: libpq matches `.pgpass` literally, so if the service/DSN says `host=localhost`, the `.pgpass` line must use `localhost` (not `127.0.0.1`).

`deploy/postgres/create.sql` creates the separate `infertop` role, database and schema (run it as a PostgreSQL superuser; set the role password separately with psql `\password`). To copy history from SQLite to PostgreSQL idempotently with row-count and payload-hash verification:

```bash
infertop migrate-storage --from sqlite:/path/to/history.db --to postgres
```

The command can also target `sqlite:PATH` for a local copy.

### Profiles

The core works with explicit paths and a generic checkpoint/results format. Project-specific path defaults, matrix cell formats, legacy archive readers and parsing quirks live in profiles under `src/infertop/profiles/`.

- `generic` (default): no path defaults; configure `root`/`db` explicitly (or with CLI flags). Reads `infertop-protocol.json` manifests.
- Optional bundled profiles add format adapters and default paths only when selected (`--profile`, `profile = ...`, or `INFERTOP_PROFILE`). Their deployment templates live in `deploy/`.

A profile is only loaded when requested; the generic core never assumes a particular user, host or directory layout.

## Interface language

English is the source language and the default. Pass `--lang ru` or set `lang = "ru"` in the config to use the simple built-in Russian string catalog (`src/infertop/locales/ru.py`). No external localization dependency is required.

## Color theme

All TUI colors come from semantic roles in `src/infertop/render/theme.py` (title, header, status bar, dim, accent, good/bad/warn, model, reference/reference_bg, quant family Q/IQ, bit scale 2..8 cold-to-warm, modifiers, bucket digits/K, branch). The default palette is Catppuccin Mocha; `--theme tokyo-night` or `theme = "tokyo-night"` selects Tokyo Night. Each palette has 256-color and 16/8-color fallbacks, and `NO_COLOR` disables color pairs while keeping reverse/dim/bold attributes.

## SQLite schema

History is stored in a single SQLite database (`PRAGMA user_version = 2`):

```sql
CREATE TABLE runs(
    run_id        TEXT PRIMARY KEY,
    meta_mtime_ns INTEGER NOT NULL,   -- source meta.json mtime; -1 for manual/eval records
    payload       TEXT NOT NULL       -- canonical JSON record (sorted keys, compact separators)
);
```

Each `payload` is a JSON object containing `run_id`, `kind`, `status`, `source`, `source_path`, `started_at`, `started`, `finished_at`, `exit_code`, `protocol`, `gate_stages`, `verifications`, and a list of `measurements`. The PostgreSQL backend stores the same payload in a `runs(run_id TEXT PRIMARY KEY, meta_mtime_ns BIGINT NOT NULL, payload JSONB NOT NULL)` table with schema version recorded in the table comment. A measurement carries its own `protocol`, `phase`, `source_path`, merge/benchmark metrics (`prefill_tps`, `decode_tps`, `avg_accept`, `ttft_s`, `vram_peak_mib`, `host_rss_kb`) and optional pack size fields (`bpw`, `pack_bytes`). Schema version 1 payloads are upgraded on write; reads are always read-only (`mode=ro`).

Ingest is transactional and idempotent: unchanged `meta.json` files are skipped by mtime, changed runs are refreshed, and the parse/DB caches are invalidated after each ingest.

## systemd timer and deployment templates

Profile deployment templates live in `deploy/q4sm/` (systemd units, shell helpers, terminal measurement helper) and contain no machine-specific paths or hostnames.

Example user units (adjust `ExecStart` to your install path):

```ini
# ~/.config/systemd/user/infertop-history.service
[Unit]
Description=Archive finished infertop runs

[Service]
Type=oneshot
UMask=0077
ExecStart=%h/.local/bin/infertop ingest --local

# ~/.config/systemd/user/infertop-history.timer
[Unit]
Description=Look for completed infertop runs every minute

[Timer]
OnStartupSec=10s
OnUnitInactiveSec=1min
AccuracySec=5s

[Install]
WantedBy=timers.target
```

```bash
systemctl --user daemon-reload
systemctl --user enable --now infertop-history.timer
```

## Development

```bash
python -m pip install -e ".[dev]"
ruff check .
mypy --check-untyped-defs src/infertop
python -m unittest discover -s tests -v
```

Golden frames live in `tests/golden/` and fixtures in `tests/fixtures/` and `tests/matrix_fixtures/`. To regenerate golden frames after an intentional layout change:

```bash
INFERTOP_UPDATE_GOLDEN=1 python -m unittest tests.test_runmon.GoldenTests -v
```

CI runs lint, type checks, unit/integration tests and golden frame tests on Python 3.11, 3.12 and 3.13.

## License

Apache-2.0. See `LICENSE`.
