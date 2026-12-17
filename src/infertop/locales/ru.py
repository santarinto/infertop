"""Russian interface catalog: English source strings mapped to translations."""

CATALOG: dict[str, str] = {
    "no estimate": "оценки нет",
    "   |   no estimate   ~ estimate   |   refresh 2s": "   |   оценки нет   ~ оценка   |   refresh 2s",
    "terminal too small: min 50×10, now {width}×{height}": "терминал мал: мин 50×10, сейчас {width}×{height}",
    "detailed": "подробно",
    "details": "детали",
    "summary": "сводка",
    "No active run, waiting for a new one": "Нет активного прогона, ожидаю новый",
    "; last: {run_id} {status} exit {exit}": "; последний: {run_id} {status} exit {exit}",
    " · checking inputs and hashes, GPU waits": " · проверка входов и хешей, GPU ждёт",
    "pack ": "пак ",
    "pack {i}/{count} {name}{placement} · speed {speed}/{speed_limit} · quality {quality}/{quality_limit}": (
        "пак {i}/{count} {name}{placement} · speed {speed}/{speed_limit} · quality {quality}/{quality_limit}"
    ),
    " · fail {failures}": " · fail {failures}",
    "speed 16 = control+panel × 4 PLE × 2 modes · quality 8 = GSM8K/HumanEval × 4 PLE": (
        "speed 16 = control+panel × 4 PLE × 2 режима · quality 8 = GSM8K/HumanEval × 4 PLE"
    ),
    "then: ARC ×{arcs} · KLD ×{klds} — no estimate": "затем: ARC ×{arcs} · KLD ×{klds} — оценки нет",
    "Q4OPT / panel benchmarks ({count} records, sorted by DECODE ratio-of-sums ↓)": (
        "Q4OPT / панельные бенчмарки ({count} записей, сортировка по DECODE ratio-of-sums ↓)"
    ),
    (
        "{count} reduced/short-protocol rows (~): fewer than 3 measured rounds, "
        "not directly comparable with 3-round rows"
    ): (
        "{count} строк с сокращённым/коротким протоколом (~): меньше 3 замерных кругов, "
        "напрямую не сравнимо с 3 кругами"
    ),
    "No q4opt measurements (run: infertop import-q4opt)": (
        "Нет замеров q4opt (запустите: infertop import-q4opt)"
    ),
    "ros = ratio-of-sums; med = median of 14 per-prompt medians; · = not available; ~ = reduced protocol": (
        "ros = ratio-of-sums; med = медиана 14 медиан по промптам; · = нет данных; ~ = сокращённый протокол"
    ),
    "FINISHED  {stages} stages + {speed_done}/{speed_total} cells": (
        "FINISHED  {stages} стадий + {speed_done}/{speed_total} клеток"
    ),
    "now: memcheck, speed not counted": "сейчас: memcheck, скорость не считается",
    "CPU stage ({workers})": "стадия на CPU ({workers})",
    " / running · partial data": " / running · частичные данные",
    "  running · partial": "  running · частичные",
    "  running  {run_id}  {mode}/{kv}  decode {decode}  prefill {prefill}  (partial data)": (
        "  running  {run_id}  {mode}/{kv}  decode {decode}  prefill {prefill}  (частичные данные)"
    ),
    " (README, not in summary)": " (README, вне сводки)",
    "INFERENCE HISTORY / DETAILED / {title} / sort: {sort} / filter: {filter}": (
        "INFERENCE HISTORY / ПОДРОБНО / {title} / sort: {sort} / filter: {filter}"
    ),
    "Legend: PROMPT SIZE = input prompt tokens; mode/KV after Δ BASE belongs to BASE.": (
        "Legend: PROMPT SIZE = входные токены промпта; режим/KV после Δ BASE относится к BASE."
    ),
    "INFERENCE HISTORY / SUMMARY / PLE: {ple} / filter: {filter}": (
        "INFERENCE HISTORY / СВОДКА / PLE: {ple} / filter: {filter}"
    ),
    "Summary": "Сводка",
    "Detailed": "Подробно",
    "Filter": "Фильтр",
    "Metrics": "Метрики",
    "Sort": "Сортировка",
    "Help": "Справка",
    "View": "Вид",
    "Protocol": "Протокол",
    "Pages": "Страницы",
    "Base": "База",
    "Prompt": "Промпт",
    "Changes": "Изменения",
    "Legacy": "Legacy",
    "Details": "Детали",
    "Select": "Выбор",
    "Expand": "Раскрыть",
    "Quit": "Выход",
    "Baseline {quant} · {bucket} · decode tok/s: {decode} · prefill tok/s: {prefill}": (
        "База {quant} · {bucket} · decode tok/s: {decode} · prefill tok/s: {prefill}"
    ),
    "GLOSSARY: ": "ОБОЗНАЧЕНИЯ: ",
    "? — help": "? — справка",
    "  no real measurements": "  нет реальных замеров",
    "no real measurements": "нет реальных замеров",
    "RECIPE/AUTHOR": "РЕЦЕПТ/АВТОР",
    "START": "СТАРТ",
    "NOW": "СЕЙЧАС",
    "COMPARISON": "СРАВНЕНИЕ",
    "QUALITY / Δ vs BF16 PLE of the same pack; grey Δ = within combined CI; [lo,hi] = Wilson 95%": (
        "QUALITY / Δ к BF16 PLE того же пака; серый Δ = в пределах combined CI; [lo,hi] = Wilson 95%"
    ),
    "No eval measurements (run: infertop ingest --gate-b <run_id>)": (
        "No eval measurements (run: infertop ingest --gate-b <run_id>)"
    ),
    "syn = synthetic (prompt_source=synthetic / decode_artifact), not a benchmark": (
        "syn = синтетика (prompt_source=synthetic / decode_artifact), не бенчмарк"
    ),
    "1gpu+ram = experts offloaded to RAM (hybrid/UVA): speed is not comparable with hot 1gpu": (
        "1gpu+ram = offload экспертов в RAM (hybrid/UVA): скорость не сравнимо с горячими 1gpu"
    ),
    "QUANT NOTATION": "ОБОЗНАЧЕНИЯ КВАНТОВ",
    "Qn = average bits per weight": "Qn = n бит на вес в среднем",
    "_0 = plain legacy block quant (scale only per block)": "_0 = простой «legacy» блочный квант (только масштаб на блок)",  # noqa: E501
    "_1 = scale + bias": "_1 = масштаб + смещение",
    "K = k-quant (superblocks with nested scales)": "K = k-quant (суперблоки с вложенными масштабами)",
    "S/M/L/XL = small/medium/large/extra-large — which tensors get more bits": (
        "S/M/L/XL = small/medium/large/extra-large — какие тензоры получают больше бит"
    ),
    "IQ = i-quant (importance matrix/lattice quant, more accurate at low bits)": (
        "IQ = i-quant (квант с матрицей важности/решётками, точнее на малых битах)"
    ),
    "XXS/XS = extra-extra-small/extra-small size variants": "XXS/XS = extra-extra-small/extra-small размерные варианты",
    "UD = Unsloth Dynamic (different bitness per layer)": "UD = Unsloth Dynamic (разная битность по слоям)",
    "GSQ-RCO = base Qwen4-35B-A3B quant by ISTA-DASLab (not a fine-tune)": (
        "GSQ-RCO = квант базовой Qwen4-35B-A3B от ISTA-DASLab (не файнтюн)"
    ),
    "CYBER = sergiogmn fine-tune on top of Qwen4-35B-A3B": "CYBER = файнтюн sergiogmn поверх Qwen4-35B-A3B",
    "base = base Qwen4-35B-A3B quants (base-q6/base-q8_0; GGUF quantized_by=Unsloth)": (
        "base = базовые кванты Qwen4-35B-A3B (base-q6/base-q8_0; GGUF quantized_by=Unsloth)"
    ),
    "BF16/F16 = no quantization": "BF16/F16 = без квантования",
    "PLE = per-layer embeddings table format": "PLE = формат таблицы per-layer embeddings",
    "COLUMNS AND SYMBOLS": "КОЛОНКИ И СИМВОЛЫ",
    "DECODE = generation speed tok/s (nospec — no speculative decoding, dflash2 — with DFlash2)": (
        "DECODE = скорость генерации tok/s (nospec — без спекулятивного декодинга, dflash2 — с DFlash2)"
    ),
    "PREFILL = prompt processing speed tok/s (separate nospec/dflash2)": (
        "PREFILL = скорость обработки промпта tok/s (отдельно nospec/dflash2)"
    ),
    "ACCEPT = average accepted tokens per speculation step (dflash2 only; nospec has no accept)": (
        "ACCEPT = среднее число принятых токенов за шаг спекуляции (только dflash2; у nospec accept нет)"
    ),
    "PLACE = 1gpu (fully on one card) / 1gpu+ram (offload to RAM) / ? (unknown) / mixed (mixed)": (
        "PLACE = 1gpu (целиком на одной карте) / 1gpu+ram (выгрузка в RAM) / ? (неизвестно) / mixed (смешано)"
    ),
    "BUCKET = PANEL (whole Spec-Bench panel, ratio-of-sums median); 2K/4K/32K — future real long prompts ~2048/~4096/~32768 (32 new tokens); control 2048×32 of the matrix is synthetic, not in summary and shown in detailed (v)": (  # noqa: E501
        "BUCKET = PANEL (Spec-Bench панель целиком, медиана ratio-of-sums); 2K/4K/32K — "
        "будущие реальные длинные промпты ~2048/~4096/~32768 (32 новых токена); "
        "control 2048×32 матрицы — синтетика, в сводку не входит и виден в detailed (v)"
    ),
    "START / NOW / Δ% = first and last comparable run of the same protocol and now/start − 1; panel rows with one run show START=NOW and 0.0%; — = one run; protocols are never mixed in one Δ (t switches protocol, default panel-engine_rc5-v1)": (  # noqa: E501
        "СТАРТ / СЕЙЧАС / Δ% = первый и последний сопоставимый прогон одного протокола и сейчас/старт − 1; "
        "панельные строки с одним прогоном показывают СТАРТ=СЕЙЧАС и 0.0%; — = один прогон; "
        "протоколы не смешиваются в одном Δ (t переключает протокол, по умолчанию panel-engine_rc5-v1)"
    ),
    "COMPARISON = decode / prefill tok/s of llama.cpp / Strata / Maya for the same bucket/PANEL and quant; decode prefers MTP/spec, else nospec; prefill is nospec; · = no measurement; ~ = reduced protocol": (  # noqa: E501
        "СРАВНЕНИЕ = decode / prefill tok/s движков llama.cpp / Strata / Maya по тому же бакету/PANEL и кванту; "
        "decode берёт MTP/spec, если есть, иначе nospec; prefill — nospec; · = замера нет; ~ = сокращённый протокол"
    ),
    "· = no measurement; — = one comparable run / no Δ; ≈ = different quant, approximate comparison; ? = unknown; mixed = mixed placement; … = running has not measured yet": (  # noqa: E501
        "· = замера нет; — = один сопоставимый прогон / нет Δ; ≈ = другой квант, сравнение приблизительное; "
        "? = неизвестно; mixed = placement смешан; … = running ещё не измерил"
    ),
    "Summary uses real Spec-Bench measurements only; synthetic stays in detailed mode (v); legacy/incompatible are excluded": (  # noqa: E501
        "Сводка только по реальным Spec-Bench замерам; синтетика осталась в подробном режиме (v); "
        "legacy/incompatible не участвуют"
    ),
    "b: BASE QUANTS = generic quants of Qwen4-35B-A3B (base/UD/GSQ-RCO via quantmeta.py); CYBER/uncensored/finetune/unknown = non-base.": (  # noqa: E501
        "b: BASE QUANTS = generic quants of Qwen4-35B-A3B (base/UD/GSQ-RCO по quantmeta.py); "
        "CYBER/uncensored/finetune/unknown = non-base."
    ),
    "KEY BINDINGS": "ГОРЯЧИЕ КЛАВИШИ",
    "? / h — help; Esc / ? / h / q — close help": "? / h — help; Esc / ? / h / q — закрыть help",
    "v — summary/detailed; e — PLE (iq4_nl/bf16/q8_0/f16/all); b — base-only": (
        "v — сводка/подробно; e — PLE (iq4_nl/bf16/q8_0/f16/all); b — base-only"
    ),
    "p — prompt≥ (0/2000/4096); c — changes only; l — legacy/incompatible; s — sort": (
        "p — prompt≥ (0/2000/4096); c — changes only; l — legacy/incompatible; s — сортировка"
    ),
    "Tab — metrics; i — details; j/k — selection; Enter — expand series/repeats": (
        "Tab — metrics; i — details; j/k — выбор; Enter — раскрыть серию/повторы"
    ),
    "1..5 — sections; ←/→ — sections; ↑/↓/PgUp/PgDn/Home — scroll; q — quit": (
        "1..5 — разделы; ←/→ — разделы; ↑/↓/PgUp/PgDn/Home — прокрутка; q — выход"
    ),
    "PANEL = Spec-Bench panel (14 prompts, up to 128 new tokens, median over repeats, ratio-of-sums)": (
        "PANEL = Spec-Bench панель (14 промптов, до 128 новых токенов, медиана по повторам, ratio-of-sums)"
    ),
    "★ (ASCII *) = reference row (profile reference quant, 1gpu, PANEL, current PLE)": (
        "★ (ASCII *) = строка эталона (квант профиля, 1gpu, PANEL, текущий PLE)"
    ),
    (
        "VRAM = experts in VRAM % · expert VRAM GiB where recorded; "
        "~ = short/reduced protocol (fewer than 3 measured rounds)"
    ): (
        "VRAM = эксперты в VRAM % · VRAM экспертов в GiB, где записано; "
        "~ = короткий/сокращённый протокол (меньше 3 замерных кругов)"
    ),
    "base model": "базовая модель",
    "fine-tune": "файнтюн",
    "via Maya": "через Maya",
    "? — model not identified from metadata": "? — модель не определена по метаданным",
    "no match in GGUF/HF metadata": "нет совпадения в GGUF/HF метаданных",
    "engine ready, waiting for the first prompt": "движок готов, ждёт первый промпт",
    "experts resident, preparing the first prompt": "эксперты разложены, готовлю первый промпт",
    "PLE loaded, laying out experts": "PLE загружена, раскладываю экспертов",
    "loading PLE table{size} into UVA RAM, this may take minutes": (
        "загружаю PLE-таблицу{size} в UVA RAM, это может занять минуты"
    ),
    "checking and loading the PLE table": "проверяю и загружаю PLE-таблицу",
    "loading dense weights": "загружаю плотные веса",
    "starting engine": "старт движка",
    "no speculation": "без спекуляции",
    "control": "контроль",
    "panel": "панель",
    "Speed test · pack {pack} · PLE {ple} · {mode} · {title}": (
        "Замер скорости · пак {pack} · PLE {ple} · {mode} · {title}"
    ),
    "warmup {index}/{warmup}": "прогрев {index}/{warmup}",
    "repeat {index}/{reps}": "повтор {index}/{reps}",
    "{title} {input_tokens}×{tokens} · prompt {prompt}/{n} · {label}": (
        "{title} {input_tokens}×{tokens} · промпт {prompt}/{n} · {label}"
    ),
    "waiting for engine output": "ожидаю вывод движка",
    "{title} · {n} prompts × up to {tokens} new tokens · {phase}": (
        "{title} · {n} промпт(ов) × до {tokens} новых токенов · {phase}"
    ),
    "Quality check · {label} · pack {pack} · PLE {ple} · {progress}": (
        "Проверка качества · {label} · пак {pack} · PLE {ple} · {progress}"
    ),
    "task {prompt}/{total}": "задача {prompt}/{total}",
    "{total} tasks · batch progress is not logged": "{total} задач · ход батча в логе не публикуется",
    "ARC-Challenge check · pack {pack} · PLE IQ4_NL": "Проверка ARC-Challenge · пак {pack} · PLE IQ4_NL",
    "Writing logits for KLD · pack {pack} · PLE IQ4_NL": "Пишу логиты для KLD · пак {pack} · PLE IQ4_NL",
    "Building CUDA sm_75 engine · nvcc compiles, ptxas emits GPU code · measurements after build": (
        "Сборка CUDA-движка sm_75 · nvcc компилирует, ptxas собирает GPU-код · замеры после сборки"
    ),
    "CPU tests for PLE GGUF loading and sm_75 validation · GPU waits for checks": (
        "CPU-тесты чтения PLE GGUF и валидации sm_75 · GPU ждёт завершения проверок"
    ),
    "Converting and validating 200 GSM8K tasks · GPU waits": "Конвертация и проверка 200 задач GSM8K · GPU ждёт",
    "Freezing datasets and their checksums · GPU waits": "Фиксация датасетов и их контрольных сумм · GPU ждёт",
    "Aggregating speed medians from completed cells": "Собираю медианы скоростей из завершённых клеток",
    "Comparing saved logits with the reference pack": "Сравниваю сохранённые логиты с эталонным паком",
    "Checking completeness and building quality summary": "Проверяю полноту и собираю сводку качества",
    "Checking and saving the final table": "Проверяю и сохраняю итоговую таблицу",
}
