"""Origin, recipe and author classification for quants in history.

One explicit table is the source of truth.  Rows are keyed by the normalized
quant name (lowercase alphanumerics only).  Evidence strings record the GGUF
header keys or repository provenance observed for each pack; unknown names are
never guessed and fall back to the ``"?"`` model/recipe/author tuple.
"""

import re
from typing import Any

from infertop.i18n import tr

BASE_MODEL = "Qwen4-35B-A3B"
CYBER_MODEL = "Qwen4-35B-A3B-Cyber"
UNKNOWN = "?"

MODEL_DESCRIPTIONS = {
    BASE_MODEL: {
        "description": "Qwen base model (Alibaba), MoE 35B/3B active, arch qwen4_moe/qwen4exp",
        "source": (
            "GGUF general.name=Qwen4-35B-A3B, general.architecture=qwen4exp, general.size_label=256x23B; "
            "HF Qwen/Qwen4-35B-A3B: author Qwen, model_type qwen4_moe, "
            "architectures Qwen4MoeForConditionalGeneration, card '35B with 3B activated', citation Alibaba Group"
        ),
    },
    CYBER_MODEL: {
        "description": "sergiogmn fine-tune on top of Qwen4-35B-A3B (LoRA/abliterated), arch qwen4_moe/qwen4exp",
        "source": (
            "Cyber GGUF: general.name=Qwen4-35B-A3B-Cyber, general.base_model.0.repo_url="
            "https://huggingface.co/Qwen/Qwen4-35B-A3B, general.tags include abliterated/cybersecurity/red-teaming; "
            "HF sergiogmn/Qwen4-35B-A3B-Cyber: base_model=Qwen/Qwen4-35B-A3B relation=finetune, "
            "tags lora/abliterated/tintero, model_type qwen4_moe, architectures Qwen4MoeForConditionalGeneration"
        ),
    },
    "GLM-5.3-Flash": {
        "description": "run through Maya (Maya-S24 IQ2_XXS_S / Maya-XS IQ1_S)",
        "source": "q4opt competitor panel metadata",
    },
    "DeepSeek-V4.1-Flash": {
        "description": "Maya-XS v2 IQ1_S, reduced protocol",
        "source": "q4opt competitor panel metadata",
    },
    "HY4-Flash": {
        "description": "Tencent Maya-S IQ2_S, reduced protocol",
        "source": "q4opt competitor panel metadata",
    },
    UNKNOWN: {
        "description": "? — model not identified from metadata",
        "source": "no match in GGUF/HF metadata",
    },
}

RECIPE_ORDER = ("base", "UD", "GSQ", "CYBER", "Maya", UNKNOWN)
RECIPE_AUTHORS = {
    "base": "Unsloth",
    "UD": "Unsloth Dynamic",
    "GSQ": "ISTA-DASLab",
    "CYBER": "sergiogmn",
    "Maya": "Maya",
}

QUANT_ALIASES = {
    # Matrix pack name -> canonical name used by legacy history/tests.
    "gsqiq3xxs": "gsqrcoiq3xxs",
    "gsqrcoiq3xxs": "gsqrcoiq3xxs",
}

# normalized quant key -> classification row
QUANT_TABLE: dict[str, dict[str, Any]] = {
    "udiq2xs": {
        "model": BASE_MODEL,
        "recipe": "UD",
        "author": "Unsloth",
        "gguf": "Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
        "evidence": "general.name=Qwen4-35B-A3B; general.quantized_by=Unsloth",
    },
    "udiq4xs": {
        "model": BASE_MODEL,
        "recipe": "UD",
        "author": "Unsloth",
        "gguf": "Qwen4-35B-A3B-UD-IQ4_XS-shard1.gguf",
        "evidence": "general.name=Qwen4-35B-A3B; general.quantized_by=Unsloth",
    },
    "udq4kxl": {
        "model": BASE_MODEL,
        "recipe": "UD",
        "author": "Unsloth",
        "gguf": "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        "evidence": "general.name=Qwen4-35B-A3B; general.quantized_by=Unsloth",
    },
    "udq5kxl": {
        "model": BASE_MODEL,
        "recipe": "UD",
        "author": "Unsloth",
        "gguf": "Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf",
        "evidence": "general.name=Qwen4-35B-A3B; general.quantized_by=Unsloth",
    },
    "udq6k": {
        "model": BASE_MODEL,
        "recipe": "UD",
        "author": "Unsloth",
        "gguf": "Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf",
        "evidence": "general.name=Qwen4-35B-A3B; general.quantized_by=Unsloth",
    },
    "baseq6": {
        "model": BASE_MODEL,
        "recipe": "base",
        "author": "Unsloth",
        "gguf": "Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf",
        "evidence": "general.name=Qwen4-35B-A3B; general.quantized_by=Unsloth; packed as base-q6",
    },
    "baseq80": {
        "model": BASE_MODEL,
        "recipe": "base",
        "author": "Unsloth",
        "gguf": "Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
        "evidence": "general.name=Qwen4-35B-A3B; general.quantized_by=Unsloth; packed as base-q8_0",
    },
    "gsqrcoiq3xxs": {
        "model": BASE_MODEL,
        "recipe": "GSQ",
        "author": "ISTA-DASLab",
        "gguf": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "evidence": (
            "HF base_model=ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF relation quantized; "
            "upstream Qwen/Qwen4-35B-A3B; alesha-pro wrapper uses runtime cvec, weights untouched"
        ),
    },
    "cyberq4km": {
        "model": CYBER_MODEL,
        "recipe": "CYBER",
        "author": "sergiogmn",
        "gguf": "Qwen4-35B-A3B-Cyber-Q4_K_M.gguf",
        "evidence": (
            "general.name=Qwen4-35B-A3B-Cyber; general.base_model.0.name=Qwen4 35B A3B; "
            "general.base_model.0.repo_url=https://huggingface.co/Qwen/Qwen4-35B-A3B"
        ),
    },
    "iq2xxss": {
        "model": "GLM-5.3-Flash",
        "recipe": "Maya",
        "author": "Maya",
        "gguf": None,
        "evidence": "q4opt competitor GLM-5.3-Flash Maya-S24 IQ2_XXS_S",
    },
    "iq1s": {
        "model": UNKNOWN,
        "recipe": "Maya",
        "author": "Maya",
        "gguf": None,
        "evidence": "q4opt competitor Maya-XS IQ1_S",
    },
    "iq2s": {
        "model": "HY4-Flash",
        "recipe": "Maya",
        "author": "Maya",
        "gguf": None,
        "evidence": "q4opt competitor HY4-Flash Maya-S IQ2_S",
    },
}

# Generic base-model quant names from legacy/ablation history; no pack
# provenance is available for them, so the author stays unknown.
for _quant_name in ("bf16", "f16", "q80", "q6k", "q5km", "q4km", "q40", "iq4nl", "iq4xs"):
    QUANT_TABLE[_quant_name] = {
        "model": BASE_MODEL,
        "recipe": "base",
        "author": UNKNOWN,
        "gguf": None,
        "evidence": "generic base-model quant name; no pack metadata",
    }


def quant_key(quant):
    text = re.sub(r"[^a-z0-9]+", "", quant.lower()) if isinstance(quant, str) else ""
    return QUANT_ALIASES.get(text, text)

CANONICAL_NAMES = {
    "udiq2xs": "UD-IQ2_XS",
    "udiq4xs": "UD-IQ4_XS",
    "udq4kxl": "UD-Q4_K_XL",
    "udq5kxl": "UD-Q5_K_XL",
    "udq6k": "UD-Q6_K",
    "baseq6": "BASE-Q6",
    "baseq80": "BASE-Q8_0",
    "gsqrcoiq3xxs": "GSQ-RCO-IQ3_XXS",
    "cyberq4km": "CYBER-Q4_K_M",
    "bf16": "BF16",
    "f16": "F16",
    "q80": "Q8_0",
    "q6k": "Q6_K",
    "q5km": "Q5_K_M",
    "q4km": "Q4_K_M",
    "q40": "Q4_0",
    "iq4nl": "IQ4_NL",
    "iq4xs": "IQ4_XS",
}


def canonical_name(quant):
    """Return the canonical display name for a known quant alias."""
    key = quant_key(quant)
    if key in CANONICAL_NAMES:
        return CANONICAL_NAMES[key]
    return quant.upper() if isinstance(quant, str) else str(quant)


QUANT_RECIPE_PREFIXES = ("GSQ-RCO", "CYBER", "UD", "BASE")
MODIFIER_RE = re.compile(r"[A-Za-z0-9]+")


def _quant_modifier_tokens(rest, tokens):
    modifiers = 0
    while rest:
        if not rest.startswith("_"):
            tokens.append((rest, "neutral"))
            return
        tokens.append(("_", "underscore"))
        rest = rest[1:]
        word = MODIFIER_RE.match(rest)
        if not word:
            if rest:
                tokens.append((rest, "neutral"))
            return
        text = word.group(0)
        rest = rest[word.end() :]
        if modifiers < 2:
            modifiers += 1
            tokens.append((text, f"mod{modifiers}"))
        else:
            tokens.append((text, "neutral"))


def quant_tokens(quant):
    """Split a quant label into (segment, role) tokens for history rendering.

    Roles: recipe, family_q, family_iq, bits_<n>, mod1, mod2, underscore, neutral.
    Unknown or trailing text is kept verbatim with the neutral role.
    """
    name = canonical_name(quant)
    if not name:
        return []
    tokens = []
    rest = name
    for prefix in QUANT_RECIPE_PREFIXES:
        if rest.startswith(prefix + "-"):
            tokens.append((prefix + "-", "recipe"))
            rest = rest[len(prefix) + 1 :]
            break
    if rest.startswith("IQ"):
        tokens.append(("IQ", "family_iq"))
        rest = rest[2:]
    elif rest.startswith("Q"):
        tokens.append(("Q", "family_q"))
        rest = rest[1:]
    else:
        tokens.append((rest, "neutral"))
        return tokens
    match = re.match(r"\d+", rest)
    if not match:
        if rest:
            tokens.append((rest, "neutral"))
        return tokens
    bits = match.group(0)
    tokens.append((bits, f"bits_{bits}"))
    _quant_modifier_tokens(rest[match.end() :], tokens)
    return tokens

parse_quant_name = quant_tokens


def classify(quant):
    key = quant_key(quant)
    row = QUANT_TABLE.get(key)
    if row is None:
        return {
            "key": key,
            "model": UNKNOWN,
            "recipe": UNKNOWN,
            "author": UNKNOWN,
            "gguf": None,
            "evidence": "no GGUF metadata/provenance match",
        }
    return {"key": key, **row}


def recipe_author(meta):
    recipe = meta.get("recipe") or UNKNOWN
    author = meta.get("author") or UNKNOWN
    if recipe == UNKNOWN and author == UNKNOWN:
        return UNKNOWN
    return f"{recipe}/{author}"


def model_info(model):
    info = MODEL_DESCRIPTIONS.get(model or UNKNOWN, MODEL_DESCRIPTIONS[UNKNOWN])
    return {"description": tr(info["description"]), "source": tr(info["source"])}


def recipe_heading(recipe, author=None):
    recipe = recipe or UNKNOWN
    if recipe == UNKNOWN:
        return UNKNOWN
    label = {"base": "base", "UD": "UD", "GSQ": "GSQ-RCO", "CYBER": "CYBER", "Maya": "Maya"}.get(
        recipe, recipe
    )
    resolved = RECIPE_AUTHORS.get(recipe) or author or UNKNOWN
    if label == resolved:
        return label
    return f"{label} · {resolved}"


def recipe_rank(recipe):
    return RECIPE_ORDER.index(recipe) if recipe in RECIPE_ORDER else len(RECIPE_ORDER)


def is_base_model(model):
    return isinstance(model, str) and model.strip().lower() == BASE_MODEL.lower()


def is_base_quant(quant):
    return classify(quant)["model"] == BASE_MODEL


def is_base_row(row):
    if not isinstance(row, dict):
        return False
    if not is_base_quant(row.get("quant")):
        return False
    model = row.get("model")
    return model is None or is_base_model(model)
