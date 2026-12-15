"""Base-model quant filter backed by the single quantmeta classification table."""

from infertop.parsers import quantmeta

BASE_FILTER_LEGEND = (
    "BASE QUANTS = generic quants of Qwen4-35B-A3B (base/UD/GSQ-RCO via quantmeta.py); "
    "CYBER/uncensored/finetune/unknown = non-base."
)


def is_base_model(model):
    return quantmeta.is_base_model(model)


def is_base_quant(quant):
    return quantmeta.is_base_quant(quant)


def is_base_row(row):
    return quantmeta.is_base_row(row)


def filter_base_rows(rows):
    return [row for row in rows if is_base_row(row)]
