# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import math
from collections.abc import Mapping


_DEFAULTS = {
    "precision": "int8",
    "smooth_k": True,
    "attention_sink": False,
    "return_sparsity": False,
    "simthreshd1": -0.1,
    "pvthreshd": 50.0,
    "cdfthreshd": None,
    "topk": 0.5,
    "output_dtype": "query.dtype",
    "tensor_layout": "NHD",
}


def _number(name, value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"SpargeAttention {name} must be a finite number")
    if name in ("topk", "cdfthreshd") and not 0 < value <= 1:
        raise ValueError(f"SpargeAttention {name} must be in (0, 1]")
    if name == "scale" and value <= 0:
        raise ValueError("SpargeAttention scale must be positive")
    return float(value)


def parse_sparge_config(config, *, head_size, causal, scale):
    if not isinstance(config, Mapping):
        raise ValueError("SpargeAttention config must be a mapping")
    config = config.get("sparge_attn", config)
    if not isinstance(config, Mapping):
        raise ValueError("sparge_attn must be a mapping")
    options = dict(_DEFAULTS, is_causal=causal, scale=scale)
    unknown = set(config) - options.keys()
    if unknown:
        raise ValueError(f"Unknown SpargeAttention options: {sorted(unknown)}")
    options.update(config)
    if options["cdfthreshd"] is not None and "topk" not in config:
        options["topk"] = None
    if (options["topk"] is None) == (options["cdfthreshd"] is None):
        raise ValueError("Set exactly one of topk and cdfthreshd")
    precision = options["precision"]
    if precision not in ("int8", "int8_bf16", "int4", "int8_fp8"):
        raise ValueError(f"Unsupported HCU SpargeAttention precision: {precision!r}")
    if precision != "int8" and head_size != 128:
        raise ValueError(f"SpargeAttention {precision} requires head size 128")
    if options["tensor_layout"] != "NHD":
        raise ValueError("SGLang SpargeAttention requires NHD layout")
    if options["output_dtype"] not in ("query.dtype", "bf16", "bfloat16", "fp16", "float16"):
        raise ValueError("output_dtype must be query.dtype, bf16 or fp16")
    for key in ("smooth_k", "attention_sink", "return_sparsity", "is_causal"):
        if not isinstance(options[key], bool):
            raise ValueError(f"SpargeAttention {key} must be boolean")
    options["scale"] = _number("scale", scale if options["scale"] is None else options["scale"])
    for key in ("topk", "cdfthreshd", "simthreshd1", "pvthreshd"):
        value = options[key]
        if value is None and key in ("topk", "cdfthreshd"):
            continue
        if isinstance(value, (list, tuple)):
            if not value:
                raise ValueError(f"SpargeAttention {key} cannot be empty")
            options[key] = tuple(_number(key, item) for item in value)
        else:
            options[key] = _number(key, value)
    return options
