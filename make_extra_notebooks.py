#!/usr/bin/env python3
"""
Build the Kaggle notebooks for the extra experiments (EXTRA_EXPERIMENTS_PLAN.md, protocol of 2026-11-29).

    python make_extra_notebooks.py OUT_DIR

extra/base.ipynb is the engine that produced results/*medium* (seeds 42-46). Every change below is an option that
defaults to the old behaviour; each notebook only sets RUN_GROUP and PRESET. Writes OUT_DIR/<group>/<group>.ipynb
and kernel-metadata.json (account from ACCOUNTS).
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# group -> (preset, Kaggle account, one-line description)
GROUPS = {
    "sgd":           ("SGD",     "mirfan899",       "B: SGD equivalence test (three fp32 models)"),
    "qwen3b":        ("MEDIUM",  "mirfan899",       "C: Qwen2.5-3B (layer subset chosen by a 5-step memory pilot)"),
    "long_qwen":     ("LONG",    "tauqueerdanish",  "D: 1,000 steps, Qwen2.5-0.5B"),
    "long_smol":     ("LONG",    "tauqueerdanish",  "D: 1,000 steps, SmolLM-360M"),
    "bigeval_qwen":  ("BIGEVAL", "muzammalhassan1", "A: 1,000 val sequences, 500 GSM8K problems, Qwen2.5-0.5B"),
    "bigeval_smol":  ("BIGEVAL", "muzammalhassan1", "A: 1,000 val sequences, 500 GSM8K problems, SmolLM-360M"),
    "bigeval_smol2": ("BIGEVAL", "muzammalhassan1", "A: 1,000 val sequences, 500 GSM8K problems, SmolLM2-360M"),
    "code1":         ("MEDIUM",  "mirfan899",       "E: CodeAlpaca, part-1 models"),
    "code2":         ("MEDIUM",  "tauqueerdanish",  "E: CodeAlpaca, OLMo-2-1B, Llama-3.2-1B, Qwen2.5-1.5B, SmolLM2-1.7B"),
}

PATCHES = [
    # presets and per-preset settings (CFG.update so a preset may override any default, e.g. ACC_BATCH)
    ('    "FULL":   dict(',
     '    "BIGEVAL": dict(SEEDS=[42, 43, 44], STEPS=100, TRAIN_EXAMPLES=256, EVAL_EXAMPLES=1000, ACC_EXAMPLES=500, ACC_BATCH=32),\n'
     '    "LONG":    dict(SEEDS=[42, 43, 44], STEPS=1000, TRAIN_EXAMPLES=1000, EVAL_EXAMPLES=100, ACC_EXAMPLES=50),\n'
     '    "SGD":     dict(SEEDS=[42, 43, 44], STEPS=100, TRAIN_EXAMPLES=256, EVAL_EXAMPLES=100, ACC_EXAMPLES=50, OPT="sgd", GRAD_CLIP=0.0),\n'
     '    "FULL":   dict('),
    ('    **PRESETS[PRESET],\n)', ')\nCFG.update(PRESETS[PRESET]); CFG.setdefault("OPT", "adamw")'),
    # extra model groups
    ('METHODS = [  # (label',
     '_P1 = MODEL_GROUPS["part1"]\n'
     'MODEL_GROUPS.update({\n'
     '    "bigeval_qwen": [_P1[0]], "bigeval_smol": [_P1[1]], "bigeval_smol2": [_P1[2]],\n'
     '    "long_qwen": [_P1[0]], "long_smol": [_P1[1]], "sgd": _P1[:3], "code1": _P1,\n'
     '    # Llama from an ungated mirror whose model.safetensors is byte-identical to meta-llama/Llama-3.2-1B-Instruct\n'
     '    "code2": MODEL_GROUPS["part2a"] + [dict(name="Llama-3.2-1B", id="unsloth/Llama-3.2-1B-Instruct", precision="bf16_sr", shard=True)]\n'
     '             + MODEL_GROUPS["part2b"],\n'
     '    "qwen3b": [dict(name="Qwen2.5-3B", id="Qwen/Qwen2.5-3B-Instruct", precision="bf16_sr", shard=True)],\n'
     '})\n'
     'TASKS = ("Code",) if RUN_GROUP.startswith("code") else ("GSM8K", "Alpaca")\n'
     'METHODS = [  # (label'),
    # SGD: the control the SGD remark predicts (lr/2 on gate/up, 2 lr on down)
    ('\n# Gated checkpoints (Llama)',
     '\nif CFG["OPT"] == "sgd":\n'
     '    METHODS.insert(2, ("Base (SGD ctrl: 0.5x gate/up, 2x W_down)", False, "sgdctrl"))\n'
     '\n# Gated checkpoints (Llama)'),
    # third dataset
    ('        ds = load_dataset("yahma/alpaca-cleaned", split="train")',
     '        ds = load_dataset({"Alpaca": "yahma/alpaca-cleaned", "Code": "sahil2801/CodeAlpaca-20k"}[task], split="train")'),
    # pair distance only over split layers
    ('def pair_divergence(model):', 'def pair_divergence(model, sel=None):'),
    ('    for lyr in get_layers(model):\n        g = lyr.mlp.gate_proj.weight.float(); h = g.shape[0] // 2',
     '    for li, lyr in enumerate(get_layers(model)):\n        if sel is not None and li not in sel: continue\n'
     '        g = lyr.mlp.gate_proj.weight.float(); h = g.shape[0] // 2'),
    # run_single: per-group lr multipliers, layer subset, SGD, optional clipping, per-model lr
    ('precision="fp32", shard=False, measure_init_acc=False, down_lr_mult=1.0):',
     'precision="fp32", shard=False, measure_init_acc=False, down_lr_mult=1.0, up_lr_mult=1.0, layer_sel="all"):'),
    ('    if tok.pad_token is None: tok.pad_token = tok.eos_token',
     '    if tok.pad_token is None or "Llama-3.2" in model_id: tok.pad_token = tok.eos_token   # mirror sets a pad token; meta-llama has none'),
    ('        fl = []\n        for lyr in get_layers(model):\n            _, f = split_swiglu_mlp(lyr.mlp, kind, c_scale, down_scale); fl.append(f)\n        model.config.intermediate_size *= 2',
     '        fl = []\n        for li, lyr in enumerate(get_layers(model)):\n            if li in sel:\n                _, f = split_swiglu_mlp(lyr.mlp, kind, c_scale, down_scale); fl.append(f)\n'
     '        if len(sel) == n_layers: model.config.intermediate_size *= 2'),
    ('    flip_frac = 0.0\n    if do_split:',
     '    flip_frac = 0.0\n    n_layers = len(get_layers(model))\n'
     '    sel = set(range(n_layers)) if layer_sel == "all" else set(range(0, n_layers, {"even": 2, "quarter": 4}[layer_sel]))\n'
     '    if do_split:'),
    ('    for lyr in get_layers(model):\n        for p in lyr.mlp.parameters():\n            p.requires_grad = True; trainable.append(p)',
     '    for li, lyr in enumerate(get_layers(model)):\n        if li not in sel: continue\n        for p in lyr.mlp.parameters():\n            p.requires_grad = True; trainable.append(p)'),
    ('    sym = {0: pair_divergence(model)} if do_split else {}', '    sym = {0: pair_divergence(model, sel)} if do_split else {}'),
    ('            sym[s + 1] = pair_divergence(model)', '            sym[s + 1] = pair_divergence(model, sel)'),
    ('    groups = [{"params": [p for p in trainable if id(p) not in down], "lr": lr},',
     '    groups = [{"params": [p for p in trainable if id(p) not in down], "lr": lr * up_lr_mult},'),
    ('    opt = AdamWSR(groups, lr=lr) if',
     '    if CFG["OPT"] == "sgd":\n        assert dtype == torch.float32, "SGD test is float32 only"\n'
     '        opt = torch.optim.SGD(groups, lr=lr, momentum=0.9)\n    else:\n        opt = AdamWSR(groups, lr=lr) if'),
    ('            torch.nn.utils.clip_grad_norm_(trainable, CFG["GRAD_CLIP"]); opt.step(); opt.zero_grad()',
     '            if CFG["GRAD_CLIP"]: torch.nn.utils.clip_grad_norm_(trainable, CFG["GRAD_CLIP"])\n            opt.step(); opt.zero_grad()'),
    # data for the chosen tasks; SGD lr selection and the 3B memory pilot run before the matrix
    ('TASK_DATA = {t: load_task_data(t) for t in ("GSM8K", "Alpaca")}',
     'TASK_DATA = {t: load_task_data(t) for t in TASKS}\n'
     'def _free():\n'
     '    gc.collect()\n'
     '    for g in range(NUM_GPUS):\n'
     '        with torch.cuda.device(g): torch.cuda.empty_cache()\n'
     'if CFG["OPT"] == "sgd":   # pre-registered: Base at each lr, seed 42, GSM8K; highest perplexity reduction wins\n'
     '    sel_log = {}\n'
     '    for m in MODELS_CONFIG:\n'
     '        scores = {}\n'
     '        for lr_try in (1e-3, 1e-2, 1e-1):\n'
     '            r = run_single(m["id"], "Base (no split)", False, None, 42, TASK_DATA["GSM8K"], 0, c_scale=0.0, lr=lr_try,\n'
     '                           precision=m["precision"], shard=m["shard"])\n'
     '            scores[lr_try] = r["ppl_drop"] if np.isfinite(r["ppl_drop"]) else -1e9\n'
     '            print(f"[sgd-lr] {m[\'name\']} lr={lr_try:g}: {r[\'ppl_drop\']:+.2f}%", flush=True)\n'
     '        m["lr"] = max(scores, key=lambda k: (scores[k], -k)); sel_log[m["name"]] = dict(scores=scores, chosen=m["lr"])\n'
     '    json.dump(sel_log, open("sgd_lr_selection.json", "w"), indent=2)\n'
     'if RUN_GROUP == "qwen3b":   # pre-registered memory pilot: largest layer subset whose split trains 5 steps\n'
     '    m = MODELS_CONFIG[0]; tiny = dict(train_texts=TASK_DATA["GSM8K"]["train_texts"][:10],\n'
     '                                      eval_texts=TASK_DATA["GSM8K"]["eval_texts"][:4], acc_items=TASK_DATA["GSM8K"]["acc_items"][:8])\n'
     '    pilot = {}\n'
     '    for ls in ("quarter", "even", "all"):\n'
     '        failed = False\n'
     '        try:\n'
     '            run_single(m["id"], "pilot", True, "dps", 42, tiny, 0, c_scale=m["C"], steps=5, precision=m["precision"],\n'
     '                       shard=m["shard"], layer_sel=ls)\n'
     '            pilot[ls] = "ok"; m["layers"] = ls\n'
     '        except Exception as e:\n'
     '            pilot[ls] = f"{type(e).__name__}: {str(e)[:200]}"; failed = True\n'
     '        sys.last_traceback = None; _free()   # after the except block, so the traceback no longer holds the model\n'
     '        if failed: break\n'
     '    print("[pilot]", pilot, "-> layers =", m.get("layers"), flush=True)\n'
     '    json.dump(dict(pilot=pilot, chosen=m.get("layers")), open("memory_pilot.json", "w"), indent=2)\n'
     '    if not m.get("layers"): raise SystemExit("no layer subset fits")\n'
     'json.dump({"preset": PRESET, "group": RUN_GROUP, "tasks": TASKS, **CFG, "models": MODELS_CONFIG,\n'
     '           "methods": [m[0] for m in METHODS]}, open("benchmark_config.json", "w"), indent=2)'),
    # worker: pass the multipliers, per-model lr and layer subset
    ('                                   down_lr_mult=2.0 if kind == "down2x" else 1.0)',
     '                                   down_lr_mult=2.0 if kind in ("down2x", "sgdctrl") else 1.0,\n'
     '                                   up_lr_mult=0.5 if kind == "sgdctrl" else 1.0,\n'
     '                                   lr=m_cfg.get("lr"), layer_sel=m_cfg.get("layers", "all"))'),
]


def build(group, out):
    preset, account, desc = GROUPS[group]
    nb = json.load(open(ROOT / "extra" / "base.ipynb"))
    cell = next(c for c in nb["cells"] if "def run_single" in "".join(c["source"]))
    s = "".join(cell["source"])
    s = s.replace('RUN_GROUP = "part1"', f'RUN_GROUP = "{group}"', 1).replace('PRESET = "MEDIUM_S45"', f'PRESET = "{preset}"', 1)
    for a, b in PATCHES:
        assert s.count(a) == 1, f"patch anchor not unique/missing: {a[:70]!r} ({s.count(a)})"
        s = s.replace(a, b)
    assert f'RUN_GROUP = "{group}"' in s and f'PRESET = "{preset}"' in s
    compile(s.replace("!pip", "#pip"), group, "exec")
    cell["source"] = s.splitlines(True)
    nb["cells"][1]["source"] = [f"> **Extra experiment {desc}.** `RUN_GROUP = \"{group}\"`, `PRESET = \"{preset}\"`; results in "
                                f"`results_{group}/`. Protocol: EXTRA_EXPERIMENTS_PLAN.md (2026-11-29).\n"]
    d = Path(out) / group; d.mkdir(parents=True, exist_ok=True)
    json.dump(nb, open(d / f"{group}.ipynb", "w"), indent=1)
    json.dump({"id": f"{account}/ps-{group.replace('_', '-')}", "title": f"ps-{group.replace('_', '-')}",
               "code_file": f"{group}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": "true",
               "enable_gpu": "true", "enable_internet": "true", "dataset_sources": [], "competition_sources": [],
               "kernel_sources": [], "model_sources": []}, open(d / "kernel-metadata.json", "w"), indent=1)
    return d


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    for g in GROUPS:
        print("built", build(g, sys.argv[1]))
