#!/usr/bin/env python3
"""
Single-load multi-split closed-set single-token logit evaluator for Qwen3.5-4B on DebugBench (A-S).
Identical prompt truncation (MAX_PROMPT_LEN = MAX_LEN - 2) as train_lora.py.
"""
import os, json, time
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

MODEL_DIR = os.environ.get("MODEL_DIR", "Qwen/Qwen3.5-4B")
ADAPTER = os.environ.get("ADAPTER", "")
EVAL_PAIRS = os.environ["EVAL_PAIRS"]
BATCH = int(os.environ.get("BATCH", "8"))
MAX_LEN = int(os.environ.get("MAX_LEN", "896"))

LETTERS = [chr(ord("A") + i) for i in range(19)]
MAX_PROMPT_LEN = MAX_LEN - 2


def encode_prompt(tok, prompt_text: str):
    try:
        s = tok.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        s = tok.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            tokenize=False,
            add_generation_prompt=True,
        )
    ids = tok.encode(s, add_special_tokens=False)
    if len(ids) > MAX_PROMPT_LEN:
        keep_tail = min(320, MAX_PROMPT_LEN // 2)
        ids = ids[: MAX_PROMPT_LEN - keep_tail] + ids[-keep_tail:]
    return ids


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    letter_ids = [tok.encode(ch, add_special_tokens=False)[0] for ch in LETTERS]

    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False
        ).to("cuda:0")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda:0")
    if ADAPTER:
        model = PeftModel.from_pretrained(model, ADAPTER)
        model = model.merge_and_unload()
    model.eval()

    pairs = [p.split(":", 1) for p in EVAL_PAIRS.split(",") if p.strip()]
    for in_path, out_path in pairs:
        rows = [json.loads(l) for l in open(in_path, encoding="utf-8") if l.strip()]
        t0 = time.time()
        enc = [(i, encode_prompt(tok, r["prompt"])) for i, r in enumerate(rows)]
        enc.sort(key=lambda x: len(x[1]))

        out_recs = [None] * len(rows)
        with torch.inference_mode():
            for st in range(0, len(enc), BATCH):
                chunk = enc[st : st + BATCH]
                max_l = max(len(ids) for _, ids in chunk)
                inp = torch.full((len(chunk), max_l), tok.pad_token_id, dtype=torch.long)
                mask = torch.zeros((len(chunk), max_l), dtype=torch.long)
                for bi, (_, ids) in enumerate(chunk):
                    L = len(ids)
                    inp[bi, max_l - L :] = torch.tensor(ids, dtype=torch.long)
                    mask[bi, max_l - L :] = 1
                logits = model(input_ids=inp.cuda(), attention_mask=mask.cuda()).logits[:, -1, :]
                sub = logits[:, letter_ids].float().cpu()
                for bi, (orig_i, _) in enumerate(chunk):
                    r = rows[orig_i]
                    k = int(r["k"])
                    probs = F.softmax(sub[bi, :k], dim=-1).tolist()
                    pi = int(max(range(k), key=lambda j: probs[j]))
                    pred = LETTERS[pi]
                    out_recs[orig_i] = {
                        "id": r["id"], "slug": r["slug"], "language": r["language"],
                        "task": r["task"], "k": k,
                        "category": r["category"], "subtype": r["subtype"],
                        "answer": r["answer"], "pred": pred,
                        "probs": [round(p, 6) for p in probs],
                    }

        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        ok = sum(1 for rec in out_recs if rec["pred"] == rec["answer"])
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            for rec in out_recs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[eval] {len(rows)} rows in {time.time()-t0:.1f}s | top1={ok}/{len(rows)} ({ok/len(rows)*100:.2f}%) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
