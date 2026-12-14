#!/usr/bin/env python3
"""
Single-load multi-split batched greedy evaluator for Qwen3.5-4B on CLINC150.
Evaluates pure direct intent prediction (no domain prefix) via EVAL_PAIRS="in1:out1,in2:out2".
"""
import os, json, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

MODEL_DIR = os.environ.get("MODEL_DIR", "Qwen/Qwen3.5-4B")
ADAPTER = os.environ.get("ADAPTER", "")
EVAL_PAIRS = os.environ["EVAL_PAIRS"]
BATCH = int(os.environ.get("BATCH", "64"))
MAX_NEW = int(os.environ.get("MAX_NEW", "12"))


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
    return tok.encode(s, add_special_tokens=False)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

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
    model.config.use_cache = True
    model.eval()

    pairs = [p.split(":", 1) for p in EVAL_PAIRS.split(",") if p.strip()]
    for in_path, out_path in pairs:
        rows = [json.loads(l) for l in open(in_path, encoding="utf-8") if l.strip()]
        t0 = time.time()
        enc = [(i, encode_prompt(tok, r["prompt"])) for i, r in enumerate(rows)]
        # Sort by prompt length for minimal padding waste
        enc.sort(key=lambda x: len(x[1]))

        preds = [None] * len(rows)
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
                gen = model.generate(
                    input_ids=inp.cuda(),
                    attention_mask=mask.cuda(),
                    max_new_tokens=MAX_NEW,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
                new_toks = gen[:, max_l:]
                texts = tok.batch_decode(new_toks, skip_special_tokens=True)
                for (orig_i, _), txt in zip(chunk, texts):
                    pred = txt.strip().splitlines()[0].strip().strip("\"'., ") if txt.strip() else ""
                    preds[orig_i] = pred

        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        ok = 0
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            for r, p in zip(rows, preds):
                hit = (p == r["answer"])
                ok += int(hit)
                rec = {
                    "id": r["id"], "task": r["task"], "domain": r["domain"],
                    "answer": r["answer"], "pred": p, "correct": hit,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[eval] {len(rows)} rows in {time.time()-t0:.1f}s | exact={ok}/{len(rows)} ({ok/len(rows)*100:.2f}%) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
