#!/usr/bin/env python3
"""
Fast single-load, multi-split prefill-only single-token logits evaluator for UNFAIR-ToS.
Supports:
  - EVAL_PAIRS="in1:out1,in2:out2" (loads the 7B base + LoRA ONCE to evaluate val and test together)
  - OR legacy DATA_PATH + OUT_PATH
Guarantees:
  - Identical prompt truncation (MAX_PROMPT_LEN = MAX_LEN - 2) as train_lora.py.
  - Multi-label aware Top-1 summary (correct iff pred in valid_answers).
"""
import os, json, time
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

MODEL_DIR = os.environ.get("MODEL_DIR", "Equall/Saul-7B-Instruct-v1")
ADAPTER = os.environ.get("ADAPTER", "")
BS = int(os.environ.get("BS", "16"))
MAX_LEN = int(os.environ.get("MAX_LEN", "640"))

LETTERS = list("ABCDEFGHI")
MAX_PROMPT_LEN = MAX_LEN - 2


def encode_prompt(tok, prompt_text: str):
    s = tok.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tok.encode(s, add_special_tokens=False)
    if len(ids) > MAX_PROMPT_LEN:
        keep_tail = min(220, MAX_PROMPT_LEN // 2)
        ids = ids[: MAX_PROMPT_LEN - keep_tail] + ids[-keep_tail:]
    return ids


def eval_one(model, tok, letter_ids, data_path, out_path):
    t0 = time.time()
    with open(data_path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]

    enc_ids = [encode_prompt(tok, r["prompt"]) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(enc_ids[i]))
    results = [None] * len(rows)

    with torch.no_grad():
        for start in range(0, len(order), BS):
            idxs = order[start : start + BS]
            max_l = max(len(enc_ids[i]) for i in idxs)
            input_ids = torch.full((len(idxs), max_l), tok.pad_token_id, dtype=torch.long)
            attn_mask = torch.zeros((len(idxs), max_l), dtype=torch.long)
            for bi, orig_i in enumerate(idxs):
                ids = enc_ids[orig_i]
                L = len(ids)
                input_ids[bi, max_l - L :] = torch.tensor(ids, dtype=torch.long)
                attn_mask[bi, max_l - L :] = 1
            logits = model(input_ids=input_ids.cuda(), attention_mask=attn_mask.cuda()).logits[:, -1, :]
            sub_logits = logits[:, letter_ids].float().cpu()

            for bi, orig_i in enumerate(idxs):
                r = rows[orig_i]
                k = r["k"]
                probs = F.softmax(sub_logits[bi, :k], dim=-1).tolist()
                pred_idx = max(range(k), key=lambda j: probs[j])
                va = r.get("valid_answers") or [r["answer"]]
                results[orig_i] = {
                    "id": r["id"],
                    "task": r["task"],
                    "k": k,
                    "answer": r["answer"],
                    "valid_answers": va,
                    "labels": r["labels"],
                    "pred": LETTERS[pred_idx],
                    "probs": [round(p, 6) for p in probs],
                }

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for res in results:
            f.write(json.dumps(res) + "\n")

    any_ok = sum(1 for r in results if r["pred"] in r["valid_answers"])
    print(f"[eval] {len(results)} rows in {time.time()-t0:.1f}s | multi-label top-1 = {any_ok}/{len(results)} ({any_ok/len(results)*100:.2f}%) -> {out_path}", flush=True)


def main():
    pairs_env = os.environ.get("EVAL_PAIRS", "").strip()
    if pairs_env:
        pairs = [tuple(p.split(":", 1)) for p in pairs_env.split(",") if p.strip()]
    else:
        pairs = [(os.environ["DATA_PATH"], os.environ["OUT_PATH"])]

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    letter_ids = []
    for ch in LETTERS:
        ids = tok.encode(ch, add_special_tokens=False)
        assert len(ids) == 1, f"Letter {ch} tokenized to {ids}, expected 1 token"
        letter_ids.append(ids[0])

    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa"
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR, torch_dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa"
        )
    if ADAPTER:
        model = PeftModel.from_pretrained(model, ADAPTER)
    model.eval()

    for data_path, out_path in pairs:
        eval_one(model, tok, letter_ids, data_path, out_path)


if __name__ == "__main__":
    main()
