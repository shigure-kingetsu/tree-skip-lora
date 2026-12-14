# -*- coding: utf-8 -*-
"""Batched letter-logit evaluation. env: MODEL, [ADAPTER], TEST, OUT. Writes one JSON line per item: id, gold, pred, probs."""
import json, os, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
E = os.environ
tok = AutoTokenizer.from_pretrained(E["MODEL"]); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(E["MODEL"], dtype=torch.bfloat16).to("cuda").eval()
if E.get("ADAPTER"):
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, E["ADAPTER"]).eval()
LID = [tok.encode(c, add_special_tokens=False)[0] for c in "ABCDEFGH"]
rows = [json.loads(l) for l in open(E["TEST"], encoding="utf-8") if l.strip()]
X = [tok.encode(tok.apply_chat_template(r["messages"][:1], tokenize=False, add_generation_prompt=True), add_special_tokens=False) for r in rows]
order = sorted(range(len(rows)), key=lambda i: len(X[i])); out = [None] * len(rows); t0 = time.time(); B = int(E.get("BATCH", "32"))
with torch.inference_mode():
    for k in range(0, len(order), B):
        ix = order[k:k + B]; m = max(len(X[i]) for i in ix)
        ids = torch.tensor([[tok.pad_token_id] * (m - len(X[i])) + X[i] for i in ix], device="cuda")
        att = torch.tensor([[0] * (m - len(X[i])) + [1] * len(X[i]) for i in ix], device="cuda")
        z = model(input_ids=ids, attention_mask=att, logits_to_keep=1).logits[:, -1].float()
        for j, i in enumerate(ix):
            p = z[j, LID[:rows[i]["n_opts"]]].softmax(-1).tolist()
            out[i] = {"id": rows[i]["id"], "gold": rows[i]["gold"], "pred": max(range(len(p)), key=lambda q: p[q]), "probs": [round(v, 6) for v in p]}
with open(E["OUT"], "w", encoding="utf-8", newline="\n") as f:
    for o in out: f.write(json.dumps(o) + "\n")
acc = sum(o["pred"] == o["gold"] for o in out) / len(out)
print(f"[eval] {len(out)} rows in {time.time() - t0:.1f}s acc={acc:.4f} -> {E['OUT']}", flush=True)
