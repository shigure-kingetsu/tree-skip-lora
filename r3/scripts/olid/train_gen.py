# -*- coding: utf-8 -*-
"""Generic letter-answer LoRA trainer (one optimizer step = MICRO*ACCUM rows; loss on the answer letter only).
env: MODEL, TRAIN_DATA, TRAIN_OUT, EPOCHS, LR, SEED, [INIT], MICRO=16, ACCUM=2, LORA_R=16, LORA_ALPHA=32"""
import json, math, os, random, time, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, PeftModel
E = os.environ
MODEL, DATA, OUT = E["MODEL"], E["TRAIN_DATA"], E["TRAIN_OUT"]
EPOCHS, LR, SEED = float(E.get("EPOCHS", "1")), float(E.get("LR", "1e-4")), int(E.get("SEED", "1"))
MICRO, ACCUM = int(E.get("MICRO", "8")), int(E.get("ACCUM", "4"))
random.seed(SEED); torch.manual_seed(SEED)
tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda"); model.config.use_cache = False
if E.get("INIT"): model = PeftModel.from_pretrained(model, E["INIT"], is_trainable=True)
else: model = get_peft_model(model, LoraConfig(r=int(E.get("LORA_R", "16")), lora_alpha=int(E.get("LORA_ALPHA", "32")), lora_dropout=0.05, task_type="CAUSAL_LM",
                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
LID = [tok.encode(c, add_special_tokens=False)[0] for c in "ABCDEFGH"]
rows = [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()]
def enc(r):
    ids = tok.encode(tok.apply_chat_template(r["messages"][:1], tokenize=False, add_generation_prompt=True), add_special_tokens=False)
    return ids, LID[r["gold"]]
S = [enc(r) for r in rows]
total = max(int(E.get('MIN_STEPS', '0')), math.ceil(len(S) * EPOCHS / (MICRO * ACCUM))); warm = max(1, int(total * 0.05))
print(f"[train] {DATA} n={len(S)} mean_len={sum(len(s[0]) for s in S) / len(S):.1f} steps={total} LR={LR} SEED={SEED} MICRO={MICRO} ACCUM={ACCUM}", flush=True)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
order, step, t0 = [], 0, time.time(); model.train()
while step < total:
    opt.zero_grad(); tot = 0.0
    for _ in range(ACCUM):
        if len(order) < MICRO:
            o = list(range(len(S))); random.shuffle(o); order += o
        b = [S[i] for i in order[:MICRO]]; order = order[MICRO:]
        m = max(len(x[0]) for x in b)
        ids = torch.tensor([[tok.pad_token_id] * (m - len(x[0])) + x[0] for x in b], device="cuda")
        att = torch.tensor([[0] * (m - len(x[0])) + [1] * len(x[0]) for x in b], device="cuda")
        logits = model(input_ids=ids, attention_mask=att, logits_to_keep=1).logits[:, -1].float()
        loss = F.cross_entropy(logits, torch.tensor([x[1] for x in b], device="cuda"))
        (loss / ACCUM).backward(); tot += loss.item() / ACCUM
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    lr = LR * (step + 1) / warm if step < warm else LR * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    for g in opt.param_groups: g["lr"] = lr
    opt.step(); step += 1
    if step % 20 == 0 or step == total: print(f"step {step}/{total} loss {tot:.4f} lr {lr:.2e} {time.time() - t0:.0f}s", flush=True)
model.save_pretrained(OUT); print(f"Saved {OUT} in {time.time() - t0:.1f}s", flush=True)
