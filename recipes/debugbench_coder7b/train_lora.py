#!/usr/bin/env python3
"""
Exact-step single-token LoRA trainer for Qwen2.5-Coder-7B-Instruct on Clean 16-class DebugBench (A-P).
Identical prompt truncation (MAX_PROMPT_LEN = MAX_LEN - 2) as eval_logits.py; final checkpoint only.
"""
import os, json, time, math, random
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, PeftModel

MODEL_DIR = os.environ.get("MODEL_DIR", "Qwen/Qwen2.5-Coder-7B-Instruct")
DATA_PATH = os.environ["DATA_PATH"]
OUT_DIR = os.environ["OUT_DIR"]
INIT_ADAPTER = os.environ.get("INIT", "")
MAX_STEPS = int(os.environ["MAX_STEPS"])
LR = float(os.environ.get("LR", "1e-4"))
MICRO = int(os.environ.get("MICRO", "2"))
ACCUM = int(os.environ.get("ACCUM", "16"))
R = int(os.environ.get("LORA_R", "16"))
ALPHA = int(os.environ.get("LORA_ALPHA", "32"))
MAX_LEN = int(os.environ.get("MAX_LEN", "896"))
SEED = int(os.environ.get("SEED", "42"))

LETTERS = [chr(ord("A") + i) for i in range(16)]
MAX_PROMPT_LEN = MAX_LEN - 2


def encode_prompt(tok, prompt_text: str):
    s = tok.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tok.encode(s, add_special_tokens=False)
    truncated = False
    if len(ids) > MAX_PROMPT_LEN:
        keep_tail = min(320, MAX_PROMPT_LEN // 2)
        ids = ids[: MAX_PROMPT_LEN - keep_tail] + ids[-keep_tail:]
        truncated = True
    return ids, truncated


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    letter_ids = {ch: tok.encode(ch, add_special_tokens=False)[0] for ch in LETTERS}

    rows = [json.loads(l) for l in open(DATA_PATH, encoding="utf-8") if l.strip()]
    encoded, truncated = [], 0
    for r in rows:
        p_ids, tr = encode_prompt(tok, r["prompt"])
        truncated += int(tr)
        ans_id = letter_ids[r["answer"]]
        encoded.append((p_ids + [ans_id, tok.eos_token_id], [-100] * len(p_ids) + [ans_id, tok.eos_token_id]))

    print(f"[train] {DATA_PATH} | n={len(encoded)} trunc={truncated} mean_len={sum(len(x[0]) for x in encoded)/len(encoded):.1f} | MAX_STEPS={MAX_STEPS} LR={LR} SEED={SEED}", flush=True)

    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa")
    model.config.use_cache = False

    if INIT_ADAPTER:
        print(f"[train] Continuing from INIT: {INIT_ADAPTER}", flush=True)
        model = PeftModel.from_pretrained(model, INIT_ADAPTER, is_trainable=True)
    else:
        cfg = LoraConfig(
            r=R, lora_alpha=ALPHA, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, cfg)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    eff_bs = MICRO * ACCUM
    need_samples = MAX_STEPS * eff_bs
    warmup_steps = max(1, int(round(MAX_STEPS * 0.05)))
    order = []
    ep = 0
    while len(order) < need_samples:
        idx = list(range(len(encoded)))
        random.Random(SEED + ep * 997).shuffle(idx)
        order.extend(idx); ep += 1
    order = order[:need_samples]

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)

    def get_lr(s0):
        if s0 < warmup_steps:
            return LR * (s0 + 1) / warmup_steps
        prog = (s0 - warmup_steps) / max(1, MAX_STEPS - warmup_steps)
        return LR * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    def collate(batch):
        max_l = max(len(x[0]) for x in batch)
        inp = torch.full((len(batch), max_l), tok.pad_token_id, dtype=torch.long)
        msk = torch.zeros((len(batch), max_l), dtype=torch.long)
        lbs = torch.full((len(batch), max_l), -100, dtype=torch.long)
        for i, (ids, lb) in enumerate(batch):
            L = len(ids)
            inp[i, :L] = torch.tensor(ids, dtype=torch.long)
            msk[i, :L] = 1
            lbs[i, :L] = torch.tensor(lb, dtype=torch.long)
        return inp.cuda(), msk.cuda(), lbs.cuda()

    model.train()
    t0 = time.time()
    rl = rc = 0
    for step in range(1, MAX_STEPS + 1):
        lr_now = get_lr(step - 1)
        for g in opt.param_groups:
            g["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        base_idx = (step - 1) * eff_bs
        sl = 0.0
        for m in range(ACCUM):
            s_i = base_idx + m * MICRO
            batch = [encoded[i] for i in order[s_i : s_i + MICRO]]
            inp, msk, lbs = collate(batch)
            loss = model(input_ids=inp, attention_mask=msk, labels=lbs).loss / ACCUM
            loss.backward()
            sl += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        rl += sl; rc += 1
        if step % 20 == 0 or step == 1 or step == MAX_STEPS:
            el = time.time() - t0
            print(f"step {step:4d}/{MAX_STEPS} | avg_loss={rl/rc:.4f} | lr={lr_now:.2e} | {el:.0f}s (eta {el/step*(MAX_STEPS-step):.0f}s)", flush=True)
            rl = rc = 0

    final_dir = os.path.join(OUT_DIR, "final")
    model.save_pretrained(final_dir)
    print(f"Saved {final_dir} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
