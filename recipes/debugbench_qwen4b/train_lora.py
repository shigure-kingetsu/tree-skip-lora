#!/usr/bin/env python3
"""
Exact-step single-token LoRA trainer for Qwen3.5-4B on DebugBench (19-class closed-set A-S).
Guarantees:
  - Exact MAX_STEPS optimizer steps with ZERO empty micro-batches.
  - Identical prompt truncation (MAX_PROMPT_LEN = MAX_LEN - 2) as eval_logits.py.
  - Assistant-only 2-token [Letter, EOS] cross-entropy loss (enable_thinking=False, use_kernels=False).
  - Saves ONLY OUT_DIR/final (zero test-set checkpoint picking).
"""
import os, json, time, math, random
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, PeftModel

MODEL_DIR = os.environ.get("MODEL_DIR", "Qwen/Qwen3.5-4B")
DATA_PATH = os.environ["DATA_PATH"]
OUT_DIR = os.environ["OUT_DIR"]
INIT_ADAPTER = os.environ.get("INIT", "")
MAX_STEPS = int(os.environ["MAX_STEPS"])
LR = float(os.environ.get("LR", "1.5e-4"))
MICRO = int(os.environ.get("MICRO", "2"))
ACCUM = int(os.environ.get("ACCUM", "16"))
R = int(os.environ.get("LORA_R", "16"))
ALPHA = int(os.environ.get("LORA_ALPHA", "32"))
MAX_LEN = int(os.environ.get("MAX_LEN", "896"))
SEED = int(os.environ.get("SEED", "42"))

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

    letter_ids = {}
    for ch in LETTERS:
        ids = tok.encode(ch, add_special_tokens=False)
        assert len(ids) == 1, f"Letter {ch} tokenized to {ids}"
        letter_ids[ch] = ids[0]

    with open(DATA_PATH, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]

    encoded = []
    truncated = 0
    for r in rows:
        p_ids, tr = encode_prompt(tok, r["prompt"])
        if tr:
            truncated += 1
        ans_id = letter_ids[r["answer"]]
        full_ids = p_ids + [ans_id, tok.eos_token_id]
        labels = [-100] * len(p_ids) + [ans_id, tok.eos_token_id]
        encoded.append((full_ids, labels))

    mean_l = sum(len(x[0]) for x in encoded) / len(encoded)
    print(f"[train] {DATA_PATH} | n={len(encoded)} truncated={truncated} mean_len={mean_l:.1f} | MAX_STEPS={MAX_STEPS} LR={LR} SEED={SEED}", flush=True)

    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False
        ).to("cuda:0")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda:0")
    model.config.use_cache = False

    if INIT_ADAPTER:
        print(f"[train] Continuing from INIT adapter: {INIT_ADAPTER}", flush=True)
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
        order.extend(idx)
        ep += 1
    order = order[:need_samples]

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)

    def get_lr(step_zero_idx):
        if step_zero_idx < warmup_steps:
            return LR * (step_zero_idx + 1) / warmup_steps
        prog = (step_zero_idx - warmup_steps) / max(1, MAX_STEPS - warmup_steps)
        return LR * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    def collate(batch):
        max_l = max(len(x[0]) for x in batch)
        input_ids = torch.full((len(batch), max_l), tok.pad_token_id, dtype=torch.long)
        attn_mask = torch.zeros((len(batch), max_l), dtype=torch.long)
        labels = torch.full((len(batch), max_l), -100, dtype=torch.long)
        for i, (ids, lbs) in enumerate(batch):
            L = len(ids)
            input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
            attn_mask[i, :L] = 1
            labels[i, :L] = torch.tensor(lbs, dtype=torch.long)
        return input_ids.cuda(), attn_mask.cuda(), labels.cuda()

    model.train()
    t0 = time.time()
    running_loss = 0.0
    running_cnt = 0
    for step in range(1, MAX_STEPS + 1):
        lr_now = get_lr(step - 1)
        for g in opt.param_groups:
            g["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        base_idx = (step - 1) * eff_bs
        step_loss = 0.0
        for m in range(ACCUM):
            s_i = base_idx + m * MICRO
            batch = [encoded[i] for i in order[s_i : s_i + MICRO]]
            input_ids, attn_mask, labels = collate(batch)
            out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
            loss = out.loss / ACCUM
            loss.backward()
            step_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running_loss += step_loss
        running_cnt += 1

        if step % 20 == 0 or step == 1 or step == MAX_STEPS:
            avg_l = running_loss / max(1, running_cnt)
            running_loss, running_cnt = 0.0, 0
            elapsed = time.time() - t0
            eta = elapsed / step * (MAX_STEPS - step)
            print(f"step {step:4d}/{MAX_STEPS} | avg_loss={avg_l:.4f} | lr={lr_now:.2e} | {elapsed:.0f}s (eta {eta:.0f}s)", flush=True)

    final_dir = os.path.join(OUT_DIR, "final")
    model.save_pretrained(final_dir)
    meta = {
        "data_path": DATA_PATH, "init_adapter": INIT_ADAPTER, "max_steps": MAX_STEPS,
        "lr": LR, "eff_bs": eff_bs, "lora_r": R, "lora_alpha": ALPHA,
        "seed": SEED, "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, "train_meta.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved {final_dir} in {meta['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
