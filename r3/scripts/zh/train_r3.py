# -*- coding: utf-8 -*-
# LoRA training script for the Chinese decision task (public copy: comments translated to English, code unchanged).
# Backbone chinese-decision-4b, use_kernels=False.
# Hyper-parameters (Stage defaults; R3 overrides via environment): r16/alpha32/dropout0.05, q,k,v,o + gate,up,down, lr 1e-4 cosine, warmup 5%,
# weight_decay 0.01, batch 32 = micro 4 x accum 8, 2 epochs, assistant-only cross-entropy on [letter, EOS]
# keeps several checkpoints
import json, math, os, random, sys, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

MODEL = os.environ.get('BASE', '/root/t/dec4b')
DATA = os.environ['TRAIN_DATA']  # comma-separated list of jsonl files
OUT = os.environ['TRAIN_OUT']
MAX_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else None  # smoke mode: limit the number of steps
LR, EPOCHS, MICRO, ACCUM, WD, WARMUP = float(os.environ.get('LR', '1e-4')), int(os.environ.get('EPOCHS', '2')), int(os.environ.get('MICRO', '4')), int(os.environ.get('ACCUM', '8')), 0.01, 0.05
SEED = int(os.environ.get('SEED', '20261205'))  # R3: seed from the environment
random.seed(SEED); torch.manual_seed(SEED)

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = 'left'
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
                                             attn_implementation='sdpa', use_kernels=False).to('cuda')
model.config.use_cache = False
cfg = LoraConfig(r=int(os.environ.get('LORA_R','16')), lora_alpha=int(os.environ.get('LORA_ALPHA','32')), lora_dropout=0.05, task_type='CAUSAL_LM',
                 target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'])
if os.environ.get('GC') == '1':  # gradient checkpointing (linear-attention activations do not fit micro-batch 4 on a 3090 otherwise)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
if os.environ.get('INIT'):  # Stage 2 continues from the Stage-1 adapter
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, os.environ['INIT'], is_trainable=True)
else:
    model = get_peft_model(model, cfg)
model.print_trainable_parameters()

def tokenize(msgs):
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    ids = tok.encode(prompt, add_special_tokens=False)
    ans = msgs[-1]['content'].strip()
    tgt = tok.encode(ans, add_special_tokens=False) + [tok.eos_token_id]
    # label alignment: the second-to-last prompt position predicts the letter, the letter position predicts EOS, the last position is ignored
    return ids + tgt, [-100] * (len(ids) - 1) + tgt + [-100]

data = [json.loads(l) for f in DATA.split(',') for l in open(f, encoding='utf-8') if l.strip()]
random.shuffle(data)
samples = [tokenize(s['messages']) for s in data]
print('train samples:', len(samples), flush=True)
lens = [len(s[0]) for s in samples]
print('len min/max/mean/P99:', min(lens), max(lens), round(sum(lens)/len(lens), 1),
      sorted(lens)[int(len(lens)*0.99)], flush=True)
# pre-training check: the only positions with labels != -100 must be exactly [letter, EOS]
print('== label mask 检查（前 2 条）==', flush=True)
for k in range(2):
    ids, lab = samples[k]
    nz = [(i, tok.decode([ids[i]])) for i in range(len(lab)) if lab[i] != -100]
    print('sample', k, 'seq_len', len(ids), '有效label位置:', nz,
          'eos_label_ok:', lab[-1] == tok.eos_token_id,
          'pad_is_eos:', tok.pad_token_id == tok.eos_token_id, flush=True)
assert all(len([1 for i in range(len(l)) if l[i] != -100]) == 2 for _, l in samples), 'label 数不为 2'
assert all(l[-1] == -100 and l[-2] != -100 and l[-3] != -100 for _, l in samples), '标签不在末尾 -3、-2 两位'
print('== label mask 检查通过：全部样本有效 label = 2（字母+EOS）==', flush=True)
steps_per_epoch = math.ceil(len(samples) / (MICRO * ACCUM))
total_steps = steps_per_epoch * EPOCHS
warmup_steps = int(total_steps * WARMUP)
print('steps_per_epoch', steps_per_epoch, 'total', total_steps, 'warmup', warmup_steps, flush=True)

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=WD)
os.makedirs(OUT, exist_ok=True)

def lr_at(step):
    if step < warmup_steps:
        return LR * (step + 1) / max(1, warmup_steps)
    t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return LR * 0.5 * (1 + math.cos(math.pi * t))

EVAL_FILE = os.environ.get('EVAL_FILE'); EVAL_EVERY = int(os.environ.get('EVAL_EVERY', '40'))
LETTERS = 'ABCDEFGHIJ'; LID = [tok.encode(c, add_special_tokens=False)[0] for c in LETTERS]
EV = [json.loads(l) for l in open(EVAL_FILE, encoding='utf-8') if l.strip()] if EVAL_FILE else []
NEGK = {'L2a': '没有', 'L2b': '没有', 'L2c': '没有', 'B1a': '没变', 'B1b': '一致'}
POSK = {'L2a': '有', 'L2b': '有', 'L2c': '有', 'B1a': '变了'}
def quick_eval(step):
    # periodic evaluation on a small evaluation set every EVAL_EVERY steps, printed as one [EVAL] line
    if not EV: return
    model.eval(); res = {}
    with torch.inference_mode():
        for x in EV:
            c = x['messages'][0]['content']
            opts = [ln.split(': ', 1)[1].split(' — ')[0] for ln in c.split('候选项：\n', 1)[1].split('\n') if len(ln) > 2 and ln[1:3] == ': ']
            ids = tok.encode(tok.apply_chat_template([{'role': 'user', 'content': c}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
            z = model(input_ids=torch.tensor([ids], device='cuda'), logits_to_keep=1, use_cache=False).logits[0, -1, LID[:len(opts)]].float()
            p = z.softmax(-1).tolist(); pr = opts[max(range(len(p)), key=lambda i: p[i])]
            res.setdefault(x['layer'], []).append((x['gold'], pr, dict(zip(opts, p))))
    out = []
    for L, R in sorted(res.items()):
        acc = sum(g == pr for g, pr, _ in R) / len(R)
        NK = NEGK.get(L) or ('都没有' if L.startswith('op') else None)
        if NK:
            neg = [r for r in R if r[0] == NK]; pos = [r for r in R if r[0] != NK]
            rec = sum(r[1] != NK for r in pos) / max(1, len(pos)); fpr = sum(r[1] != NK for r in neg) / max(1, len(neg))
            ex = sum(r[1] == r[0] for r in pos) / max(1, len(pos))
            pm = sum(1 - r[2].get(NK, 0) for r in neg) / max(1, len(neg))
            out.append(f"{L} 召回{rec:.2f}(全对{ex:.2f}) 误报{fpr:.2f} 干净句平均有错概率{pm:.2f}")
        else:
            out.append(f"{L} 准{acc:.2f}")
    print(f"[EVAL] step {step} | " + " | ".join(out), flush=True)
    model.train()

def save_ckpt(step):
    path = os.path.join(OUT, f'step-{step:04d}')
    model.save_pretrained(path)
    print('CKPT saved', path, flush=True)

step = 0
for epoch in range(EPOCHS):
    random.shuffle(samples)
    micro = 0
    ep_steps = 0
    ep_loss = 0.0
    opt.zero_grad()
    for i in range(0, len(samples), MICRO):
        rows = samples[i:i + MICRO]
        m = max(len(r[0]) for r in rows)
        ids = torch.tensor([[tok.pad_token_id] * (m - len(r[0])) + r[0] for r in rows], device='cuda')
        att = torch.tensor([[0] * (m - len(r[0])) + [1] * len(r[0]) for r in rows], device='cuda')
        lab = torch.tensor([[(-100)] * (m - len(r[0])) + r[1] for r in rows], device='cuda')
        # keep only the logits of the last 3 positions (left padding, labels fixed at -3 and -2) to save memory with a 250k vocabulary
        logits = model(input_ids=ids, attention_mask=att, use_cache=False, logits_to_keep=3).logits
        loss = F.cross_entropy(logits[:, :2].reshape(-1, logits.size(-1)).float(), lab[:, -3:-1].reshape(-1), ignore_index=-100)
        (loss / ACCUM).backward()
        ep_loss += loss.item()
        micro += 1
        if micro % ACCUM == 0:
            total_norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            for g in opt.param_groups:
                g['lr'] = lr_at(step)
            opt.step(); opt.zero_grad()
            step += 1
            ep_steps += 1
            if EV and step % EVAL_EVERY == 0:
                quick_eval(step)
            if step % 10 == 0:
                print(f'epoch {epoch} step {step}/{total_steps} loss {round(ep_loss / ep_steps, 4)} '
                      f'grad_norm {round(float(total_norm), 3)} lr {opt.param_groups[0]["lr"]:.2e}', flush=True)
            # save 3 intermediate checkpoints per epoch plus the end of the epoch
            if False:  # R3: keep only the final checkpoint
                save_ckpt(step)
            if MAX_STEPS and step >= MAX_STEPS:
                save_ckpt(step)
                print('SMOKE DONE at step', step, flush=True)
                sys.exit(0)
    # end of epoch (save if the last step was not already saved)
    save_ckpt(step)
print('TRAIN DONE total_steps', step, flush=True)
