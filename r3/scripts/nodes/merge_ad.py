# -*- coding: utf-8 -*-
"""Merge two LoRA adapters by concatenation (delta = dA + dB, exact sum). env: MODEL, AD1, AD2, OUT, [W1=1, W2=1]"""
import os, shutil, torch
from transformers import AutoModelForCausalLM
from peft import PeftModel
E = os.environ
m = AutoModelForCausalLM.from_pretrained(E["MODEL"], dtype=torch.bfloat16)
m = PeftModel.from_pretrained(m, E["AD1"], adapter_name="a1")
m.load_adapter(E["AD2"], adapter_name="a2")
m.add_weighted_adapter(["a1", "a2"], [float(E.get("W1", "1")), float(E.get("W2", "1"))], "mg", combination_type="cat")
tmp = E["OUT"] + ".tmp"
m.save_pretrained(tmp, selected_adapters=["mg"])
src = os.path.join(tmp, "mg") if os.path.isdir(os.path.join(tmp, "mg")) else tmp
shutil.rmtree(E["OUT"], ignore_errors=True); shutil.move(src, E["OUT"]); shutil.rmtree(tmp, ignore_errors=True)
print("[merge] saved", E["OUT"], flush=True)
