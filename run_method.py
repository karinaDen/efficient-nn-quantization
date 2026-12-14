"""Квантизация одним методом семейства GPTQ (библиотека GPTQModel) и замеры.
Запускается из ноутбука отдельным процессом: если CUDA упадёт, ноутбук останется живым.
Печатает строку RESULT_JSON:{...} с метриками."""
import argparse, gc, json, os, shutil, time
# в Колабе 2 ядра CPU: GPTQModel по умолчанию берёт 1 CPU-воркера, а ему нужно минимум 2
os.environ.setdefault("GPTQMODEL_CPU_WORKERS", "4")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # в Kaggle две T4: меряем на одной, как в Colab
import torch
from datasets import load_dataset
from transformers import AutoTokenizer
import gptqmodel
from gptqmodel import BACKEND, GPTQModel, GPTQConfig, GPTAQConfig, FOEMConfig
print("версия gptqmodel:", getattr(gptqmodel, "__version__", "?"))
try:  # новый API (7.14+)
    from gptqmodel import CalibrationConfig
    def do_quantize(m, calib):
        m.quantize(CalibrationConfig(dataset=calib, batch_size=1))
except ImportError:  # старый API (7.10)
    def do_quantize(m, calib):
        m.quantize(calib, batch_size=1)

def _opt(name):
    return getattr(gptqmodel, name, None)

MODEL = "Qwen/Qwen2.5-1.5B"
SEQ_LEN, GEN_PROMPT, GEN_NEW, GEN_RUNS, DEV = 1024, 128, 128, 3, "cuda"

def _need(name):
    c = _opt(name)
    if c is None:
        raise SystemExit(f"{name} нет в установленной версии gptqmodel ({getattr(gptqmodel, '__version__', '?')}), нужна 7.14.0")
    return c

CONFIGS = {
    "gptq":      lambda: GPTQConfig(bits=4, group_size=128),
    "gptaq":     lambda: GPTQConfig(bits=4, group_size=128, gptaq=GPTAQConfig(alpha=0.25)),
    "foem":      lambda: GPTQConfig(bits=4, group_size=128, foem=FOEMConfig(alpha=0.0, beta=0.2)),
    "foemgptaq": lambda: GPTQConfig(bits=4, group_size=128, foem=FOEMConfig(alpha=0.25, beta=0.2)),
    "g2ptq":     lambda: GPTQConfig(bits=4, group_size=128, g2ptq=_need("G2PTQConfig")()),
    "admmq":     lambda: _need("ADMMQConfig")(bits=4, group_size=128),
    "jointq":    lambda: GPTQConfig(bits=4, group_size=128, jointq=_need("JointQConfig")()),
}

ap = argparse.ArgumentParser()
ap.add_argument("--slug", required=True, choices=list(CONFIGS))
ap.add_argument("--name", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(MODEL)
test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
enc = tok("\n\n".join(test["text"]), return_tensors="pt").input_ids

path = f"{a.out}/native_{a.slug}"
tfile = f"{path}/quant_time.json"
if not os.path.exists(f"{path}/quant_time.json"):
    shutil.rmtree(path, ignore_errors=True)
    train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    calib = [t for t in train["text"] if len(t) > 500][:128]
    t = time.time()
    m = GPTQModel.load(MODEL, CONFIGS[a.slug]())
    do_quantize(m, calib)
    qs = time.time() - t
    m.save(path)
    json.dump({"quant_s": qs}, open(tfile, "w"))
    del m; gc.collect(); torch.cuda.empty_cache()
quant_s = json.load(open(tfile))["quant_s"]

t = time.time()
# AUTO выбирает ядро Marlin, оно не собирается на T4/Colab: берём triton, запасной вариант torch
model = None
for be in (BACKEND.GPTQ_TRITON, BACKEND.GPTQ_TORCH):
    try:
        # T4 не умеет bfloat16 (compute capability 7.5), поэтому инференс строго в float16
        model = GPTQModel.load(path, backend=be, dtype=torch.float16)
        print("ядро для инференса:", be)
        break
    except Exception as e:
        print("ядро", be, "не подошло:", repr(e)[:200])
if model is None:
    raise SystemExit("не удалось загрузить модель ни с одним ядром")
load_s = time.time() - t
disk = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs) / 1e9
torch.cuda.reset_peak_memory_stats()

@torch.no_grad()
def perplexity():
    nll, cnt = 0.0, 0
    for i in range(enc.shape[1] // SEQ_LEN):
        ids = enc[:, i * SEQ_LEN:(i + 1) * SEQ_LEN].to(DEV)
        out = model(ids)
        logits = (out.logits if hasattr(out, "logits") else out[0])[:, :-1].float()
        nll += torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), reduction="sum").item()
        cnt += ids.size(1) - 1
    return float(torch.exp(torch.tensor(nll / cnt)))

@torch.no_grad()
def speed():
    ids = enc[:, :GEN_PROMPT].to(DEV)
    kw = dict(max_new_tokens=GEN_NEW, min_new_tokens=GEN_NEW, do_sample=False, pad_token_id=tok.eos_token_id)
    model.generate(ids, **{**kw, "max_new_tokens": 16, "min_new_tokens": 16})
    rates = []
    for _ in range(GEN_RUNS):
        torch.cuda.synchronize(); t0 = time.time()
        model.generate(ids, **kw)
        torch.cuda.synchronize(); rates.append(GEN_NEW / (time.time() - t0))
    return sum(rates) / len(rates)

ppl = perplexity()
tps = speed()
r = dict(method=a.name, ppl=round(ppl, 3), tokens_per_s=round(tps, 1),
         peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
         weights_mem_gb=round(torch.cuda.memory_allocated() / 1e9, 2),
         disk_gb=round(disk, 2), load_s=round(load_s, 1), quant_min=round(quant_s / 60, 1))
print("RESULT_JSON:" + json.dumps(r, ensure_ascii=False))
