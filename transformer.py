"""Fine-tune PhoBERT / XLM-R on UIT-ViSFD. Usage: python transformer.py <data_dir> <model> <sentiment|aspect> [seed]"""
import json, sys, time
import numpy as np, torch
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, accuracy_score, classification_report
from transformers import AutoTokenizer, AutoModelForSequenceClassification, set_seed
from underthesea import word_tokenize
from prep import load, clean, ASPECTS, SENT

data_dir, name, task = sys.argv[1:4]
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 42
set_seed(seed)
dev_ = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(name)

def prepare(split):
    d = load(f"{data_dir}/{split}.csv")
    if task == "sentiment":
        d = d[d.sentiment.notna()]
        y = torch.tensor(d.sentiment.map(SENT.index).to_numpy())
    else:
        y = torch.tensor([[a in f for a in ASPECTS] for f in d.found], dtype=torch.float)
    x = [clean(c) for c in d.comment]
    if "phobert" in name:
        # shortcut: underthesea segmentation; PhoBERT authors recommend VnCoreNLP, switch for the final numbers
        x = [word_tokenize(t, format="text") for t in x]
    return x, y

def batches(x, y, size=16, shuffle=False):
    """Yield (indices, encodings, labels); similar lengths share a batch so CPU time is not spent on padding."""
    order = torch.randperm(len(x)).tolist() if shuffle else list(range(len(x)))
    pool = size * 50 if shuffle else len(x)
    order = [i for k in range(0, len(order), pool) for i in sorted(order[k:k + pool], key=lambda j: len(x[j]))]
    groups = [order[i:i + size] for i in range(0, len(order), size)]
    if shuffle:
        groups = [groups[g] for g in torch.randperm(len(groups))]
    for ix in groups:
        enc = tok([x[j] for j in ix], truncation=True, max_length=128, padding=True, return_tensors="pt")
        yield ix, enc.to(dev_), y[ix].to(dev_)

tr, dv, te = prepare("Train"), prepare("Dev"), prepare("Test")
kind = "single_label_classification" if task == "sentiment" else "multi_label_classification"
model = AutoModelForSequenceClassification.from_pretrained(
    name, num_labels=len(SENT if task == "sentiment" else ASPECTS), problem_type=kind).to(dev_)
if task == "sentiment":   # same class balancing as the baselines
    w = compute_class_weight("balanced", classes=np.arange(len(SENT)), y=tr[1].numpy())
    loss_fn = torch.nn.CrossEntropyLoss(torch.tensor(w, dtype=torch.float, device=dev_))
else:
    loss_fn = torch.nn.BCEWithLogitsLoss()
opt = torch.optim.AdamW(model.parameters(), lr=2e-5)

@torch.no_grad()
def predict(split):
    model.eval()
    ix, out = zip(*[(i, model(**enc).logits.cpu()) for i, enc, _ in batches(*split, size=64)])
    out = torch.cat(out)[torch.tensor(sum(ix, [])).argsort()]   # back to the original row order
    return (out.argmax(1) if task == "sentiment" else (out > 0).int()).numpy()

best, state, t0, bad = -1, None, time.time(), 0
for epoch in range(3):   # shortcut: 3 epochs for CPU; raise to 5 on a GPU
    model.train()
    for step, (_, enc, y) in enumerate(batches(*tr, shuffle=True)):
        if step % 100 == 0:
            print(f"  step {step} ({time.time() - t0:.0f}s)", flush=True)
        loss_fn(model(**enc).logits, y).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad()
    score = f1_score(dv[1].numpy(), predict(dv), average="macro")
    print(f"epoch {epoch + 1} dev macro-F1 {score:.4f} ({time.time() - t0:.0f}s)", flush=True)
    if score > best:
        best, bad, state = score, 0, {k: v.cpu().clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad == 2:
            break
model.load_state_dict(state)
tag = f"{name.split('/')[-1]}_{task}_{seed}"
model.save_pretrained(tag); tok.save_pretrained(tag)
y, p = te[1].numpy(), predict(te)
res = {"model": name, "task": task, "seed": seed, "dev_macro_f1": best, "train_seconds": time.time() - t0,
       "macro_f1": f1_score(y, p, average="macro"), "micro_f1": f1_score(y, p, average="micro"),
       "accuracy": accuracy_score(y, p),
       "per_class": classification_report(y, p, output_dict=True, zero_division=0,
                                          target_names=SENT if task == "sentiment" else ASPECTS)}
json.dump(res, open(f"{tag}.json", "w"), indent=1)
print({k: res[k] for k in ("macro_f1", "micro_f1", "accuracy")})
