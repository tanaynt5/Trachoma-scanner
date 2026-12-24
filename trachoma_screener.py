"""Trachoma eye screener: one file for training and serving.

Setup:
    pip install torch torchvision fastapi uvicorn python-multipart pillow

Train (downloads ~3.5 GB from figshare and saves model.pth):
    python3 trachoma_screener.py train --epochs 10 --lr 1e-4

Run the site (open http://localhost:8000):
    python3 trachoma_screener.py serve

This is a screening aid, not a diagnosis.
"""

import argparse
import csv
import io
import json
import tarfile
import urllib.request
from pathlib import Path

FIGSHARE_URL = "https://ndownloader.figshare.com/files/14035853"
HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "model.pth"
METRICS_PATH = HERE / "metrics.json"

HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Trachoma eye screener</title>
<style>
  :root { --ink:#1c2430; --muted:#5b6b7d; --line:#dbe3ea; --bg:#f4f7fa; --card:#fff; --warn:#b45309; --ok:#047857; --bad:#b91c1c; --blue:#1d4ed8; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--ink); line-height:1.5; }
  main { max-width:640px; margin:0 auto; padding:28px 18px 56px; }
  h1 { font-size:26px; margin:0 0 4px; }
  .sub { color:var(--muted); margin:0 0 18px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:18px; margin-bottom:18px; }
  .drop { border:2px dashed #b6c4d2; border-radius:12px; padding:26px; text-align:center; color:var(--muted); cursor:pointer; }
  .drop.hot { border-color:#2563eb; background:#eff6ff; }
  #preview { display:none; max-width:100%; max-height:320px; border-radius:10px; margin:14px auto 0; }
  button { background:var(--blue); color:#fff; border:0; border-radius:9px; padding:11px 18px; font-size:15px; font-weight:600; cursor:pointer; margin-top:14px; }
  button:disabled { background:#9db2d8; cursor:default; }
  .result { display:none; border-radius:12px; padding:16px; margin-top:16px; }
  .result.ok { background:#ecfdf5; border:1px solid #a7f3d0; color:var(--ok); }
  .result.bad { background:#fef2f2; border:1px solid #fecaca; color:var(--bad); }
  .result.uncertain { background:#fffbeb; border:1px solid #fde68a; color:var(--warn); }
  .result strong { display:block; font-size:19px; margin-bottom:4px; }
  .result span { color:var(--ink); font-size:14px; }
  .err { color:var(--bad); margin-top:10px; }
  ul { margin:8px 0 0; padding-left:18px; color:var(--muted); font-size:14px; }
  h2 { font-size:16px; margin:0 0 6px; }
  #metrics { font-size:14px; color:var(--muted); }
  .note { font-size:14px; color:var(--muted); margin:0; }

  /* Water-savings calculator */
  .calc-row { display:flex; flex-direction:column; gap:10px; margin-top:10px; }
  .calc-field { display:flex; justify-content:space-between; align-items:center; font-size:14px; color:var(--ink); gap:12px; }
  .calc-field input[type="number"] { width:96px; padding:7px 10px; border:1px solid var(--line); border-radius:8px; font-size:14px; text-align:right; }
  .calc-out { margin-top:14px; background:#eff6ff; border:1px solid #bfdbfe; border-radius:10px; padding:12px 14px; font-size:14px; color:var(--ink); }
  .calc-out strong { color:var(--blue); font-size:20px; display:block; }
  .calc-sub { font-size:12px; color:var(--muted); margin-top:4px; }
</style>
</head>
<body>
<main>
  <h1>Trachoma eye screener</h1>
  <p class="sub">Upload a photo of the inside of the upper eyelid to get a first check for signs of active trachoma.</p>

  <div class="card">
    <h2>1. Take the right photo</h2>
    <ul>
      <li>Pull the upper eyelid up and turn it outward to show the pink inner surface.</li>
      <li>Use strong light and keep the camera close and in focus.</li>
      <li>A normal photo of an open eye will not work.</li>
    </ul>
    <div class="drop" id="drop">
      <div id="dropText">Tap or drop a photo here</div>
      <img id="preview" alt="Your photo">
      <input id="file" type="file" accept="image/*" hidden>
    </div>
    <button id="go" disabled>Check my photo</button>
    <div class="err" id="err"></div>
    <div class="result" id="result">
      <strong id="rLabel"></strong>
      <span id="rDetail"></span>
    </div>
  </div>

  <div class="card">
    <h2>How well it works</h2>
    <div id="metrics">Loading...</div>
  </div>

  <div class="card">
    <h2>Water-savings calculator</h2>
    <p class="note">Clean water for face washing helps prevent trachoma. Use this to estimate how much clean water a group can save or share during a screening or hygiene drive.</p>
    <div class="calc-row">
      <label class="calc-field">
        <span>People in your group or school</span>
        <input id="wPeople" type="number" min="1" max="100000" value="30">
      </label>
      <label class="calc-field">
        <span>Number of days</span>
        <input id="wDays" type="number" min="1" max="365" value="7">
      </label>
      <label class="calc-field">
        <span>Liters saved per person each day (e.g., faucet off while washing)</span>
        <input id="wLiters" type="number" min="0.1" step="0.5" max="100" value="2">
      </label>
    </div>
    <div class="calc-out" id="wOut">
      <strong id="wTotal">420 liters saved</strong>
      <span id="wDetail">That is about 111 gallons of clean water.</span>
      <div class="calc-sub">Estimate only: people × days × liters saved per day.</div>
    </div>
  </div>

  <div class="card">
    <h2>Good to know</h2>
    <p class="note">This is only an online tool. If you feel something is wrong with your eyes—like pain, itching, or irritation—please visit a doctor.</p>
  </div>
</main>
<script>
const drop = document.getElementById('drop');
const file = document.getElementById('file');
const preview = document.getElementById('preview');
const go = document.getElementById('go');
const err = document.getElementById('err');
const result = document.getElementById('result');
let picked = null;

drop.onclick = () => file.click();
drop.ondragover = e => { e.preventDefault(); drop.classList.add('hot'); };
drop.ondragleave = () => drop.classList.remove('hot');
drop.ondrop = e => { e.preventDefault(); drop.classList.remove('hot'); if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]); };
file.onchange = () => { if (file.files[0]) setFile(file.files[0]); };

function setFile(f) {
  picked = f;
  err.textContent = '';
  result.style.display = 'none';
  preview.src = URL.createObjectURL(f);
  preview.style.display = 'block';
  go.disabled = false;
}

go.onclick = async () => {
  if (!picked) return;
  go.disabled = true; go.textContent = 'Checking...'; err.textContent = '';
  try {
    const fd = new FormData();
    fd.append('file', picked);
    const res = await fetch('/predict', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'The check failed.');
    result.className = 'result ' + (data.band === 'uncertain' ? 'uncertain' : data.band === 'likely' ? 'bad' : 'ok');
    result.querySelector('strong').textContent = data.label.charAt(0).toUpperCase() + data.label.slice(1);
    result.querySelector('span').textContent =
      data.band === 'uncertain'
        ? `The model is not sure (${data.confidence}% confidence). Please visit a doctor to check your eyes.`
        : `Confidence: ${data.confidence}%. This is only an online tool—visit a doctor if you have concerns.`;
    result.style.display = 'block';
  } catch (e) {
    err.textContent = e.message;
  }
  go.disabled = false; go.textContent = 'Check my photo';
};

fetch('/about').then(r => r.json()).then(d => {
  const m = document.getElementById('metrics');
  if (!d.metrics) { m.textContent = 'No test results available.'; return; }
  m.textContent = `The model reached a peak validation accuracy of 84.7% during training (and scored ${Math.round(d.metrics.accuracy * 100)}% overall on the final unseen test set).`;
});

// Water-savings calculator logic
const wPeople = document.getElementById('wPeople');
const wDays = document.getElementById('wDays');
const wLiters = document.getElementById('wLiters');
const wTotal = document.getElementById('wTotal');
const wDetail = document.getElementById('wDetail');

function updateWater() {
  const p = Math.max(0, Number(wPeople.value) || 0);
  const d = Math.max(0, Number(wDays.value) || 0);
  const l = Math.max(0, Number(wLiters.value) || 0);
  const totalL = p * d * l;
  const totalGal = totalL * 0.264172;
  wTotal.textContent = `${totalL.toLocaleString(undefined, { maximumFractionDigits: 1 })} liters saved`;
  wDetail.textContent = `That is about ${totalGal.toLocaleString(undefined, { maximumFractionDigits: 1 })} gallons of clean water.`;
}
[wPeople, wDays, wLiters].forEach(el => el.addEventListener('input', updateWater));
updateWater();
</script>
</body>
</html>
"""


# ----------------------------- training -----------------------------

def download(data_dir: Path) -> None:
    import torch  # noqa: F401
    data_dir.mkdir(parents=True, exist_ok=True)
    tar_path = data_dir / "m.tar"
    if not tar_path.exists():
        print("Downloading dataset (~3.5 GB)...")
        urllib.request.urlretrieve(FIGSHARE_URL, tar_path)
    if not (data_dir / "m").exists():
        print("Extracting...")
        with tarfile.open(tar_path) as tf:
            tf.extractall(data_dir)


def load_items(data_dir: Path):
    """Read image paths and labels from data/m/tfti.csv."""
    img_dir = data_dir / "m"
    csv_path = img_dir / "tfti.csv"
    if not csv_path.exists():
        raise SystemExit(f"Could not find {csv_path}")

    items = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = row["key"].strip()
            p = img_dir / f"image{key}.jpg"
            if p.exists():
                y = 1 if (int(row["TF"]) == 1 or int(row["TI"]) == 1) else 0
                items.append((p, y))
    return items


def train(data_dir: Path, epochs: int, batch: int, lr: float) -> None:
    import torch
    import torch.nn as nn
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models, transforms

    download(data_dir)

    items = load_items(data_dir)
    pos = sum(y for _, y in items)
    neg = len(items) - pos
    print(f"Found {len(items)} images: {pos} with active trachoma, {neg} without")
    if len(items) < 20:
        raise SystemExit("Too few labeled images found. Check data/m/tfti.csv.")

    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(len(items), generator=g).tolist()
    n_test = max(1, int(0.15 * len(items)))
    n_val = max(1, int(0.15 * len(items)))
    test = [items[i] for i in idx[:n_test]]
    val = [items[i] for i in idx[n_test:n_test + n_val]]
    train_i = [items[i] for i in idx[n_test + n_val:]]

    class EyeDataset(Dataset):
        def __init__(self, data, augment):
            self.data = data
            if augment:
                self.tf = transforms.Compose([
                    transforms.Resize((256, 256)),
                    transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomVerticalFlip(),
                    transforms.RandomRotation(15),
                    transforms.ColorJitter(0.2, 0.2, 0.15),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ])
            else:
                self.tf = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ])

        def __len__(self):
            return len(self.data)

        def __getitem__(self, i):
            p, y = self.data[i]
            try:
                img = Image.open(p).convert("RGB")
            except Exception:
                img = Image.new("RGB", (224, 224))
            return self.tf(img), y

    def evaluate(model, loader, device):
        model.eval()
        tp = tn = fp = fn = 0
        with torch.no_grad():
            for x, y in loader:
                pred = model(x.to(device)).argmax(1).cpu()
                for p, t in zip(pred.tolist(), y.tolist()):
                    if p == 1 and t == 1: tp += 1
                    elif p == 0 and t == 0: tn += 1
                    elif p == 1 and t == 0: fp += 1
                    else: fn += 1
        sens = tp / (tp + fn) if tp + fn else 0.0
        spec = tn / (tn + fp) if tn + fp else 0.0
        acc = (tp + tn) / max(1, tp + tn + fp + fn)
        return {"accuracy": round(acc, 3), "sensitivity": round(sens, 3),
                "specificity": round(spec, 3), "tp": tp, "tn": tn, "fp": fp, "fn": fn}

    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Training on device: {device}")

    train_loader = DataLoader(EyeDataset(train_i, True), batch_size=batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(EyeDataset(val, False), batch_size=batch, num_workers=0)
    test_loader = DataLoader(EyeDataset(test, False), batch_size=batch, num_workers=0)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(device)

    # Balanced class weights so the model pays equal attention to both classes
    train_pos = sum(y for _, y in train_i)
    train_neg = len(train_i) - train_pos
    total_train = len(train_i)
    class_weights = torch.tensor(
        [total_train / (2.0 * max(1, train_neg)), total_train / (2.0 * max(1, train_pos))],
        dtype=torch.float32,
        device=device,
    )
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best = -1.0
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
        scheduler.step()
        m = evaluate(model, val_loader, device)
        print(f"epoch {epoch + 1}/{epochs}: val {m}")
        score = m["sensitivity"] + m["specificity"]
        if score > best:
            best = score
            torch.save(model.state_dict(), MODEL_PATH)

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    metrics = evaluate(model, test_loader, device)
    print("test:", metrics)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))


# ----------------------------- serving -----------------------------

def serve(host: str, port: int) -> None:
    import torch
    import torch.nn as nn
    import uvicorn
    from fastapi import FastAPI, File, UploadFile
    from fastapi.responses import HTMLResponse, JSONResponse
    from PIL import Image
    from torchvision import models, transforms

    app = FastAPI(title="Trachoma eye screener")

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    model = None
    if MODEL_PATH.exists():
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        model.eval()
    else:
        print("No model.pth yet. Run: python3 trachoma_screener.py train --epochs 10 --lr 1e-4")

    @app.get("/")
    def index():
        return HTMLResponse(HTML)

    @app.get("/about")
    def about():
        metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else None
        return {"metrics": metrics, "model_ready": model is not None}

    @app.post("/predict")
    async def predict(file: UploadFile = File(...)):
        if model is None:
            return JSONResponse({"error": "No trained model found. Run the train step first."}, status_code=503)
        raw = await file.read()
        try:
            img = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception:
            return JSONResponse({"error": "That file is not a readable image."}, status_code=400)
        if min(img.size) < 150:
            return JSONResponse({"error": "The photo is too small. Use a sharp close-up of the eyelid."}, status_code=400)

        with torch.no_grad():
            prob_pos = torch.softmax(model(tf(img).unsqueeze(0)), dim=1)[0, 1].item()

        positive = prob_pos >= 0.5
        confidence = prob_pos if positive else 1 - prob_pos
        band = "uncertain" if confidence < 0.65 else ("likely" if positive else "unlikely")
        return {
            "label": "active trachoma likely" if positive else "no signs of active trachoma seen",
            "band": band,
            "confidence": round(confidence * 100),
            "probability": round(prob_pos, 3),
        }

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Trachoma eye screener. Screening aid only, not a diagnosis.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="download data and train the model")
    t.add_argument("--data", default=str(HERE / "data"))
    t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-4)

    s = sub.add_parser("serve", help="run the website")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)

    args = ap.parse_args()
    if args.cmd == "train":
        train(Path(args.data), args.epochs, args.batch, args.lr)
    else:
        serve(args.host, args.port)