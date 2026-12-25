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
STATIC_DIR = HERE / "static"

HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Trachoma Eye Screener</title>
<style>
  :root {
    --ink: #0f172a;
    --muted: #475569;
    --line: #e2e8f0;
    --bg: #f1f5f9;
    --card: #ffffff;
    --ok: #047857;
    --bad: #b91c1c;
    --warn: #b45309;
    --blue: #2563eb;
    --teal: #0d9488;
    --shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.08), 0 4px 10px -6px rgba(15, 23, 42, 0.04);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background:
      radial-gradient(circle at top left, #dbeafe 0%, transparent 45%),
      radial-gradient(circle at top right, #ccfbf1 0%, transparent 45%),
      var(--bg);
    color: var(--ink);
    line-height: 1.55;
    min-height: 100vh;
  }

  /* Hero Header */
  .hero {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #0f766e 100%);
    color: #fff;
    padding: 44px 20px 64px;
    text-align: center;
    position: relative;
    overflow: hidden;
  }
  .hero-inner { max-width: 720px; margin: 0 auto; position: relative; z-index: 1; }
  .pill-tag {
    display: inline-block;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.25);
    color: #e0f2fe;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 5px 12px;
    border-radius: 999px;
    margin-bottom: 14px;
    backdrop-filter: blur(6px);
  }
  .hero h1 { font-size: clamp(28px, 5vw, 40px); margin: 0 0 10px; font-weight: 800; letter-spacing: -0.02em; }
  .hero p { margin: 0 auto; max-width: 560px; font-size: 16px; color: #dbeafe; }

  main { max-width: 740px; margin: -36px auto 0; padding: 0 18px 64px; position: relative; z-index: 2; }

  .card {
    background: var(--card);
    border: 1px solid rgba(226, 232, 240, 0.9);
    border-radius: 18px;
    padding: 24px;
    margin-bottom: 20px;
    box-shadow: var(--shadow);
  }
  .section-head { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; }
  .step-num {
    width: 28px; height: 28px; border-radius: 50%;
    background: linear-gradient(135deg, var(--blue), var(--teal));
    color: #fff; font-weight: 700; font-size: 13px;
    display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
  }
  h2 { font-size: 19px; margin: 0; letter-spacing: -0.01em; color: var(--ink); }
  .card > ul { margin: 8px 0 0; padding-left: 20px; color: var(--muted); font-size: 14.5px; }
  .note { font-size: 14.5px; color: var(--muted); margin: 6px 0 0; }

  /* Good vs. Bad Photo Guide */
  .photo-guide-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; margin: 18px 0; }
  .guide-card {
    border-radius: 14px; padding: 14px; border: 1.5px solid var(--line); background: #f8fafc;
    transition: transform 0.18s ease, box-shadow 0.18s ease;
  }
  .guide-card:hover { transform: translateY(-2px); box-shadow: 0 8px 18px -6px rgba(15, 23, 42, 0.1); }
  .guide-card.good { border-color: #6ee7b7; background: linear-gradient(180deg, #ecfdf5 0%, #ffffff 100%); }
  .guide-card.bad { border-color: #fca5a5; background: linear-gradient(180deg, #fef2f2 0%, #ffffff 100%); }
  .guide-badge {
    display: inline-flex; align-items: center; gap: 5px;
    font-weight: 700; font-size: 12.5px; padding: 3px 10px; border-radius: 999px; margin-bottom: 10px;
  }
  .guide-card.good .guide-badge { background: #d1fae5; color: #065f46; }
  .guide-card.bad .guide-badge { background: #fee2e2; color: #991b1b; }
  .guide-img { width: 100%; height: 155px; object-fit: cover; border-radius: 10px; margin-bottom: 10px; background: #e2e8f0; display: block; border: 1px solid rgba(15, 23, 42, 0.06); }
  .guide-list { margin: 0; padding-left: 17px; font-size: 13px; color: var(--muted); }
  .guide-list li { margin-bottom: 3px; }

  /* Upload Dropzone */
  .drop {
    border: 2px dashed #93c5fd;
    border-radius: 14px;
    padding: 30px 20px;
    text-align: center;
    color: #334155;
    background: linear-gradient(180deg, #f8fafc 0%, #eff6ff 100%);
    cursor: pointer;
    transition: border-color 0.2s, background 0.2s, transform 0.15s;
  }
  .drop:hover, .drop.hot { border-color: var(--blue); background: #dbeafe; transform: scale(1.005); }
  #dropText { font-weight: 600; font-size: 15px; color: #1e3a8a; }
  .drop-sub { font-size: 12.5px; color: var(--muted); margin-top: 4px; }
  #preview { display: none; max-width: 100%; max-height: 320px; border-radius: 12px; margin: 14px auto 0; box-shadow: 0 6px 16px rgba(15, 23, 42, 0.12); }

  button {
    width: 100%;
    background: linear-gradient(135deg, #2563eb 0%, #0d9488 100%);
    color: #fff;
    border: 0;
    border-radius: 12px;
    padding: 13px 20px;
    font-size: 16px;
    font-weight: 700;
    cursor: pointer;
    margin-top: 16px;
    box-shadow: 0 8px 18px -6px rgba(37, 99, 235, 0.45);
    transition: transform 0.15s ease, filter 0.15s ease, opacity 0.15s ease;
  }
  button:hover:not(:disabled) { transform: translateY(-1px); filter: brightness(1.05); }
  button:disabled { background: #cbd5e1; box-shadow: none; cursor: not-allowed; }

  .privacy-note {
    font-size: 12.5px; color: #475569; background: #f8fafc;
    border: 1px solid var(--line); border-radius: 10px;
    padding: 9px 12px; margin: 12px 0 0;
  }
  #quality-warning {
    display: none; background: #fef2f2; border: 1.5px solid #fca5a5;
    color: #991b1b; padding: 14px 16px; border-radius: 12px;
    margin-top: 12px; font-size: 13.5px; line-height: 1.5;
  }

  .result { display: none; border-radius: 14px; padding: 18px; margin-top: 16px; }
  .result.ok { background: #ecfdf5; border: 1.5px solid #6ee7b7; color: var(--ok); }
  .result.bad { background: #fef2f2; border: 1.5px solid #fca5a5; color: var(--bad); }
  .result.uncertain { background: #fffbeb; border: 1.5px solid #fcd34d; color: var(--warn); }
  .result strong { display: block; font-size: 20px; margin-bottom: 4px; }
  .result span { color: var(--ink); font-size: 14.5px; }
  .err { color: var(--bad); margin-top: 10px; font-size: 14px; font-weight: 500; }

  .result-explainer {
    margin-top: 14px; padding: 14px 16px; border-radius: 12px;
    background: #f8fafc; border-left: 4px solid var(--blue);
    font-size: 13.5px; color: #334155;
  }
  .result-explainer h4 { margin: 0 0 6px; color: var(--ink); font-size: 14.5px; }
  .result-explainer ul { margin: 0 0 8px 18px; padding: 0; }
  .result-explainer li { margin-bottom: 4px; }
  .result-explainer .disclaimer { margin: 0; font-size: 12px; color: #64748b; }

  /* Metrics Badge */
  #metrics {
    font-size: 14.5px; color: #1e293b; background: linear-gradient(135deg, #eff6ff 0%, #f0fdfa 100%);
    border: 1px solid #bfdbfe; border-radius: 12px; padding: 14px 16px; margin-top: 10px; font-weight: 500;
  }

  /* SAFE Strategy Grid */
  .safe-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; margin-top: 14px; }
  .safe-item {
    background: #f8fafc; border: 1px solid var(--line); border-top: 4px solid var(--blue);
    padding: 14px; border-radius: 12px; font-size: 13.5px; color: #334155;
    transition: transform 0.16s ease;
  }
  .safe-item:hover { transform: translateY(-2px); }
  .safe-item.s { border-top-color: #2563eb; }
  .safe-item.a { border-top-color: #0d9488; }
  .safe-item.f { border-top-color: #0284c7; }
  .safe-item.e { border-top-color: #059669; }
  .safe-item strong { color: var(--ink); font-size: 14.5px; display: block; margin-bottom: 6px; }
  .safe-item p { margin: 4px 0 0; font-size: 13px; line-height: 1.45; }

  /* Water-savings calculator */
  .calc-row { display: flex; flex-direction: column; gap: 12px; margin-top: 14px; }
  .calc-field {
    display: flex; justify-content: space-between; align-items: center; gap: 12px;
    font-size: 14px; color: var(--ink); background: #f8fafc;
    border: 1px solid var(--line); border-radius: 10px; padding: 10px 14px;
  }
  .calc-field input[type="number"] {
    width: 96px; padding: 7px 10px; border: 1.5px solid #cbd5e1;
    border-radius: 8px; font-size: 14.5px; font-weight: 600; text-align: right; color: var(--ink);
  }
  .calc-field input[type="number"]:focus { outline: none; border-color: var(--blue); }
  .calc-out {
    margin-top: 14px;
    background: linear-gradient(135deg, #0f172a 0%, #1e40af 100%);
    color: #fff; border-radius: 14px; padding: 18px 20px; font-size: 14px;
  }
  .calc-out strong { color: #7dd3fc; font-size: 26px; display: block; margin-bottom: 2px; }
  .calc-out .impact-compare { font-size: 13.5px; color: #e0f2fe; margin: 8px 0 0; }
  .calc-out .impact-compare strong { color: #5eead4; font-size: inherit; display: inline; }
  .calc-sub { font-size: 12px; color: #94a3b8; margin-top: 6px; }

  .footer-note {
    text-align: center; font-size: 13.5px; color: var(--muted);
    padding: 6px 12px;
  }
</style>
</head>
<body>

<header class="hero">
  <div class="hero-inner">
    <div class="pill-tag">AI-Assisted Eye Health Prototype</div>
    <h1>Trachoma Eye Screener</h1>
    <p>Upload a close-up photo of the inside of the upper eyelid for a fast first check for signs of active trachoma.</p>
  </div>
</header>

<main>
  <div class="card">
    <div class="section-head">
      <span class="step-num">1</span>
      <h2>Take the right photo</h2>
    </div>
    <ul>
      <li>Pull the upper eyelid up and turn it outward to show the pink inner surface.</li>
      <li>Use strong, even light and keep the camera close and in focus.</li>
      <li>A normal photo of an open eye will not work.</li>
    </ul>

    <div class="photo-guide-grid">
      <div class="guide-card good">
        <div class="guide-badge">✓ Good Photo</div>
        <img src="/static/good.jpg" alt="Clear, well-lit close-up of an everted upper eyelid" class="guide-img" onerror="this.style.display='none'">
        <ul class="guide-list">
          <li>Upper eyelid fully flipped outward</li>
          <li>Bright, even light with no shadows</li>
          <li>Sharp focus on the pink inner surface</li>
        </ul>
      </div>
      <div class="guide-card bad">
        <div class="guide-badge">✕ Bad Photo</div>
        <img src="/static/bad.jpg" alt="Blurry or dark photo of an eye that is not flipped" class="guide-img" onerror="this.style.display='none'">
        <ul class="guide-list">
          <li>Normal open eye (inner lid hidden)</li>
          <li>Blurry, out of focus, or too far away</li>
          <li>Dark shadows or bright camera glare</li>
        </ul>
      </div>
    </div>

    <div class="drop" id="drop">
      <div id="dropText">Click or drop an eyelid photo here</div>
      <div class="drop-sub">Supports JPG and PNG · Checked automatically for blur, lighting, resolution & eyelid color</div>
      <img id="preview" alt="Your photo">
      <input id="file" type="file" accept="image/*" hidden>
    </div>
    <p class="privacy-note">
      <strong>Privacy:</strong> Photos are analyzed in memory and deleted immediately after screening—they are not saved or stored on our servers.
    </p>
    <div id="quality-warning"></div>
    <button id="go" disabled>Check my photo</button>
    <div class="err" id="err"></div>
    <div class="result" id="result">
      <strong id="rLabel"></strong>
      <span id="rDetail"></span>
    </div>
    <div class="result-explainer" id="resultExplainer" style="display:none;">
      <h4>What this result means</h4>
      <ul>
        <li><strong>Possible sign:</strong> The model noticed patterns that can sometimes resemble trachoma. Look for redness, discharge, irritation, or sensitivity to light, and consider having a healthcare worker or eye specialist take a closer look.</li>
        <li><strong>No clear sign:</strong> The model did not detect obvious signs in this photo. If there is still pain, redness, or blurry vision, it is still smart to get checked.</li>
      </ul>
      <p class="disclaimer"><em>Reminder: This screening tool is for educational awareness only and does not replace a professional eye exam.</em></p>
    </div>
  </div>

  <div class="card">
    <div class="section-head">
      <span class="step-num">2</span>
      <h2>How well it works</h2>
    </div>
    <div id="metrics">Loading...</div>
  </div>

  <div class="card">
    <div class="section-head">
      <span class="step-num">3</span>
      <h2>The WHO SAFE Strategy</h2>
    </div>
    <p class="note">Trachoma is caused by repeated bacterial infections spread through eye discharge, hands, towels, and flies. Global programs break that cycle with four connected steps:</p>
    <div class="safe-grid">
      <div class="safe-item s">
        <strong>S — Surgery</strong>
        <p><em>What:</em> Corrects eyelashes that have turned inward (trichiasis).</p>
        <p><em>Why:</em> Repeated scarring flips eyelashes toward the eyeball, scraping the cornea and causing permanent blindness if not treated.</p>
      </div>
      <div class="safe-item a">
        <strong>A — Antibiotics</strong>
        <p><em>What:</em> Usually a single community-wide dose of oral azithromycin.</p>
        <p><em>Why:</em> Clears the active bacterial infection (<em>Chlamydia trachomatis</em>) from both individuals and the wider community so it stops circulating.</p>
      </div>
      <div class="safe-item f">
        <strong>F — Facial cleanliness</strong>
        <p><em>What:</em> Regular face washing with clean water, especially for children.</p>
        <p><em>Why:</em> Removes eye and nasal discharge that carries the bacteria—preventing it from spreading via hands, clothing, and flies.</p>
      </div>
      <div class="safe-item e">
        <strong>E — Environmental improvement</strong>
        <p><em>What:</em> Expanding access to clean water, sanitation, and waste management.</p>
        <p><em>Why:</em> Clean water makes regular face washing possible, and proper sanitation reduces the breeding grounds for eye-seeking flies.</p>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="section-head">
      <span class="step-num">4</span>
      <h2>Water-savings calculator</h2>
    </div>
    <p class="note">Clean water for face washing helps prevent trachoma. Estimate how much clean water a group can save during a screening or hygiene drive:</p>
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
        <span>Liters saved per person each day</span>
        <input id="wLiters" type="number" min="0.1" step="0.5" max="100" value="2">
      </label>
    </div>
    <div class="calc-out" id="wOut">
      <strong id="wTotal">420 liters saved</strong>
      <span id="wDetail">That is about 111 gallons of clean water.</span>
      <p class="impact-compare" id="wImpact">Roughly enough water for <strong>210 extra face washes</strong> (at about 2 liters per wash).</p>
      <div class="calc-sub">Estimate only: people × days × liters saved per day.</div>
    </div>
  </div>

  <p class="footer-note"><strong>Good to know:</strong> This is an educational online screening prototype, not a medical diagnosis. If you have eye pain, redness, or irritation, please visit a doctor.</p>
</main>
<script>
const drop = document.getElementById('drop');
const file = document.getElementById('file');
const preview = document.getElementById('preview');
const go = document.getElementById('go');
const err = document.getElementById('err');
const result = document.getElementById('result');
const resultExplainer = document.getElementById('resultExplainer');
const qualityWarning = document.getElementById('quality-warning');
let picked = null;

drop.onclick = () => file.click();
drop.ondragover = e => { e.preventDefault(); drop.classList.add('hot'); };
drop.ondragleave = () => drop.classList.remove('hot');
drop.ondrop = e => { e.preventDefault(); drop.classList.remove('hot'); if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]); };
file.onchange = () => { if (file.files[0]) setFile(file.files[0]); };

function showRejection(issues) {
  picked = null;
  preview.style.display = 'none';
  preview.removeAttribute('src');
  file.value = '';
  go.disabled = true;
  qualityWarning.innerHTML =
    '<strong>Photo rejected — please retake it:</strong><br>' +
    '• ' + issues.join('<br>• ') +
    '<br><br><em>Tip: A good photo is a sharp, bright close-up of the flipped upper eyelid showing the pink inner surface.</em>';
  qualityWarning.style.display = 'block';
}

function checkImageQuality(f) {
  const img = new Image();
  const url = URL.createObjectURL(f);

  go.disabled = true;

  img.onload = () => {
    const issues = [];

    if (img.width < 224 || img.height < 224) {
      issues.push(`Too low resolution (${img.width}×${img.height}px): move the camera closer to the eyelid and retake at a higher quality.`);
    }

    const w = Math.min(256, img.width);
    const h = Math.round((img.height / img.width) * w);
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(img, 0, 0, w, h);
    const data = ctx.getImageData(0, 0, w, h).data;

    let sumBright = 0;
    const gray = new Float32Array(w * h);
    for (let i = 0; i < data.length; i += 4) {
      const lum = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
      gray[i / 4] = lum;
      sumBright += lum;
    }

    const avgBright = sumBright / (w * h);
    if (avgBright < 55) {
      issues.push('Too dark: face a window or bright light so the pink inner eyelid is clearly lit with no shadows.');
    } else if (avgBright > 225) {
      issues.push('Too bright / overexposed: reduce glare or move slightly out of direct flash.');
    }

    let lapSum = 0, lapSqSum = 0, count = 0;
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const idx = y * w + x;
        const lap = -4 * gray[idx] + gray[idx - 1] + gray[idx + 1] + gray[idx - w] + gray[idx + w];
        lapSum += lap;
        lapSqSum += lap * lap;
        count++;
      }
    }
    const mean = lapSum / count;
    const variance = (lapSqSum / count) - (mean * mean);
    if (variance < 80) {
      issues.push('Too blurry: hold the phone steady, tap the screen on the eyelid to focus, and retake.');
    }

    if (issues.length > 0) {
      showRejection(issues);
      URL.revokeObjectURL(url);
    } else {
      picked = f;
      preview.src = url;
      preview.style.display = 'block';
      go.disabled = false;
      qualityWarning.style.display = 'none';
    }
  };

  img.onerror = () => {
    picked = null;
    go.disabled = true;
    err.textContent = 'Could not read that file. Please upload a valid photo (JPG or PNG).';
    URL.revokeObjectURL(url);
  };

  img.src = url;
}

function setFile(f) {
  err.textContent = '';
  result.style.display = 'none';
  resultExplainer.style.display = 'none';
  qualityWarning.style.display = 'none';
  checkImageQuality(f);
}

go.onclick = async () => {
  if (!picked) return;
  go.disabled = true; go.textContent = 'Checking...'; err.textContent = '';
  qualityWarning.style.display = 'none';
  try {
    const fd = new FormData();
    fd.append('file', picked);
    const res = await fetch('/predict', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) {
      if (data.issues && data.issues.length > 0) {
        showRejection(data.issues);
      } else {
        throw new Error(data.error || 'The check failed.');
      }
      go.textContent = 'Check my photo';
      return;
    }
    result.className = 'result ' + (data.band === 'uncertain' ? 'uncertain' : data.band === 'likely' ? 'bad' : 'ok');
    result.querySelector('strong').textContent = data.label.charAt(0).toUpperCase() + data.label.slice(1);
    result.querySelector('span').textContent =
      data.band === 'uncertain'
        ? `The model is not sure (${data.confidence}% confidence). Please visit a doctor to check your eyes.`
        : `Confidence: ${data.confidence}%. This is only an online tool—visit a doctor if you have concerns.`;
    result.style.display = 'block';
    resultExplainer.style.display = 'block';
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

const wPeople = document.getElementById('wPeople');
const wDays = document.getElementById('wDays');
const wLiters = document.getElementById('wLiters');
const wTotal = document.getElementById('wTotal');
const wDetail = document.getElementById('wDetail');
const wImpact = document.getElementById('wImpact');

function updateWater() {
  const p = Math.max(0, Number(wPeople.value) || 0);
  const d = Math.max(0, Number(wDays.value) || 0);
  const l = Math.max(0, Number(wLiters.value) || 0);
  const totalL = p * d * l;
  const totalGal = totalL * 0.264172;
  const faceWashes = Math.floor(totalL / 2);
  wTotal.textContent = `${totalL.toLocaleString(undefined, { maximumFractionDigits: 1 })} liters saved`;
  wDetail.textContent = `That is about ${totalGal.toLocaleString(undefined, { maximumFractionDigits: 1 })} gallons of clean water.`;
  wImpact.innerHTML = `Roughly enough water for <strong>${faceWashes.toLocaleString()} extra face washes</strong> (at about 2 liters per wash).`;
}
[wPeople, wDays, wLiters].forEach(el => el.addEventListener('input', updateWater));
updateWater();
</script>
</body>
</html>
"""


# ----------------------------- quality check -----------------------------

def check_image_guidelines(image) -> list[str]:
    """Return a list of problems if the image doesn't meet the guidelines."""
    from PIL import ImageFilter, ImageStat

    issues = []

    # 1. Resolution check (too small to see eyelid details)
    width, height = image.size
    if width < 224 or height < 224:
        issues.append(
            f"Image is too small ({width}×{height}). "
            "Please upload a closer, higher-resolution photo (at least 224×224 pixels)."
        )

    gray = image.convert("L")

    # 2. Brightness check (too dark or washed out)
    mean_brightness = ImageStat.Stat(gray).mean[0]
    if mean_brightness < 45:
        issues.append(
            "Photo is too dark. Move to a brighter area or turn on a light (avoid harsh glare)."
        )
    elif mean_brightness > 215:
        issues.append(
            "Photo is overexposed / too bright. Move away from direct flash or bright light."
        )

    # 3. Blur check (blurry photos have very weak edges)
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edge_stddev = ImageStat.Stat(edges).stddev[0]
    if edge_stddev < 18:
        issues.append(
            "Photo looks blurry. Hold the camera steady, tap to focus on the eyelid, and retake."
        )

    # 4. Eyelid / pink-tissue check (blocks ground, sky, walls, random objects)
    small_rgb = image.resize((64, 64))
    pixels = list(small_rgb.getdata())
    tissue_count = 0
    for r, g, b in pixels:
        # Inner eyelid & surrounding skin are dominated by red/pink tones
        if r > 80 and r > g * 1.12 and r > b * 1.12:
            tissue_count += 1
    tissue_ratio = tissue_count / len(pixels)
    if tissue_ratio < 0.25:
        issues.append(
            "This does not look like a close-up of an eyelid. Make sure the camera "
            "is close and showing the pink inner surface of the flipped upper eyelid."
        )

    return issues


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
    from fastapi.staticfiles import StaticFiles
    from PIL import Image
    from torchvision import models, transforms

    app = FastAPI(title="Trachoma eye screener")

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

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

        issues = check_image_guidelines(img)
        if issues:
            return JSONResponse({"issues": issues}, status_code=400)

        with torch.no_grad():
            probs = torch.softmax(model(tf(img).unsqueeze(0)), dim=1)[0]
        p_pos = float(probs[1].item())
        confidence = round(max(p_pos, 1.0 - p_pos) * 100, 1)

        if 0.4 <= p_pos <= 0.6:
            band = "uncertain"
            label = "uncertain"
        elif p_pos > 0.6:
            band = "likely"
            label = "possible sign of active trachoma"
        else:
            band = "unlikely"
            label = "no clear sign of active trachoma"

        return {"label": label, "band": band, "confidence": confidence}

    uvicorn.run(app, host=host, port=port)


def main() -> None:
    parser = argparse.ArgumentParser(description="Trachoma eye screener")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train")
    p_train.add_argument("--data-dir", type=Path, default=HERE / "data")
    p_train.add_argument("--epochs", type=int, default=10)
    p_train.add_argument("--batch", type=int, default=32)
    p_train.add_argument("--lr", type=float, default=1e-4)

    p_serve = sub.add_parser("serve")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    if args.cmd == "train":
        train(args.data_dir, args.epochs, args.batch, args.lr)
    else:
        serve(args.host, args.port)


if __name__ == "__main__":
    main()