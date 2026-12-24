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

  /* 1. Good vs. Bad Photo Guide */
  .photo-guide-grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:12px; margin:14px 0; }
  .guide-card { border-radius:12px; padding:12px; border:1px solid var(--line); background:#fff; }
  .guide-card.good { border-color:#8fd1ab; }
  .guide-card.bad { border-color:#e6a0a0; }
  .guide-badge { font-weight:700; font-size:13px; margin-bottom:6px; }
  .guide-card.good .guide-badge { color:#1f7a4c; }
  .guide-card.bad .guide-badge { color:#a63232; }
  .guide-card svg { width:100%; height:auto; display:block; margin-bottom:6px; }
  .guide-card p { margin:0; font-size:13px; color:var(--muted); }

  /* 2. Privacy Notice & 3. Quality Check Warning */
  .privacy-note { font-size:13px; color:#475569; background:#f1f5f9; border-radius:8px; padding:8px 12px; margin:10px 0 0; }
  #quality-warning { display:none; background:#fff8e6; border:1px solid #f5c96b; color:#7a5200; padding:10px 12px; border-radius:8px; margin-top:10px; font-size:13px; }

  /* 4. Result Explainer */
  .result-explainer { margin-top:12px; padding:12px 14px; border-radius:10px; background:#f8fafc; border-left:4px solid var(--blue); font-size:13px; color:#334155; }
  .result-explainer h4 { margin:0 0 6px 0; color:var(--ink); font-size:14px; }
  .result-explainer ul { margin:0 0 8px 16px; padding:0; color:#334155; font-size:13px; }
  .result-explainer li { margin-bottom:4px; }
  .result-explainer .disclaimer { margin:0; font-size:12px; color:#64748b; }

  /* 5. SAFE Strategy Card */
  .safe-grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:10px; margin-top:10px; }
  .safe-item { background:#f0f9ff; border:1px solid #bae6fd; padding:10px 12px; border-radius:10px; font-size:13px; color:#334155; }
  .safe-item strong { color:#0c4a6e; display:block; margin-bottom:2px; }

  /* Water-savings calculator */
  .calc-row { display:flex; flex-direction:column; gap:10px; margin-top:10px; }
  .calc-field { display:flex; justify-content:space-between; align-items:center; font-size:14px; color:var(--ink); gap:12px; }
  .calc-field input[type="number"] { width:96px; padding:7px 10px; border:1px solid var(--line); border-radius:8px; font-size:14px; text-align:right; }
  .calc-out { margin-top:14px; background:#eff6ff; border:1px solid #bfdbfe; border-radius:10px; padding:12px 14px; font-size:14px; color:var(--ink); }
  .calc-out strong { color:var(--blue); font-size:20px; display:block; }
  .calc-sub { font-size:12px; color:var(--muted); margin-top:4px; }
  .impact-compare { font-size:13px; color:#0f766e; margin:8px 0 0; font-weight:500; }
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

    <div class="photo-guide-grid">
      <div class="guide-card good">
        <div class="guide-badge">✓ Good Photo</div>
        <svg viewBox="0 0 180 100" aria-label="Good eyelid photo example">
          <rect width="180" height="100" rx="10" fill="#eef9f2"/>
          <path d="M25,52 Q90,15 155,52 Q90,85 25,52 Z" fill="#fff" stroke="#1f7a4c" stroke-width="2.5"/>
          <path d="M40,48 Q90,22 140,48 Q90,40 40,48 Z" fill="#f2a6a6"/>
          <circle cx="90" cy="56" r="14" fill="#3a6b88"/>
          <circle cx="90" cy="56" r="6" fill="#1b2a34"/>
          <circle cx="94" cy="52" r="2.5" fill="#fff"/>
        </svg>
        <p>Bright, even lighting, sharp focus, and inner eyelid clearly visible.</p>
      </div>
      <div class="guide-card bad">
        <div class="guide-badge">✕ Bad Photo</div>
        <svg viewBox="0 0 180 100" aria-label="Bad eyelid photo example">
          <rect width="180" height="100" rx="10" fill="#fdf0f0"/>
          <path d="M35,55 Q90,35 145,55 Q90,75 35,55 Z" fill="#d8d8d8" stroke="#a63232" stroke-width="2" stroke-dasharray="4 3"/>
          <circle cx="90" cy="55" r="11" fill="#6b6b6b" opacity="0.5"/>
          <line x1="30" y1="20" x2="150" y2="80" stroke="#c93b3b" stroke-width="3" opacity="0.45"/>
        </svg>
        <p>Too dark, blurry, too far away, or eyelid hidden by shadow/glare.</p>
      </div>
    </div>

    <div class="drop" id="drop">
      <div id="dropText">Tap or drop a photo here</div>
      <img id="preview" alt="Your photo">
      <input id="file" type="file" accept="image/*" hidden>
    </div>
    <p class="privacy-note">
      🔒 <strong>Privacy:</strong> Photos are analyzed in memory and deleted immediately after screening—they are not saved or stored on our servers.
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
    <h2>How well it works</h2>
    <div id="metrics">Loading...</div>
  </div>

  <div class="card">
    <h2>The WHO SAFE Strategy</h2>
    <p class="note">Global programs prevent and eliminate trachoma using four connected pillars:</p>
    <div class="safe-grid">
      <div class="safe-item"><strong>S — Surgery</strong>Corrects turned-in eyelashes (trichiasis) to prevent blindness.</div>
      <div class="safe-item"><strong>A — Antibiotics</strong>Clears the bacterial infection that causes trachoma.</div>
      <div class="safe-item"><strong>F — Facial cleanliness</strong>Regular face washing helps stop bacteria from spreading.</div>
      <div class="safe-item"><strong>E — Environmental improvement</strong>Better access to clean water and sanitation lowers risk.</div>
    </div>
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
      <p class="impact-compare" id="wImpact">💧 That is roughly enough water for <strong>210 extra face washes</strong> (at about 2 liters per wash).</p>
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
const resultExplainer = document.getElementById('resultExplainer');
const qualityWarning = document.getElementById('quality-warning');
let picked = null;

drop.onclick = () => file.click();
drop.ondragover = e => { e.preventDefault(); drop.classList.add('hot'); };
drop.ondragleave = () => drop.classList.remove('hot');
drop.ondrop = e => { e.preventDefault(); drop.classList.remove('hot'); if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]); };
file.onchange = () => { if (file.files[0]) setFile(file.files[0]); };

function checkImageQuality(f) {
  const img = new Image();
  const url = URL.createObjectURL(f);
  img.onload = () => {
    const warnings = [];
    if (img.width < 224 || img.height < 224) {
      warnings.push(`Low resolution (${img.width}×${img.height}px). Try taking a closer, clearer photo.`);
    }
    const w = Math.min(256, img.width);
    const h = Math.round((img.height / img.width) * w);
    const canvas = document.createElement('canvas');
    canvas.width = w; canvas.height = h;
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
      warnings.push('Photo looks too dark. Move into brighter, even light.');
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
      warnings.push('Photo may be blurry. Hold the camera steady and tap to focus.');
    }

    if (warnings.length > 0) {
      qualityWarning.innerHTML = '<strong>Quick check before scanning:</strong><br>• ' + warnings.join('<br>• ');
      qualityWarning.style.display = 'block';
    } else {
      qualityWarning.style.display = 'none';
    }
    URL.revokeObjectURL(url);
  };
  img.src = url;
}

function setFile(f) {
  picked = f;
  err.textContent = '';
  result.style.display = 'none';
  resultExplainer.style.display = 'none';
  preview.src = URL.createObjectURL(f);
  preview.style.display = 'block';
  go.disabled = false;
  checkImageQuality(f);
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
    resultExplainer.style.display = 'block';
  } catch (e) {
    err.textContent = e.message;
  }
  go.disabled = false; go.textContent = 'Check my photo';
};

fetch('/about').then(r => r.json()).then(d => {
  const m = document.getElementById('metrics');
  if (!d.metrics) { m.textContent = 'No test results available.'; return; }
  m.textContent = `The model