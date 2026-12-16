import os
import pickle
import warnings

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template_string, request

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "knn.pkl")

app = Flask(__name__)

# ---- Load model once at startup ------------------------------------------
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

FEATURES = list(model.feature_names_in_)  # ['cgpa', 'iq']
TRAIN_X = np.asarray(model._fit_X)
TRAIN_Y = np.asarray(model._y)
TRAIN_POINTS = [
    {"cgpa": float(x[0]), "iq": float(x[1]), "label": int(y)}
    for x, y in zip(TRAIN_X, TRAIN_Y)
]
BOUNDS = {
    "cgpa": [float(TRAIN_X[:, 0].min()), float(TRAIN_X[:, 0].max())],
    "iq": [float(TRAIN_X[:, 1].min()), float(TRAIN_X[:, 1].max())],
}

PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Placement Predictor · KNN</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
  :root{
    --bg1:#0f172a; --bg2:#1e1b4b; --card:rgba(255,255,255,.07);
    --border:rgba(255,255,255,.14); --text:#f1f5f9; --muted:#94a3b8;
    --accent:#818cf8; --accent2:#c084fc; --good:#34d399; --bad:#fb7185;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{
    font-family:'Inter',system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
    color:var(--text); min-height:100vh;
    background:radial-gradient(1200px 600px at 10% -10%,#4338ca55,transparent),
               radial-gradient(900px 500px at 100% 10%,#a855f755,transparent),
               linear-gradient(160deg,var(--bg1),var(--bg2));
    background-attachment:fixed; padding:32px 16px;
  }
  .wrap{max-width:1050px;margin:0 auto}
  header{text-align:center;margin-bottom:34px}
  .badge{display:inline-block;padding:6px 14px;border-radius:999px;font-size:.78rem;font-weight:600;
    letter-spacing:.06em;text-transform:uppercase;color:#c7d2fe;border:1px solid var(--border);background:var(--card)}
  h1{font-size:clamp(2rem,5vw,3.2rem);font-weight:800;margin:16px 0 10px;
    background:linear-gradient(90deg,#a5b4fc,#e879f9);-webkit-background-clip:text;background-clip:text;color:transparent}
  header p{color:var(--muted);max-width:560px;margin:0 auto;line-height:1.6}
  .grid{display:grid;grid-template-columns:1fr 1fr;gap:22px}
  @media(max-width:820px){.grid{grid-template-columns:1fr}}
  .card{background:var(--card);border:1px solid var(--border);border-radius:22px;padding:28px;
    backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);box-shadow:0 20px 50px #0004}
  .card h2{font-size:1.1rem;font-weight:700;margin-bottom:20px}
  .field{margin-bottom:24px}
  .field label{display:flex;justify-content:space-between;font-size:.9rem;font-weight:600;margin-bottom:10px}
  .field label span{color:var(--accent);font-variant-numeric:tabular-nums}
  input[type=number]{width:100%;padding:13px 15px;border-radius:12px;border:1px solid var(--border);
    background:#0f172a99;color:var(--text);font-size:1rem;font-family:inherit;outline:none;transition:.2s}
  input[type=number]:focus{border-color:var(--accent);box-shadow:0 0 0 3px #818cf833}
  input[type=range]{width:100%;margin-top:12px;accent-color:var(--accent)}
  .hint{font-size:.78rem;color:var(--muted);margin-top:6px}
  button{width:100%;padding:15px;border:0;border-radius:14px;cursor:pointer;font-size:1rem;font-weight:700;
    font-family:inherit;color:#fff;background:linear-gradient(90deg,#6366f1,#a855f7);transition:.2s;
    box-shadow:0 10px 25px #6366f155}
  button:hover{transform:translateY(-2px);box-shadow:0 14px 30px #6366f188}
  button:disabled{opacity:.6;cursor:wait;transform:none}
  #result{margin-top:22px;border-radius:16px;padding:22px;text-align:center;display:none;border:1px solid var(--border)}
  #result.show{display:block;animation:pop .35s ease}
  #result.good{background:#34d39922;border-color:#34d39966}
  #result.bad{background:#fb718522;border-color:#fb718566}
  #result .emoji{font-size:2.6rem}
  #result .title{font-size:1.35rem;font-weight:800;margin:6px 0}
  #result .sub{color:var(--muted);font-size:.9rem}
  .bar{height:10px;border-radius:99px;background:#ffffff1a;overflow:hidden;margin-top:14px}
  .bar>div{height:100%;width:0;background:linear-gradient(90deg,#34d399,#6ee7b7);transition:width .6s ease}
  .error{color:var(--bad);margin-top:14px;font-size:.9rem;text-align:center;display:none}
  canvas{width:100%;height:auto;border-radius:14px;background:#0f172a88;border:1px solid var(--border)}
  .legend{display:flex;gap:18px;justify-content:center;margin-top:14px;font-size:.82rem;color:var(--muted);flex-wrap:wrap}
  .dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
  footer{text-align:center;color:var(--muted);font-size:.8rem;margin-top:30px}
  @keyframes pop{from{opacity:0;transform:scale(.95)}to{opacity:1;transform:scale(1)}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <span class="badge">K-Nearest Neighbors · k = {{ k }}</span>
    <h1>Placement Predictor</h1>
    <p>Enter a student's CGPA and IQ and the model will predict whether they are likely to get placed.</p>
  </header>

  <div class="grid">
    <section class="card">
      <h2>🎓 Student details</h2>
      <form id="form">
        <div class="field">
          <label for="cgpa">CGPA <span id="cgpaVal">7.0</span></label>
          <input type="number" id="cgpa" step="0.1" min="0" max="10" value="7.0" required>
          <input type="range" id="cgpaRange" min="0" max="10" step="0.1" value="7.0">
          <div class="hint">Training data range: {{ bounds.cgpa[0] }} – {{ bounds.cgpa[1] }}</div>
        </div>
        <div class="field">
          <label for="iq">IQ <span id="iqVal">120</span></label>
          <input type="number" id="iq" step="1" min="0" max="300" value="120" required>
          <input type="range" id="iqRange" min="0" max="300" step="1" value="120">
          <div class="hint">Training data range: {{ bounds.iq[0] | int }} – {{ bounds.iq[1] | int }}</div>
        </div>
        <button type="submit" id="btn">Predict placement</button>
        <div class="error" id="error"></div>
      </form>

      <div id="result">
        <div class="emoji" id="emoji"></div>
        <div class="title" id="title"></div>
        <div class="sub" id="sub"></div>
        <div class="bar"><div id="barFill"></div></div>
      </div>
    </section>

    <section class="card">
      <h2>📊 Where this student sits</h2>
      <canvas id="chart" width="560" height="460"></canvas>
      <div class="legend">
        <span><i class="dot" style="background:#34d399"></i>Placed</span>
        <span><i class="dot" style="background:#fb7185"></i>Not placed</span>
        <span><i class="dot" style="background:#fff;box-shadow:0 0 8px #fff"></i>Your input</span>
      </div>
    </section>
  </div>

  <footer>Built with Flask &amp; scikit-learn · Deployed on Render</footer>
</div>

<script>
const POINTS = {{ points | tojson }};
const B = {{ bounds | tojson }};
const canvas = document.getElementById('chart');
const ctx = canvas.getContext('2d');
const pad = {l:56, r:20, t:20, b:48};
let userPt = null;

function bindPair(num, rng, val){
  const n = document.getElementById(num), r = document.getElementById(rng), v = document.getElementById(val);
  n.addEventListener('input', () => { r.value = n.value; v.textContent = n.value; });
  r.addEventListener('input', () => { n.value = r.value; v.textContent = r.value; });
}
bindPair('cgpa','cgpaRange','cgpaVal');
bindPair('iq','iqRange','iqVal');

function draw(){
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0,0,W,H);
  const xMin = Math.min(B.cgpa[0], userPt ? userPt.cgpa : Infinity) - .3;
  const xMax = Math.max(B.cgpa[1], userPt ? userPt.cgpa : -Infinity) + .3;
  const yMin = Math.min(B.iq[0], userPt ? userPt.iq : Infinity) - 10;
  const yMax = Math.max(B.iq[1], userPt ? userPt.iq : -Infinity) + 10;
  const sx = x => pad.l + (x-xMin)/(xMax-xMin)*(W-pad.l-pad.r);
  const sy = y => H-pad.b - (y-yMin)/(yMax-yMin)*(H-pad.t-pad.b);

  ctx.strokeStyle = '#ffffff14'; ctx.fillStyle = '#94a3b8';
  ctx.font = '12px Inter, sans-serif'; ctx.lineWidth = 1;
  for(let i=0;i<=5;i++){
    const xv = xMin + (xMax-xMin)*i/5, yv = yMin + (yMax-yMin)*i/5;
    ctx.beginPath(); ctx.moveTo(sx(xv),pad.t); ctx.lineTo(sx(xv),H-pad.b); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(pad.l,sy(yv)); ctx.lineTo(W-pad.r,sy(yv)); ctx.stroke();
    ctx.textAlign='center'; ctx.fillText(xv.toFixed(1), sx(xv), H-pad.b+18);
    ctx.textAlign='right';  ctx.fillText(Math.round(yv), pad.l-8, sy(yv)+4);
  }
  ctx.textAlign='center'; ctx.fillText('CGPA', (W+pad.l)/2, H-8);
  ctx.save(); ctx.translate(14,(H-pad.b)/2); ctx.rotate(-Math.PI/2); ctx.fillText('IQ',0,0); ctx.restore();

  POINTS.forEach(p=>{
    ctx.beginPath(); ctx.arc(sx(p.cgpa), sy(p.iq), 5, 0, 7);
    ctx.fillStyle = p.label ? '#34d399cc' : '#fb7185cc'; ctx.fill();
  });

  if(userPt){
    const x = sx(userPt.cgpa), y = sy(userPt.iq);
    ctx.beginPath(); ctx.arc(x,y,13,0,7); ctx.strokeStyle='#fff'; ctx.lineWidth=2; ctx.stroke();
    ctx.beginPath(); ctx.arc(x,y,6,0,7); ctx.fillStyle='#fff'; ctx.shadowColor='#fff'; ctx.shadowBlur=14; ctx.fill();
    ctx.shadowBlur=0;
  }
}
draw();

document.getElementById('form').addEventListener('submit', async e => {
  e.preventDefault();
  const btn = document.getElementById('btn'), err = document.getElementById('error');
  const res = document.getElementById('result');
  err.style.display = 'none'; btn.disabled = true; btn.textContent = 'Predicting…';
  try{
    const r = await fetch('/predict', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({cgpa: document.getElementById('cgpa').value, iq: document.getElementById('iq').value})
    });
    const d = await r.json();
    if(!r.ok) throw new Error(d.error || 'Something went wrong');

    const ok = d.prediction === 1;
    res.className = 'show ' + (ok ? 'good' : 'bad');
    document.getElementById('emoji').textContent = ok ? '🎉' : '📉';
    document.getElementById('title').textContent = ok ? 'Likely to be placed' : 'Unlikely to be placed';
    document.getElementById('sub').textContent =
      `${Math.round(d.probability_placed*100)}% of the ${d.k} nearest students were placed`;
    document.getElementById('barFill').style.width = (d.probability_placed*100) + '%';
    userPt = {cgpa: d.cgpa, iq: d.iq}; draw();
  }catch(ex){
    err.textContent = ex.message; err.style.display = 'block';
  }finally{
    btn.disabled = false; btn.textContent = 'Predict placement';
  }
});
</script>
</body>
</html>
"""


@app.route("/")
def home():
    return render_template_string(
        PAGE, points=TRAIN_POINTS, bounds=BOUNDS, k=model.n_neighbors
    )


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or request.form
    try:
        cgpa = float(data.get("cgpa"))
        iq = float(data.get("iq"))
    except (TypeError, ValueError):
        return jsonify(error="Please enter valid numbers for CGPA and IQ."), 400

    if not (0 <= cgpa <= 10):
        return jsonify(error="CGPA must be between 0 and 10."), 400
    if not (0 <= iq <= 300):
        return jsonify(error="IQ must be between 0 and 300."), 400

    X = pd.DataFrame([[cgpa, iq]], columns=FEATURES)
    pred = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]
    classes = list(model.classes_)
    p_placed = float(proba[classes.index(1)]) if 1 in classes else float(pred)

    return jsonify(
        prediction=pred,
        probability_placed=p_placed,
        k=int(model.n_neighbors),
        cgpa=cgpa,
        iq=iq,
    )


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
