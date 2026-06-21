#!/usr/bin/env python3
"""
Buenos Vecinos — Reconocimiento visual de reportes.
API local + página demo para clasificar fotos de reportes urbanos. Corre 100%
en tu máquina: sin API paga, sin llamadas externas, escucha en 127.0.0.1.

Uso:
    pip install -r requirements.txt
    python serve.py            # -> http://127.0.0.1:8077

Pedile una predicción:
    curl -s -F "file=@foto.jpg" http://127.0.0.1:8077/classify

El modelo (model.joblib) es un clasificador entrenado sobre embeddings
CLIP + DINOv2 (open-source, se descargan solos la primera vez).
"""
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from sentence_transformers import SentenceTransformer, util
import uvicorn

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "model.joblib"
TYPES_JSON = HERE / "categories.json"
HOST = os.environ.get("CLASSIFIER_HOST", "127.0.0.1")
PORT = int(os.environ.get("CLASSIFIER_PORT", "8077"))
EMBED_MODEL = os.environ.get("EMBED_MODEL", "clip-ViT-B-32")

# English visual descriptions per category — used only for the zero-shot fallback.
# (CLIP reads English best; the trained model uses your labels directly.)
ZS_PROMPTS = {
    "recoleccion": "garbage bags and household trash piled on the sidewalk",
    "retiro_escombros": "construction debris and rubble left on the street",
    "retiro_muebles": "discarded furniture or appliances left on the sidewalk",
    "retiro_objetos": "discarded bulky objects left on the street",
    "barrido": "a dirty street with scattered litter that needs sweeping",
    "obstruccion": "an object obstructing or blocking the sidewalk",
    "ocupacion_comercial": "a shop occupying the sidewalk with merchandise and racks",
    "ocupacion_gastronomica": "a restaurant with tables and chairs out on the sidewalk",
    "manteros": "street vendors selling goods laid out on blankets on the sidewalk",
    "puesto_diarios": "a newspaper kiosk stand on the street",
    "puesto_flores": "a flower stall on the street",
    "columna_poste_cable": "a damaged street pole, light column or hanging cable",
    "vehiculo_mal_estacionado": "a badly parked car blocking the street or sidewalk",
    "vehiculo_abandonado": "an abandoned, damaged car left on the street",
    "lavado_contenedor": "a dirty large street waste container dumpster",
    "reposicion_contenedor": "a large street waste container knocked over or out of place",
    "reparacion_contenedor": "a broken, damaged large street waste container dumpster",
    "reposicion_cesto": "a small street litter basket bin fallen off its post",
    "lavado_cesto": "a dirty small street litter basket bin on a post",
    "reparacion_cesto": "a broken small street litter basket bin on a post",
    "vaciado_cesto": "an overflowing, full small street litter basket bin on a post",
    "reubicacion_cesto": "a small street litter basket bin placed in the wrong spot",
    "acopio_recuperadores": "piles of recyclables gathered by waste pickers in public space",
    "plantacion_arbol": "an empty tree pit on the sidewalk where a tree should be planted",
    "problemas_arbolado": "a damaged or badly pruned street tree",
    "residuos_establecimiento": "commercial business waste improperly dumped on the street",
    "mayor_iluminacion": "a dark, poorly lit street or square at night",
    "situacion_calle": "a homeless person living on the street",
    "trapitos": "an informal street parking attendant",
    "reparacion_bache": "a pothole in the road surface",
    "destape_sumidero": "a clogged storm drain or sewer grate on the street",
    "reparacion_cordon": "a damaged curb at the edge of the sidewalk",
    "retiro_afiches": "illegal posters and flyers stuck on a wall or pole",
}


def load_labels():
    if TYPES_JSON.exists():
        return json.loads(TYPES_JSON.read_text())   # { key: "Etiqueta en español" }
    return {}


LABELS_ES = load_labels()
label_es = lambda k: LABELS_ES.get(k, k)

print(f"Loading CLIP '{EMBED_MODEL}' (first run downloads it once)...")
embedder = SentenceTransformer(EMBED_MODEL)

# DINOv2 is loaded lazily, only if the trained model was built with it.
_dino = {}
def dino_vec(img):
    if not _dino:
        import torch
        from transformers import AutoImageProcessor, AutoModel
        name = os.environ.get("DINO_MODEL", "facebook/dinov2-base")
        print(f"Loading {name} for combined features...")
        _dino["torch"] = torch
        _dino["proc"] = AutoImageProcessor.from_pretrained(name)
        _dino["model"] = AutoModel.from_pretrained(name).eval()
    with _dino["torch"].no_grad():
        out = _dino["model"](**_dino["proc"](images=img, return_tensors="pt"))
    v = out.pooler_output[0].numpy().astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


def image_features(img):
    """Build the feature vector matching the loaded model's embed_model."""
    clip_v = embedder.encode([img], convert_to_numpy=True, normalize_embeddings=True)[0]
    if "dinov2" in STATE.get("embed_model", "").lower():
        return np.concatenate([clip_v, dino_vec(img)]).reshape(1, -1)
    return clip_v.reshape(1, -1)


import joblib

# Model state that hot-reloads whenever serving/model.joblib changes on disk,
# so auto-retraining takes effect without restarting this server.
STATE = {"mtime": None, "clf": None, "classes": [], "mode": "zero-shot",
         "embed_model": "", "multilabel": False}
zs_keys, zs_text_emb = [], None
THRESHOLD = float(os.environ.get("PREDICT_THRESHOLD", "0.5"))


def setup_zeroshot():
    global zs_keys, zs_text_emb
    if zs_text_emb is None:
        zs_keys = list(ZS_PROMPTS.keys())
        prompts = [f"a street photo of {ZS_PROMPTS[k]}" for k in zs_keys]
        zs_text_emb = embedder.encode(prompts, convert_to_tensor=True, normalize_embeddings=True)


def refresh_model():
    """Reload model.joblib if it appeared or changed (after a retrain)."""
    if MODEL_PATH.exists():
        m = MODEL_PATH.stat().st_mtime
        if m != STATE["mtime"]:
            bundle = joblib.load(MODEL_PATH)
            classes = bundle.get("classes") or list(bundle["clf"].classes_)
            STATE.update(mtime=m, clf=bundle["clf"], classes=list(classes),
                         multilabel=bundle.get("multilabel", False),
                         mode="trained", embed_model=bundle.get("embed_model", EMBED_MODEL))
            print(f"Loaded {'multi-label' if STATE['multilabel'] else 'single-label'} model: "
                  f"{len(STATE['classes'])} categories (features: {STATE['embed_model']}).")
    elif STATE["mode"] != "zero-shot":
        STATE.update(mode="zero-shot")


refresh_model()
if STATE["mode"] == "zero-shot":
    setup_zeroshot()
    print("No trained model yet — using zero-shot fallback. Train one to use your own labels.")

app = FastAPI(title="bacollab trash-photo classifier")


def predict(img):
    refresh_model()
    if STATE["mode"] == "trained":
        clf, classes = STATE["clf"], STATE["classes"]
        proba = clf.predict_proba(image_features(img))[0]
        # multi-label: each column is an INDEPENDENT probability for that category
        pairs = list(zip(classes, [float(p) for p in proba]))
        ranked = sorted(pairs, key=lambda x: -x[1])
    else:
        setup_zeroshot()
        emb = embedder.encode(img, convert_to_tensor=True, normalize_embeddings=True)
        sims = util.cos_sim(emb, zs_text_emb)[0].cpu().numpy()
        scaled = sims / 0.07  # temperature-scaled softmax for a readable confidence
        ex = np.exp(scaled - scaled.max())
        proba = ex / ex.sum()
        order = np.argsort(proba)[::-1]
        ranked = [(zs_keys[i], float(proba[i])) for i in order]

    top = ranked[:5]
    fmt = lambda lst: [{"key": k, "label": label_es(k), "score": round(s, 4)} for k, s in lst]
    predicted = [p for p in ranked if p[1] >= THRESHOLD] or ranked[:1]
    return {
        "mode": STATE["mode"],
        "multilabel": STATE.get("multilabel", False),
        "type": top[0][0],
        "label": label_es(top[0][0]),
        "confidence": round(top[0][1], 4),
        "threshold": THRESHOLD,
        "top5": fmt(top),
        "predicted": fmt(predicted),       # categories above threshold (the multi-label call)
        "probabilities": fmt(ranked),      # every category's % — for downstream use
    }


@app.get("/health")
def health():
    refresh_model()
    return {"ok": True, "mode": STATE["mode"],
            "classes": STATE["classes"] if STATE["mode"] == "trained" else zs_keys}


@app.post("/classify")
async def classify(file: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "no pude leer la imagen")
    return JSONResponse(predict(img))


@app.get("/logo.jpg")
def logo():
    p = Path(__file__).resolve().parent / "logo.jpg"
    if p.exists():
        return FileResponse(p, media_type="image/jpeg")
    raise HTTPException(404, "no logo")


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


PAGE = """<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Buenos Vecinos - Probar clasificador</title>
<style>
  :root{--bg:#f4f4f4;--surface:#ffffff;--surface-soft:#fafafa;--ink:#111111;
        --muted:#666666;--muted-2:#8a8a8a;--line:#dedede;--line-strong:#bdbdbd;
        --accent:#111111;--bar:#e8e8e8;--shadow:0 18px 45px rgba(0,0,0,.08)}
  *{box-sizing:border-box}
  body{margin:0;min-height:100vh;font:15px/1.5 Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
       background:linear-gradient(180deg,rgba(255,255,255,.86),rgba(255,255,255,0) 320px),var(--bg);color:var(--ink)}
  button,input{font:inherit}
  .wrap{width:min(920px,100%);margin:0 auto;padding:28px 20px 44px}
  .masthead{display:flex;align-items:center;gap:13px;margin-bottom:20px;padding-bottom:22px;border-bottom:1px solid var(--line)}
  .logo{width:38px;height:38px;flex:0 0 auto;object-fit:contain}
  h1{font-size:18px;line-height:1.1;letter-spacing:.08em;margin:0}
  .tagline{margin-top:3px;color:var(--muted);font-size:13px;font-weight:700}
  .sub{color:var(--muted-2);font-size:13px;margin-top:5px}
  .mode{display:inline-block;font-size:12px;padding:3px 10px;border-radius:20px;
        border:1px solid var(--line-strong);background:var(--surface);color:var(--muted)}
  .mode.trained,.mode.zs{color:var(--ink);border-color:var(--line-strong);background:var(--surface-soft)}
  #drop{margin-top:18px;border:1px dashed var(--line-strong);border-radius:8px;background:var(--surface);
        padding:44px 20px;text-align:center;cursor:pointer;transition:border-color .15s,background .15s,box-shadow .15s}
  #drop:hover,#drop.over{border-color:var(--accent);background:var(--surface-soft);box-shadow:inset 0 0 0 1px var(--accent)}
  #drop p{margin:6px 0;color:var(--muted)}
  #drop strong{color:var(--ink)}
  .grid{display:grid;grid-template-columns:300px minmax(0,1fr);gap:22px;margin-top:22px;align-items:start}
  #preview{width:100%;border-radius:8px;border:1px solid var(--line);background:#111111;display:none}
  .res{display:none;border:1px solid var(--line);border-radius:8px;background:var(--surface);padding:18px}
  .res h2{font-size:12px;text-transform:uppercase;letter-spacing:.07em;color:var(--muted);margin:0 0 10px}
  .top{font-size:23px;font-weight:760;margin:0 0 2px}
  .topkey{color:var(--muted);font-size:13px;margin-bottom:16px}
  .row{margin:9px 0}
  .row .name{display:flex;justify-content:space-between;font-size:13px;margin-bottom:3px}
  .row .name .pct{color:var(--muted)}
  .track{height:8px;background:var(--bar);border-radius:999px;overflow:hidden}
  .track>i{display:block;height:100%;background:var(--accent);border-radius:999px}
  .row:not(:first-child) .track>i{background:#747474}
  .hint{color:var(--muted);font-size:12px;margin-top:18px;line-height:1.6}
  .err{color:var(--ink);font-size:13px;font-weight:700;margin-top:10px}
  .api{margin-top:30px;border-top:1px solid var(--line);padding-top:22px}
  .api h2{font-size:12px;text-transform:uppercase;letter-spacing:.07em;color:var(--muted);margin:0 0 8px}
  .endpoint{font:13px ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--surface);
            border:1px solid var(--line);border-radius:8px;padding:8px 11px;margin-bottom:14px}
  .endpoint b{color:var(--accent)}
  .tabs{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px}
  .tab{padding:5px 12px;border:1px solid var(--line);border-radius:8px;background:var(--surface);
       cursor:pointer;font-size:13px;color:var(--muted)}
  .tab.active{color:#fff;border-color:var(--accent);background:var(--accent)}
  pre.code,pre.json{background:#111111;color:#f2f2f2;padding:14px;border-radius:8px;overflow:auto;
       font:12.5px/1.55 ui-monospace,SFMono-Regular,Menlo,monospace;white-space:pre;margin:0}
  pre.code{display:none}
  pre.code.active{display:block}
  .json-wrap{margin-top:20px}
  @media(max-width:700px){.wrap{padding:20px 14px 36px}.masthead{align-items:flex-start}.grid{grid-template-columns:1fr}}
</style></head>
<body><div class="wrap">
  <header class="masthead">
    <img class="logo" src="/logo.jpg" alt="Buenos Vecinos">
    <div>
      <h1>BUENOS VECINOS</h1>
      <div class="tagline">Reconocimiento visual de reportes</div>
      <div class="sub">Probar clasificador de fotos · Demo local para reportes visuales.</div>
    </div>
  </header>
  <span id="modechip" class="mode">cargando…</span>
  <div id="drop">
    <p><strong>Arrastrá una foto acá</strong> o hacé clic para elegir</p>
    <p>JPG / PNG / WEBP</p>
    <input id="file" type="file" accept="image/*" hidden>
  </div>
  <div class="err" id="err"></div>
  <div class="grid">
    <img id="preview" alt="">
    <div class="res" id="res">
      <h2>Resultado</h2>
      <div class="top" id="top">—</div>
      <div class="topkey" id="topkey"></div>
      <div id="bars"></div>
    </div>
  </div>
  <div class="hint" id="hint"></div>

  <div class="api">
    <h2>API</h2>
    <div class="endpoint"><b>POST</b> <span id="ep-url">/classify</span> &nbsp;·&nbsp; multipart/form-data, campo <b>file</b></div>
    <div class="tabs" id="tabs">
      <button class="tab active" data-lang="curl">curl</button>
      <button class="tab" data-lang="php">PHP</button>
      <button class="tab" data-lang="js">JavaScript</button>
      <button class="tab" data-lang="python">Python</button>
    </div>
    <pre class="code active" id="code-curl"></pre>
    <pre class="code" id="code-php"></pre>
    <pre class="code" id="code-js"></pre>
    <pre class="code" id="code-python"></pre>

    <div class="json-wrap">
      <h2>Respuesta JSON</h2>
      <pre class="json" id="json">// subí una foto arriba para ver la respuesta real</pre>
    </div>
  </div>
</div>
<script>
const $=s=>document.querySelector(s);
const drop=$('#drop'),file=$('#file');

// --- API reference snippets (use this page's real origin) ---
const O=location.origin;
$('#ep-url').textContent=O+'/classify';
const SNIPPETS={
  curl:`curl -s -F "file=@foto.jpg" ${O}/classify`,
  php:`<?php
$ch = curl_init("${O}/classify");
curl_setopt($ch, CURLOPT_RETURNTRANSFER, true);
curl_setopt($ch, CURLOPT_POST, true);
curl_setopt($ch, CURLOPT_POSTFIELDS, ["file" => new CURLFile("foto.jpg")]);
$response = curl_exec($ch);
curl_close($ch);
$data = json_decode($response, true);
echo $data["type"], " ", $data["confidence"];`,
  js:`const fd = new FormData();
fd.append("file", fileInput.files[0]);   // a File/Blob
const res = await fetch("${O}/classify", { method: "POST", body: fd });
const data = await res.json();
console.log(data.type, data.confidence, data.probabilities);`,
  python:`import requests

with open("foto.jpg", "rb") as f:
    r = requests.post("${O}/classify", files={"file": f})
data = r.json()
print(data["type"], data["confidence"])`
};
['curl','php','js','python'].forEach(l=>{ $('#code-'+l).textContent=SNIPPETS[l]; });
$('#tabs').addEventListener('click',e=>{
  const b=e.target.closest('.tab'); if(!b) return;
  document.querySelectorAll('.tab').forEach(t=>t.classList.toggle('active',t===b));
  document.querySelectorAll('.code').forEach(c=>c.classList.remove('active'));
  $('#code-'+b.dataset.lang).classList.add('active');
});
fetch('/health').then(r=>r.json()).then(h=>{
  const chip=$('#modechip');
  if(h.mode==='trained'){chip.textContent='modelo entrenado con tus etiquetas';chip.className='mode trained';
    $('#hint').textContent='Usando tu clasificador entrenado. A medida que etiquetás más fotos y reentrenás, mejora.';}
  else{chip.textContent='modo aproximado (sin entrenar)';chip.className='mode zs';
    $('#hint').textContent='Todavía no hay modelo entrenado: esto es una estimación con CLIP. Etiquetá fotos y entrená para usar tu propio modelo más preciso.';}
});
drop.onclick=()=>file.click();
['dragover','dragenter'].forEach(e=>drop.addEventListener(e,ev=>{ev.preventDefault();drop.classList.add('over')}));
['dragleave','drop'].forEach(e=>drop.addEventListener(e,ev=>{ev.preventDefault();drop.classList.remove('over')}));
drop.addEventListener('drop',ev=>{if(ev.dataTransfer.files[0])send(ev.dataTransfer.files[0])});
file.addEventListener('change',()=>{if(file.files[0])send(file.files[0])});
function send(f){
  $('#err').textContent='';
  const img=$('#preview');img.src=URL.createObjectURL(f);img.style.display='block';
  const fd=new FormData();fd.append('file',f);
  fetch('/classify',{method:'POST',body:fd}).then(r=>{if(!r.ok)throw new Error('no pude leer la imagen');return r.json()})
    .then(d=>{
      $('#res').style.display='block';
      $('#top').textContent=d.label;
      $('#topkey').textContent=d.type+' · '+Math.round(d.confidence*100)+'% de confianza';
      $('#json').textContent=JSON.stringify(d,null,2);
      $('#bars').innerHTML=d.top5.map(t=>`
        <div class="row"><div class="name"><span>${t.label}</span><span class="pct">${Math.round(t.score*100)}%</span></div>
        <div class="track"><i style="width:${Math.max(2,Math.round(t.score*100))}%"></i></div></div>`).join('');
    }).catch(e=>{$('#err').textContent=e.message});
}
</script></body></html>"""


if __name__ == "__main__":
    print(f"Classifier test page -> http://{HOST}:{PORT}  (mode: {STATE['mode']})")
    uvicorn.run(app, host=HOST, port=PORT)
