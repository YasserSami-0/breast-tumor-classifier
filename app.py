"""Flask front end for the tumor classifier trained by ml_pipeline.py."""
import json
import math
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template_string, request

ART = Path(__file__).parent / "artifacts"
model = joblib.load(ART / "model.joblib")
meta = json.loads((ART / "meta.json").read_text())
report = json.loads((ART / "report.json").read_text())

FEATURES = meta["features"]
RANGES = meta["ranges"]
THRESHOLD = meta["threshold"]
SELECTED = meta["selected_model"]
METRICS = report["test_results"][SELECTED]
TOP_DRIVERS = list(report["feature_importance_permutation"].items())[:3]

app = Flask(__name__)


def parse_inputs(form):
    """Validate every field. Returns (clean_values, errors)."""
    values, errors = {}, {}
    for f in FEATURES:
        raw = (form.get(f) or "").strip()
        r = RANGES[f]
        if raw == "":
            errors[f] = "This field is required."
            continue
        try:
            v = float(raw)
        except ValueError:
            errors[f] = "Enter a number, for example 14.2."
            continue
        if not math.isfinite(v):
            errors[f] = "Enter a finite number."
            continue
        if v < r["min"] or v > r["max"]:
            errors[f] = (f"Must be between {r['min']:.4g} and {r['max']:.4g}. "
                         "The model was trained only on values in this range.")
            continue
        values[f] = v
    return values, errors


def explain(values):
    """Plain-language view of which inputs sit furthest from the typical sample."""
    drivers = []
    for f in FEATURES:
        r = RANGES[f]
        z = (values[f] - r["mean"]) / r["std"]
        drivers.append({
            "feature": f,
            "value": values[f],
            "z": z,
            "direction": "above" if z >= 0 else "below",
        })
    drivers.sort(key=lambda d: -abs(d["z"]))
    return drivers[:3]


def render_page(values, errors=None, result=None, status=200):
    html = render_template_string(
        PAGE,
        features=FEATURES,
        ranges=RANGES,
        values=values,
        errors=errors or {},
        result=result,
        threshold=THRESHOLD,
        model_name=SELECTED.replace("_", " "),
        metrics=METRICS,
        ci=METRICS.get("roc_auc_95ci_bootstrap"),
        top_drivers=TOP_DRIVERS,
        cm=METRICS["confusion_matrix"],
        n_test=sum(METRICS["confusion_matrix"].values()),
    )
    return html, status


@app.get("/")
def index():
    values = {f: RANGES[f]["median"] for f in FEATURES}
    return render_page(values)


@app.post("/predict")
def predict():
    values, errors = parse_inputs(request.form)
    raw_values = {f: request.form.get(f, "") for f in FEATURES}
    if errors:
        return render_page(raw_values, errors=errors, status=400)

    X = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)
    prob = float(model.predict_proba(X)[0, 1])
    label = "malignant" if prob >= THRESHOLD else "benign"
    result = {
        "label": label,
        "prob_pct": f"{prob * 100:.1f}",
        "bar_pct": f"{prob * 100:.1f}",
        "color": "bad" if label == "malignant" else "ok",
        "drivers": explain(values),
    }
    return render_page(raw_values, result=result)


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tumor classifier</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--muted:#5b6475;--accent:#2f5bd3;
--bad:#b42318;--ok:#067647;--line:#dde1e8}
*{box-sizing:border-box}
body{margin:0;font:16px/1.5 system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--ink)}
main{max-width:920px;margin:0 auto;padding:24px 16px}
h1{font-size:1.6rem;margin:0 0 4px}
h2{font-size:1.1rem;margin:0 0 10px}
.sub{color:var(--muted);margin:0 0 20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px;margin-bottom:16px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px}
label{display:block;font-weight:600;font-size:.92rem}
.hint{display:block;font-weight:400;color:var(--muted);font-size:.8rem}
input{width:100%;padding:9px 10px;border:1px solid var(--line);border-radius:8px;font:inherit;margin-top:4px;background:#fff}
input:focus{outline:2px solid var(--accent);outline-offset:1px}
input.invalid{border-color:var(--bad)}
.err{color:var(--bad);font-size:.85rem;margin-top:4px}
.actions{margin-top:16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
button{background:var(--accent);color:#fff;border:0;border-radius:8px;padding:11px 18px;font:inherit;font-weight:600;cursor:pointer}
button:hover{opacity:.92}
a.reset{color:var(--accent)}
.result-label{font-size:1.4rem;font-weight:700}
.ok{color:var(--ok)} .bad{color:var(--bad)}
.bar{height:10px;background:var(--line);border-radius:6px;overflow:hidden;margin:10px 0}
.bar span{display:block;height:100%;background:var(--accent)}
table{width:100%;border-collapse:collapse;font-size:.92rem}
td,th{text-align:left;padding:6px;border-bottom:1px solid var(--line)}
.note{font-size:.88rem;color:var(--muted)}
.warn{background:#fff7e6;border:1px solid #f0c36d;border-radius:8px;padding:10px 12px;font-size:.9rem}
</style></head>
<body><main>
<h1>Breast tumor classifier</h1>
<p class="sub">Estimates whether a tumor is malignant from 8 cell-nucleus measurements.
This is an educational demo, not a medical diagnosis.</p>

{% if result %}
<section class="card" aria-live="polite" aria-labelledby="res">
  <h2 id="res">Result</h2>
  <div class="result-label {{ result.color }}">Predicted: {{ result.label|capitalize }}</div>
  <p>Estimated probability of malignancy: <strong>{{ result.prob_pct }}%</strong>.
     Values at or above {{ '%.0f'|format(threshold*100) }}% are labelled malignant.</p>
  <div class="bar" role="img" aria-label="Estimated probability {{ result.prob_pct }} percent">
    <span style="width: {{ result.bar_pct }}%"></span></div>
  <p>Inputs that stand out most from the typical sample in the training data:</p>
  <ul>
  {% for d in result.drivers %}
    <li><strong>{{ d.feature }}</strong> = {{ '%.4g'|format(d.value) }},
        {{ '%.1f'|format(d.z|abs) }} standard deviations {{ d.direction }} the average</li>
  {% endfor %}
  </ul>
  <p class="note">These show what is unusual about the input. They do not prove what caused the result.
     Results near the cutoff are uncertain.</p>
</section>
{% endif %}

<form method="post" action="/predict" class="card" aria-labelledby="inp">
  <h2 id="inp">Measurements</h2>
  <div class="grid">
  {% for f in features %}
    {% set fid = f|replace(' ', '_') %}
    {% set r = ranges[f] %}
    <div>
      <label for="{{ fid }}">{{ f|capitalize }}
        <span class="hint">Allowed: {{ '%.4g'|format(r.min) }} to {{ '%.4g'|format(r.max) }}</span>
      </label>
      <input id="{{ fid }}" name="{{ f }}" type="number" step="any"
             min="{{ r.min }}" max="{{ r.max }}" required
             value="{{ values[f] }}"
             class="{{ 'invalid' if f in errors }}"
             {% if f in errors %}aria-invalid="true" aria-describedby="{{ fid }}-err"{% endif %}>
      {% if f in errors %}<div class="err" id="{{ fid }}-err">{{ errors[f] }}</div>{% endif %}
    </div>
  {% endfor %}
  </div>
  <div class="actions">
    <button type="submit">Classify</button>
    <a class="reset" href="/">Reset to typical values</a>
  </div>
</form>

<section class="card">
  <h2>How well this model works</h2>
  <p>Model: <strong>{{ model_name }}</strong>, scored on {{ n_test }} held-out samples that it never saw during training.</p>
  <table>
    <tr><th>Metric</th><th>Value</th><th>What it means</th></tr>
    <tr><td>ROC-AUC</td><td>{{ '%.3f'|format(metrics.roc_auc) }}{% if ci %} (95% CI {{ ci[0] }}–{{ ci[1] }}){% endif %}</td>
        <td>Chance the model ranks a random malignant case above a random benign one.</td></tr>
    <tr><td>Recall</td><td>{{ '%.3f'|format(metrics.recall) }}</td>
        <td>Share of malignant cases it flags.</td></tr>
    <tr><td>Precision</td><td>{{ '%.3f'|format(metrics.precision) }}</td>
        <td>Share of flagged cases that are truly malignant.</td></tr>
    <tr><td>F1</td><td>{{ '%.3f'|format(metrics.f1) }}</td>
        <td>Balance of precision and recall.</td></tr>
    <tr><td>Errors on test set</td><td>{{ cm.fp }} false alarms, {{ cm.fn }} missed malignant</td>
        <td>Confusion matrix at the {{ '%.2f'|format(threshold) }} cutoff.</td></tr>
  </table>
  <p class="note">Most influential inputs overall: {% for f, v in top_drivers %}{{ f }}{% if not loop.last %}, {% endif %}{% endfor %}.</p>
  <p class="warn">Do not use this tool for medical decisions. It is trained on one small public dataset
     and has not been clinically validated.</p>
</section>
</main></body></html>
"""

if __name__ == "__main__":
    app.run(debug=False, port=5000)
