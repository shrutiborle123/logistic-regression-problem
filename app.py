import math
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

# Only load pickle files you trust.
with open(Path(__file__).with_name("logisticRegression.pkl"), "rb") as f:
    model = pickle.load(f)

# ASSUMPTION: text columns were encoded with LabelEncoder (alphabetical order).
# Check these numbers against your training notebook.
CHOICES = {
    "education_level": ["Graduate", "Highschool", "No formal", "Postgraduate"],
    "employment_status": ["Employed", "Retired", "Student", "Unemployed"],
    "family_history_diabetes": ["No", "Yes"],
    "diabetes_stage": ["Gestational", "No Diabetes", "Pre-Diabetes", "Type 1", "Type 2"],
}

# name: (label, min, max)
NUMBERS = {
    "age": ("Age (years)", 18, 100),
    "physical_activity_minutes_per_week": ("Activity (minutes per week)", 0, 1000),
    "diet_score": ("Diet score (0 to 10)", 0, 10),
    "bmi": ("BMI", 10, 60),
    "waist_to_hip_ratio": ("Waist to hip ratio", 0.5, 1.5),
    "systolic_bp": ("Systolic BP (mmHg)", 70, 220),
    "diastolic_bp": ("Diastolic BP (mmHg)", 40, 140),
    "heart_rate": ("Heart rate (bpm)", 35, 200),
    "cholesterol_total": ("Total cholesterol (mg/dL)", 80, 400),
    "hdl_cholesterol": ("HDL (mg/dL)", 10, 150),
    "ldl_cholesterol": ("LDL (mg/dL)", 20, 300),
    "triglycerides": ("Triglycerides (mg/dL)", 20, 800),
    "glucose_fasting": ("Fasting glucose (mg/dL)", 50, 400),
    "glucose_postprandial": ("Glucose after meals (mg/dL)", 50, 500),
    "insulin_level": ("Insulin (µU/mL)", 0, 100),
    "hba1c": ("HbA1c (%)", 3, 15),
    "diabetes_risk_score": ("Diabetes risk score", 0, 100),
}

GROUPS = [
    ("About you", ["age", "education_level", "employment_status", "family_history_diabetes"]),
    ("Lifestyle and body", ["physical_activity_minutes_per_week", "diet_score", "bmi", "waist_to_hip_ratio"]),
    ("Heart and cholesterol", ["systolic_bp", "diastolic_bp", "heart_rate", "cholesterol_total",
                               "hdl_cholesterol", "ldl_cholesterol", "triglycerides"]),
    ("Blood sugar", ["glucose_fasting", "glucose_postprandial", "insulin_level", "hba1c",
                     "diabetes_risk_score", "diabetes_stage"]),
]

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GlucoCheck | Diabetes prediction</title>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;800&family=Figtree:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{--ink:#132a4c;--blue:#2456d6;--mist:#eef3fb;--berry:#c72c5b;--leaf:#13795b}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--mist);color:var(--ink);font:16px/1.6 Figtree,sans-serif}
h1,h2,legend{font-family:'Bricolage Grotesque',sans-serif;line-height:1.1}
.wrap{max-width:1040px;margin:auto;padding:0 20px}
header{background:var(--ink);color:#fff}
nav{display:flex;justify-content:space-between;padding:18px 0;font-weight:600}
nav a{color:#fff}
.hero{display:grid;grid-template-columns:1.2fr 1fr;gap:32px;align-items:center;padding:32px 0 56px}
h1{font-size:clamp(2.2rem,6vw,4rem);margin:0 0 16px}
.btn{display:inline-block;background:var(--berry);color:#fff;border:0;border-radius:8px;padding:14px 26px;font:600 1rem Figtree,sans-serif;text-decoration:none;cursor:pointer}
svg{width:100%;height:auto}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:24px;padding:40px 0}
.cards svg{width:72px}
form,.result{background:#fff;border-radius:16px;padding:28px;margin-bottom:28px}
fieldset{border:0;border-top:2px solid var(--mist);margin:0 0 24px;padding:16px 0 0;display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:16px}
legend{font-size:1.25rem;padding-right:12px}
label{display:block;font-weight:600;font-size:.9rem}
input,select{width:100%;margin-top:4px;padding:11px;border:1px solid #b9c6dc;border-radius:8px;font:inherit;background:#fff;color:var(--ink)}
:focus-visible{outline:3px solid #f2a93b;outline-offset:2px}
.result{border-left:10px solid var(--leaf)}
.result.high{border-color:var(--berry)}
meter{width:100%;height:24px}
footer{padding:24px 0 40px;font-size:.9rem}
@media(max-width:720px){.hero,.cards{grid-template-columns:1fr}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
</style>
</head>
<body>
<header><div class="wrap">
<nav><span>GlucoCheck</span><a href="#check">Start check</a></nav>
<div class="hero">
 <div><h1>See what your health numbers suggest</h1>
 <p>Enter your lab results and daily habits to get a diabetes prediction from a machine learning model.</p>
 <a class="btn" href="#check">Check my numbers</a></div>
 <svg viewBox="0 0 360 280" role="img" aria-label="Glucose meter and blood drop">
  <circle cx="180" cy="140" r="130" fill="#2456d6"/>
  <rect x="90" y="55" width="130" height="190" rx="24" fill="#fff"/>
  <rect x="108" y="78" width="94" height="72" rx="8" fill="#132a4c"/>
  <path d="M116 122h20l9-24 14 40 10-22h25" fill="none" stroke="#6ee7b7" stroke-width="5"/>
  <circle cx="132" cy="190" r="12" fill="#2456d6"/><circle cx="178" cy="190" r="12" fill="#2456d6"/>
  <path d="M265 90c30 42 45 65 45 88a45 45 0 0 1-90 0c0-23 15-46 45-88z" fill="#c72c5b"/>
 </svg>
</div></div></header>

<main class="wrap">
<section class="cards">
 <div><svg viewBox="0 0 64 64" aria-hidden="true"><circle cx="32" cy="36" r="22" fill="#13795b"/><path d="M32 16q2-12 16-12-2 14-16 12" fill="#2456d6"/></svg><h2>Eat well</h2><p>Vegetables, whole grains and fewer sugary drinks support healthy blood sugar.</p></div>
 <div><svg viewBox="0 0 64 64" aria-hidden="true"><path d="M4 34h14l8-22 12 40 8-18h14" fill="none" stroke="#c72c5b" stroke-width="6"/></svg><h2>Keep moving</h2><p>Adults are advised to get at least 150 minutes of moderate activity a week.</p></div>
 <div><svg viewBox="0 0 64 64" aria-hidden="true"><path d="M32 4c14 20 20 29 20 38a20 20 0 0 1-40 0c0-9 6-18 20-38z" fill="#2456d6"/></svg><h2>Get tested</h2><p>Only a doctor can diagnose diabetes, using proper blood tests.</p></div>
</section>

<div id="check">
{% if error %}<div class="result high" role="alert">{{ error }}</div>{% endif %}
{% if prob is not none %}
<div class="result {{ 'high' if label else '' }}" role="status">
 <h2>{{ 'Model result: diabetes likely' if label else 'Model result: diabetes unlikely' }}</h2>
 <meter min="0" max="100" value="{{ prob }}"></meter>
 <p>Model score: {{ '%.1f'|format(prob) }}%. This is not a diagnosis. Please discuss your results with a doctor.</p>
</div>
{% endif %}

<form method="post" action="/#check">
{% for title, names in groups %}
 <fieldset><legend>{{ title }}</legend>
 {% for n in names %}
  {% if n in choices %}
  <label>{{ n.replace('_', ' ').capitalize() }}
   <select name="{{ n }}" required><option value="">Choose</option>
   {% for c in choices[n] %}<option value="{{ loop.index0 }}" {{ 'selected' if form.get(n) == loop.index0|string }}>{{ c }}</option>{% endfor %}
   </select></label>
  {% else %}
  <label>{{ numbers[n][0] }}
   <input type="number" step="any" name="{{ n }}" min="{{ numbers[n][1] }}" max="{{ numbers[n][2] }}" value="{{ form.get(n, '') }}" required></label>
  {% endif %}
 {% endfor %}
 </fieldset>
{% endfor %}
 <button class="btn" type="submit">Get prediction</button>
</form>
</div>
<footer>For learning and demonstration only. Not medical advice.</footer>
</main>
</body>
</html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    prob = label = error = None
    if request.method == "POST":
        try:
            row = {}
            for name in model.feature_names_in_:
                value = float(request.form[name])
                if name in CHOICES:
                    low, high = 0, len(CHOICES[name]) - 1
                else:
                    low, high = NUMBERS[name][1:]
                if not (math.isfinite(value) and low <= value <= high):
                    raise ValueError(name)
                row[name] = value
            data = pd.DataFrame([row], columns=model.feature_names_in_)
            prob = float(model.predict_proba(data)[0, 1]) * 100
            label = int(model.predict(data)[0])
        except (KeyError, ValueError):
            error = "Some values are missing or out of range. Check the form and try again."
    return render_template_string(PAGE, groups=GROUPS, choices=CHOICES, numbers=NUMBERS,
                                  form=request.form, prob=prob, label=label, error=error)


if __name__ == "__main__":
    app.run()