# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "pyyaml", "pydantic>=2"]
# ///
"""Build steps.html: key findings (findings.md), steps, and one results table per phase from runs/*/run.yaml.

Phases by run-name prefix: b_ = training parameters, c_ = confirmation, everything else = box generation.
Noise per phase = half range of mAP50-95 over that phase's baseline seeds.
"""
from __future__ import annotations

import html
import re
import statistics
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DEFAULT_CONFIG, EXP_ROOT, load_config, to_dict  # noqa: E402
from run import _diff  # noqa: E402

OUT = EXP_ROOT / "steps.html"

STEPS = [
    ("01 Datensatz prüfen", "01_dataset_stats/out/stats.md",
     "2190 / 281 / 281 Paare, 1152×768, IDs 0–8 + 255. 25–35 % der Komponenten &lt; 50 px."),
    ("02 Closing", "02_fragments/out/fragments.md",
     "Closing schließt Lücken, verschmilzt aber Nachbarn. 3×3 bestes Verhältnis."),
    ("03 Hindernis-Filter", "03_obstacle_filter/out/conclusion.md",
     "Dünn gefüllte große Hindernisse sind meist Pfosten+Zaun (echte Objekte) → aus."),
    ("04 Mindestgröße", "04_thresholds/out/thresholds.md",
     "min_area 100 px behält 97–99,9 % der Objektpixel."),
    ("05 Export", "05_convert/out/summary.json",
     "Schreibt YOLO-Labels in den Datensatz (einziger schreibender Schritt)."),
    ("06 Sweep", "runs/summary.md",
     "Pro Variante eigene Labels in <code>runs/&lt;name&gt;/</code> + kurzes YOLO-Training. Val-GT immer Default."),
    ("07 Instanz-Split", "07_instance_split/out/split.md",
     "Watershed auf Distanztransformation trennt verschmolzene Objekte an Engstellen (+2–9 % Boxen), schneidet aber auch willkürlich."),
    ("08 Viewer", "08_viewer/out/viewer.html",
     "Interaktiver Vergleich: 16 Val-Bilder, Box-Varianten nebeneinander, Maske/Ignore einblendbar, Modell-Vorhersagen."),
    ("09 Test-Split", "09_test_eval/out/test.md", "Trainierte Phase-C-Gewichte einmalig auf dem zurückgehaltenen Test-Split evaluiert."),
    ("10 Ignore-Eval", "10_ignore_eval/out/ignore_eval.md", "Vorhersagen auf 255-Bereichen (ungelabelte Objekte) verwerfen, dann mAP: zeigt, wie viel FP auf Ignore kosten."),
    ("11 Relevante GT", "11_relevant_eval/out/relevant_eval.md", "Bewertung nur auf relevanten Objekten (bei Zielauflösung sichtbar bzw. nah) mit vorhandenen Gewichten."),
    ("12 Crop-Eval", "12_crop_eval/out/crop_eval.md", "Unterer mittlerer Ausschnitt: nur bei Inferenz vs. auch im Training zugeschnitten."),
]

PHASES = [
    ("A – Box-Erzeugung", lambda n: not n.startswith(("b_", "c_", "d_", "e_", "f_")), "default"),
    ("B – Trainingsparameter", lambda n: n.startswith("b_"), "b_base"),
    ("C – Bestätigung", lambda n: n.startswith("c_"), "c_base"),
    ("D – Nachfolge", lambda n: n.startswith("d_"), "d_none"),
    ("E – Deployment-Auflösung", lambda n: n.startswith("e_"), "e_none"),
    ("F – Embedded-Varianten", lambda n: n.startswith("f_"), "f_none"),
]

CSS = """body{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#222}
h1{font-size:1.5rem}h2{font-size:1.15rem;margin-top:2rem}table{border-collapse:collapse;width:100%;font-size:13px}
th,td{border-bottom:1px solid #ddd;padding:4px 6px;text-align:right}th:first-child,td:first-child,td.l,th.l{text-align:left}
.step{margin:.4rem 0}.step b{display:inline-block;min-width:10rem}code{background:#f3f3f3;padding:0 3px}
.good{color:#0a7a2f;font-weight:600}.bad{color:#b3261e;font-weight:600}.muted{color:#777}a{color:#0b57d0}
ul.find li{margin:.25rem 0}"""


def load_runs() -> list[dict]:
    return [yaml.safe_load(f.read_text(encoding="utf-8")) for f in sorted((EXP_ROOT / "runs").glob("*/run.yaml"))]


def phase_table(runs: list[dict], base_prefix: str, ref: dict) -> str:
    names = list(ref["classes"].values())
    base = [r["results"]["eval"]["map50_95"] for r in runs if r["config"]["name"].startswith(base_prefix)]
    mean = statistics.mean(base) if base else None
    noise = (max(base) - min(base)) / 2 if len(base) > 1 else None
    extra = any("params_m" in r["results"].get("eval", {}) for r in runs)
    head = ("<tr><th class=l>Run</th><th class=l>Änderung ggü. Default</th><th>Train-Boxen</th><th>mAP50</th>"
            "<th>mAP50-95</th><th>Δ</th>" + "".join(f"<th>{n}</th>" for n in names)
            + ("<th>Params M</th><th>GFLOPs</th><th>ms/Bild</th>" if extra else "") + "<th>min</th></tr>")
    body = []
    for r in sorted(runs, key=lambda r: -r["results"].get("eval", {}).get("map50_95", -1)):
        ev = r["results"].get("eval", {})
        m = ev.get("map50_95")
        if mean is not None and m is not None:
            d = m - mean
            cls = "good" if noise is not None and d > 2 * noise else "bad" if noise is not None and d < -2 * noise else "muted"
            delta = f"<td class={cls}>{d:+.4f}</td>"
        else:
            delta = "<td>–</td>"
        n = r["config"]["name"]
        body.append(
            f"<tr><td><a href='runs/{n}/run.yaml'>{html.escape(n)}</a></td>"
            f"<td class=l>{html.escape(', '.join(_diff(r['config'], ref)) or '–')}</td>"
            f"<td>{r['results']['labels']['train']['boxes']}</td><td>{ev.get('map50', '–')}</td><td>{m}</td>{delta}"
            + "".join(f"<td>{ev.get('per_class', {}).get(c, {}).get('ap50_95', '–')}</td>" for c in names)
            + (f"<td>{ev.get('params_m', '–')}</td><td>{ev.get('gflops_at_imgsz', '–')}</td>"
               f"<td>{ev.get('inference_ms_per_img', '–')}</td>" if extra else "")
            + f"<td>{ev.get('train_minutes', '–')}</td></tr>"
        )
    note = (f"<p class=muted>Δ = mAP50-95 minus Mittel der Baseline-Seeds ({mean:.4f}, n={len(base)}, Rauschen "
            f"±{noise:.4f}). Farbig nur bei |Δ| &gt; 2× Rauschen.</p>" if mean is not None and noise is not None
            else "<p class=muted>Δ relativ zur Baseline; kein Seed-Rauschen verfügbar.</p>" if mean is not None else "")
    return f"<table>{head}{''.join(body)}</table>{note}"


def findings() -> str:
    f = EXP_ROOT / "findings.md"
    if not f.exists():
        return "<p class=muted>Noch keine.</p>"
    items = [re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(line[2:].strip()))
             for line in f.read_text(encoding="utf-8").splitlines() if line.startswith("- ")]
    items = [re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", i) for i in items]
    return "<ul class=find>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def main() -> None:
    runs = load_runs()
    ref = to_dict(load_config(DEFAULT_CONFIG))
    steps = "".join(f"<div class=step><b>{html.escape(t)}</b> {txt} <a href='{link}'>Details</a></div>"
                    for t, link, txt in STEPS)
    tables = ""
    for title, sel, base in PHASES:
        rs = [r for r in runs if sel(r["config"]["name"])]
        if rs:
            tables += f"<h2>{title}</h2>" + phase_table(rs, base, ref)
    page = f"""<!DOCTYPE html><html lang=de><head><meta charset=utf-8><title>Mask → Bounding Box</title>
<style>{CSS}</style></head><body>
<h1>Segmentierungsmasken → Bounding Boxen (SENSATION-DS)</h1>
<p>Aus semantischen Masken YOLO-Boxen für <code>{", ".join(ref["classes"].values())}</code> ableiten:
Binärmaske je Klasse → Closing → zusammenhängende Flächen (optional Watershed-Split) → Box je Fläche → Filter.
Bewertung: kurzes YOLO-Training, mAP auf Validation gegen feste Default-Labels.</p>
<h2>Wichtigste Erkenntnisse</h2>{findings()}
<h2>Schritte</h2>{steps}
{tables}
<h2>Grenzen</h2><ul><li>Keine Instanzlabels: berührende Objekte einer Klasse werden eine Box.</li>
<li>Hindernis uneinheitlich gelabelt (z. B. Kanaldeckel je nach Quelle).</li>
<li>Kurze Trainings: Aussagen sind relativ zwischen Varianten, keine finale Baseline.</li></ul>
<h2>Ausführen</h2><pre><code>uv run run.py configs/sweep/*.yaml   # Runs (fertige werden übersprungen)
uv run report.py                     # diese Seite neu bauen</code></pre>
<p class=muted>Einstellungen: <a href='configs/default.yaml'>configs/default.yaml</a> (Optionen als Kommentare).
Varianten: <code>configs/sweep*/</code>. Plan &amp; Log: <a href='PLAN.md'>PLAN.md</a>.</p></body></html>"""
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUT} ({len(runs)} runs)")


if __name__ == "__main__":
    main()
