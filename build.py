"""foundationalprediction.com: generated from the skaters canonical store.

Every number on the site is read from files the skaters repository commits:
benchmarks/canonical_summary_vs_laplace.csv and _coverage.csv (the paired
per-series study), benchmarks/perf_results.json (cost per observation) and
benchmarks/frontier3d.json (footprint). Nothing is typed. The roster is the
best models only, each with code and a pinned checkpoint that was run here.

    SKATERS_DIR=../skaters python build.py      # writes docs/
"""
from __future__ import annotations

import collections
import csv
import json
import os
import shutil
import statistics
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SKATERS = os.path.abspath(os.environ.get("SKATERS_DIR", os.path.join(HERE, "..", "skaters")))
BENCH = os.path.join(SKATERS, "benchmarks")
OUT = os.path.join(HERE, "docs")

# the strata of the FRED panel, in the order the tables show them
STRATA = [
    ("weekly:econ",    "Weekly economic series"),
    ("monthly:econ",   "Monthly economic series"),
    ("daily:econ",     "Daily economic series"),
    ("m4-hourly:econ", "Hourly, strongly seasonal (M4)"),
    ("daily:price",    "Daily asset prices and returns"),
]

# the roster: display name, store arm, perf model, frontier3d name, kind, note
TAGS = {"laplace": ["online", "no training"], "learned laplace": ["trained", "held-out half"],
        "Timestral-209M": ["zero-shot", "21 q"], "t0-gamma": ["zero-shot", "21 q"],
        "TimesFM 3.0": ["zero-shot", "9 q"], "TimesFM 2.5": ["zero-shot", "9 q"],
        "TiRex": ["zero-shot", "9 q"], "Chronos-Bolt": ["zero-shot", "9 q"]}

ROSTER = [
    ("laplace",         "laplace",             "laplace (Rust) k=1", "laplace (Rust core)", "online, training-free",
     "the yardstick; every other row is paired against it"),
    ("learned laplace", None,                  None,                 None,                  "trained on half of FRED by family",
     "scored on the other half only; see the skaters page for the model"),
    ("Timestral-209M",  "Timestral-209M(q21)", "Timestral-209M",     "Timestral-209M",      "zero-shot, pretrained",
     "native 21 quantile levels"),
    ("t0-gamma",        "t0-gamma(q21)",       "t0-gamma",           "t0-gamma",            "zero-shot, pretrained",
     "native 21 quantile levels"),
    ("TimesFM 3.0",     "TimesFM3(wide)",      "TimesFM-3.0",        "TimesFM 3.0",         "zero-shot, pretrained",
     "nine deciles, generous reconstruction"),
    ("TimesFM 2.5",     "TimesFM(wide)",       "TimesFM-2.5-200M",   "TimesFM 2.5",         "zero-shot, pretrained",
     "nine deciles, generous reconstruction"),
    ("TiRex",           "TiRex(wide)",         "TiRex",              "TiRex",               "zero-shot, pretrained",
     "nine deciles, generous reconstruction"),
    ("Chronos-Bolt",    "Chronos(wide)",       "Chronos-Bolt-small", "Chronos-Bolt-small",  "zero-shot, pretrained",
     "nine deciles, generous reconstruction"),
]


def load():
    vs = {}
    for r in csv.DictReader(open(os.path.join(BENCH, "canonical_summary_vs_laplace.csv"))):
        vs[(r["study"], r["model"])] = r
    cov = {}
    for r in csv.DictReader(open(os.path.join(BENCH, "canonical_summary_coverage.csv"))):
        cov[(r["study"], r["method"])] = r
    perf = json.load(open(os.path.join(BENCH, "perf_results.json")))
    warm = {r["model"]: r["ms"] for r in perf["rows"] if r["regime"] == "warm"}
    f3 = json.load(open(os.path.join(BENCH, "frontier3d.json")))
    mb = {p["name"]: p["mb"] for p in f3["points"]}
    mb.update({q["name"]: q["mb"] for q in sizes(f3)})
    return vs, cov, warm, mb, perf.get("meta", {}), f3.get("meta", {})


def sizes(f3):
    """Size records [{name, slug, mb, footprint_how}], ascending. laplace's two
    rows and granger's come from the frontier record; every other arm from the
    size roster in benchmarks/footprint_results.json ("models"), which needs
    neither an accuracy nor a timing run. A skaters checkout without that
    roster falls back to the frontier points."""
    out = [dict(name="granger", slug="laplacepp", mb=p["mb"], footprint_how=p["footprint_how"])
           if p["name"].startswith("granger") else
           dict(name=p["name"], slug="laplace", mb=p["mb"], footprint_how=p["footprint_how"])
           for p in f3["points"] if p["group"] == "laplace"]
    try:
        models = json.load(open(os.path.join(BENCH, "footprint_results.json"))).get("models")
    except OSError:
        models = None
    if models:
        out += [dict(name=m["name"], slug=m["slug"], mb=m["bytes"] / 1e6, footprint_how=m["footprint_how"]) for m in models]
    else:
        out += [dict(name=p["name"], slug=None, mb=p["mb"], footprint_how=p["footprint_how"])
                for p in f3["points"] if p["group"] != "laplace"]
    return sorted(out, key=lambda q: q["mb"])


def learned_arm(vs, stratum):
    """The learned model's mixture arm with the most validation series on this stratum."""
    best = None
    for (st, m), r in vs.items():
        if st != stratum or not m.startswith("learned(") and m != "learned":
            continue
        if "expert" in m:
            continue
        if best is None or int(r["n_series"]) > int(vs[(st, best)]["n_series"]):
            best = m
    return best


def provenance():
    def git(*args):
        return subprocess.run(["git", "-C", SKATERS, *args], capture_output=True, text=True).stdout.strip()
    return {"skaters_commit": git("rev-parse", "--short", "HEAD"),
            "skaters_date": git("log", "-1", "--format=%cs"),
            "built": time.strftime("%Y-%m-%d")}


def fmt_pct(x):
    return f"{x:.0%}"


def table(stratum, vs, cov, warm, mb):
    rows = []
    for name, arm, pm, fm, kind, note in ROSTER:
        arm_ = learned_arm(vs, stratum) if name == "learned laplace" else arm
        if arm_ is None:
            continue
        r = vs.get((stratum, arm_))
        if arm_ == "laplace":
            c = cov.get((stratum, "laplace"))
            rows.append(dict(name=name, kind=kind, note=note, n=None, w=None, d=None, l=None, dll=0.0,
                             crps=1.0, cov=float(c["cov_central90"]) if c else None,
                             ms=warm.get(pm), mb=mb.get(fm), yardstick=True))
            continue
        if not r:
            continue
        c = cov.get((stratum, arm_))
        rows.append(dict(name=name, kind=kind, note=note + (f" ({arm_})" if name == "learned laplace" else ""),
                         n=int(r["n_series"]), w=int(r["win"]), d=int(r["draw"]), l=int(r["loss"]),
                         dll=float(r["med_dLL"]), crps=float(r["med_crps_ratio"]),
                         cov=float(c["cov_central90"]) if c else None,
                         ms=warm.get(pm), mb=mb.get(fm), yardstick=False))
    rows.sort(key=lambda x: -x["dll"])
    trs = []
    for x in rows:
        if x["yardstick"]:
            wdl = '<td class="muted" colspan="2">yardstick</td>'
        else:
            tot = (x["w"] + x["d"] + x["l"]) or 1
            bar = (f'<span class="wdl"><i class="w" style="width:{x["w"]/tot*100:.1f}%"></i>'
                   f'<i class="d" style="width:{x["d"]/tot*100:.1f}%"></i>'
                   f'<i class="l" style="width:{x["l"]/tot*100:.1f}%"></i></span>')
            wdl = f'<td class="num">{x["n"]:,}</td><td>{bar}<span class="wdlnum">{fmt_pct(x["w"]/tot)} / {fmt_pct(x["l"]/tot)}</span></td>'
        ms = "&ndash;" if x["ms"] is None else (f"{x['ms']*1000:.0f} &micro;s" if x["ms"] < 1 else f"{x['ms']:.0f} ms")
        size = "&ndash;" if x["mb"] is None else (f"{x['mb']*1000:.0f} KB" if x["mb"] < 1 else f"{x['mb']:,.0f} MB")
        covs = "&ndash;" if x["cov"] is None else f"{x['cov']:.2f}"
        cls = ' class="yard"' if x["yardstick"] else ""
        tags = "".join(f'<span class="tag">{t}</span>' for t in TAGS.get(x["name"], []))
        trs.append(f'<tr{cls}><td title="{x["kind"]}; {x["note"]}"><b>{x["name"]}</b> {tags}</td>'
                   f'{wdl}<td class="num">{x["dll"]:+.3f}</td><td class="num">{x["crps"]:.3f}</td>'
                   f'<td class="num">{covs}</td><td class="num">{ms}</td><td class="num">{size}</td></tr>')
    # the pick: ahead of laplace at the median AND on more series than it is behind
    pick = next((x for x in rows if not x["yardstick"] and x["w"] > x["l"] and x["dll"] > 0), None)
    return "\n".join(trs), pick, rows


TAB_LABEL = {"weekly:econ": "Weekly", "monthly:econ": "Monthly", "daily:econ": "Daily",
             "m4-hourly:econ": "Hourly", "daily:price": "Prices"}

TAB_JS = """
(function () {
  var tabs = Array.prototype.slice.call(document.querySelectorAll('.tab'));
  var panels = Array.prototype.slice.call(document.querySelectorAll('.panel'));
  function show(id) {
    if (!document.getElementById(id)) id = tabs[0].dataset.tab;
    tabs.forEach(function (t) { var on = t.dataset.tab === id; t.classList.toggle('on', on); t.setAttribute('aria-selected', on); });
    panels.forEach(function (p) { p.hidden = p.id !== id; });
    if (id === 'frontier' && window.Plotly) { var el = document.getElementById('frontier3d'); if (el && el.data) Plotly.Plots.resize(el); }
    try { history.replaceState(null, '', '#' + id); } catch (e) {}
  }
  tabs.forEach(function (t) { t.addEventListener('click', function () { show(t.dataset.tab); }); });
  show((location.hash || '').slice(1));
})();
"""

NAV = """  <header class="site-header">
    <div class="nav-inner">
      <a class="brand" href="./index.html">foundational prediction</a>
      <nav>
        <span class="menu" tabindex="0"><span class="menu-label">Accuracy &#9662;</span>
          <span class="drop">
            <a href="./index.html">Leaderboard</a>
            <a href="./horizon-weights.html">Horizon weights</a>
            <a href="./methodology.html">Methodology and Focus</a>
            <a href="./reproduction.html">Reproduction</a>
          </span>
        </span>
        <span class="menu" tabindex="0"><span class="menu-label">Performance &#9662;</span>
          <span class="drop">
            <a href="./frontier.html">Overview</a>
            <a href="./speed.html">Speed</a>
            <a href="./size.html">Size</a>
          </span>
        </span>
        <span class="menu" tabindex="0"><span class="menu-label">Models &#9662;</span>
          <span class="drop">
            <a href="./laplace.html">laplace</a>
            <a href="./laplacepp.html">granger</a>
          </span>
        </span>
        <span class="menu" tabindex="0"><span class="menu-label">Papers &#9662;</span>
          <span class="drop">
            <a href="./papers.html">This site's papers</a>
            <a href="./bibliography.html">Bibliography</a>
            <span class="drop-head">Paper stream</span>
            <a href="./literature.html">Recent literature</a>
            <a href="https://paper.stream/submit/">Submit a paper</a>
          </span>
        </span>
        <span class="menu" tabindex="0"><span class="menu-label">Social &#9662;</span>
          <span class="drop">
            <a href="./social.html">Posts and threads</a>
          </span>
        </span>
        <a href="https://github.com/microprediction/foundationalprediction">GitHub</a>
        <span class="menu" tabindex="0"><span class="menu-label">Other &#9662;</span>
          <span class="drop">
            <a href="https://skaters.microprediction.org/">skaters</a>
            <a href="./other-benchmarks.html">Other benchmarks</a>
          </span>
        </span>
      </nav>
    </div>
  </header>"""

STYLE = """
    .wdl { display:inline-flex; height:13px; width:120px; border-radius:3px; overflow:hidden; border:1px solid #ddd; vertical-align:middle; }
    .wdl i { display:block; height:100%; }
    .wdl .w { background:#1a8c4a; } .wdl .d { background:#c8c8d4; } .wdl .l { background:#c0392b; }
    .wdlnum { font-size:.8rem; color:#666; margin-left:8px; }
    .muted { color:#777; } .small { font-size:.82rem; }
    table.lb { border-collapse:collapse; width:100%; margin:6px 0 10px; }
    table.lb th, table.lb td { border-bottom:1px solid #e5e5e5; padding:7px 8px; text-align:left; vertical-align:middle; font-size:.93rem; }
    table.lb th { border-bottom:2px solid #bbb; font-weight:600; }
    table.lb td.num, table.lb th.num { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
    table.lb td { white-space:nowrap; }
    .tag { display:inline-block; font-size:.72rem; color:#555; background:#f0f0f4; border-radius:3px;
           padding:1px 6px; margin-left:4px; vertical-align:middle; font-weight:400; }
    .wdlnum { display:inline-block; min-width:72px; }
    tr.yard td { background:#f4f9f5; }
    .pick { background:#f6f4ff; border-left:4px solid #4a3aff; padding:8px 12px; margin:10px 0 18px; }
    .stamp { color:#888; font-size:.85em; font-style:italic; }
    .foot { font-size:.82rem; color:#666; margin-top:4px; }
    .tabs { display:flex; flex-wrap:wrap; gap:4px; border-bottom:2px solid #ddd; margin:14px 0 0; }
    .tab { background:none; border:none; border-bottom:3px solid transparent; margin-bottom:-2px;
           padding:8px 14px; font:inherit; font-size:.95rem; color:#555; cursor:pointer; }
    .tab:hover { color:#111; }
    .tab.on { color:#4a3aff; border-bottom-color:#4a3aff; font-weight:600; }
    .panel { padding-top:6px; overflow-x:auto; }
    header.site-header nav .menu .drop .drop-head { display:block; padding:8px 14px 2px; font-size:.7rem;
           letter-spacing:.06em; text-transform:uppercase; color:rgba(255,255,255,.55); }
    header.site-header nav .menu .drop { max-height:80vh; overflow-y:auto; }
    ol.refs li, ul.refs li { font-size:.92rem; margin-bottom:6px; }
"""


def page(title, body, desc, extra_css=""):
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>{title}</title>
  <meta name="description" content="{desc}" />
  <link rel="stylesheet" href="./academic.css" />
  <style>{STYLE}{extra_css}</style>
</head>
<body>
{NAV}
  <main>
{body}
  </main>
  <footer>
    Generated from the <a href="https://github.com/microprediction/skaters">skaters</a> canonical store.
    Part of the <a href="https://repos.microprediction.org/">microprediction</a> family.
  </footer>
</body>
</html>
"""


def index(vs, cov, warm, mb, prov, perf_meta):
    sections, picks, tabs = [], [], []
    for st, long in STRATA:
        trs, pick, rows = table(st, vs, cov, warm, mb)
        if not rows:
            continue
        if pick:
            picks.append((long, pick))
            lead = (f'<div class="pick">For the next {long.lower().replace(" series", "")} observation the best-scoring '
                    f'model here is <b>{pick["name"]}</b>: {pick["dll"]:+.3f} nats against laplace at the median, '
                    f'ahead on {fmt_pct(pick["w"]/(pick["w"]+pick["d"]+pick["l"]))} of series and behind on '
                    f'{fmt_pct(pick["l"]/(pick["w"]+pick["d"]+pick["l"]))}.</div>')
        else:
            lead = ('<div class="pick">No model on the roster beats laplace more often than it loses on this '
                    'stratum; laplace is the pick.</div>')
        slug = st.replace(":", "-")
        tabs.append(f'<button class="tab" role="tab" data-tab="{slug}">{TAB_LABEL.get(st, long)}</button>')
        sections.append(f"""
    <section class="panel" role="tabpanel" id="{slug}">
    {lead}
    <table class="lb">
      <thead><tr><th>model</th><th class="num">series</th>
      <th title="Share of series won / lost against laplace by a Diebold-Mariano test; the rest are draws">win / loss</th>
      <th class="num" title="Median per-series log-score gap in nats; positive beats laplace">&Delta;LL</th>
      <th class="num" title="Median CRPS ratio to laplace; below 1 is better">CRPS</th>
      <th class="num" title="Central 90% interval coverage; target 0.90">cov<sub>90</sub></th>
      <th class="num" title="Cost of one new observation, streaming, one CPU">per obs</th>
      <th class="num" title="Bytes a deployment carries">size</th></tr></thead>
      <tbody>
{trs}
      </tbody>
    </table>
    </section>""")
    tabs.append('<button class="tab" role="tab" data-tab="frontier">All three axes</button>')
    sections.append("""
    <section class="panel" role="tabpanel" id="frontier">
      <div id="frontier3d" style="width:100%;min-height:520px;"></div>
      <p id="frontier3d-caption" class="muted small"></p>
    </section>""")
    body = f"""
    <h1>Which model for the next data point?</h1>
    <p class="lede">The next observation, scored alone. Every model paired against laplace on the same series.</p>
    <div class="tabs" role="tablist">{"".join(tabs)}</div>
{"".join(sections)}
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
    <script src="./frontier3d.js"></script>
    <script>{TAB_JS}</script>
    <p class="stamp">Built {prov['built']} from skaters commit {prov['skaters_commit']} ({prov['skaters_date']}).
      Cost measured {perf_meta.get('date', '')} on {perf_meta.get('machine', '')}.</p>
"""
    return page("Foundational prediction: the next data point", body,
                "Which model to use for the next data point: foundation models and a training-free baseline, paired on identical series, one horizon isolated.")


def methodology(prov):
    body = """
    <h1>Methodology and Focus</h1>
    <p class="lede">This page sets out what the site measures and how the tables are scored. The
      <a href="https://skaters.microprediction.org/guide.html">skaters guide</a> documents how laplace and
      granger are built.</p>
    <h2>Purpose</h2>
    <p>The site compares foundation models with classical models on predictions in an economic
      setting, where the horizon of interest is usually short. Foundation models are one option among
      several here, and every table puts them beside classical methods on the same series.</p>
    <p>laplace was built for production: one-step-ahead prediction and running standardization of
      streams, and it runs on more than 100,000 series. It needs no tuning, no training and no human
      choices per series. Its secondary use here is as a yardstick for the progress of foundation
      models. The usual classical benchmarks can be soft on accuracy and speed together, the corner that
      often matters in financial applications, so any model that beats laplace across diverse
      collections of series has beaten a strong default.
      The <a href="frontier.html">accuracy and performance plots</a> place every model on both axes at once.</p>
    <p>Economic time series seldom orbit or carry strong waveforms. An interest rate or a price can
      wander across much of its range, and a good share of that range has a fair chance of being
      visited. The emphasis here is on models that cope with that case. For strongly seasonal or waveform data (energy load,
      traffic, sensor and web series), long horizons, or multivariate problems, the
      <a href="other-benchmarks.html">other benchmarks</a> may be a better guide.</p>
    <h2>The question</h2>
    <p>Which model should forecast the next observation of a stream? That question needs the one-step
      metric isolated. Suites that pool steps 1 to H into one score cannot answer it, and a model that is
      strong at step one and ordinary after is indistinguishable there from one that is flat. Why the
      next step carries most of the weight for a trader, and how much later steps carry once trading
      costs money, is on the <a href="horizon-weights.html">horizon weights</a> page and in the
      <a href="horizon-note.pdf">horizon note</a>. The leaderboard's default view is the next step
      alone. Its Horizon menu weights leads 1 to 12 for a trading set-up instead (below).</p>
    <h2>The panels</h2>
    <p>Economic series from FRED at weekly, monthly and daily frequency, daily price series, and the
      414 M4 hourly series. The target is the one-step change of each series: its first difference, or
      its log difference for a strictly positive series.</p>
    <h2>The protocol</h2>
    <p>Every model forecasts the next change from the 128 changes before it, rolling over the last 64
      steps of each series, and every forecast becomes a full predictive density scored by log
      likelihood and CRPS at the realised value. laplace sees the whole history up to each step and the
      classical models a window that starts at their last 750 observations and grows through the test steps. Pretrained models run zero-shot, each in its own environment and at a pinned
      checkpoint, on CPU, and receive the same 128 changes as their context. Feeding them levels
      instead has been run for TimeH2O and Chronos-2 as separate <code>(levels)</code> arms, which are
      not on the tables; for Chronos-2, levels score lower than changes on the weekly, monthly and daily
      economic panels.</p>
    <p>Quantile outputs become densities by a stated reconstruction. A model is scored on its native
      levels where it emits more than nine (21 for Timestral, t0-gamma, Chronos-2, ChakraTS-OS and iAmTime;
      99 for PatchTST-FM, TS-ICL, Tabby and Kumo; 103 for Chronos-3), and through the generous bandwidth
      when it emits nine deciles, because a tight reconstruction of nine deciles manufactures about half
      a nat of apparent deficit. Two models on the tables build their output from samples: Yug's nine
      quantiles come from 100 sampled trajectories, and CSP's predictive from 256 pool draws. Their
      scores carry sampling noise that native quantile outputs do not.</p>
    <p>Some models state a density outright, and need no reconstruction: laplace and granger, the
      classical models (Gaussian, and GARCH-t's Student-t), and foundation models with a parametric
      output head (Moirai 1.x and Moirai-MoE, Lag-Llama, Toto 1.0). These are scored by their own density
      at the realised value; their quantiles and CRPS come from 300 draws of the same distribution. The
      leaderboard's <i>densities only</i> box keeps just these models.</p>
    <h2>Longer horizons</h2>
    <p>The Horizon menu replaces the one-step score with a weighted score over leads 1 to 12. For each
      target, each lead's log score is weighted by how much that lead matters to the chosen trading
      set-up (the presets on the <a href="horizon-weights.html">horizon weights</a> page), and the
      weighted score is paired with laplace's series by series, as above. CRPS and coverage are weighted
      the same way.</p>
    <p>The foundation models make one 12-step request per origin, and every lead is read from it.
      laplace is run separately for each lead. These views cover eight models (laplace, AutoARIMA,
      AutoETS, smooth, Chronos-2, TiRex, Timestral-209M and TimeH2O) on the first 200 series of each
      panel, fewer after the distinct-values rule below (49 on daily prices).
      For set-ups that put material weight past lead 12 (for example daily equity at 30 bp, hourly crypto), the first
      twelve leads are renormalised, so early leads are overweighted. Adjacent leads overlap, which
      makes the per-series test's win and loss counts approximate there.</p>
    <p>A series is left out when its outcomes over the test window take fewer than three distinct
      values. Most such series never move in the window (425 of 3,013 weekly test windows are all
      zero), and a log score on them measures how sharply a model spikes at zero. The rule uses only
      the realised values, so it is the same for every model.</p>
    <h2>Pairing and the test</h2>
    <p>Every pair of models is compared on identical series and windows. The default reference is
      laplace, the training-free online model. The Reference menu offers one model per family (the
      family's page in the Models menu), plus laplace, granger, CSP and the classical models; the
      per-series test is precomputed for every row against each of these. Further sizes and conformal
      wrappers cannot be the reference, and a wrapper is paired only with its base model and laplace.</p>
    <p>Per series, the mean log-score differential is tested by Diebold&ndash;Mariano with a
      Newey&ndash;West standard error, after flooring each log score at &minus;20 nats. A win or a loss is a difference beyond 1.96 standard errors, and
      the rest are draws. A draw means the window cannot separate the two models, so the median gap is
      the better measure of size.</p>
    <h2>Baselines that keep learning</h2>
    <p>The classical baselines in published suites are fit once at the window origin and never updated.
      Here every baseline is online: it sees every observation before it forecasts the next. The gap
      between foundation models and classical methods shown here is therefore the gap a practitioner
      running a stream would see. AutoETS, AutoTheta and the smooth package's models are refit at every
      step on a window that starts with 750 observations and grows by one each step. GARCH-t is refit at
      every step on the trailing 750. AutoARIMA chooses its order once, on the history before the test
      window, and re-estimates its coefficients at every step on the growing window.</p>
    <h2>Trained models</h2>
    <p>granger is the one trained model here. It is trained on half of each panel it runs on, split by series
      family, and every number shown for it is on the other half. Training data added from outside the
      panel is never one of the held-out series. How it is built and what it guarantees are on the
      <a href="laplacepp.html">granger</a> page.</p>
    <h2>Roster</h2>
    <p>Only the best models in each class, each with public code and a pinned checkpoint that was run
      here. Submissions that cannot be rerun are not listed.</p>
    <h2>Licences and versions</h2>
    <p>The licence column gives each model's terms. %LICENCES% All evaluation here is non-commercial
      benchmarking. Every pretrained model runs at a pinned checkpoint revision, stated on its model
      page.</p>
    <h2>Training-data overlap</h2>
    <p>A pretrained model may have seen the evaluation series, or earlier stretches of them, in
      training. The panels are FRED economic and price series and the M4 hourly set. What each model's
      own documentation says:</p>
    <ul>
      <li><b>Chronos-2</b>: pretraining includes all 414 M4 hourly series, the whole hourly panel here,
        and other M4 frequencies; no FRED dataset is named
        (<a href="https://arxiv.org/abs/2510.15821">report</a>, Table 6).</li>
      <li><b>Chronos-3</b>: training data lists the M4 competition series and datasets drawn from GIFT-Eval's pretraining
        set, with a cutoff of 2025-01-15; no FRED dataset is named. Its decontamination removed
        fev-bench, TIME and GIFT-Eval test series, not these panels, so its hourly row may measure
        recall (<a href="https://huggingface.co/amazon/chronos-3-base/blob/main/TRAINING_DATA.md">training data</a>).</li>
      <li><b>Moirai 2.0</b>: pretraining includes GIFT-Eval's pretraining set, which contains
        <code>fred_md</code> (107 FRED-MD monthly series), and GIFT-Eval's training split, which covers
        every M4 frequency (<a href="https://arxiv.org/abs/2511.11698">paper</a>).</li>
      <li><b>TTM-R3</b>: trained on selected GIFT-Eval pretraining and training datasets; the list is
        not published (<a href="https://huggingface.co/ibm-granite/granite-timeseries-ttm-r3">model card</a>).</li>
      <li><b>TiRex-2</b>: pretrained on the Chronos datasets and LOTSA, which include M4 and the Monash
        archive's <code>fred_md</code> (<a href="https://huggingface.co/NX-AI/TiRex-2">model card</a>).</li>
      <li><b>TinyCast</b>: GIFT-Eval's pretraining set with the datasets that overlap the GIFT-Eval and
        Chronos zero-shot test sets removed; the exclusion list is not published
        (<a href="https://arxiv.org/abs/2608.15767">paper</a>).</li>
      <li><b>Toto 2.0</b>: Datadog observability metrics and synthetic series only, no public
        forecasting data (<a href="https://arxiv.org/abs/2605.20119">paper</a>).</li>
      <li><b>Simons</b>: the published pretraining list names no FRED, FRED-MD or M4 data. Its
        configuration (added 7 December 2026) gives a knowledge cutoff of October 2026 overall and
        August 2026 for economics, finance and sales, so its training data can reach into the
        final months of the weekly and daily test windows
        (<a href="https://huggingface.co/abel-lab/Simons-297M/blob/main/config.json">config</a>).</li>
      <li><b>Fluxa</b>: its released configs give nonzero training weight to <code>m4_hourly</code>
        and <code>m4_daily</code>, so its hourly row may measure recall; no FRED dataset is named
        (<a href="https://huggingface.co/aira-holding/Fluxa-30K/blob/main/config.json">config</a>).</li>
      <li><b>Moirai 1.x and Moirai-MoE</b>: pretrained on LOTSA, which includes M4 and the Monash
        archive's <code>fred_md</code>.</li>
      <li>The other models on the tables have not yet been checked against these panels.</li>
      <li><b>granger</b>: the tables show its weekly and monthly runs. It is trained on one half
        of each, split by series family, and scored on the other; the weekly run also trained on
        GIFT-Eval's weekly pretraining series (NN5, road and web traffic), none of them in the panels.</li>
    </ul>
    <p>Where a model has seen a panel, its row on that panel measures recall as well as forecasting.</p>
    <h2>Source</h2>
    <p>The tables are generated from the skaters repository's committed summaries, the per-step store
      behind them, its cost measurements and its footprint measurements, by
      <code>build.py</code> in this repository. The same files drive
      <a href="https://skaters.microprediction.org/benchmarks.html">skaters.microprediction.org</a>,
      which carries the per-model pages, the sandwich results and the papers.</p>
"""
    def _names(cls):
        out = sorted({FP_MODELS[a][0] for a, lic in FP_LICENSES.items() if lic[1] == cls and a in FP_MODELS},
                     key=str.lower)
        return ", ".join(out[:-1]) + (" and " if len(out) > 1 else "") + out[-1] if out else ""
    restricted, noncomm = _names("restricted"), _names("noncommercial")
    lic = []
    if restricted:
        lic.append(f"{restricted} are free below a revenue threshold.")
    if noncomm:
        lic.append(f"{noncomm} are licensed for non-commercial use, research or evaluation only.")
    lic.append("The other models, laplace, granger and the classical models included, are open.")
    body = body.replace("%LICENCES%", " ".join(lic))
    return page("Foundational prediction: methodology and focus", body,
                "How the tables are computed: one-step and horizon-weighted densities, paired Diebold-Mariano tests, online baselines, a family split for trained models.")


def horizons():
    body = """
    <h1>Per-horizon scores</h1>
    <p>The next data point is step one. This page will carry the same table at every step from 1 to H,
      each isolated, so a model's curve over the fan is visible instead of pooled. The k&gt;1 arms are
      being scored; the page fills in as they land.</p>
"""
    return page("Foundational prediction: horizons", body, "Per-horizon scores, each step isolated.")


# Other public benchmarks of forecasting models, each linked to its leaderboard (or, with
# none, its results). Every link was checked to resolve
# (2026-12-04); add a row only after opening the site.
OTHER_BENCHMARKS = [
    ("GIFT-Eval", "Salesforce", "https://huggingface.co/spaces/Salesforce/GIFT-Eval",
     "https://github.com/SalesforceAIResearch/gift-eval",
     "Many datasets at short, medium and long horizons. Each configuration is scored over its whole "
     "prediction length by MASE and by a quantile loss on nine levels, and aggregated by geometric mean."),
    ("fev-bench", "AutoGluon (AWS)", "https://huggingface.co/spaces/autogluon/fev-leaderboard",
     "https://github.com/autogluon/fev",
     "Forecasting tasks with and without covariates, scored as skill against a seasonal-naive "
     "baseline with bootstrap intervals."),
    ("BOOM", "Datadog", "https://huggingface.co/spaces/Datadog/BOOM",
     "https://huggingface.co/datasets/Datadog/BOOM",
     "Observability metrics from Datadog's platform, a domain that the public collections cover little."),
    ("OpenTS (TFB)", "decisionintelligence",
     "https://decisionintelligence.github.io/OpenTS/leaderboards/#univariate_forecasting",
     "https://github.com/decisionintelligence/TFB",
     "Univariate and multivariate point forecasting across many datasets, with classical, deep and "
     "foundation models under one pipeline. The link opens its univariate leaderboard."),
    ("ProbTS", "Microsoft", "https://arxiv.org/abs/2310.07446", "https://github.com/microsoft/ProbTS",
     "Point and probabilistic forecasting at short and long horizons, comparing task-specific models "
     "with foundation models. It has no public leaderboard; the link opens the paper with its results."),
    ("Monash Time Series Forecasting Archive", "Monash University", "https://forecastingdata.org/#results", "",
     "The archive of datasets that most of the suites above draw on, with baseline results per dataset."),
    ("Time-Series-Library", "THUML, Tsinghua",
     "https://github.com/thuml/Time-Series-Library#leaderboard-for-time-series-analysis", "",
     "A library and leaderboard for deep forecasting models, mostly long-horizon point forecasting."),
    ("Foundation time series arena", "Nixtla",
     "https://github.com/Nixtla/nixtla/tree/main/experiments/foundation-time-series-arena#results", "",
     "A comparison of time-series foundation models with statistical baselines."),
    # TS-Arena opened 2026-12-10.
    ("TS-Arena", "Paderborn University", "https://ts-arena.live/", "https://github.com/DAG-UPB/ts-arena",
     "A live benchmark on energy series at 15-minute and hourly frequency, a day and a week ahead. "
     "Forecasts are registered before the values they predict exist, which rules out test-set "
     "leakage. It scores by MASE and ranks models by pairwise error ratios."),
]


REPRO_STEPS = [
    ("Get the code",
     "The pipeline lives in the skaters repository. The newest model arms are on the "
     "<code>study/nn-orbit</code> branch until they are merged into <code>main</code>.",
     "git clone https://github.com/microprediction/skaters\ncd skaters\ngit checkout study/nn-orbit"),
    ("Build the corpus cache",
     "Once, with network access. Put a free FRED API key in a gitignored <code>.env</code> file. "
     "The cache is written to <code>benchmarks/preds/_corpus_&lt;panel&gt;.jsonl</code>; the M4 hourly "
     "set is downloaded from the M4 competition repository.",
     "echo 'FRED_API_KEY=your-key' > .env\n"
     "uv venv -p 3.12 .venv-sota && VIRTUAL_ENV=.venv-sota uv pip install -r benchmarks/sota_requirements.lock\n"
     "PYTHONPATH=src:benchmarks .venv-sota/bin/python benchmarks/build_corpus_cache.py"),
    ("Make a model's environment",
     "Each model has its own lock file in <code>benchmarks/</code>, pinned to the versions used here. "
     "The environment each arm runs in is listed in <code>MODELS</code> in <code>benchmarks/week_study.py</code>.",
     "uv venv -p 3.12 .venv-chronos3\n"
     "VIRTUAL_ENV=.venv-chronos3 uv pip install -r benchmarks/chronos3_requirements.lock"),
    ("Score one model on one panel",
     "One row per series and step goes to the output file: the realised value, the predictive's mean, "
     "standard deviation and quantiles, its log density and CRPS. The run resumes where it stopped.",
     "PYTHONPATH=src:benchmarks ARM_METHODS='Chronos-3-base(q103)' ARM_CORPUS=weekly \\\n"
     "  PRED_OUT='benchmarks/preds/Chronos-3-base(q103)__weekly.csv' \\\n"
     "  .venv-chronos3/bin/python benchmarks/run_arm.py"),
    ("Or run a roster",
     "The round-robin driver runs many models over many panels in parallel, each in its own environment, "
     "adding series round by round.",
     "WEEK_MODELS='laplace,Chronos-3-base(q103),TimeH2O-v1(wide)' WEEK_CORPORA='weekly monthly' \\\n"
     "  python3 benchmarks/week_study.py"),
    ("Summarise",
     "One pass over the per-step store gives every table on this site: paired verdicts against laplace, "
     "coverage, and with the options below the per-series and per-pair files behind the leaderboard.",
     "PYTHONPATH=src:benchmarks CANON_PER_SERIES=1 CANON_PAIRS='laplace,Chronos-3-base(q103),TimeH2O-v1(wide)' \\\n"
     "  .venv-sota/bin/python benchmarks/summarize_canonical.py"),
    ("Build the site",
     "This repository turns the summaries into the pages you are reading.",
     "git clone https://github.com/microprediction/foundationalprediction\ncd foundationalprediction\n"
     "SKATERS_DIR=../skaters python3 build.py"),
]


def reproduction_page(prov):
    import html
    steps = "".join(
        f'<h2>{i}. {t}</h2><p>{p}</p><pre class="cmd"><code>{html.escape(c)}</code></pre>'
        for i, (t, p, c) in enumerate(REPRO_STEPS, 1))
    body = f"""
    <h1>Reproduction</h1>
    <p class="lede">Every number on this site comes from one pipeline that anyone can rerun on a laptop CPU.</p>
    <p>Models run zero-shot on CPU, each at a pinned checkpoint revision stated in its adapter and on its model
      page. The monthly panel uses the first 5,600 cached series. A full roster takes days on one machine; a
      single model on one panel takes minutes to hours.</p>
    {steps}
    <p class="foot">Protocol details are on the <a href="methodology.html">methodology</a> page. Questions and
      corrections: <a href="https://github.com/microprediction/skaters/issues">skaters issues</a>.</p>
    <p class="stamp">Built {prov['built']} from skaters commit {prov['skaters_commit']}.</p>
"""
    css = """
    pre.cmd { background: var(--code-bg); padding: 12px 14px; border-radius: 6px; overflow-x: auto; font-size: .88rem; line-height: 1.5; }
"""
    return page("Foundational prediction: reproduction", body,
                "How to rerun the benchmark behind every table on this site, step by step.", extra_css=css)


def other_benchmarks():
    rows = "".join(
        f'<tr><td><a href="{url}">{name}</a>'
        f'{" &middot; <a href=" + chr(34) + code + chr(34) + ">" + ("data" if "/datasets/" in code else "code") + "</a>" if code else ""}</td>'
        f'<td>{who}</td><td style="white-space:normal">{what}</td></tr>'
        for name, who, url, code, what in OTHER_BENCHMARKS)
    body = f"""
    <h1>Other benchmarks</h1>
    <p class="lede">Public benchmarks and leaderboards for forecasting models, foundation models included.</p>
    <p>This site differs from them in the question it asks: which model should forecast the next value
      of a stream. It scores the one-step predictive density by log score and CRPS, pairs models per
      series, keeps every baseline online, and states each model's training-data overlap with the
      panels. The suites below pool their scores over longer horizons and mostly score quantiles or
      points; each answers its own question, and several are the source of the models run here.</p>
    <table class="lb"><thead><tr><th>benchmark</th><th>maintained by</th><th>what it scores</th></tr></thead>
    <tbody>{rows}</tbody></table>
"""
    return page("Foundational prediction: other benchmarks", body,
                "Other public benchmarks and leaderboards for forecasting and foundation models.")


# Horizon weighting on the leaderboard: the Horizon menu swaps the next-data-point data for
# one of these, scored by summarize_canonical.py CANON_WEIGHTS over the lead 1-12 study
# (preds_leads12) into canonical_{pairs,per_series}_hw_<key>.csv. Weights are the presets
# on the horizon weights page.
HW_PRESETS = [  # (summary key, preset label in horizon_weights_data.json)
    ("futures", "Daily index futures, 1 bp"),
    ("fx", "Weekly FX, 2 bp"),
    ("alloc", "Monthly asset allocation, 10 bp"),
    ("largecap", "Daily US large-cap equity, 5 bp"),
    ("equity30", "Daily equity, 30 bp"),
    ("crypto", "Hourly crypto (taker), 10 bp"),
]


def horizon_options():
    """[{key, label, note}] for the presets whose weighted files exist."""
    presets = {p["label"]: p for p in json.load(open(os.path.join(HERE, "horizon_weights_data.json")))["presets"]}
    out = []
    for key, label in HW_PRESETS:
        if label not in presets or not os.path.exists(os.path.join(BENCH, f"canonical_pairs_hw_{key}.csv")):
            continue
        w = presets[label]["w"]
        s12 = sum(w[:12])
        beyond = max(0.0, 1.0 - s12)
        note = (f"Leads 1 to 12, each target's log score weighted for {label[0].lower() + label[1:]}; lead 1 carries "
                f"{fmt_pct(w[0] / s12)} of the weight (<a href=\"horizon-weights.html\">horizon weights</a>). "
                f"First 200 series of each panel. Foundation models read every lead from one 12-step request; "
                f"laplace runs per lead.")
        if beyond >= 0.01:
            note += (f" Leads past 12 carry {fmt_pct(beyond)} of this set-up's weight and are not scored, so the "
                     f"early leads are overweighted.")
        note += " Adjacent leads overlap, so read win and loss counts as approximate."
        out.append(dict(key=key, label=label, note=note))
    return out


# "Densities only" on the leaderboard keeps the models whose log score is their own
# predictive density, with no reconstruction from quantiles or draws: laplace and granger;
# the classical arms (Gaussian; GARCH-t's Student-t as a fine Gaussian scale mixture); and
# foundation models with a parametric head, scored by that density at the realised value
# (arm_adapters.NativeDensity).
DENSITY_MODELS = ["laplace", "learned(e2)", "GARCH-t", "AutoARIMA", "AutoETS", "AutoTheta", "smooth-AutoMSARIMA",
                  "Moirai-1.0-R-small(native)", "Moirai-1.1-R-small(native)", "Moirai-MoE-small(native)",
                  "Lag-Llama(native)", "Toto-Open-Base-1.0(native)",
                  # the wrappers warp the base density by a monotone map, so they keep an exact density
                  "AutoARIMA+roll", "AutoARIMA+nexcp", "AutoARIMA+aci", "AutoARIMA+pid",
                  "laplace+roll", "laplace+nexcp", "laplace+aci", "laplace+pid",
                  "AutoARIMA+probit", "laplace+probit", "AutoARIMA+platt", "laplace+platt"]


# Published interviews, newest first: (slug, name, affiliation, date, one-line summary).
# The approved text is interviews/<slug>.md, verbatim: each "## " line is a question and
# the paragraphs under it the answer. It is rendered to docs/interview-<slug>.html. The
# "Interviews" nav item and interviews.html appear only once this list is non-empty.
INTERVIEWS = [
    ("yhatlabs", "Shubham Agrawal", 'YHat Labs, makers of <a href="./model-chakrats.html">ChakraTS-OS</a>', "December 2026",
     "Orbits and nearest neighbours, invariance under differencing and units, whose prior is inside a "
     "pretrained model, and the dumbest trick that paid."),
]


def interview_page(slug, name, affil, date):
    import html
    qs, cur = [], None
    for block in open(os.path.join(HERE, "interviews", f"{slug}.md")).read().split("\n\n"):
        block = block.strip()
        if not block:
            continue
        if block.startswith("## "):
            cur = [block[3:].strip(), []]
            qs.append(cur)
        elif cur is not None:
            cur[1].append(block)
    items = "".join(
        f'<section class="qa"><div class="q"><span class="qn">{i}</span><p>{html.escape(q)}</p></div>'
        f'<div class="a">' + "".join(f"<p>{html.escape(a)}</p>" for a in ans) + "</div></section>"
        for i, (q, ans) in enumerate(qs, 1))
    body = f"""
    <article class="interview">
    <p class="kicker">Interview &middot; {date}</p>
    <h1>{name}</h1>
    <p class="lede">{affil}</p>
    <p class="intro">Ten questions in writing from foundationalprediction.com, answered by {name} and published as
      received. <a href="./interviews.html">All interviews</a></p>
    {items}
    </article>
"""
    css = """
    .interview { max-width: 720px; margin: 0 auto; }
    .interview .kicker { text-transform: uppercase; letter-spacing: .08em; font-size: .78rem; color: var(--muted); margin: 0 0 .3em; }
    .interview h1 { margin: 0 0 .2em; }
    .interview .lede { margin-top: 0; }
    .interview .intro { color: var(--muted); font-size: .95rem; border-bottom: 1px solid var(--border); padding-bottom: 1.4em; margin-bottom: 2em; }
    .qa { margin: 0 0 2.4em; }
    .qa .q { display: flex; gap: 14px; align-items: flex-start; background: var(--panel); border-left: 3px solid var(--accent);
             border-radius: 0 6px 6px 0; padding: 14px 18px; margin-bottom: 1em; }
    .qa .q p { margin: 0; font-weight: 600; line-height: 1.55; }
    .qa .qn { flex: none; font-weight: 700; color: var(--accent); font-size: 1.05rem; line-height: 1.5; min-width: 1.2em; }
    .qa .a { padding-left: 21px; }
    .qa .a p { line-height: 1.7; margin: 0 0 .9em; }
    @media (max-width: 600px) { .qa .q { padding: 12px 14px; } .qa .a { padding-left: 0; } }
"""
    return page(f"Foundational prediction: interview with {name}", body,
                f"A written interview with {name} on forecasting with foundation models.", extra_css=css)


def interviews_page():
    rows = "".join(
        f'<tr><td><a href="./interview-{slug}.html">{name}</a></td><td>{affil}</td><td>{date}</td>'
        f'<td style="white-space:normal">{summary}</td></tr>'
        for slug, name, affil, date, summary in INTERVIEWS)
    body = f"""
    <h1>Interviews</h1>
    <p class="lede">Written interviews with the people who build forecasting models.</p>
    <table class="lb"><thead><tr><th>with</th><th>from</th><th>date</th><th>about</th></tr></thead>
    <tbody>{rows}</tbody></table>
"""
    return page("Foundational prediction: interviews", body,
                "Written interviews with the people who build forecasting models.")


def gift():
    body = """
    <h1>GIFT-Eval reconciliation</h1>
    <p>GIFT-Eval reports one number per model and configuration, pooled over its horizon (8 steps for
      weekly series, 12 for monthly, in the short-term track) and over rolling windows, as MASE and a
      quantile loss on nine levels. This page will carry those published numbers for the roster models
      beside the per-horizon and density columns this site adds, so every row can be reconciled with
      the leaderboard and then read further. Pretraining overlap with the evaluation data is declared
      per model where it is known.</p>
"""
    return page("Foundational prediction: GIFT-Eval reconciliation", body,
                "The published GIFT-Eval numbers for the roster beside the per-horizon and density columns.")



# store arm -> (display name, kind) for every model the explorer can show
FP_MODELS = {
    "laplace": ("laplace", "ours"), "learned(e2)": ("granger", "ours"),
    "Timestral-209M(q21)": ("Timestral-209M", "foundation"), "t0-gamma(q21)": ("t0-gamma", "foundation"),
    "TimesFM3(wide)": ("TimesFM 3.0", "foundation"), "TimesFM(wide)": ("TimesFM 2.5", "foundation"),
    "TiRex(wide)": ("TiRex", "foundation"), "Chronos(wide)": ("Chronos-Bolt", "foundation"),
    "TimeH2O-v1(wide)": ("TimeH2O", "foundation"),
    # #329 additions: the 21-level Chronos-2 natively, the nine-decile models through the generous nozzle
    "Chronos-2": ("Chronos-2", "foundation"), "TiRex-2(wide)": ("TiRex-2", "foundation"),
    "Toto2-2.5B(wide)": ("Toto 2.0 2.5B", "foundation"), "Toto2-313m(wide)": ("Toto 2.0 313M", "foundation"),
    "TTM-R3(wide)": ("TTM-R3", "foundation"), "Moirai-2.0-small(wide)": ("Moirai 2.0 small", "foundation"),
    "TinyCast(wide)": ("TinyCast", "foundation"),
    # #355 additions (November 2026): nine-decile models through the generous
    # nozzle, iAmTime on its 21 native levels, and the conformal baseline
    "Simons-297M(wide)": ("Simons 297M", "foundation"), "Simons-60M(wide)": ("Simons 60M", "foundation"),
    "ci-proto(wide)": ("ci-proto", "foundation"), "Hirondel-7M(wide)": ("Hirondel-7M", "foundation"),
    "iAmTime-base": ("iAmTime-base", "foundation"), "TimeSSM-2.5M(wide)": ("TimeSSM-2.5M", "foundation"),
    "CSP": ("CSP", "conformal"), "CSP&lap": ("CSP & laplace portfolio", "conformal"),
    "AutoARIMA": ("AutoARIMA", "classical"), "AutoETS": ("AutoETS", "classical"),
    "AutoTheta": ("AutoTheta", "classical"), "GARCH-t": ("GARCH-t", "classical"),
    # Svetunkov's smooth (skaters #411): the strongest of its four automatic models is the headline
    "smooth-AutoMSARIMA": ("smooth MSARIMA", "classical"),
    # November 2026 additions (skaters #383): headline arms, native levels where the model has 99
    "PatchTST-FM-r2(q99)": ("PatchTST-FM r2", "foundation"), "Tafsut-base(wide)": ("Tafsut", "foundation"),
    "Tabby-Pretrain(q99)": ("Tabby-Pretrain", "foundation"), "Yug(wide)": ("Yug", "foundation"),
    "CITRAS-FM(wide)": ("CITRAS-FM", "foundation"), "TS-ICL(q99)": ("TS-ICL", "foundation"),
    "TS-ICL-v2(q99)": ("TS-ICL v2", "foundation"),
    "Fit2Mix~lap": ("Fit2Mix + laplace", "foundation"),
    "Fluxa-30K(wide)": ("Fluxa-30K", "foundation"), "Fluxa-6K(wide)": ("Fluxa-6K", "foundation"),
    "Fluxa-30K-QAT(wide)": ("Fluxa-30K (QAT)", "foundation"), "Fluxa-6K-QAT(wide)": ("Fluxa-6K (QAT)", "foundation"),
    "Kairos-50m(wide)": ("Kairos 50M", "foundation"), "Timer-S1(wide)": ("Timer-S1", "foundation"),
    # December 2026: Zitra-Core-3.5, a 256M distilled fine-tune of the t0 architecture, on its
    # 21 native levels; run per series with its clip, snap and cross-series switches off
    "Zitra-Core-3.5(q21)": ("Zitra-Core 3.5", "foundation"),
    "Kumo-large-reg(q99)": ("Kumo Tabular large", "foundation"),
    # December 2026 (skaters PR #418, from yhatlabs): native 21 levels. The licence asks
    # that a leaderboard entry name the model "ChakraTS-OS" and cite its model card.
    "ChakraTS-OS-10M(q21)": ("ChakraTS-OS 10M", "foundation"),
    # December 2026 (skaters #430): Amazon's Chronos-3, the 473M base size on its 103 native levels
    "Chronos-3-base(q103)": ("Chronos-3 base", "foundation"),
    # time-series conformal wrappers (skaters PR #325, conformal_arms.py) on AutoARIMA and laplace:
    # each pushes the base predictive through a monotone map fitted online to its PIT scores
    "AutoARIMA+roll": ("AutoARIMA + rolling split conformal", "conformal"),
    "AutoARIMA+nexcp": ("AutoARIMA + NexCP", "conformal"),
    "AutoARIMA+aci": ("AutoARIMA + ACI", "conformal"),
    "AutoARIMA+pid": ("AutoARIMA + conformal PID", "conformal"),
    "laplace+roll": ("laplace + rolling split conformal", "conformal"),
    "laplace+nexcp": ("laplace + NexCP", "conformal"),
    "laplace+aci": ("laplace + ACI", "conformal"),
    "laplace+pid": ("laplace + conformal PID", "conformal"),
    "vovk-hist": ("Vovk histogram predictive system", "conformal"),
    # smooth recalibration (skaters conformal_arms.py, methods "probit" and "platt"): a shift and a
    # stretch of the base on the probit or the logit scale, two numbers fitted to the same rolling
    # window of PIT scores. NOT conformal (no distribution-free coverage guarantee), so these have
    # their own kind and their own box
    "AutoARIMA+probit": ("AutoARIMA + probit recalibration", "recal"),
    "laplace+probit": ("laplace + probit recalibration", "recal"),
    "AutoARIMA+platt": ("AutoARIMA + Platt recalibration", "recal"),
    "laplace+platt": ("laplace + Platt recalibration", "recal"),
    # density-native foundation models (scored by their own output density)
    "Lag-Llama(native)": ("Lag-Llama", "foundation"),
    "Moirai-1.0-R-small(native)": ("Moirai 1.0 small", "foundation"),
    "Moirai-1.1-R-small(native)": ("Moirai 1.1 small", "foundation"),
    "Moirai-MoE-small(native)": ("Moirai-MoE small", "foundation"),
    "Toto-Open-Base-1.0(native)": ("Toto 1.0", "foundation"),
}
_CONFORMAL_WRAPPER_LIC = {
    "AutoARIMA": ("Apache-2.0", "open", "https://github.com/Nixtla/statsforecast",
                  "Apache-2.0 (statsforecast) for the base; the conformal wrapper is MIT (skaters): commercial use allowed"),
    "laplace": ("MIT", "open", "https://github.com/microprediction/skaters/blob/main/LICENSE", "MIT: commercial use allowed"),
}
# store arm -> (short label, class, link, tooltip). class: open, restricted (free below a
# revenue threshold), noncommercial
_APACHE = ("Apache-2.0", "open", "https://www.apache.org/licenses/LICENSE-2.0", "Apache License 2.0: commercial use allowed")
FP_LICENSES = {
    "laplace": ("MIT", "open", "https://github.com/microprediction/skaters/blob/main/LICENSE", "MIT: commercial use allowed"),
    "learned(e2)": ("MIT", "open", "https://github.com/microprediction/skaters/blob/main/LICENSE", "MIT: commercial use allowed"),
    "Timestral-209M(q21)": ("Modified MIT", "restricted", "https://huggingface.co/mistralai/Timestral-209M/blob/main/LICENSE",
                            "Modified MIT: no rights for companies above $20M monthly revenue"),
    "t0-gamma(q21)": _APACHE[:2] + ("https://huggingface.co/theforecastingcompany/t0-gamma",) + _APACHE[3:],
    "TimesFM3(wide)": ("Non-commercial", "noncommercial", "https://huggingface.co/google/timesfm-3.0-pytorch/blob/main/LICENSE",
                       "TimesFM Non-Commercial License v1.0: testing, evaluation and research only"),
    "TimesFM(wide)": _APACHE[:2] + ("https://huggingface.co/google/timesfm-2.5-200m-pytorch",) + _APACHE[3:],
    "TiRex(wide)": ("NXAI Community", "restricted", "https://huggingface.co/NX-AI/TiRex/blob/main/LICENSE",
                    "NXAI Community License: commercial terms apply above EUR 100M annual revenue"),
    "Chronos(wide)": _APACHE[:2] + ("https://huggingface.co/amazon/chronos-bolt-small",) + _APACHE[3:],
    "TimeH2O-v1(wide)": ("Non-commercial", "noncommercial", "https://huggingface.co/h2oai/timeh2o-v1",
                         "H2O Model Non-Commercial Licence v1.0: testing, evaluation, benchmarking and research only"),
    "Chronos-2": _APACHE[:2] + ("https://huggingface.co/amazon/chronos-2",) + _APACHE[3:],
    "TiRex-2(wide)": _APACHE[:2] + ("https://huggingface.co/NX-AI/TiRex-2",) + _APACHE[3:],
    "Toto2-2.5B(wide)": _APACHE[:2] + ("https://huggingface.co/Datadog/Toto-2.0-2.5B",) + _APACHE[3:],
    "Toto2-313m(wide)": _APACHE[:2] + ("https://huggingface.co/Datadog/Toto-2.0-313m",) + _APACHE[3:],
    "TTM-R3(wide)": _APACHE[:2] + ("https://huggingface.co/ibm-granite/granite-timeseries-ttm-r3",) + _APACHE[3:],
    "Moirai-2.0-small(wide)": ("CC BY-NC 4.0", "noncommercial", "https://huggingface.co/Salesforce/moirai-2.0-R-small",
                               "Creative Commons Attribution-NonCommercial 4.0: non-commercial use only"),
    "TinyCast(wide)": _APACHE[:2] + ("https://huggingface.co/raws-labs/tinycast",) + _APACHE[3:],
    "Simons-297M(wide)": ("OpenMDW-1.1", "open", "https://huggingface.co/abel-lab/Simons-297M",
                          "Open Model, Data and Weights License 1.1: permissive, commercial use allowed"),
    "Simons-60M(wide)": ("OpenMDW-1.1", "open", "https://huggingface.co/abel-lab/Simons-60M",
                         "Open Model, Data and Weights License 1.1: permissive, commercial use allowed"),
    "ci-proto(wide)": ("ci-proto licence", "open", "https://huggingface.co/ContinuousIntelligence/ci-proto",
                       "ci-proto Code and Model Licence v1.0: free for commercial use, with a public attribution notice and a one-time e-mail to Continuous Intelligence on commercial use or redistribution"),
    "Hirondel-7M(wide)": _APACHE[:2] + ("https://huggingface.co/Tncrd/Hirondel-7M",) + _APACHE[3:],
    "iAmTime-base": _APACHE[:2] + ("https://huggingface.co/anishsaha/iAmTime-base-forecast",) + _APACHE[3:],
    "TimeSSM-2.5M(wide)": _APACHE[:2] + ("https://huggingface.co/IUseAMouse/timessm-2.5m",) + _APACHE[3:],
    "CSP": ("MIT", "open", "https://github.com/valeman/csp-forecaster", "MIT (csp-forecaster, the author's reference package): commercial use allowed"),
    "CSP&lap": ("MIT", "open", "https://github.com/valeman/csp-forecaster", "MIT (csp-forecaster) for the CSP half; the portfolio weights and laplace are MIT (skaters)"),
    "AutoARIMA": _APACHE[:2] + ("https://github.com/Nixtla/statsforecast",) + _APACHE[3:],
    "AutoETS": _APACHE[:2] + ("https://github.com/Nixtla/statsforecast",) + _APACHE[3:],
    "AutoTheta": _APACHE[:2] + ("https://github.com/Nixtla/statsforecast",) + _APACHE[3:],
    "GARCH-t": ("NCSA", "open", "https://github.com/bashtage/arch/blob/main/LICENSE.md", "University of Illinois/NCSA (arch package): commercial use allowed"),
    "smooth-AutoMSARIMA": ("LGPL-2.1+", "open", "https://github.com/openforecast-org/smooth", "GNU LGPL 2.1 or later (smooth package): commercial use allowed"),
    "PatchTST-FM-r2(q99)": ("OpenMDW-1.0", "open", "https://huggingface.co/ibm-granite/granite-timeseries-patchtst-fm-r2",
                            "OpenMDW-1.0 (Open Model, Data and Weights): commercial use allowed"),
    "Tafsut-base(wide)": ("MIT", "open", "https://huggingface.co/Tafsut-FM/tafsut-univariate-base", "MIT: commercial use allowed"),
    "Tabby-Pretrain(q99)": ("CC BY-NC 4.0", "noncommercial", "https://huggingface.co/paris-noah/Tabby-Pretrain",
                            "Creative Commons Attribution-NonCommercial 4.0: non-commercial use only"),
    "Yug(wide)": ("CC BY-NC 4.0", "noncommercial", "https://huggingface.co/birlaailabs/yug",
                  "Weights CC BY-NC 4.0 (code Apache-2.0): non-commercial use only"),
    "CITRAS-FM(wide)": ("CC BY-NC-SA 4.0", "noncommercial", "https://huggingface.co/hitachi-nlp/citras-fm",
                        "Creative Commons Attribution-NonCommercial-ShareAlike 4.0: non-commercial use only"),
    "TS-ICL(q99)": ("Non-commercial", "noncommercial", "https://huggingface.co/taharnbl/TS-ICL",
                    "TS-ICL licence (other): non-commercial use, see the model card"),
    "TS-ICL-v2(q99)": ("Non-commercial", "noncommercial", "https://huggingface.co/taharnbl/TS-ICL",
                       "EDF TS-ICL Non-Commercial License: non-commercial use, see the model card"),
    "Fit2Mix~lap": ("MIT", "open", "https://github.com/Oryxo/Fit2Mix", "MIT licence: code and weights"),
    **{_m: _APACHE[:2] + (f"https://huggingface.co/aira-holding/Fluxa-{_s}",) + _APACHE[3:]
       for _m, _s in [("Fluxa-30K(wide)", "30K"), ("Fluxa-6K(wide)", "6K"), ("Fluxa-30K-QAT(wide)", "30K"), ("Fluxa-6K-QAT(wide)", "6K")]},
    "Kairos-50m(wide)": _APACHE[:2] + ("https://huggingface.co/mldi-lab/Kairos_50m",) + _APACHE[3:],
    "Zitra-Core-3.5(q21)": _APACHE[:2] + ("https://huggingface.co/tomcupr/Zitra-Core-3.5",) + _APACHE[3:],
    "Timer-S1(wide)": _APACHE[:2] + ("https://huggingface.co/bytedance-research/Timer-S1",) + _APACHE[3:],
    "Kumo-large-reg(q99)": ("OpenMDW-1.1", "open", "https://huggingface.co/nvidia/Kumo-Tabular",
                            "OpenMDW-1.1 (Open Model, Data and Weights): commercial use allowed"),
    "ChakraTS-OS-10M(q21)": ("Non-commercial", "noncommercial", "https://huggingface.co/yhatlabs/ChakraTS-OS-10M",
                             "Chakra Non-Commercial Model License 1.0: research, evaluation and benchmarking only"),
    "Chronos-3-base(q103)": _APACHE[:2] + ("https://huggingface.co/amazon/chronos-3-base",) + _APACHE[3:],
    **{f"{b}+{w}": _CONFORMAL_WRAPPER_LIC[b] for b in ("AutoARIMA", "laplace") for w in ("roll", "nexcp", "aci", "pid", "probit", "platt")},
    "vovk-hist": ("MIT", "open", "https://github.com/microprediction/skaters/blob/main/LICENSE",
                  "MIT (skaters implementation of Vovk's histogram predictive system): commercial use allowed"),
    "Lag-Llama(native)": _APACHE[:2] + ("https://huggingface.co/time-series-foundation-models/Lag-Llama",) + _APACHE[3:],
    **{_m: ("CC BY-NC 4.0", "noncommercial", _u, "Creative Commons Attribution-NonCommercial 4.0: non-commercial use only") for _m, _u in [("Moirai-1.0-R-small(native)", "https://huggingface.co/Salesforce/moirai-1.0-R-small"), ("Moirai-1.1-R-small(native)", "https://huggingface.co/Salesforce/moirai-1.1-R-small"), ("Moirai-MoE-small(native)", "https://huggingface.co/Salesforce/moirai-moe-1.0-R-small")]},
    "Toto-Open-Base-1.0(native)": _APACHE[:2] + ("https://huggingface.co/Datadog/Toto-Open-Base-1.0",) + _APACHE[3:],
}
# laplace++ runs in priority order: the most-trained run scored on a stratum is shown
# monthly: the run with the most training data scored so far; weekly: e3 (a third
# pass, e4, overfit on held-out weekly series and is not listed)
_LAPLACEPP_DEFAULT = ["learned(wswa2)", "learned(swa6)", "learned(swa5)", "learned(swa4)", "learned(swa3)", "learned(e4s21000)", "learned(e4s18000)", "learned(e4s15000)", "learned(e4s12000)",
                  "learned(e4s9000)", "learned(e3)", "learned(e2)", "learned(e2s1000)", "learned(e2s500)"]
# weekly: gpswa (FRED weekly train + GIFT-Eval weekly pretraining, running average)
# beats wswa2 head to head 238-62 on 1,522 held-out series; hourly's gpswa is
# worse than e3, so the order is per stratum
LAPLACEPP_RUNS = {"weekly:econ": ["learned(gpswa)"] + _LAPLACEPP_DEFAULT, "*": _LAPLACEPP_DEFAULT}

# Further sizes of families already listed, each fully scored on the four panels.
# (arm, display name, arm whose licence it shares, model-card URL)
SIZE_VARIANTS = [
    ("Chronos-3-small(q103)", "Chronos-3 small", "Chronos-3-base(q103)", "https://huggingface.co/amazon/chronos-3-small"),
    ("Chronos-3-large(q103)", "Chronos-3 large", "Chronos-3-base(q103)", "https://huggingface.co/amazon/chronos-3-large"),
    ("Chronos-3-mini(q103)", "Chronos-3 mini", "Chronos-3-base(q103)", "https://huggingface.co/amazon/chronos-3-mini"),
    ("Chronos-3-tiny(q103)", "Chronos-3 tiny", "Chronos-3-base(q103)", "https://huggingface.co/amazon/chronos-3-tiny"),
    ("Timestral-123M(q21)", "Timestral-123M", "Timestral-209M(q21)", "https://huggingface.co/mistralai/Timestral-123M"),
    ("Timestral-28M(q21)", "Timestral-28M", "Timestral-209M(q21)", "https://huggingface.co/mistralai/Timestral-28M"),
    ("Timestral-5M(q21)", "Timestral-5M", "Timestral-209M(q21)", "https://huggingface.co/mistralai/Timestral-5M"),
    ("TimeH2O-v1-tiny(wide)", "TimeH2O tiny", "TimeH2O-v1(wide)", "https://huggingface.co/h2oai/timeh2o-v1-tiny"),
    ("t0-beta(q21)", "t0-beta", "t0-gamma(q21)", "https://huggingface.co/theforecastingcompany/t0-beta"),
    ("t0-alpha(q21)", "t0-alpha", "t0-gamma(q21)", "https://huggingface.co/theforecastingcompany/t0-alpha"),
    ("Toto2-1B(wide)", "Toto 2.0 1B", "Toto2-2.5B(wide)", "https://huggingface.co/Datadog/Toto-2.0-1B"),
    ("Toto2-22m(wide)", "Toto 2.0 22M", "Toto2-2.5B(wide)", "https://huggingface.co/Datadog/Toto-2.0-22m"),
    ("Toto2-4m(wide)", "Toto 2.0 4M", "Toto2-2.5B(wide)", "https://huggingface.co/Datadog/Toto-2.0-4m"),
    ("Simons-178M(wide)", "Simons 178M", "Simons-297M(wide)", "https://huggingface.co/abel-lab/Simons-178M"),
    ("Simons-25M(wide)", "Simons 25M", "Simons-297M(wide)", "https://huggingface.co/abel-lab/Simons-25M"),
    ("Kumo-small-reg(q99)", "Kumo Tabular small", "Kumo-large-reg(q99)", "https://huggingface.co/nvidia/Kumo-Tabular"),
]
for _a, _name, _like, _url in SIZE_VARIANTS:
    FP_MODELS.setdefault(_a, (_name, FP_MODELS[_like][1]))
    _l = FP_LICENSES[_like]
    FP_LICENSES.setdefault(_a, _l[:2] + (_url,) + _l[3:])

# The explorer's reference menu: laplace, granger, CSP, the classical models and one
# model per family with a page in the Models menu (its flagship size). Pairs are shipped
# only where one side is a reference (summarize_canonical CANON_PAIR_REFS), and a
# conformal wrapper only with its base and laplace, so the data grows with rows x
# references, not rows squared.
EXPLORER_REFS = [
    "laplace", "learned(e2)", "CSP",
    "AutoARIMA", "AutoETS", "AutoTheta", "GARCH-t", "smooth-AutoMSARIMA",
    "Chronos-2", "Chronos-3-base(q103)", "TimesFM3(wide)", "TiRex(wide)", "Timestral-209M(q21)",
    "Toto2-2.5B(wide)", "TimeH2O-v1(wide)", "Kumo-large-reg(q99)", "t0-gamma(q21)", "Simons-297M(wide)",
    "TS-ICL(q99)", "ChakraTS-OS-10M(q21)", "PatchTST-FM-r2(q99)", "Chronos(wide)",
    "TimesFM(wide)", "iAmTime-base", "ci-proto(wide)", "Hirondel-7M(wide)", "Timer-S1(wide)",
    "Tafsut-base(wide)", "Lag-Llama(native)", "Toto-Open-Base-1.0(native)", "Moirai-MoE-small(native)",
    "Kairos-50m(wide)", "Moirai-2.0-small(wide)", "TimeSSM-2.5M(wide)", "TinyCast(wide)", "TiRex-2(wide)",
    "TTM-R3(wide)", "Yug(wide)", "CITRAS-FM(wide)", "Tabby-Pretrain(q99)", "Zitra-Core-3.5(q21)",
]
# The explorer's rows: every reference, every other size of each family, and the
# models shown only as rows (each scored against the reference chosen).
EXPLORER_MODELS = EXPLORER_REFS + [
    "TS-ICL-v2(q99)", "Fit2Mix~lap", "Fluxa-30K(wide)", "Fluxa-6K(wide)", "Fluxa-30K-QAT(wide)", "Fluxa-6K-QAT(wide)",
    "Moirai-1.0-R-small(native)", "Moirai-1.1-R-small(native)",
    "CSP&lap", "AutoARIMA+roll", "AutoARIMA+nexcp", "AutoARIMA+aci", "AutoARIMA+pid",
    "laplace+roll", "laplace+nexcp", "laplace+aci", "laplace+pid", "vovk-hist",
    "AutoARIMA+probit", "laplace+probit", "AutoARIMA+platt", "laplace+platt",
    "Chronos-3-small(q103)", "Chronos-3-large(q103)", "Chronos-3-mini(q103)", "Chronos-3-tiny(q103)", "Timestral-123M(q21)", "Timestral-28M(q21)", "Timestral-5M(q21)",
    "t0-beta(q21)", "t0-alpha(q21)", "TimeH2O-v1-tiny(wide)", "Toto2-1B(wide)", "Toto2-313m(wide)", "Toto2-22m(wide)", "Toto2-4m(wide)",
    "Simons-178M(wide)", "Simons-60M(wide)", "Simons-25M(wide)", "Kumo-small-reg(q99)",
]

# conformal wrappers on foundation models (skaters conformal_arms.FM_BASES), shown behind the
# "include conformal wrappers" box; a base joins this list once its wrapper runs land
CF_FM_BASES = ["Chronos-3-base(q103)", "TimeH2O-v1(wide)", "Timestral-209M(q21)", "Toto2-2.5B(wide)", "Chronos-2"]
_CF_LABEL = {"roll": "rolling split conformal", "nexcp": "NexCP", "aci": "ACI", "pid": "conformal PID"}
for _b in CF_FM_BASES:
    for _w, _lab in _CF_LABEL.items():
        FP_MODELS[f"{_b}+{_w}"] = (f"{FP_MODELS[_b][0]} + {_lab}", "conformal")
        FP_LICENSES[f"{_b}+{_w}"] = FP_LICENSES[_b]
        EXPLORER_MODELS.append(f"{_b}+{_w}")
# smooth recalibration on foundation models, behind the "show probit and Platt wrappers" box; a
# base joins this list once its runs land
SMOOTH_SUFFIXES = ("+probit", "+platt")
SMOOTH_FM_BASES = []
for _b in SMOOTH_FM_BASES:
    for _w, _lab in (("probit", "probit"), ("platt", "Platt")):
        FP_MODELS[f"{_b}+{_w}"] = (f"{FP_MODELS[_b][0]} + {_lab} recalibration", "recal")
        FP_LICENSES[f"{_b}+{_w}"] = FP_LICENSES[_b]
        EXPLORER_MODELS.append(f"{_b}+{_w}")
# every smooth-recalibration arm waits for full coverage before it is shown
# SMOOTH_LIVE: the smooth-recalibration arms and their box stay off the site until every base has
# both wrappers on all four panels
SMOOTH_LIVE = False
if not SMOOTH_LIVE:
    for _m in [m for m in FP_MODELS if m.endswith(SMOOTH_SUFFIXES)]:
        del FP_MODELS[_m]
    EXPLORER_MODELS[:] = [m for m in EXPLORER_MODELS if not m.endswith(SMOOTH_SUFFIXES)]
PROBIT_ARMS = {m for m in FP_MODELS if m.endswith(SMOOTH_SUFFIXES)}

FP_STRATA = [
    {"id": "weekly:econ", "kind": "Economic", "freq": "Weekly"},
    {"id": "monthly:econ", "kind": "Economic", "freq": "Monthly"},
    {"id": "daily:econ", "kind": "Economic", "freq": "Daily"},
    {"id": "m4-hourly:econ", "kind": "Economic", "freq": "Hourly (M4)"},
    {"id": "daily:price", "kind": "Prices", "freq": "Daily"},
]


def leaderboard(prov, written, pages=None, horizons=None):
    import explorer
    strata = [x for x in FP_STRATA if x["id"] in written]
    names = {k: v[0] for k, v in FP_MODELS.items()}
    kinds = {k: v[1] for k, v in FP_MODELS.items()}
    body = f"""
    <h1>Which model for the next data point?</h1>
    <p class="lede">Select your horizon weights and reference model.</p>
    <div class="picker">
      <span class="lab">Series</span>
      <div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px 14px">
        <div class="segs" id="ex-kind"></div>
        <span style="display:inline-flex;flex-wrap:wrap;align-items:center;gap:8px">
          <span class="lab">Frequency</span><span class="segs" id="ex-freq"></span></span>
      </div>
      <span class="lab">Reference</span><div><select id="ex-ref"></select>
        <label class="small muted" style="margin-left:14px" title="granger is trained on one half of the series and scored only on the other. Tick to score every model on that held-out half, so all rows cover the same series.">
        <input type="checkbox" id="ex-held"> held-out series only</label></div>
      <span class="lab">Horizon</span><div><select id="ex-hz" title="Score the next data point alone, or every lead from 1 to 12 weighted for a trading set-up (weights from the horizon weights page)"></select>
        <label class="small muted" style="margin-left:14px" title="Keep only models that state a probability density and are scored by it: no reconstruction from quantiles or draws">
        <input type="checkbox" id="ex-dens"> densities only</label>
        <label class="small muted" style="margin-left:14px" title="Show the time-series conformal wrappers on AutoARIMA and laplace (rolling split, NexCP, ACI, conformal PID)">
        <input type="checkbox" id="ex-wrap"> include conformal wrappers</label>
        <label class="small muted" style="margin-left:14px{"" if SMOOTH_LIVE else ";display:none"}" title="Show the smooth recalibration wrappers: a shift and a stretch of the base on the probit scale or the logit scale (Platt), two numbers fitted to the same rolling window as the conformal wrappers. Not conformal: no coverage guarantee">
        <input type="checkbox" id="ex-probit"> show probit and Platt wrappers</label></div>
    </div>
    <p id="ex-hnote" class="small muted"></p>
    <details><summary class="small muted">Series types <button class="linkbtn" id="ex-clear">clear</button></summary>
      <div id="ex-tags"></div>
    </details>
    <p id="ex-pick" class="pick"></p>
    <div style="overflow-x:auto">
    <table class="lb" id="ex-table">
      <thead><tr><th data-col="name">model</th><th class="num" data-col="n">series</th>
      <th data-col="net" title="Share of series won / lost against the reference, by a per-series Diebold-Mariano test on log predictive density; the rest are draws; sorts by win minus loss">win / loss*</th>
      <th class="num" data-col="dll" title="Median per-series log-score gap in nats; positive beats the reference">&Delta;LL</th>
      <th class="num" data-col="crps" title="Median per-series CRPS ratio to the reference; below 1 is better">CRPS</th>
      <th class="num" data-col="cov" title="Central 90% interval coverage, pooled over the selected series; target 0.90">cov<sub>90</sub></th>
      <th data-col="lic" title="Licence of the model weights or package; hover a cell for the terms">licence</th></tr></thead>
      <tbody id="ex-body"></tbody>
    </table>
    </div>
    <p class="foot" id="ex-runs"></p>
    <p class="foot">granger is trained on one half of each panel (split by series family) and scored only on the other
      half, so its row covers fewer series; tick <i>held-out series only</i> to put every model on that same half.</p>
    <p class="foot">* By log score: a per-series Diebold&ndash;Mariano test on the log predictive density (lead-weighted under a Horizon preset), 64
      points per series. Click a column to sort.</p>
    <div class="legend"><span><span class="dot foundation"></span>foundation model</span>
      <span><span class="dot classical"></span>classical, refit every step</span>
      <span><span class="dot ours"></span>laplace and granger</span>
      <span><span class="lic open">open</span> commercial use allowed</span>
      <span><span class="lic restricted">restricted</span> free below a revenue threshold</span>
      <span><span class="lic noncommercial">non-commercial</span> research and evaluation only</span></div>
    <p class="foot">TimeH2O: h2oai/timeh2o-v1 at Hugging Face revision c556990 (weights unchanged since 60b68fa, 2026-10-22), evaluated 2026-11-03 to 2026-11-04
      under its non-commercial licence. Method: <a href="methodology.html">methodology and focus</a>.
      Models we track but cannot run here are listed, with reasons, under <a href="not-evaluated.html">not evaluated</a>.</p>
    <p class="stamp">Built {prov['built']} from skaters commit {prov['skaters_commit']} ({prov['skaters_date']}).</p>
    <script>window.FP_NAMES = {json.dumps(names)}; window.FP_KIND = {json.dumps(kinds)}; window.FP_STRATA = {json.dumps(strata)}; window.FP_LIC = {json.dumps(FP_LICENSES)}; window.FP_PAGES = {json.dumps(pages or {})}; window.FP_HORIZONS = {json.dumps(horizons or [])}; window.FP_DENSITY = {json.dumps({m: 1 for m in DENSITY_MODELS})}; window.FP_WRAPPERS = {json.dumps({m: 1 for m in FP_MODELS if "+" in m and not m.endswith(SMOOTH_SUFFIXES)})}; window.FP_PROBIT = {json.dumps({m: 1 for m in FP_MODELS if m.endswith(SMOOTH_SUFFIXES)})};</script>
    <script>{explorer.EXPLORER_JS}</script>
"""
    return page("Foundational prediction: the next data point", body,
                "Which model to use for the next data point: foundation, classical and online models paired on identical series, filtered by series type, with a choice of reference.",
                extra_css=explorer.EXPLORER_CSS)


def frontier_page(prov):
    f3 = json.load(open(os.path.join(BENCH, "frontier3d.json")))
    n = max((p.get("n_series") or 0) for p in f3["points"])
    under = f3["meta"].get("below_csp") or []
    below = (f" Models that score below CSP are left off so the rest can be read: {', '.join(under)}."
             if under else "")
    body = f"""
    <h1>Performance</h1>
    <p class="lede">One point per model. Drag to rotate and scroll to zoom (on a phone, use the Wide, Closer and Closest buttons). The buttons above the plot narrow the vertical axis while keeping the axes in view; the toolbar resets the view. <a href="https://lnkd.in/p/gHJzWkzy">Discuss</a>.</p>
    <p><b>Height</b> is accuracy: the median per-series gap in one-step log score against laplace, in nats.
      It pools the FRED economic panels at daily, weekly and monthly frequency, {n:,} series, each model
      paired with laplace on the same series. Daily prices and the M4 hourly series are not included.
      granger's point pools its weekly and monthly runs, the two the tables show.</p>
    <p><b>Across</b> is footprint: weight files for pretrained models, the installed package for the
      others. <b>Depth</b> is the time to forecast after each new observation on one CPU, from the
      <a href="speed.html">speed</a> page. The green planes mark laplace (zero) and granger; the yellow
      plane marks the conformal baseline, CSP.{below}</p>
    <div id="frontier3d" style="width:min(1500px, 96vw);position:relative;left:50%;transform:translateX(-50%);min-height:640px;"></div>
    <p id="frontier3d-caption" class="muted small"></p>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
    <script src="./frontier3d.js"></script>
    <p class="stamp">Built {prov['built']} from skaters commit {prov['skaters_commit']}.</p>
"""
    return page("Foundational prediction: performance", body,
                "Accuracy, cost per observation and footprint of each model in one chart.")



def _fmt_ms(ms):
    if ms is None or ms != ms:
        return "&ndash;"
    return f"{ms * 1000:.0f} &micro;s" if ms < 1 else f"{ms:,.1f} ms"


def _kind_of(name):
    n = name.lower()
    if n.startswith(("laplace", "granger")):
        return "ours"
    if any(x in n for x in ("arima", "ets", "theta", "garch", "prophet")):
        return "classical"
    if n == "csp":
        return "conformal"
    return "foundation"


_KCOL = {"ours": "#1a8c4a", "foundation": "#8f84ff", "classical": "#e09b2d", "conformal": "#d9534f", "recal": "#2a9d9d"}


def _times(r):
    """A multiple to two significant figures: 1.7x, 14x, 370x, 37,000x."""
    import math
    p = 10 ** (math.floor(math.log10(r)) - 1)
    r = round(r / p) * p                    # two significant figures first, then the format
    return f"{r:.1f}×" if r < 10 else f"{r:,.0f}×"


def hbars(items, fmt, unit_note, power=0.25, ref=None):
    """Horizontal bars, length proportional to value**power (0 < power < 1 sits
    between a log scale and a linear one: 0.25 keeps a 10,000x range readable
    while the gaps still look like gaps). items = [(label, value)], ascending.
    With ref = (label, value), each bar above it also states its multiple of
    that value, since the compressed scale understates the ratios."""
    import math
    items = [(l, v) for l, v in items if v and v > 0]
    if not items:
        return ""
    vmax = max(v for _, v in items)
    W, LW, RW, BH, GAP = 760, 190, (190 if ref else 90), 20, 8
    PW = W - LW - RW
    H = len(items) * (BH + GAP) + 34
    def x(v):
        return LW + PW * (v / vmax) ** power
    out = [f'<svg viewBox="0 0 {W} {H}" style="width:100%;max-width:{W}px;height:auto;display:block;margin:10px 0 4px" '
           f'role="img" aria-label="Bar chart, fourth-root scale, {unit_note}">']
    vmin = min(v for _, v in items)
    k = 10 ** math.ceil(math.log10(vmin))
    ticks = []
    while k <= vmax * 1.0001:
        ticks.append(k); k *= 10
    for t in ticks:
        xx = x(t)
        out.append(f'<line x1="{xx:.1f}" y1="0" x2="{xx:.1f}" y2="{H - 26}" stroke="#e5e5e5"/>')
        out.append(f'<text x="{xx:.1f}" y="{H - 10}" font-size="11" fill="#888" text-anchor="middle">{fmt(t)}</text>')
    for i, (label, v) in enumerate(items):
        y = i * (BH + GAP)
        col = _KCOL[_kind_of(label)]
        out.append(f'<text x="{LW - 10}" y="{y + BH * 0.72:.1f}" font-size="13" fill="#333" text-anchor="end">{label}</text>')
        out.append(f'<rect x="{LW}" y="{y}" width="{max(x(v) - LW, 2):.1f}" height="{BH}" rx="3" fill="{col}"/>')
        note = fmt(v)
        if ref and v >= 1.5 * ref[1]:
            note += f'  <tspan fill="#999">{_times(v / ref[1])} {ref[0]}</tspan>'
        out.append(f'<text x="{x(v) + 6:.1f}" y="{y + BH * 0.72:.1f}" font-size="12" fill="#555">{note}</text>')
    out.append("</svg>")
    return "".join(out)


def _fmt_mb(mb):
    if mb < 1:
        return f"{mb * 1000:,.0f} KB"
    if mb < 10:
        return f"{mb:.1f} MB"
    return f"{mb:,.0f} MB" if mb < 1000 else f"{mb / 1000:,.1f} GB"


def _fmt_ms_plain(ms):
    return f"{ms * 1000:,.0f} µs" if ms < 1 else (f"{ms:,.0f} ms" if ms < 1000 else f"{ms / 1000:,.1f} s")



# Older timing rows named for what they time. The leaderboard's AutoARIMA chooses its order once and
# refits the coefficients ("ARIMA (order fixed, refit)"); the "AutoARIMA (refit)" row re-runs the
# order search every step, which the board does not do.
SPEED_RENAME = {"ARIMA (order fixed, refit)": "AutoARIMA (order chosen once, as on the board)",
                "AutoARIMA (refit)": "AutoARIMA (order search every step, not on the board)",
                "laplace++ (torch) k=1": "granger (torch) k=1"}
# Timed models that are not on the leaderboard but have an accuracy page elsewhere.
SPEED_LINKS = {"Sundial-base-128m": "https://skaters.microprediction.org/foundation/sundial.html"}


def speed_page(prov, perf, perf_meta):
    # rows timed through the study adapter carry the arm: show its leaderboard name, and
    # leave out arms the leaderboard does not list (timing-only helpers such as a point model)
    rows = [dict(r, model=FP_MODELS[r["arm"]][0]) if r.get("arm") else dict(r, model=SPEED_RENAME.get(r["model"], r["model"]))
            for r in perf["rows"] if not r.get("arm") or r["arm"] in FP_MODELS]
    models = []
    for r in rows:
        if r["model"] not in models:
            models.append(r["model"])
    by = {(r["model"], r["regime"]): r["ms"] for r in rows}
    warm = sorted(models, key=lambda m: by.get((m, "warm"), float("inf")))
    trs = []
    for m in warm:
        cold = [by.get((m, c)) for c in ("cold b=1", "cold b=16", "cold b=64")]
        name = f'<a href="{SPEED_LINKS[m]}" title="Accuracy results (not on the leaderboard)">{m}</a>' if m in SPEED_LINKS else m
        trs.append(f'<tr><td><b>{name}</b></td><td class="num">{_fmt_ms(by.get((m, "warm")))}</td>'
                   + "".join(f'<td class="num">{_fmt_ms(c)}</td>' for c in cold) + "</tr>")
    body = f"""
    <h1>Speed</h1>
    <p class="lede">Milliseconds per forecast on one CPU, one thread.</p>
    {hbars([(m, by.get((m, "warm"))) for m in warm], _fmt_ms_plain, "streaming cost per new observation", ref=("laplace (Python)", by.get(("laplace (Python) k=1", "warm"))) if by.get(("laplace (Python) k=1", "warm")) else None)}
    <p class="foot">Streaming: the cost of one new observation. Bar length is the fourth root of the time,
      between a log and a linear scale.</p>
    <table class="lb">
      <thead><tr><th>model</th>
      <th class="num" title="One new observation arrives: an online model updates its state, a stateless model re-runs on its context">streaming</th>
      <th class="num" title="A series never seen before, one at a time">batch, 1</th>
      <th class="num" title="Per series, 16 series per call">batch, 16</th>
      <th class="num" title="Per series, 64 series per call">batch, 64</th></tr></thead>
      <tbody>
{chr(10).join(trs)}
      </tbody>
    </table>
    <p class="foot">Streaming is the cost of the next data point. Batch is the cost of a fresh series, where a
      pretrained model amortises one forward pass over many series. Hover a column for its definition.</p>
    <p class="stamp">Measured between {_perf_dates(perf_meta)[0]} and {_perf_dates(perf_meta)[1]} on {perf_meta.get('machine', '')}
      (rows were timed in several sessions); built {prov['built']}.</p>
"""
    return page("Foundational prediction: speed", body, "Cost per forecast, streaming and batch, on one CPU.")


def _perf_dates(meta):
    """Earliest and latest timing session in perf_results.json's meta (top level, groups, arms)."""
    ds = [meta.get("date")] + [g.get("date") for g in (meta.get("groups") or {}).values() if isinstance(g, dict)]
    arms = meta.get("arms") or {}
    ds += [a.get("date") if isinstance(a, dict) else a for a in (arms.values() if isinstance(arms, dict) else [])]
    ds = sorted(d for d in ds if isinstance(d, str) and d[:2] == "20")
    return (ds[0], ds[-1]) if ds else ("", "")


def size_page(prov, f3, slugs):
    """One row per checkpoint of every model that has a page on the site."""
    pts = [q for q in sizes(f3) if q["slug"] is None or q["slug"] in ("laplace", "laplacepp") or q["slug"] in slugs]
    trs = []
    for q in pts:
        trs.append(f'<tr><td><b>{q["name"]}</b></td><td class="num">{_fmt_mb(q["mb"])}</td>'
                   f'<td class="muted small">{q["footprint_how"]}</td></tr>')
    body = f"""
    <h1>Size</h1>
    <p class="lede">What a deployment carries. <a href="https://lnkd.in/p/et-Thq-a">Discuss</a>.</p>
    {hbars([(q["name"], q["mb"]) for q in pts], _fmt_mb, "bytes each model carries", ref=next((("laplace", q["mb"]) for q in pts if q["name"] == "laplace (pure Python)"), None))}
    <p class="foot">Bar length is the fourth root of the size, between a log and a linear scale.</p>
    <table class="lb">
      <thead><tr><th>model</th><th class="num">size</th><th>measured as</th></tr></thead>
      <tbody>
{chr(10).join(trs)}
      </tbody>
    </table>
    <p class="stamp">Built {prov['built']}.</p>
"""
    return page("Foundational prediction: size", body, "Bytes each model carries: weights for pretrained models, the package for laplace.")



# what each laplace++ run was trained on (the run shown per stratum comes from LAPLACEPP_RUNS)
LAPLACEPP_TRAINING = {
    "learned(gpswa)": "the FRED weekly training half plus GIFT-Eval's weekly pretraining series (NN5, road traffic, web traffic), running weight average",
    "learned(wswa2)": "the FRED weekly training half, three passes, averaged with a run that added leak-checked daily-to-weekly series",
    "learned(swa5)": "the FRED monthly training half, four passes, average of five checkpoints along the fourth",
    "learned(e3)": "the M4 hourly training half (split by series id), three passes",
}


def _summary_rows():
    vs, cov = {}, {}
    for r in csv.DictReader(open(os.path.join(BENCH, "canonical_summary_vs_laplace.csv"))):
        vs[(r["study"], r["model"])] = r
    for r in csv.DictReader(open(os.path.join(BENCH, "canonical_summary_coverage.csv"))):
        cov[(r["study"], r["method"])] = float(r["cov_central90"])
    return vs, cov


def laplace_page(prov, perf):
    by = {(r["model"], r["regime"]): r["ms"] for r in perf["rows"]}
    rows = "".join(
        f'<tr><td><b>{m}</b></td><td class="num">{_fmt_ms(by.get((m, "warm")))}</td>'
        f'<td class="num">{_fmt_ms(by.get((m, "cold")))}</td></tr>'
        for m in ("laplace (Rust) k=1", "laplace (Python) k=1") if (m, "warm") in by)
    body = f"""
    <h1>laplace</h1>
    <p class="lede">The reference model on every leaderboard here: an online forecaster that needs no training.</p>
    <p>laplace updates its state with each new observation and issues a full predictive density for the
      next one. It is the default skater in the <a href="https://skaters.microprediction.org/">skaters</a>
      package, pure Python with a compiled Rust core, and the same model has twins in JavaScript, R and
      Julia that agree with the Python to 1e-6. How it is built, from its transform chains to the tail
      splice, is in the <a href="https://skaters.microprediction.org/guide.html">skaters guide</a>.</p>
    <h2>Cost</h2>
    <table class="lb"><thead><tr><th>build</th><th class="num">one update</th>
      <th class="num">cold start, 256 points</th></tr></thead><tbody>{rows}</tbody></table>
    <p class="foot">Measured on one CPU thread ({perf.get("meta", {}).get("machine", "")}), skaters
      {perf.get("meta", {}).get("version", "")}; foundation-model costs are on the <a href="speed.html">Speed</a> page.</p>
    <h2>Why it is the reference</h2>
    <p>It sees every observation before forecasting the next, as a deployed forecaster would, and it
      costs microseconds. A model that cannot beat it on the next data point is not worth its weight for
      that job. laplace is also one of the two components of <a href="laplacepp.html">granger</a>.</p>
    <p class="stamp">Built {prov['built']} from skaters commit {prov['skaters_commit']}.</p>
"""
    return page("laplace", body, "laplace: the training-free online forecaster used as the reference on every leaderboard.")


def laplacepp_page(prov):
    vs, cov = _summary_rows()
    trs, shown = [], []
    for x in FP_STRATA:
        st = x["id"]
        label = f'{x["kind"]}, {x["freq"]}'
        f = os.path.join(OUT, "data", st.replace(":", "-") + ".json")
        run = json.load(open(f)).get("runs", {}).get("learned(e2)") if os.path.exists(f) else None
        if run is not None and (st, run) not in vs:
            run = None
        if run is None:
            why = "not trained: too few price series on the training side" if "price" in st else "no trained run beats laplace yet"
            trs.append(f'<tr><td>{label}</td><td colspan="6" class="muted">{why}</td></tr>')
            continue
        shown.append(run)
        r = vs[(st, run)]
        e = vs.get((st, run.replace("learned(", "learned-expert(")))
        n, w, l = int(r["n_series"]), int(r["win"]), int(r["loss"])
        expert = "" if e is None else f'{float(e["med_dLL"]):+.3f}'
        trs.append(f'<tr><td>{label}</td><td class="num">{n:,}</td><td class="num">{w:,}</td>'
                   f'<td class="num">{l:,}</td><td class="num">{float(r["med_dLL"]):+.3f}</td>'
                   f'<td class="num">{expert}</td>'
                   f'<td class="num">{cov.get((st, run), float("nan")):.2f}</td></tr>')
    notes = "".join(f"<li><b>{name.replace('learned(', '').rstrip(')')}</b>: {LAPLACEPP_TRAINING.get(name, 'see the skaters repository')}.</li>"
                    for name in dict.fromkeys(shown))
    body = f"""
    <h1>granger</h1>
    <p class="lede">The trained laplace. Shown on this site as laplace++ until November 2026; the package calls it <code>granger</code>.</p>
    <p class="lede">laplace with its parameters learned from data, mixed with the original so that it can
      never do much worse.</p>
    <p>It ships in the skaters package as <code>granger</code>, in all five ports; the
      <a href="https://skaters.microprediction.org/guide.html">skaters guide</a> describes how it and
      laplace are built.</p>
    <h2>The mixture</h2>
    <p>Two forecasters each issue a predictive density for the next value: the original laplace,
      <i>p</i><sub>lap</sub>, and a trained copy of laplace's own machinery, <i>p</i><sub>exp</sub>.
      granger issues</p>
    <p class="pick"><i>q<sub>t</sub></i>(<i>y</i>) = <i>w<sub>t</sub></i> <i>p</i><sub>lap,t</sub>(<i>y</i>)
      + (1 &minus; <i>w<sub>t</sub></i>) <i>p</i><sub>exp,t</sub>(<i>y</i>),</p>
    <p>where <i>w<sub>t</sub></i> is the posterior weight on laplace given the series so far: a prior
      &pi; = 0.25 times laplace's likelihood on the observations to date, against 0.75 times the trained
      model's. This is Vovk's Aggregating Algorithm for log loss. Multiplying the mixture densities along
      a series telescopes the weights, so for every series, whatever the data,</p>
    <p class="pick">total log score of granger &ge; total log score of laplace &minus; log 4,</p>
    <p>and it is never more than log(4/3) behind the trained model. The bound needs the exact log
      densities in the weights (no floor). It concerns log score, not coverage; the coverage below is
      measured, not guaranteed.</p>
    <h2>Training and scoring</h2>
    <p>Each panel is split by series family. The trained model learns on one half by prequential
      truncated backpropagation (each forecast is issued before its outcome is used), and every number
      below is on the other half. Training data from outside the panel is never one of the held-out
      series, and series derived from FRED are screened out if they nearly duplicate one.</p>
    <h2>Against laplace, held-out series</h2>
    <table class="lb"><thead><tr><th>panel</th><th class="num">series</th><th class="num">granger wins</th>
      <th class="num">laplace wins</th><th class="num">median gain</th><th class="num">trained model alone</th>
      <th class="num">cov<sub>90</sub></th></tr></thead><tbody>{"".join(trs)}</tbody></table>
    <p class="foot">Wins are per-series Diebold&ndash;Mariano tests on log score; the rest are draws. Median
      gain is the per-series mean log-score difference in nats per step, at the median series.</p>
    <h2>Runs shown</h2>
    <ul class="small">{notes}</ul>
    <p class="stamp">Built {prov['built']} from skaters commit {prov['skaters_commit']}.</p>
"""
    return page("granger", body, "granger: a learned laplace mixed with the original by the Aggregating Algorithm, with a log-score guarantee against laplace.")


PAPERS = [
    dict(slug="horizon-note",
         title="Financially Motivated Horizon-Weighting in Foundational Time-Series Model Evaluation",
         authors="Peter Cotton", status="technical note, December 2026",
         discuss="https://lnkd.in/p/eyQ_AQTB"),
]


def _abstract(slug):
    """The paper's abstract, read from its tex so the card never goes stale."""
    import re as _re
    tex = open(os.path.join(HERE, "papers", slug, slug + ".tex")).read()
    ab = _re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, _re.S).group(1).strip()
    ab = _re.sub(r"\\(?:code|texttt|emph)\{([^}]*)\}", r"\1", ab)
    ab = ab.replace("D_{\\mathrm{KL}}(P\\|Q)", "<i>D</i><sub>KL</sub>(<i>P</i>&#8214;<i>Q</i>)")
    ab = ab.replace("G\\^arleanu", "G&acirc;rleanu").replace("$", "").replace("~", " ")
    ab = _re.sub(r"\\[A-Za-z]+", "", ab)          # any macro left over is dropped rather than shown raw
    return ab


def papers_page(prov):
    cards = []
    for p in PAPERS:
        discuss = f' &middot;\n        <a href="{p['discuss']}">Discuss</a>' if p.get("discuss") else ""
        cards.append(f"""
    <div class="paper">
      <h2><a href="./{p['slug']}.pdf">{p['title']}</a></h2>
      <p class="meta muted small">{p['authors']} &middot; {p['status']} &middot;
        <a href="./{p['slug']}.pdf">PDF</a> &middot;
        <a href="https://github.com/microprediction/foundationalprediction/blob/main/papers/{p['slug']}/{p['slug']}.tex">tex</a> &middot;
        <a href="https://github.com/microprediction/foundationalprediction/blob/main/papers/{p['slug']}/{p['slug']}.bib">bib</a>{discuss}</p>
      <p class="abstract">{_abstract(p['slug'])}</p>
    </div>""")
    body = f"""
    <h1>Papers</h1>
    <p class="lede">Notes and papers behind the leaderboards. Each lives in its own folder under
      <code>papers/</code> in the repository, with the PDF served from this site.</p>
{''.join(cards)}
    <h2>Related</h2>
    <p>The benchmark paper that defines the protocol used here,
      <a href="https://skaters.microprediction.org/papers.html">A stronger univariate benchmark for
      foundational time-series model evaluation</a>, lives with the <code>skaters</code> package.</p>
    <p class="stamp">Built {prov['built']}.</p>
"""
    return page("Foundational prediction: papers", body,
                "Notes and papers behind the leaderboards: the one-step case for evaluating time-series models in an investment context.")


def _bib_entries(path):
    """Minimal BibTeX reader: {key: {field: value}} for the plain entries these files use."""
    import re
    out = {}
    src = open(path).read()
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)\n\}", src, re.S):
        fields = {}
        for f in re.finditer(r"(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", m.group(3), re.S):
            fields[f.group(1).lower()] = re.sub(r"\s+", " ", f.group(2).replace("{", "").replace("}", "")).strip()
        fields["_type"] = m.group(1).lower()
        out[m.group(2)] = fields
    return out


def _bib_html(e):
    import html
    def short(a):            # "Last, First Middle" or "First Middle Last" -> "Last, F. M."
        last, first = (a.split(",", 1) + [""])[:2] if "," in a else (a.split()[-1], " ".join(a.split()[:-1]))
        ini = " ".join(p[0] + "." for p in first.replace("-", " ").split() if p[0].isalpha())
        return f"{last.strip()}, {ini}" if ini else last.strip()
    authors = [a.strip() for a in e.get("author", "").split(" and ") if a.strip()]
    more = len(authors) > 3 or "others" in authors
    authors = [short(a) for a in authors if a != "others"][:3]
    who = (", ".join(authors[:-1]) + " and " + authors[-1] if len(authors) > 1 and not more
           else ", ".join(authors) + (" et al." if more else "")) if authors else ""
    venue = e.get("journal") or e.get("booktitle") or e.get("publisher") or e.get("howpublished") or ""
    link = e.get("url") or (f"https://doi.org/{e['doi']}" if e.get("doi") else "")
    title = e.get("title", "").rstrip(".")
    s = f"{html.escape(who)} ({e.get('year', 'n.d.')}). {html.escape(title)}{'' if title.endswith(('?', '!')) else '.'}"
    if venue:
        s += f" <i>{html.escape(venue)}</i>."
    if link:
        s += f' <a href="{html.escape(link)}">{html.escape(link.replace("https://", ""))}</a>'
    return s


def bibliography_page(prov, specs):
    """The literature the site draws on: the reference lists of the site's own papers and of
    the benchmark paper, then the papers behind each model on the leaderboard."""
    import glob as _g
    bibs = sorted(_g.glob(os.path.join(HERE, "papers", "*", "*.bib")))
    bibs += sorted(_g.glob(os.path.join(SKATERS, "papers", "stronger-benchmark", "*.bib")))
    entries = {}
    for b in bibs:
        for k, e in _bib_entries(b).items():
            entries.setdefault(k, e)
    general = sorted(entries.values(), key=lambda e: (e.get("author", "").split(",")[0].lower(), e.get("year", "")))
    model_refs = []
    for spec in specs:
        items = [f'{t}: <a href="{u}">{u.replace("https://", "")}</a>' for t, u in spec.get("links", [])
                 if t.lower().startswith(("paper", "report"))] + MODEL_REFS.get(spec["slug"], [])
        if items:
            model_refs.append(f'<li><a href="./model-{spec["slug"]}.html">{spec["name"]}</a>: ' + "; ".join(items) + "</li>")
    body = f"""
    <h1>Bibliography</h1>
    <p class="lede">The literature behind the leaderboards: forecast evaluation, scoring rules, foundation
      models and the trading questions that motivate the horizon weights.</p>
    <p class="small muted">Drawn from the reference lists of <a href="./papers.html">this site's papers</a> and the
      <a href="https://skaters.microprediction.org/papers.html">benchmark paper</a>, then the papers behind each
      model on the board. {len(general)} works.</p>
    <h2>General</h2>
    <ol class="refs">{"".join(f"<li>{_bib_html(e)}</li>" for e in general)}</ol>
    <h2>Models on the board</h2>
    <ul class="refs">{"".join(model_refs)}</ul>
    <p class="stamp">Built {prov['built']}.</p>
"""
    return page("Foundational prediction: bibliography", body,
                "References on forecast evaluation, scoring rules and time-series foundation models.")


# ---------------------------------------------------------------- model pages
# One page per model used on the site. Foundation-model metadata (vendor, size,
# licence, how it was run, links) is read from the skaters repository's
# benchmarks/foundation_pages.py (its MODELS dict), so the two sites say the
# same thing; the classical and conformal arms are described here.
FM_META_PATH = os.environ.get("SKATERS_PAGES", os.path.join(SKATERS, "benchmarks", "foundation_pages.py"))


def _fm_meta():
    try:
        src = open(FM_META_PATH).read()
    except OSError:
        return {}
    i = src.index("\nMODELS = {"); j = src.index("\n}\n", i) + 3
    ns = {"dict": dict, "_fixed_tight": lambda arm: ""}
    return eval(src[i + len("\nMODELS = "):j], ns)


_LOCAL_MODELS = {
    "csp": dict(name="Conformal Seasonal Pools", kind="conformal", perf_names=("CSP",), vendor="Valeriy Manokhin (csp-forecaster)",
                version="0.2.0", license="MIT",
                blurb="CSP forecasts a series by drawing from its own past at the same phase of the cycle, around a "
                      "seasonal-naive forecast. Nothing is trained; the pool is the predictive.",
                note="Run from the author's package as its README directs, default configuration, refit at every "
                     "step on the trailing 750 observations with 256 samples; season 24 on hourly, 5 on daily, 52 "
                     "on weekly, 12 on monthly. The combination arms join it with laplace: &amp;lap is the "
                     "likelihood-weighted portfolio, +lap stacks CSP on laplace's residuals, ~lap the reverse, "
                     "@lap recalibrates CSP's PIT against laplace.",
                links=[("Paper", "https://arxiv.org/abs/2605.03789"), ("Code", "https://github.com/valeman/csp-forecaster"),
                       ("Review", "https://conformalprediction.net/csp.html")],
                arch="A same-phase pool and a residual pool around the seasonal naive, mixed and sampled. Its density "
                     "is conditional on the phase for free, which is where it beats laplace on strongly seasonal "
                     "series; on series that do not repeat, the pool describes a regime that has moved on.",
                arms=[("CSP", "default configuration"), ("CSP(paper)", "paper-exact pool"), ("CSP&lap", "portfolio with laplace"),
                      ("CSP@lap", "PIT-recalibrated against laplace"), ("CSP+lap", "on laplace's residuals"), ("CSP~lap", "laplace on its residuals")]),
    "autoarima": dict(name="AutoARIMA", kind="classical", vendor="Nixtla (statsforecast)", version="statsforecast", license="Apache-2.0",
                      blurb="Automatic ARIMA order selection by AICc, the classical workhorse.",
                      note="The order is chosen once by AICc on the history before the test window; the coefficients are "
                           "re-estimated at every step on a window that starts with 750 observations and grows by one each step, so it sees every observation before "
                           "forecasting the next. The +roll, +nexcp, +aci and +pid arms wrap it in rolling split conformal, "
                           "NexCP, adaptive conformal inference and a PID-controlled conformal interval. The +id arm is the "
                           "identity wrapper: it returns the base unchanged and checks that the wrapper code does not alter it.",
                      links=[("Code", "https://github.com/Nixtla/statsforecast")],
                      arch="Gaussian predictive from the fitted ARIMA; the conformal wrappers adjust its quantiles.",
                      arms=[("AutoARIMA", "refit every step"), ("AutoARIMA+id", "identity wrapper (a check)"),
                            ("AutoARIMA+roll", "with rolling split conformal"), ("AutoARIMA+nexcp", "with NexCP"),
                            ("AutoARIMA+aci", "with ACI"), ("AutoARIMA+pid", "with a PID conformal interval")]),
    "autoets": dict(name="AutoETS", kind="classical", vendor="Nixtla (statsforecast)", version="statsforecast", license="Apache-2.0",
                    blurb="Automatic exponential smoothing with error, trend and seasonal components chosen by AICc.",
                    note="Refit at every step on a window that starts with 750 observations and grows by one each step.", links=[("Code", "https://github.com/Nixtla/statsforecast")],
                    arch="Gaussian predictive from the fitted state-space form.", arms=[("AutoETS", "refit every step")]),
    "autotheta": dict(name="AutoTheta", kind="classical", vendor="Nixtla (statsforecast)", version="statsforecast", license="Apache-2.0",
                      blurb="The Theta method, the M3 competition winner, with its parameters chosen automatically.",
                      note="Refit at every step on a window that starts with 750 observations and grows by one each step.", links=[("Code", "https://github.com/Nixtla/statsforecast")],
                      arch="Gaussian predictive around the theta-line forecast.", arms=[("AutoTheta", "refit every step")]),
    "garcht": dict(name="GARCH-t", kind="classical", vendor="Kevin Sheppard (arch)", version="arch", license="NCSA",
                   blurb="GARCH(1,1) with Student-t innovations: the standard model for returns with volatility clustering.",
                   note="Refit at every step. On daily prices it is ahead of laplace: it wins on more series than it loses, "
                        "by a small median margin (the table below).",
                   links=[("Code", "https://github.com/bashtage/arch")],
                   arch="Conditional-variance recursion with heavy-tailed innovations; a fitted scale, not a mean model.",
                   arms=[("GARCH-t", "refit every step")]),
    "smooth": dict(name="smooth", kind="classical", vendor="Ivan Svetunkov (smooth)", version="1.2.0 (Python)",
                   license="LGPL-2.1+",
                   blurb="Svetunkov's smooth package: state-space models fitted by likelihood with automatic "
                         "selection. ADAM covers ETS and ARIMA in one framework; CES is complex exponential smoothing.",
                   note="The Python port, refit at every step (model selection and estimation) on a window that "
                        "starts with 750 observations and grows by one each step, as for the statsforecast arms, with season 12 on monthly and 24 on hourly "
                        "series and none on daily or weekly. The analytic "
                        "90% interval is read as a Gaussian. TBATS is not run: in version 1.2.0 it floors its forecasts "
                        "at zero (reported upstream as openforecast-org/smooth#447). On the weekly panel smooth cannot "
                        "fit a few mostly-zero series, so its weekly rows cover slightly fewer series than the other arms.",
                   links=[("Code", "https://github.com/openforecast-org/smooth"),
                          ("Book", "https://openforecast.org/adam/")],
                   arch="Gaussian predictive from the selected state-space model. MSARIMA is the headline arm, the "
                        "strongest of the four on the economic and hourly panels; on daily prices the four are level.",
                   arms=[("smooth-AutoMSARIMA", "multiple seasonal ARIMA, automatic orders"),
                         ("smooth-AutoADAM", "ADAM, automatic ETS form"),
                         ("smooth-AutoCES", "complex exponential smoothing"),
                         ("smooth-ES", "exponential smoothing")]),
}


# Arms shown on another arm's model page that are not further sizes: (arm, label, page's arm, url).
PAGE_EXTRA_ARMS = [("TS-ICL-v2(q99)", "version 2", "TS-ICL(q99)", "")]

# Timing rows measured before the study adapters were timed carry the vendor's model name, not
# an arm; each belongs to exactly one page. Rows that carry an arm are matched by the arm.
PERF_LEGACY = {
    "chronos": ("Chronos-Bolt-small",), "chronos2": ("Chronos-2",), "tirex": ("TiRex",), "tirex2": ("TiRex-2",),
    "timesfm": ("TimesFM-2.5-200M",), "timesfm3": ("TimesFM-3.0",), "timestral": ("Timestral-209M", "Timestral-28M"),
    "t0gamma": ("t0-gamma",), "timeh2o": ("TimeH2O-v1",), "ttm3": ("TTM-R3",), "moirai2": ("Moirai 2.0 small",),
    "tinycast": ("TinyCast",), "toto2": ("Toto 2.0 313M", "Toto 2.0 2.5B"), "simons": ("Simons-60M", "Simons-297M"),
    "ciproto": ("ci-proto",), "hirondel": ("Hirondel-7M",), "iamtime": ("iAmTime-base",), "timessm": ("TimeSSM-2.5M",),
    "csp": ("CSP",), "autoarima": ("ARIMA (order fixed, refit)",), "autoets": ("AutoETS (refit)",),
    "autotheta": ("AutoTheta (refit)",), "garcht": ("GARCH-t (refit)",),
}


def model_specs():
    """Ordered list of page specs: foundation models from the skaters metadata that have an arm on the
    site, then the conformal baseline, then the classical arms."""
    vs, _ = _summary_rows()
    arms_in_store = {m for (_, m) in vs}
    out = []
    for slug, m in _fm_meta().items():
        arms = []
        for a, lab in [(m.get("key"), "headline"), (m.get("tight_key"), "tight reconstruction")] + list(m.get("variants", [])):
            if a and a in arms_in_store and a not in [x for x, _ in arms]:
                arms.append((a, lab))
        if not arms or not any(a in FP_MODELS for a, _ in arms):
            continue
        # further sizes of the family (SIZE_VARIANTS) and later versions scored under the same page
        heads = {a for a, _ in arms}
        for a, name, base, _u in SIZE_VARIANTS + PAGE_EXTRA_ARMS:
            if base in heads and a in arms_in_store and a not in [x for x, _ in arms]:
                arms.append((a, name))
        # the metadata links to the skaters site's /foundation/<slug>.html; here the page is model-<slug>.html
        local = lambda s: s.replace('href="/foundation/', 'href="./model-')
        out.append(dict(slug=slug, name=m["name"], kind="foundation", vendor=m.get("vendor", ""), version=m.get("version", ""),
                        license=m.get("license", ""), blurb=local(m.get("blurb", "")), note=local(m.get("note", "")),
                        links=m.get("links", []), arch=local(m.get("arch", "")), arms=arms, **({"perf_names": m["perf_names"]} if "perf_names" in m else {})))
    out.sort(key=lambda d: d["name"].lower())
    for slug in ("csp", "autoarima", "autoets", "autotheta", "garcht", "smooth"):
        m = dict(_LOCAL_MODELS[slug]); m["slug"] = slug
        m["arms"] = [(a, lab) for a, lab in m["arms"] if a in arms_in_store]
        out.append(m)
    return out


def _bar(w, d, l):
    tot = (w + d + l) or 1
    return (f'<span class="wdl"><i class="w" style="width:{w/tot*100:.1f}%"></i><i class="d" style="width:{d/tot*100:.1f}%"></i>'
            f'<i class="l" style="width:{l/tot*100:.1f}%"></i></span><span class="wdlnum">{fmt_pct(w/tot)} / {fmt_pct(l/tot)}</span>')


def _norm(s):
    return "".join(ch for ch in s.lower() if ch.isalnum())


# Papers behind each model, beyond the paper links in the shared metadata. Only
# references with a verified venue or arXiv number are listed; models with no
# published paper say so.
MODEL_REFS = {
    "ttm3": ['Ekambaram, V., Jati, A., Dayama, P., et al. (2024). Tiny Time Mixers (TTMs): fast pre-trained models for enhanced zero/few-shot forecasting of multivariate time series. <i>NeurIPS 2024</i>. <a href="https://arxiv.org/abs/2401.03955">arXiv:2401.03955</a>'],
    "timesfm3": ['Das, A., Kong, W., Sen, R., and Zhou, Y. (2024). A decoder-only foundation model for time-series forecasting. <i>ICML 2024</i>. <a href="https://arxiv.org/abs/2310.10688">arXiv:2310.10688</a> (the TimesFM architecture; version 3.0 is documented on its model card).'],
    "autoarima": ['Hyndman, R. J. and Khandakar, Y. (2008). Automatic time series forecasting: the forecast package for R. <i>Journal of Statistical Software</i> 27(3). <a href="https://doi.org/10.18637/jss.v027.i03">doi:10.18637/jss.v027.i03</a>'],
    "autoets": ['Hyndman, R. J., Koehler, A. B., Snyder, R. D. and Grose, S. (2002). A state space framework for automatic forecasting using exponential smoothing methods. <i>International Journal of Forecasting</i> 18(3), 439&ndash;454. <a href="https://doi.org/10.1016/S0169-2070(01)00110-8">doi:10.1016/S0169-2070(01)00110-8</a>'],
    "autotheta": ['Assimakopoulos, V. and Nikolopoulos, K. (2000). The theta model: a decomposition approach to forecasting. <i>International Journal of Forecasting</i> 16(4), 521&ndash;530. <a href="https://doi.org/10.1016/S0169-2070(00)00066-2">doi:10.1016/S0169-2070(00)00066-2</a>',
                  'Hyndman, R. J. and Billah, B. (2003). Unmasking the Theta method. <i>International Journal of Forecasting</i> 19(2), 287&ndash;290. <a href="https://doi.org/10.1016/S0169-2070(01)00143-1">doi:10.1016/S0169-2070(01)00143-1</a>'],
    "garcht": ['Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. <i>Journal of Econometrics</i> 31(3), 307&ndash;327. <a href="https://doi.org/10.1016/0304-4076(86)90063-1">doi:10.1016/0304-4076(86)90063-1</a>',
               'Bollerslev, T. (1987). A conditionally heteroskedastic time series model for speculative prices and rates of return. <i>Review of Economics and Statistics</i> 69(3), 542&ndash;547. <a href="https://doi.org/10.2307/1925546">doi:10.2307/1925546</a>'],
    "smooth": ['Svetunkov, I. (2023). <i>Forecasting and Analytics with the Augmented Dynamic Adaptive Model (ADAM)</i>. Chapman and Hall/CRC. <a href="https://doi.org/10.1201/9781003452652">doi:10.1201/9781003452652</a>; online edition <a href="https://openforecast.org/adam/">openforecast.org/adam</a>'],
}
NO_PAPER = {"timestral", "timeh2o", "ciproto", "hirondel", "simons", "timessm"}
SITE_PAPERS = ['Cotton, P. (2026). A stronger univariate benchmark for foundational time-series model evaluation. <a href="https://skaters.microprediction.org/papers.html">skaters papers</a> (the protocol and the reconstruction question used on every table here).',
               'Cotton, P. (2026). Financially motivated horizon-weighting in foundational time-series model evaluation. <a href="./horizon-note.pdf">PDF</a> (why the leaderboards are one step ahead).']


def references_block(spec):
    items = [f'{t}: <a href="{u}">{u}</a>' for t, u in spec.get("links", []) if t.lower().startswith(("paper", "report"))]
    items += MODEL_REFS.get(spec["slug"], [])
    if not items and spec["slug"] in NO_PAPER:
        items = ["No paper has been published for this model; the model card and code linked above are its documentation."]
    out = "<h2>References</h2><ol class='refs'>" + "".join(f"<li>{x}</li>" for x in items) + "</ol>" if items else ""
    out += "<h3>Evaluated on this site in</h3><ul class='refs'>" + "".join(f"<li>{x}</li>" for x in SITE_PAPERS) + "</ul>"
    return out


# ---------------------------------------------------------------- lineage
# Where a model's weights or design come from: (child arm, relation, parent arm, source, paired).
# "weights": the child's weights were fine-tuned or distilled starting from the parent's network.
# "teacher": the child was distilled from an ensemble that includes the parent.
# "succeeds": an earlier release of the same line by the same maker.
# paired=True tables the child against the parent on every panel (the pair must be in
# canonical_pairs.csv); False where the two headline arms are reconstructed differently.
_ZITRA_CARD = "https://huggingface.co/tomcupr/Zitra-Core-3.5"
_TITAN_CARD = "https://huggingface.co/tomcupr/Zitra-Titan-3.5"
LINEAGE = [
    ("Zitra-Core-3.5(q21)", "weights", "t0-gamma(q21)", _ZITRA_CARD, True),
    ("Zitra-Core-3.5(q21)", "teacher", "Toto2-2.5B(wide)", _TITAN_CARD, False),
    ("Zitra-Core-3.5(q21)", "teacher", "PatchTST-FM-r2(q99)", _TITAN_CARD, False),
    ("Zitra-Core-3.5(q21)", "teacher", "iAmTime-base", _TITAN_CARD, False),
    ("Zitra-Core-3.5(q21)", "teacher", "Chronos-2", _TITAN_CARD, False),
    ("t0-gamma(q21)", "succeeds", "t0-beta(q21)", "", True),
    ("t0-beta(q21)", "succeeds", "t0-alpha(q21)", "", True),
    ("TimesFM3(wide)", "succeeds", "TimesFM(wide)", "", True),
    ("TiRex-2(wide)", "succeeds", "TiRex(wide)", "", True),
    ("TS-ICL-v2(q99)", "succeeds", "TS-ICL(q99)", "", True),
    ("Chronos-3-base(q103)", "succeeds", "Chronos-2", "", True),
    ("Chronos-2", "succeeds", "Chronos(wide)", "", True),
    ("Toto2-2.5B(wide)", "succeeds", "Toto-Open-Base-1.0(native)", "", False),
    ("Moirai-2.0-small(wide)", "succeeds", "Moirai-1.1-R-small(native)", "", False),
    ("Moirai-1.1-R-small(native)", "succeeds", "Moirai-1.0-R-small(native)", "", True),
]
_LINEAGE_UP = {"weights": "Weights fine-tuned or distilled from", "teacher": "Distilled from an ensemble that includes",
               "succeeds": "Succeeds"}
_LINEAGE_DOWN = {"weights": "Starting weights for", "teacher": "One of the teachers of", "succeeds": "Succeeded by"}
_lineage_cache = {}


def _arm_name(arm):
    if arm in FP_MODELS:
        return FP_MODELS[arm][0]
    return next((n for a, n, _b, _u in SIZE_VARIANTS if a == arm), arm)


def _lineage_pairs():
    """{(child, parent): {stratum: [(verdict for child, child minus parent log score, crps child over parent)]}}
    for the paired edges, read in one pass over canonical_pairs.csv."""
    if "pairs" in _lineage_cache:
        return _lineage_cache["pairs"]
    want = {}
    for c, _rel, p_, _src, paired in LINEAGE:
        if paired:
            want[(c, p_)] = (c, p_, 1); want[(p_, c)] = (c, p_, -1)
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    flip = {"W": "L", "L": "W", "D": "D"}
    try:
        f = open(os.path.join(BENCH, "canonical_pairs.csv"))
    except OSError:
        f = None
    if f:
        f.readline()
        for line in f:
            st, _se, a, b, v, d, cr = line.rstrip("\n").split(",")
            k = want.get((a, b))
            if k is None:
                continue
            c, p_, sign = k
            cr = float(cr) if cr else None
            if sign < 0:
                v = flip.get(v, v); d = -float(d); cr = (1.0 / cr) if cr else None
            out[(c, p_)][st].append((v, float(d), cr))
        f.close()
    _lineage_cache["pairs"] = out
    return out


def _arm_pages():
    if "pages" not in _lineage_cache:
        _lineage_cache["pages"] = {a: s_["slug"] for s_ in model_specs() for a, _ in s_["arms"]}
    return _lineage_cache["pages"]


def lineage_block(spec):
    """The 'Lineage' section of a model page: where its arms come from, what came from them, and
    for the paired edges the child against its parent on every panel."""
    arms = [a for a, _ in spec["arms"]]
    pages = _arm_pages()

    def link(arm):
        slug = pages.get(arm)
        name = _arm_name(arm)
        return f'<a href="model-{slug}.html">{name}</a>' if slug and slug != spec["slug"] else name
    scored = {m for (_st, m) in _summary_rows()[0]}          # an edge is shown once both ends are scored
    ups = [e for e in LINEAGE if e[0] in arms and e[2] in scored]
    downs = [e for e in LINEAGE if e[2] in arms and e[0] not in arms and e[0] in scored]
    if not ups and not downs:
        return ""
    items = []
    for c, rel, p_, src, _paired in ups:
        cite = f' (<a href="{src}">source</a>)' if src else ""
        items.append(f"<li>{_arm_name(c)}: {_LINEAGE_UP[rel].lower()} {link(p_)}{cite}</li>")
    for c, rel, p_, src, _paired in downs:
        cite = f' (<a href="{src}">source</a>)' if src else ""
        items.append(f"<li>{_arm_name(p_)}: {_LINEAGE_DOWN[rel].lower()} {link(c)}{cite}</li>")
    pairs = _lineage_pairs()
    trs = []
    for c, rel, p_, _src, paired in ups:
        if not paired or (c, p_) not in pairs:
            continue
        first = True
        for x in FP_STRATA:
            rows = pairs[(c, p_)].get(x["id"])
            if not rows:
                continue
            w = sum(v == "W" for v, _, _ in rows); l = sum(v == "L" for v, _, _ in rows); d = len(rows) - w - l
            med = float(statistics.median([dd for _, dd, _ in rows]))
            crs = [cr for _, _, cr in rows if cr]
            crps = f"{float(statistics.median(crs)):.3f}" if crs else "&ndash;"
            cell = f"<td>{_arm_name(c)}<br><span class=\"muted small\">against {_arm_name(p_)}</span></td>" if first else "<td></td>"
            first = False
            trs.append(f'<tr>{cell}<td>{x["kind"]}, {x["freq"]}</td><td class="num">{len(rows):,}</td><td>{_bar(w, d, l)}</td>'
                       f'<td class="num">{med:+.3f}</td><td class="num">{crps}</td></tr>')
    table = ""
    if trs:
        table = ('<p class="small muted">Each model against the one it descends from, paired per series: the same test as '
                 'below with the parent in place of laplace. Median &Delta;LL is the descendant\'s log score minus the '
                 'parent\'s; CRPS ratio is descendant over parent.</p>'
                 '<table class="lb"><thead><tr><th>pair</th><th>panel</th><th class="num">series</th>'
                 '<th>wins / losses vs parent</th><th class="num">median &Delta;LL</th><th class="num">CRPS ratio</th>'
                 f'</tr></thead><tbody>{"".join(trs)}</tbody></table>')
    return f'<h2>Lineage</h2><ul>{"".join(items)}</ul>{table}'


def model_page(spec, prov, perf, mb, by_slug=None):
    vs, cov = _summary_rows()
    trs = []
    for arm, lab in spec["arms"]:
        first = True
        for x in FP_STRATA:
            r = vs.get((x["id"], arm))
            if r is None:
                continue
            c = cov.get((x["id"], arm))
            w, d, l = int(r["win"]), int(r["draw"]), int(r["loss"])
            med = float(r["med_dLL"]); crps = r.get("med_crps_ratio", "")
            cov90 = f'{c:.3f}' if c is not None else "&ndash;"
            armcell = f'<td><code>{arm}</code><br><span class="muted small">{lab}</span></td>' if first else '<td></td>'
            first = False
            trs.append(f'<tr>{armcell}<td>{x["kind"]}, {x["freq"]}</td><td class="num">{int(r["n_series"]):,}</td>'
                       f'<td>{_bar(w, d, l)}</td><td class="num">{med:+.3f}</td><td class="num">{float(crps):.3f}</td><td class="num">{cov90}</td></tr>')
    table = ('<table class="lb"><thead><tr><th>arm</th><th>panel</th><th class="num">series</th><th>wins / losses vs laplace</th>'
             '<th class="num">median &Delta;LL</th><th class="num">CRPS ratio</th><th class="num">coverage 90</th></tr></thead>'
             f'<tbody>{"".join(trs)}</tbody></table>') if trs else '<p class="muted">No scored arm on the current panel.</p>'
    # cost and size: exact matches only, by the page's arms and its legacy timing names
    names = set(spec.get("perf_names") or ()) | set(PERF_LEGACY.get(spec["slug"], ())) | {a for a, _ in spec["arms"]}
    match = lambda m: m in names
    warm = sorted(((m, ms) for (m, reg), ms in perf.items() if reg == "warm" and match(m)), key=lambda t: t[1])
    size = [(q["name"], q["mb"]) for q in (by_slug or []) if q["slug"] == spec["slug"]][::-1]
    if not size:
        size = [(m, v) for m, v in mb.items() if match(m)]
    cost = ""
    if warm or size:
        cost = "<h2>Cost and size</h2><ul>"
        for m, ms in warm:
            cost += f"<li>{m}: {_fmt_ms(ms)} per forecast on one CPU thread (how it is timed: <a href=\"speed.html\">speed</a>)</li>"
        for m, v in size:
            cost += f"<li>{m}: {_fmt_mb(v)} on disk (what is counted: <a href=\"size.html\">size</a>)</li>"
        cost += "</ul>"
    links = " &middot; ".join(f'<a href="{u}">{t}</a>' for t, u in spec.get("links", []))
    from urllib.parse import quote as _q
    head_arm = next((a for a, _ in spec["arms"] if a in FP_MODELS), spec["arms"][0][0] if spec["arms"] else None)
    res = "".join(f'<li><a href="{u}">{t}</a> &mdash; <span class="muted small">{u}</span></li>' for t, u in spec.get("links", []))
    resources = (f'<h2>Resources</h2><ul class="refs">{res}</ul>') if res else ""
    tool = (f'<p>On the <a href="https://foundationalprediction.com/#All/All/{_q(head_arm)}">interactive leaderboard</a> '
            f'you can make {spec["name"]} the reference and see every other model paired against it, on any panel or subset '
            f'of series; the tables below keep laplace as the reference.</p>') if head_arm else ""
    body = f"""
    <h1>{spec['name']}</h1>
    <p class="muted small">{spec['kind']} &middot; {spec['vendor']} &middot; {spec['version']} &middot; licence: {spec['license']}{(' &middot; ' + links) if links else ''}</p>
    <p class="lede">{spec['blurb']}</p>
    <h2>How it was run</h2>
    <p>{spec['note']}</p>
    {('<p>' + spec['arch'] + '</p>') if spec.get('arch') else ''}
    {resources}
    {lineage_block(spec)}
    <h2>Against laplace, one step ahead</h2>
    {tool}
    <p class="small muted">Per series, Diebold&ndash;Mariano on the log score; a win is the model ahead beyond 1.96 standard
      errors, a loss laplace ahead, the rest draws. Median &Delta;LL is the model's log score minus laplace's, in nats per step;
      CRPS ratio is model over laplace (below 1 favours the model); coverage is the share of outcomes inside the central 90%.
      The <a href="methodology.html">methodology</a> page has the protocol; the <a href="index.html">leaderboards</a> place
      the model among the rest.</p>
    {table}
    {cost}
    {references_block(spec)}
    <p class="stamp">Built {prov['built']} from skaters commit {prov['skaters_commit']}.</p>
"""
    return page(f"Foundational prediction: {spec['name']}", body, f"{spec['name']}: how it was run and how it compares with laplace one step ahead on every panel.")


# Models we track but cannot score here, with the reason and the date it was last checked.
# One list feeds docs/not-evaluated.html and NOT_EVALUATED.md; move a model out when it runs.
NOT_EVALUATED = [
    dict(name="Morpheus-2.0", vendor="JPMorganChase", issue=6, checked="2026-11-19",
         link="https://arxiv.org/abs/2610.24321",
         reason="No public weights or inference code. The paper and a GIFT-Eval submission are public; the model is not."),
    dict(name="TempoPFN 38M", vendor="AutoML Freiburg", issue=7, checked="2026-11-19",
         link="https://github.com/automl/TempoPFN",
         reason="Inference needs a CUDA GPU: it depends on Triton and flash-linear-attention kernels. This benchmark runs on CPU."),
    dict(name="TailDART Dense-2.68M", vendor="NTU / A*STAR", issue=11, checked="2026-11-19",
         link="https://github.com/jjchat/taildart",
         reason="A checkpoint is public but the repository has no licence, so there is no permission to use it. Its continued pretraining also includes FRED-MD and M4 hourly, which overlap this panel."),
    dict(name="Order-flow model (Shabashev)", vendor="", issue=12, checked="2026-11-19",
         link="https://arxiv.org/abs/2611.14117",
         reason="Paper only: no code, weights or adapters are released. Its inputs are order-book events, not scalar series, and its heads output moments rather than a full predictive distribution."),
    dict(name="Time-MoE", vendor="", issue=None, checked="2026-11-19",
         link="https://github.com/Time-MoE/Time-MoE",
         reason="Point forecasts only. The leaderboard scores predictive distributions by log score."),
    dict(name="Mantis 2", vendor="", issue=9, checked="2026-12-07",
         link="https://arxiv.org/abs/2611.16935",
         reason="Built for infectious-disease series. The panels here are economic and price series, so a score would need a disease panel."),
    dict(name="GRAIN", vendor="", issue=52, checked="2026-12-07",
         link="https://arxiv.org/abs/2612.05032",
         reason="A yearly-series specialist. The panels have no yearly frequency."),
    dict(name="PatternForge 22K", vendor="", issue=53, checked="2026-12-07",
         link="https://huggingface.co/vinitnp/patternforge-22k-shared-continuation",
         reason="A checkpoint is public but carries no licence, so there is no permission to use it."),
    dict(name="MOMENT-1", vendor="AutonLab (CMU)", issue=38, checked="2026-12-24",
         link="https://huggingface.co/AutonLab/MOMENT-1-large",
         reason="Point forecasts only. The released forecasting paths return one value per step, with no quantiles, distribution parameters or draws to score."),
    dict(name="Timer-XL (timer-base-84m)", vendor="Tsinghua (THUML)", issue=39, checked="2026-12-24",
         link="https://huggingface.co/thuml/timer-base-84m",
         reason="Point forecasts only. The checkpoint the authors link for zero-shot use returns a point sequence. Timer-S1, from the same group, gives nine quantiles and is on the leaderboard."),
    dict(name="Time-LLM", vendor="", issue=40, checked="2026-12-24",
         link="https://github.com/KimMeen/Time-LLM",
         reason="A framework, not a pretrained forecaster. The forecasting layers are trained per dataset with a squared-error loss and return point forecasts; no fitted checkpoint is released."),
    dict(name="TabPFN-4", vendor="Prior Labs", issue=46, checked="2026-12-24",
         link="https://priorlabs.ai/blog-posts/tabpfn-4",
         reason="Available through a hosted API only. Open weights are planned for 2027. Every row here is run locally from pinned weights."),
    dict(name="UniTFU", vendor="", issue=20, checked="2026-12-24",
         link="https://arxiv.org/abs/2611.31921",
         reason="Paper only: no code or weights are released. The paper reports point forecasts."),
    dict(name="CPSS on TimesFM 2.5", vendor="", issue=45, checked="2026-12-24",
         link="https://arxiv.org/abs/2612.00100",
         reason="Paper only. The trained scenario head and its code are promised with final publication."),
    dict(name="Saturn-20M with forecasting head", vendor="Forgis / ETH Zurich", issue=65, checked="2026-12-24",
         link="https://huggingface.co/Forgis/saturn-20m",
         reason="Only the 20.8M encoder is public, under a non-commercial licence. The forecasting head described in the paper is not released."),
    dict(name="InFORM and InFORM-lite", vendor="", issue=66, checked="2026-12-24",
         link="https://github.com/ashutoshgi/InFORM",
         reason="Code is public; pretrained weights are not yet. The released code returns point predictions, and the model is built for ground-displacement series."),
    dict(name="VQ-LLMTS", vendor="Meituan", issue=70, checked="2026-12-24",
         link="https://arxiv.org/abs/2612.30433",
         reason="Training code and the tokenizer weights are public. The trained forecasting checkpoint is not."),
    dict(name="LaCQF", vendor="", issue=61, checked="2026-12-24",
         link="https://arxiv.org/abs/2612.07369",
         reason="Paper only: no code. If code appears it would run as a wrapper beside the conformal arms."),
    dict(name="InducedTFM", vendor="", issue=62, checked="2026-12-24",
         link="https://arxiv.org/abs/2611.32504",
         reason="Paper only: no code or weights. A tabular model that would join the lag-table group."),
    dict(name="NiTSFM (about 300M)", vendor="NIO", issue=72, checked="2026-12-24",
         link="https://huggingface.co/ytuing/NiTSFM",
         reason="Announced on a model card; the repository holds no weights or inference code yet."),
]


# Open-weight fine-tunes of time-series foundation models, built for a purpose. Read from each model
# card and config on the date in FINETUNES_CHECKED; nothing here has been run yet. bench: "yes" =
# public, ungated weights giving a predictive distribution from a univariate history under a licence
# that permits evaluation; "partly" = runs univariate, but was trained or documented with covariates
# or several series; "no" = the reason given blocks a score on this site's panels.
FINETUNES_CHECKED = "2026-12-14"
_C2, _CB, _TTM, _TFM1 = "Chronos-2", "Chronos-Bolt", "Granite TTM-r2", "TimesFM 1.0"
FINETUNES = [
    # id, base, kind, purpose, output, licence, bench, reason, created
    ("menes000/chronos-2-xauusd-3m-lora", _C2, "LoRA", "Gold (XAUUSD), 3-minute closes, 1 to 3 hours ahead", "21 quantiles", "Apache-2.0", "yes", "", "2026-10-28"),
    ("albertooooz/chronos-2-lora-crypto-hourly", _C2, "LoRA", "25 crypto perpetuals (Hyperliquid), hourly, 24 hours ahead", "21 quantiles", "Apache-2.0", "yes", "", "2026-11-06"),
    ("albertooooz/chronos-2-lora-pl-day-ahead", _C2, "LoRA", "Polish day-ahead electricity price, hourly", "21 quantiles", "Apache-2.0", "yes", "", "2026-07-07"),
    ("HarrisDe/chronos2-lora-eu-load", _C2, "LoRA", "Day-ahead electricity load in five European countries, hourly", "21 quantiles", "Apache-2.0", "yes", "", "2026-11-15"),
    ("MubitLabs/Mubit-Chronos-2-RegimePatch", _C2, "full", "Regime shocks (tariffs, holidays, stimulus)", "21 quantiles", "Apache-2.0", "yes", "", "2026-12-06"),
    ("chelvaser/indiavol-chronos2", _C2, "full", "Indian equity realized variance, daily", "21 quantiles", "Apache-2.0", "yes", "", "2026-10-24"),
    ("lawrencehui/chronos-2-empty-history-fix", _C2, "weight edit", "Fixes very wide ranges when the history is empty; identical to the base otherwise", "21 quantiles", "Apache-2.0", "yes", "", "2026-11-05"),
    ("Verm1ion/turkforecast-fm-chronos2-lora-v1", _C2, "LoRA + calibrators", "General forecasting, tuned toward Turkish telecom series", "9 quantiles", "Apache-2.0", "yes", "", "2026-05-14"),
    ("mskayacioglu/chronos-bolt-base-monash-electricity-hourly", _CB + " base", "full", "Hourly electricity demand (Monash)", "9 quantiles", "Apache-2.0", "yes", "", "2026-07-09"),
    ("CommerAI/tirex-multidomain-forecaster", "TiRex", "full", "Several domains (energy, health, retail, economics)", "9 quantiles", "NXAI Community", "yes", "", "2025-11-17"),
    ("DAG-UPB/chronos-2-heat-demand-aalborg", _C2, "full", "District-heat demand in Aalborg, hourly", "21 quantiles", "Apache-2.0", "partly", "Trained and documented with temperature and calendar covariates.", "2026-11-08"),
    ("mikumiiku/chronos-2-drilling-base", _C2, "full", "Oil and gas drilling telemetry", "21 quantiles", "Apache-2.0", "partly", "Trained on eight drilling channels together.", "2026-12-06"),
    ("code7monkey/cho-state-chronos2-final350-full", _C2, "full", "CHO bioreactor states (cell density, glucose, lactate)", "quantiles", "Apache-2.0", "partly", "Multivariate with covariates; uses the author's loader.", "2026-10-21"),
    ("wfscut/chronos2-ashare-full-24k", _C2, "full and LoRA (8 repos)", "Chinese A-share 1-minute bars, 10-bar return", "21 quantiles", "none stated", "no", "No licence on the fine-tune; needs OHLCV and calendar inputs.", "2026-11-30"),
    ("SWARM-Lab/CoCo-Chronos2-LoRA", _C2, "LoRA", "Text-aided forecasting", "21 quantiles", "none stated", "no", "Needs forecasts from a language model as covariates.", "2026-10-08"),
    ("rafiqalhaa/chronos2-battery-mesh", _C2, "full", "Smartphone battery charge on hikes, 15-minute", "3 quantiles", "Apache-2.0", "no", "Needs device covariates (temperature, signal, GPS duty).", "2026-12-12"),
    ("balllvin/crystal-intra-1.0", "Timestral-5M", "full + trees, ONNX", "US equity intraday returns and volatility, 5-minute", "21 quantiles", "Mistral modified MIT", "no", "Needs intraday OHLCV session bars, not a single series.", "2026-12-12"),
    ("0xdeadf1sh/chronos-bolt-mini-ft-metabonet", _CB + " mini", "full, ExecuTorch", "Type 1 diabetes blood glucose, 5-minute", "band from fixed offsets", "Apache-2.0", "no", "Weights ship only as an ExecuTorch file, and the band is fixed offsets rather than the model's quantiles.", "2026-12-11"),
    ("EnergyFM/energy-ttm", _TTM, "full", "Building electricity load, hourly", "point", "Apache-2.0", "no", "Point forecasts only.", "2026-06-18"),
    ("AurelPx/VolaTTM", _TTM, "full", "Realized volatility across equities, FX and futures, daily", "point", "Apache-2.0", "no", "Point forecasts only; needs 12 input features.", "2026-07-21"),
    ("msradam/Granite-TTM-r2-Battery-Surge", _TTM, "full", "Storm surge at the Battery, New York, hourly", "point", "Apache-2.0", "no", "Point forecasts only; the author advises against use.", "2026-05-05"),
    ("gft/ttm4hvac", _TTM, "full", "Building HVAC digital twin, 15-minute", "point", "Apache-2.0", "no", "Point forecasts only; needs weather and setpoint inputs.", "2025-11-18"),
    ("fatemeh-chitsaz/dual-adaptation-tsfm", _TFM1, "adapters", "Stock prices, daily, one step ahead", "point", "Apache-2.0", "no", "Point forecasts only; the checkpoint needs the authors' JAX code.", "2026-12-13"),
    ("fatemeh-chitsaz/learning-what-matters-first", _TFM1, "full", "Stock prices, daily, one step ahead", "point", "Apache-2.0", "no", "Point forecasts only; the checkpoint needs the authors' JAX code.", "2026-12-13"),
    ("Datadog/Toto-1.0-QA-Experimental", "Toto 1.0 + Qwen3-VL", "LoRA", "Question answering about incident time series", "text", "Apache-2.0", "no", "Answers questions; does not forecast.", "2026-04-21"),
    ("getVivax/cwm-icu-v5.1", "own clinical model", "adapter", "ICU clinical forecasting", "unstated", "non-commercial", "no", "Gated, research-only licence.", "2026-12-14"),
]
# Checked and left out of the table: not a fine-tune, or nothing to run.
FINETUNES_LEFT_OUT = [
    ("general-forecast/chronos-2", "a re-save of Chronos-2 with unchanged weights"),
    ("general-forecast/timestral-209m", "a re-save of Timestral-209M with unchanged weights"),
    ("mangaba-ai/Mangaba-Previsao", "byte-identical to Chronos-Bolt small"),
    ("huggingface-mic/timesfm-2.0-500m-pytorch-mic", "a random-weight test fixture"),
    ("ColonelParrot/benchstreet-chronos-t5-small-sp500", "trained from scratch on one series, not from Chronos weights"),
    ("vennyvirtuoso/chronos-energy-iot-small", "the card reports the same loss before and after tuning"),
    ("NeoZJX/inventory-fusion-commercial-v1", "an ensemble package with no weights of its own"),
    ("ypolatog/player-value-chronos-bolt", "a wrapper with no weights of its own"),
    ("zerom-ai/axon-retail-pro", "an API with no public weights"),
    ("zhengzhihust/spendlens-spending-chronos-bolt-tiny", "coursework on synthetic data"),
    ("ANANT786/pm25-forecaster-72h", "a GRU trained from scratch, not a foundation-model fine-tune"),
    ("1234Frede/v3chronos2-lora-dk1-all-zone-inputs", "empty model card, no licence"),
    ("InfomaxAI/TimeSeries-Anomaly", "empty model card"),
    ("inaf-oact-ai/sfforecaster-M24h-goes-n1440-moirai2-small", "empty model card, no config"),
]


def finetunes_page():
    order = {"yes": 0, "partly": 1, "no": 2}
    label = {"yes": '<b style="color:#1a8c4a">Yes</b>', "partly": '<b style="color:#b07d00">Partly</b>',
             "no": '<b style="color:#c0392b">No</b>'}
    rows = "".join(
        f'<tr><td><a href="https://huggingface.co/{i}">{i.split("/")[1]}</a><div class="muted small">{i.split("/")[0]}</div></td>'
        f'<td>{base}<div class="muted small">{kind}</div></td><td style="white-space:normal;min-width:180px">{purpose}</td>'
        f'<td>{out}</td><td>{lic}</td><td style="white-space:normal;min-width:200px">{label[b]}'
        f'{"<div class=\"small\">" + why + "</div>" if why else ""}</td><td class="small">{made}</td></tr>'
        for i, base, kind, purpose, out, lic, b, why, made in
        sorted(sorted(FINETUNES, key=lambda r: r[8], reverse=True), key=lambda r: order[r[6]]))
    n = {k: sum(r[6] == k for r in FINETUNES) for k in order}
    left = "".join(f'<li><a href="https://huggingface.co/{i}">{i}</a>: {why}.</li>' for i, why in FINETUNES_LEFT_OUT)
    body = f"""
    <h1>Fine-tuned models</h1>
    <p class="lede">Open-weight fine-tunes of time-series foundation models, built for a particular domain.</p>
    <p>Each row is a public Hugging Face repository that adapts a foundation model to a purpose. The last column says
      whether it can be scored on this site's panels: one-step predictive distributions on univariate economic and price
      series, run on CPU. {n["yes"]} can be, {n["partly"]} can be with a caveat, and {n["no"]} cannot.</p>
    <p>A domain fine-tune scored on economic series is out of its domain, so a score here measures what the tuning
      costs or keeps outside its target. None of these has been scored yet.</p>
    <div class="panel"><table class="lb"><thead><tr><th>model</th><th>base</th><th>purpose</th><th>output</th>
      <th>licence</th><th>can be benchmarked here</th><th>released</th></tr></thead><tbody>{rows}</tbody></table></div>
    <p class="foot">Read from each model card and its config files on {FINETUNES_CHECKED}. Nothing on this page has
      been run, so the output and inputs are as the authors state them. <b>Partly</b> means the model runs on a single
      series but was trained or documented with covariates or several series together.</p>
    <h2>Checked and left out</h2>
    <p>These repositories carry a fine-tune tag but add no trained weights to run, or say too little to list.</p>
    <ul class="refs">{left}</ul>
    <p>Know of a fine-tune that belongs here? <a href="https://github.com/microprediction/foundationalprediction/issues">Open an issue</a>.</p>
"""
    return page("Fine-tuned time-series foundation models", body,
                "Open-weight fine-tunes of time-series foundation models for particular domains, and which of them can be benchmarked here.")


def not_evaluated_page():
    rows = "".join(
        f'<tr><td><a href="{m["link"]}">{m["name"]}</a>{" <span class=\"muted small\">(" + m["vendor"] + ")</span>" if m["vendor"] else ""}</td>'
        f'<td>{m["reason"]}</td><td class="small">{m["checked"]}'
        f'{" &middot; <a href=\"https://github.com/microprediction/foundationalprediction/issues/" + str(m["issue"]) + "\">#" + str(m["issue"]) + "</a>" if m["issue"] else ""}</td></tr>'
        for m in NOT_EVALUATED)
    body = f"""
    <h1>Models not evaluated</h1>
    <p class="lede">Models we track but cannot score on this benchmark yet, and why.</p>
    <p>Every row on the leaderboard is a model run here, on CPU, from pinned public weights under a licence that permits it,
      producing a predictive distribution for the next point. The models below miss one of those conditions.
      A model moves to the leaderboard when the blocker clears.</p>
    <table class="lb"><thead><tr><th>model</th><th>reason</th><th>checked</th></tr></thead><tbody>{rows}</tbody></table>
    <p class="foot">Models that run but have not yet covered half the series in every stratum are held back from the leaderboard
      until they do; they are not listed here.</p>
"""
    return page("Models not evaluated", body, "Time-series foundation models tracked but not yet scored on the one-step benchmark, with the reason for each.")


def not_evaluated_md():
    out = ["# Models not evaluated", "",
           "Generated by build.py from `NOT_EVALUATED`; also published as docs/not-evaluated.html.", "",
           "| model | reason | checked | issue |", "|---|---|---|---|"]
    for m in NOT_EVALUATED:
        who = f" ({m['vendor']})" if m["vendor"] else ""
        iss = f"#{m['issue']}" if m["issue"] else ""
        out.append(f"| [{m['name']}]({m['link']}){who} | {m['reason']} | {m['checked']} | {iss} |")
    return "\n".join(out) + "\n"


def models_nav_block(specs):
    head = lambda t: f'<span class="drop-head">{t}</span>'
    items = [head("Reference"), '<a href="./laplace.html">laplace</a>', '<a href="./laplacepp.html">granger</a>']
    for kind, title in (("foundation", "Foundational models"), ("conformal", "Conformal"), ("classical", "Classical")):
        group = [s for s in specs if s["kind"] == kind]
        if group:
            items.append(head(title))
            items += [f'<a href="./model-{s["slug"]}.html">{s["name"]}</a>' for s in group]
    items += [head("Community"), '<a href="./fine-tunes.html">Fine-tunes</a>']
    items += [head("Absent"), '<a href="./not-evaluated.html">Not evaluated</a>']
    return "\n".join("            " + it for it in items)


# A model is listed only once it is scored on at least this share of the series the
# best-covered model has in every stratum. New arms join the study breadth-first and
# would otherwise appear with a few dozen series beside rows with thousands.
MIN_SHARE = 0.5
# Only arms still filling in are gated. Arms already published stay up while the
# panel grows under them (the daily:price stratum grew to 8.7k series in November).
GATED = {"PatchTST-FM-r2(q99)", "Tafsut-base(wide)", "Tabby-Pretrain(q99)", "Yug(wide)",
         "CITRAS-FM(wide)", "TS-ICL(q99)", "Kairos-50m(wide)", "Timer-S1(wide)",
         "Kumo-large-reg(q99)", "ChakraTS-OS-10M(q21)"}


def gate_by_coverage(vs):
    """Drop from FP_MODELS / EXPLORER_MODELS every non-reference arm below MIN_SHARE
    coverage in any stratum; return the held-back arms with their coverage."""
    global FP_MODELS, EXPLORER_MODELS
    full = {}
    shown = {x["id"] for x in FP_STRATA}
    for (study, _model), r in vs.items():
        if study in shown:          # a panel the site does not show must not hold a model back
            full[study] = max(full.get(study, 0), int(r["n_series"]))
    held = {}
    for arm, (_name, kind) in list(FP_MODELS.items()):
        if kind == "ours" or arm not in GATED | PROBIT_ARMS:
            continue
        short = [f"{s} {int(vs[(s, arm)]['n_series']) if (s, arm) in vs else 0}/{n}"
                 for s, n in full.items()
                 if (s, arm) not in vs or int(vs[(s, arm)]["n_series"]) < MIN_SHARE * n]
        if short:
            held[arm] = short
    FP_MODELS = {k: v for k, v in FP_MODELS.items() if k not in held}
    EXPLORER_MODELS = [m for m in EXPLORER_MODELS if m not in held]
    return held



# Recent literature: papers close to this site's subject, live from paper.stream's widget, which picks them by
# these terms and rates them; the Papers menu's "Paper stream" group links here and to paper.stream's destinations.
LITERATURE_WORDS = "time series foundation models, time series forecasting, zero-shot forecasting, probabilistic forecasting, forecast evaluation, pretrained forecasting models, online forecasting, conformal prediction, benchmark"


# Posts and threads about what this site measures, newest first: (date, title, author, venue, url, summary).
# Anyone's posts belong here; suggestions arrive as GitHub issues.
DISCUSSION = [
    ("December 2026", "Conformal Prediction is an Ultimately Unsound Gambit", "Peter Cotton", "LinkedIn",
     "https://lnkd.in/p/gbXnasv5",
     "Conformal wrappers on this site's leaderboard: on weekly economic data they help AutoARIMA and weaker "
     "models, and cost laplace and the top foundation models log score and CRPS. Coverage improves, at a cost "
     "elsewhere. A chess analogy: an opening with a great history that machines no longer choose."),
]


def discuss_page():
    items = "".join(
        f'<li style="margin:0 0 18px;"><a href="{u}"><b>{t}</b></a> <span class="muted small">{who}, {venue}, {d}</span>'
        f'<div>{s}</div></li>' for d, t, who, venue, u, s in DISCUSSION)
    body = f"""    <h1>Social</h1>
    <p class="lede">Posts and threads about what this site measures, by its authors and by others, newest first.</p>
    <p>The comment threads under these posts are where the results get argued about.</p>
    <ul style="list-style:none;padding:0;">{items}</ul>
    <p class="foot">Written a post or seen a thread that belongs here, for or against?
      <a href="https://github.com/microprediction/foundationalprediction/issues">Open an issue</a> with the link.</p>"""
    return page("Foundational prediction: social", body,
                "Posts and threads about time-series foundation model evaluation and the results on this site.")


def literature_page():
    body = f"""    <h1>Recent literature</h1>
    <p>Recent papers close to what this site measures: foundation models for time series, and how forecasts are
    evaluated. Chosen and rated by <a href="https://paper.stream/about/rankings/">paper.stream</a>, and refreshed as
    new papers arrive.</p>
    <div data-paperstream="{LITERATURE_WORDS}" data-n="10" data-days="90"></div>
    <script type="module" src="https://paper.stream/web/widget.js"></script>"""
    return page("Foundational prediction: recent literature", body,
                "Recent papers on time series foundation models and forecast evaluation, from paper.stream.")

def main():
    vs, cov, warm, mb, perf_meta, f3_meta = load()
    held = gate_by_coverage(vs)
    for arm, short in held.items():
        print(f"[build] held back (coverage below {MIN_SHARE:.0%}): {arm}: {', '.join(short)}")
    prov = provenance()
    specs = model_specs()
    global NAV
    i0 = NAV.index('<a href="./laplace.html">laplace</a>'); i1 = NAV.index('<a href="./laplacepp.html">granger</a>') + len('<a href="./laplacepp.html">granger</a>')
    NAV = NAV[:NAV.rfind("\n", 0, i0) + 1] + models_nav_block(specs) + NAV[i1:]
    if INTERVIEWS:                      # the Social menu lists interviews once one is published
        posts = '            <a href="./social.html">Posts and threads</a>\n'
        NAV = NAV.replace(posts, posts + '            <a href="./interviews.html">Interviews</a>\n')
    os.makedirs(OUT, exist_ok=True)
    shutil.copy(os.path.join(SKATERS, "docs", "academic.css"), os.path.join(OUT, "academic.css"))
    shutil.copy(os.path.join(SKATERS, "docs", "assets", "frontier3d.js"), os.path.join(OUT, "frontier3d.js"))
    import explorer
    shown = {x["id"] for x in FP_STRATA}
    written = explorer.export(BENCH, OUT, EXPLORER_MODELS, aliases={"learned(e2)": LAPLACEPP_RUNS}, strata=shown, refs=EXPLORER_REFS)
    horizons = horizon_options()
    for h in horizons:                  # the Horizon menu's data: same strata, lead-weighted scores
        explorer.export(BENCH, OUT, EXPLORER_MODELS, suffix=f"_hw_{h['key']}", strata=shown, refs=EXPLORER_REFS)
    pages = {"laplace": "laplace.html", "learned(e2)": "laplacepp.html"}
    for spec in specs:
        for a, _lab in spec["arms"]:
            pages.setdefault(a, f"model-{spec['slug']}.html")
    # rows the model pages do not list link to their family's page: a further size goes to
    # the page of the arm it shares a licence with, a conformal wrapper to its base model's page
    like = {a: base for a, _n, base, _u in SIZE_VARIANTS}
    like.update({"TS-ICL-v2(q99)": "TS-ICL(q99)"})
    for m in EXPLORER_MODELS:
        if m not in pages:
            base = m.split("+")[0] if "+" in m else m
            base = like.get(base, base)
            if base in pages:
                pages[m] = pages[base]
    open(os.path.join(OUT, "index.html"), "w").write(leaderboard(prov, written, pages, horizons))
    open(os.path.join(OUT, "frontier.html"), "w").write(frontier_page(prov))
    perf = json.load(open(os.path.join(BENCH, "perf_results.json")))
    f3 = json.load(open(os.path.join(BENCH, "frontier3d.json")))
    open(os.path.join(OUT, "speed.html"), "w").write(speed_page(prov, perf, perf.get("meta", {})))
    open(os.path.join(OUT, "size.html"), "w").write(size_page(prov, f3, {s["slug"] for s in specs}))
    open(os.path.join(OUT, "methodology.html"), "w").write(methodology(prov))
    open(os.path.join(OUT, "not-evaluated.html"), "w").write(not_evaluated_page())
    open(os.path.join(OUT, "fine-tunes.html"), "w").write(finetunes_page())
    import horizon_weights as hw
    open(os.path.join(OUT, "horizon-weights.html"), "w").write(page(
        "Horizon weights", hw.page_body(),
        "How much each forecast lead matters to a trader who pays a proportional cost to trade, by set-up.",
        extra_css=hw.HW_CSS))
    open(os.path.join(os.path.dirname(OUT), "NOT_EVALUATED.md"), "w").write(not_evaluated_md())
    open(os.path.join(OUT, "laplace.html"), "w").write(laplace_page(prov, perf))
    open(os.path.join(OUT, "laplacepp.html"), "w").write(laplacepp_page(prov))
    perf_by = {(r["model"], r["regime"]): r["ms"] for r in perf["rows"]}
    for spec in specs:
        open(os.path.join(OUT, f"model-{spec['slug']}.html"), "w").write(model_page(spec, prov, perf_by, mb, sizes(f3)))
    # gift.html (the GIFT-Eval reconciliation) is not built until the reconciliation exists
    open(os.path.join(OUT, "other-benchmarks.html"), "w").write(other_benchmarks())
    open(os.path.join(OUT, "reproduction.html"), "w").write(reproduction_page(prov))
    if INTERVIEWS:
        open(os.path.join(OUT, "interviews.html"), "w").write(interviews_page())
        for slug, name, affil, date, _ in INTERVIEWS:
            open(os.path.join(OUT, f"interview-{slug}.html"), "w").write(interview_page(slug, name, affil, date))
    open(os.path.join(OUT, "papers.html"), "w").write(papers_page(prov))
    open(os.path.join(OUT, "bibliography.html"), "w").write(bibliography_page(prov, specs))
    open(os.path.join(OUT, "literature.html"), "w").write(literature_page())
    open(os.path.join(OUT, "social.html"), "w").write(discuss_page())
    open(os.path.join(OUT, ".nojekyll"), "w").write("")
    json.dump(prov, open(os.path.join(OUT, "provenance.json"), "w"), indent=1)
    print(f"[build] docs/ written from skaters {prov['skaters_commit']}")


if __name__ == "__main__":
    main()
