"""How much each forecast lead matters to a trader who pays to trade.

One definition, from the trader's optimal policy.

The trader has quadratic risk aversion and pays a proportional cost c per unit
traded. The one-step expected return p is an AR(1) with a given half-life.
Units: the standard deviation of p is 1 (so c is in multiples of alpha, the
typical expected return per interval) and risk aversion is 1. Each step the
trader sees p, pays c|dx| to move the position x, and earns x p - x^2/2.

Let M(x, p) be the marginal value of arriving with position x. Then

    G(x, p) = p - x + E[ M(x, p') | p ],        M = clip(G, -c, c),

and the optimal policy is a no-trade band: hold while -c < G < c, otherwise
trade to the edge where G = +c (buy) or G = -c (sell).

Unrolled at a band edge, G is the sum of (p_j - x) over the steps until the
position next leaves the band, plus the cost paid there. So a change in the
expected return at lead j moves today's trade in proportion to P(tau >= j),
where tau is the time to the next trade:

    w_j = P(tau >= j) / E[tau].

The weights fall with the lead, and w_1 = 1/E[tau] is the share of periods in
which the trader trades. With no cost the trader trades every period and lead 1
has all the weight. If the forecast were known with certainty an entering trade
would be held a fixed H periods (a flat block of weights, Isichenko 2021,
arXiv:2110.15239); if a fixed share of the position turned over each period the
weights would be geometric (the quadratic-cost model of Garleanu and Pedersen
2013). Related: de Lataillade, Deremble, Potters and Bouchaud 2012,
arXiv:1203.5957, for the band policy with a predictor.

The numbers on the page are computed by write_data() (numpy needed) into
horizon_weights_data.json, which page_body() reads, so the site build needs
only the standard library.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "horizon_weights_data.json")

# (label, one-way cost in bps, per-interval volatility in percent, information coefficient,
#  signal half-life in intervals, interval)
# Illustrative assumptions, not measurements. alpha = IC * sigma per interval.
PRESETS = [
    ("Frictionless, any interval", 0.0, 1.0, 0.02, 5.0, "interval"),
    ("Daily index futures, 1 bp", 1.0, 1.0, 0.02, 5.0, "day"),
    ("Weekly FX, 2 bp", 2.0, 1.4, 0.03, 8.0, "week"),
    ("Monthly asset allocation, 10 bp", 10.0, 4.0, 0.05, 6.0, "month"),
    ("Daily US large-cap equity, 5 bp", 5.0, 1.5, 0.02, 10.0, "day"),
    ("Daily equity, 30 bp", 30.0, 2.0, 0.02, 20.0, "day"),
    ("Hourly crypto (taker), 10 bp", 10.0, 0.6, 0.02, 24.0, "hour"),
]
N_LEADS = 200


def decay(half_life):
    """Per-interval decay phi of the signal: phi^half_life = 1/2."""
    return 0.5 ** (1.0 / half_life)


def optimal_band(c, phi, nx=241, npg=121, xmax=5.0, pmax=4.5, max_iter=20000, tol=1e-6):
    """Grid of p, and the buy edge lo(p) and sell edge hi(p) of the optimal no-trade band."""
    import math
    import numpy as np
    p = np.linspace(-pmax, pmax, npg)
    x = np.linspace(-xmax, xmax, nx)
    step = p[1] - p[0]
    sd = math.sqrt(1.0 - phi * phi)
    cdf = np.vectorize(lambda z: 0.5 * (1.0 + math.erf(z / math.sqrt(2.0))))
    up = cdf((p[None, :] + step / 2 - phi * p[:, None]) / sd)
    dn = cdf((p[None, :] - step / 2 - phi * p[:, None]) / sd)
    P = up - dn                                              # P[i, k] = Prob(p' in cell k | p_i)
    P[:, 0] = up[:, 0]
    P[:, -1] = 1.0 - dn[:, -1]
    M = np.zeros((nx, npg))
    for _ in range(max_iter):
        G = p[None, :] - x[:, None] + M @ P.T
        Mn = np.clip(G, -c, c)
        if np.max(np.abs(Mn - M)) < tol:
            M = Mn
            break
        M = Mn
    G = p[None, :] - x[:, None] + M @ P.T                    # decreasing in x for each p

    def cross(target):
        i = np.clip((G > target).sum(axis=0), 1, nx - 1)     # first grid point with G <= target
        k = np.arange(npg)
        g0, g1 = G[i - 1, k], G[i, k]
        return x[i - 1] + (g0 - target) / (g0 - g1) * (x[i] - x[i - 1])
    return p, cross(c), cross(-c)


def trade_weights(c_bps, sigma_pct, ic, half_life, n=N_LEADS, T=600000, seed=0):
    """(weights w_1..w_n, share of periods with a trade, mean lead, net value as a share of the
    no-cost value) under the optimal policy. Net value 1.0 means costs take nothing."""
    import numpy as np
    alpha = ic * sigma_pct * 100.0
    phi = decay(half_life)
    c = c_bps / alpha
    pg, lo, hi = optimal_band(c, phi)
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(T) * (1.0 - phi * phi) ** 0.5
    p = np.empty(T)
    p[0] = rng.standard_normal()
    for t in range(1, T):
        p[t] = phi * p[t - 1] + e[t]
    lo_t, hi_t = np.interp(p, pg, lo), np.interp(p, pg, hi)
    x = np.empty(T)
    prev = 0.0
    for t in range(T):
        prev = min(max(prev, lo_t[t]), hi_t[t])
        x[t] = prev
    dx = np.abs(np.diff(np.concatenate([[0.0], x])))
    burn = 5000
    trade_t = np.nonzero(dx[burn:] > 1e-12)[0]
    tau = np.diff(trade_t)                                   # steps from each trade to the next
    if len(tau) == 0:
        return [0.0] * n, 0.0, float("nan"), 0.0
    counts = np.bincount(np.minimum(tau, n + 1), minlength=n + 2)
    surv = counts[::-1].cumsum()[::-1]                       # surv[j] = number of spells with tau >= j
    w = (surv[1:n + 1] / tau.sum()).tolist()
    net = 2.0 * (x * p - 0.5 * x * x - c * dx)[burn:].mean()
    mean_lead = float((tau * (tau + 1) / 2.0).sum() / tau.sum())
    return w, float(len(tau) / tau.sum()), mean_lead, float(net)


def check():
    """Limits with known answers. Run by write_data()."""
    import numpy as np
    # no cost: the band is the cost-free position p itself, a trade every step, all weight on lead 1
    pg, lo, hi = optimal_band(0.0, 0.5)
    assert np.max(np.abs(lo - pg)) < 1e-9 and np.max(np.abs(hi - pg)) < 1e-9
    w, freq, mean_lead, net = trade_weights(0.0, 1.0, 0.02, 5.0, n=5, T=60000)
    assert abs(w[0] - 1.0) < 1e-12 and sum(w[1:]) == 0.0 and abs(freq - 1.0) < 1e-12 and abs(mean_lead - 1.0) < 1e-12
    assert abs(net - 1.0) < 0.03                              # the no-cost value, up to sampling
    # any cost: the band has width, weights fall with the lead, lead 1 is the share of periods with a trade
    pg, lo, hi = optimal_band(1.0, decay(10.0))
    assert np.all(hi - lo > 0)
    w, freq, _, net = trade_weights(5.0, 1.5, 0.02, 10.0, n=400, T=60000)
    assert all(a >= b - 1e-15 for a, b in zip(w, w[1:])) and abs(w[0] - freq) < 1e-12 and sum(w) <= 1.0 + 1e-9
    assert 0.0 < net < 1.0


def check_survival_identity(c=1.5, half_life=8.0, leads=(1, 2, 3, 5, 8, 13), i0=(45, 60, 80), eps=1e-3,
                            nx=481, npg=121):
    """The weights formula against a direct perturbation, with no sampling.

    Shift the expected return at one lead J by eps (for every path), re-solve the
    dynamic programme backward from the stationary solution, and measure how far
    the buy edge at today's state moves. The formula says the move is
    eps * P(tau >= J) / E[tau], with tau the time until the level first leaves the
    no-trade band, computed here by propagating the state chain with killing.
    Returns rows (p0, J, measured, predicted).
    """
    import math
    import numpy as np
    phi = decay(half_life)
    p = np.linspace(-4.5, 4.5, npg)
    x = np.linspace(-5.0, 5.0, nx)
    step = p[1] - p[0]
    sd = math.sqrt(1.0 - phi * phi)
    cdf = np.vectorize(lambda z: 0.5 * (1.0 + math.erf(z / math.sqrt(2.0))))
    up = cdf((p[None, :] + step / 2 - phi * p[:, None]) / sd)
    dn = cdf((p[None, :] - step / 2 - phi * p[:, None]) / sd)
    P = up - dn
    P[:, 0] = up[:, 0]
    P[:, -1] = 1.0 - dn[:, -1]
    M = np.zeros((nx, npg))
    for _ in range(40000):
        Mn = np.clip(p[None, :] - x[:, None] + M @ P.T, -c, c)
        if np.max(np.abs(Mn - M)) < 1e-10:
            M = Mn
            break
        M = Mn
    G = p[None, :] - x[:, None] + M @ P.T

    def edge(Gm, k, target):                                   # x with Gm(x, p_k) = target
        col = Gm[:, k]
        i = int(np.clip((col > target).sum(), 1, nx - 1))
        return x[i - 1] + (col[i - 1] - target) / (col[i - 1] - col[i]) * (x[i] - x[i - 1])

    def G_perturbed(J, e):                                     # shift the lead-J expected return by e
        Mk = M
        for lead in range(max(leads) + 2, 0, -1):
            Gk = p[None, :] - x[:, None] + (e if lead == J else 0.0) + Mk @ P.T
            Mk = np.clip(Gk, -c, c)
        return Gk

    rows = []
    for k in i0:
        x0 = edge(G, k, c)                                     # today's buy edge at p_k
        i = int(np.clip(np.searchsorted(x, x0), 1, nx - 1))
        a = (x0 - x[i - 1]) / (x[i] - x[i - 1])
        g = (1 - a) * G[i - 1, :] + a * G[i, :]                # G(x0, p) across states
        inside = (np.abs(g) < c).astype(float)                 # the level is strictly inside the band
        dist = np.zeros(npg)
        dist[k] = 1.0
        surv = [1.0]                                           # P(tau >= 1) = 1
        for _ in range(5000):
            dist = (dist @ P) * inside
            surv.append(float(dist.sum()))
            if surv[-1] < 1e-12:
                break
        etau = sum(surv)
        for J in leads:
            measured = (edge(G_perturbed(J, eps), k, c) - edge(G_perturbed(J, -eps), k, c)) / (2 * eps)
            rows.append((float(p[k]), J, float(measured), surv[J - 1] / etau))
    return rows


def write_data():
    """Compute the weights for every preset and write horizon_weights_data.json."""
    check()
    rows = []
    for label, c, s, ic, hl, unit in PRESETS:
        w, freq, mean_lead, net = trade_weights(c, s, ic, hl)
        cum, n95 = 0.0, len(w)
        for j, v in enumerate(w):
            cum += v
            if cum >= 0.95:
                n95 = j + 1
                break
        rows.append(dict(label=label, c=c, sigma=s, ic=ic, hl=hl, unit=unit, alpha=ic * s * 100.0,
                         w=[round(v, 5) for v in w[:max(12, min(n95 + 3, 80))]],
                         w1=w[0], m5=sum(w[:5]), m20=sum(w[:20]), n95=n95, mean=mean_lead, net=net))
    json.dump(dict(steps=600000, seed=0, presets=rows), open(DATA, "w"), indent=1)
    return rows


def page_body():
    rows = json.load(open(DATA))["presets"]
    trs = "".join(
        f'<tr><td>{x["label"]}</td><td class="num">{x["c"]:g}</td><td class="num">{x["sigma"]:g}%</td>'
        f'<td class="num">{x["ic"]:g}</td><td class="num">{x["alpha"]:.1f}</td>'
        f'<td class="num">{x["hl"]:g} {x["unit"]}s</td>'
        f'<td class="num"><b>{x["w1"]:.0%}</b></td><td class="num">{x["m5"]:.0%}</td><td class="num">{x["m20"]:.0%}</td>'
        f'<td class="num">{x["mean"]:.1f} {x["unit"]}s</td></tr>'
        for x in rows)
    presets_js = json.dumps([dict(label=x["label"], unit=x["unit"], w=x["w"], w1=x["w1"], m5=x["m5"],
                                  mean=x["mean"], c=x["c"], alpha=x["alpha"], hl=x["hl"]) for x in rows])
    return f"""
    <h1>Horizon weights</h1>
    <p class="lede">How much each forecast lead matters to a trader who pays to trade.</p>
    <p>A frictionless log-optimal trader uses only the next interval's predictive distribution, which is why the
      <a href="index.html">leaderboard</a> scores one step ahead (<a href="horizon-note.pdf">note</a>). With trading
      costs, later leads enter today's trade. The chart shows by how much, for a few common set-ups.</p>

    <div class="picker hw-picker">
      <label class="lab" for="hw-preset">Set-up</label><select id="hw-preset"></select>
    </div>
    <p id="hw-summary" class="pick"></p>
    <div id="hw-chart" class="hw-chart" role="img" aria-label="Weight on each forecast lead"></div>
    <p class="small muted">Bars: the weight on each lead. Grey rectangle: GIFT-Eval's weights, equal on every lead of its
      short-term prediction length for the set-up's frequency (48 hourly, 30 daily, 8 weekly, 12 monthly; ten and fifteen
      times longer in its medium and long terms). Hover a bar for its value.</p>

    <h2>Presets</h2>
    <table class="lb"><thead><tr><th>set-up</th><th class="num">cost (bp)</th><th class="num">vol</th><th class="num">IC</th>
      <th class="num" title="typical expected return per interval, IC times volatility">alpha (bp)</th>
      <th class="num" title="time for the expected return to halve">half-life</th>
      <th class="num" title="also the share of periods in which the trader trades">lead 1</th>
      <th class="num">leads 1&ndash;5</th><th class="num">leads 1&ndash;20</th><th class="num">mean lead</th></tr></thead>
      <tbody>{trs}</tbody></table>
    <p class="small muted">The cost, volatility, IC and half-life columns are illustrative assumptions, not measurements.</p>

    <h2>Where the weights come from</h2>
    <p>The trader has quadratic risk aversion and pays a proportional cost on every trade, as a spread or a fee is.
      The expected return for the next interval moves around and decays with the half-life shown. The best policy is a
      no-trade band: hold the position while it is inside the band, and trade to the nearest edge when it is not.</p>
    <p>An extra unit held today earns the expected return of each later interval for as long as the position is left
      alone. Once the trader trades again, the value of that unit is set by the cost and no longer by the forecast.
      So the forecast for lead <i>j</i> matters to today's trade in proportion to the chance that no trade has happened
      by then:</p>
    <p style="text-align:center"><i>w<sub>j</sub></i> = P(no trade before lead <i>j</i>) / (mean time between trades).</p>
    <p>Two things follow. The weights can only fall as the lead grows, so lead 1 always carries the most. And the
      weight on lead 1 is the share of periods in which the trader trades. With no cost the trader trades every
      period and lead 1 has all the weight. As costs rise the trader trades less often and the weight spreads to later
      leads.</p>
    <p>The band is computed from the trader's dynamic programme and the times between trades from 600,000 simulated
      periods under that policy.</p>

    <h2>What the weights are not</h2>
    <ul>
      <li>They are for one signal with one half-life, a proportional cost and quadratic risk. Market impact, which
        grows faster than the trade size, would spread the weights further out.</li>
      <li>They describe how today's trade responds to expected returns. How much a lead matters for ranking
        forecasters also depends on how much of that lead can be forecast at all.</li>
      <li>Lead <i>j</i> means the return over the single interval <i>j</i> steps ahead. A pooled benchmark scores the
        level at step <i>j</i>, which bundles every interval up to <i>j</i>.</li>
    </ul>
    <script>window.HW_PRESETS = {presets_js};</script>
    <script>{HW_JS}</script>
"""


HW_CSS = """
    .hw-picker { display:grid; grid-template-columns:max-content 1fr; gap:6px 12px; align-items:center; max-width:520px; }
    .hw-picker select { max-width:300px; }
    .hw-chart { position:relative; margin:8px 0 4px; }
    .hw-chart svg { display:block; width:100%; height:auto; }
    .hw-tip { position:absolute; pointer-events:none; background:var(--panel); border:1px solid var(--border);
              border-radius:4px; padding:3px 7px; font-size:.8rem; color:var(--text); display:none; white-space:nowrap; }
"""

HW_JS = r"""
(function () {
  var P = window.HW_PRESETS, sel = document.getElementById('hw-preset');
  P.forEach(function (p, i) { var o = document.createElement('option'); o.value = i; o.textContent = p.label; sel.appendChild(o); });
  function pct(x) { return (100 * x).toFixed(x < 0.1 ? 1 : 0) + '%'; }
  function draw(i) {
    var p = P[i], w = p.w, n = w.length, unit = p.unit;
    document.getElementById('hw-summary').innerHTML = 'Cost ' + p.c + ' bp against a typical expected return of ' +
      p.alpha.toFixed(1) + ' bp per ' + unit + ', halving every ' + p.hl + ' ' + unit + 's. Lead 1 carries <b>' + pct(p.w1) +
      '</b> of the weight and leads 1&ndash;5 carry ' + pct(p.m5) + '. Mean lead <b>' + p.mean.toFixed(1) + ' ' + unit + 's</b>.';
    // GIFT-Eval scores leads 1..G equally; G is its short-term prediction length for the
    // setting's frequency (PRED_LENGTH_MAP in gift-eval's data.py: H 48, D 30, W 8, M 12).
    var G = {hour: 48, day: 30, week: 8, month: 12}[unit] || 48;
    var W = 640, H = 236, L = 40, B = 44, T = 8, R = 8, pw = (W - L - R) / n, ymax = Math.max(w[0], 1 / G) * 1.1;
    var y = function (v) { return T + (H - T - B) * (1 - v / ymax); };
    var svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" xmlns="http://www.w3.org/2000/svg">';
    [0, 0.25, 0.5, 0.75, 1].forEach(function (f) { var v = f * ymax / 1.1, yy = y(v);
      svg += '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + yy + '" y2="' + yy + '" stroke="#e8e8e8"/>' +
             '<text x="' + (L - 6) + '" y="' + (yy + 4) + '" text-anchor="end" font-size="11" fill="#5a5a5a">' + pct(v) + '</text>'; });
    var gy = y(1 / G), gx = L + Math.min(G, n) * pw;
    svg += '<rect x="' + L + '" y="' + gy + '" width="' + (gx - L) + '" height="' + ((H - B) - gy) + '" fill="#9a9a9a" fill-opacity="0.22" stroke="#7a7a7a" stroke-dasharray="5 4"/>';
    svg += '<text x="' + (gx - 6) + '" y="' + (gy - 5) + '" text-anchor="end" font-size="11" fill="#5a5a5a">GIFT-Eval: ' + pct(1 / G) +
           ' on each of ' + G + ' leads' + (G > n ? ' (shown to ' + n + ')' : '') + '</text>';
    for (var k = 0; k < n; k++) {
      var x = L + k * pw + 1, bw = Math.max(1, pw - 2), y0 = y(w[k]), h = Math.max(0, (H - B) - y0);
      svg += '<rect class="hwb" x="' + x + '" y="' + y0 + '" width="' + bw + '" height="' + h + '" rx="' + Math.min(4, bw / 2) + '" fill="#4a3aff"/>';
      svg += '<rect class="hwh" data-i="' + k + '" x="' + (L + k * pw) + '" y="' + T + '" width="' + pw + '" height="' + (H - T - B) + '" fill="transparent"/>';
      if (k === 0 || (k + 1) % Math.ceil(n / 12) === 0) svg += '<text x="' + (x + bw / 2) + '" y="' + (H - B + 16) + '" text-anchor="middle" font-size="11" fill="#5a5a5a">' + (k + 1) + '</text>';
    }
    svg += '<text x="' + (W - R) + '" y="' + (H - 2) + '" text-anchor="end" font-size="11" fill="#5a5a5a">lead (' + unit + 's ahead)</text></svg>';
    var box = document.getElementById('hw-chart'); box.innerHTML = svg + '<div class="hw-tip"></div>';
    var tip = box.querySelector('.hw-tip');
    box.querySelectorAll('.hwh').forEach(function (el) {
      el.addEventListener('mousemove', function (e) { var k = +el.getAttribute('data-i'), rb = box.getBoundingClientRect();
        tip.style.display = 'block'; tip.textContent = 'lead ' + (k + 1) + ': ' + pct(w[k]);
        tip.style.left = (e.clientX - rb.left + 12) + 'px'; tip.style.top = (e.clientY - rb.top - 28) + 'px'; });
      el.addEventListener('mouseleave', function () { tip.style.display = 'none'; });
    });
  }
  sel.addEventListener('change', function () { draw(+sel.value); });
  var start = Math.min(4, P.length - 1); sel.value = start; draw(start);
})();
"""
