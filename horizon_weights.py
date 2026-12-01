"""Which forecast leads matter to a trader who pays a proportional cost to trade.

Model (Isichenko 2021, "Costly Trading", arXiv:2110.15239; discrete form here).
A trader with quadratic risk aversion kappa pays c per unit traded and holds
x_j over interval j, with expected returns f_j known today. He maximises

    sum_j [ f_j x_j - (kappa/2) x_j^2 - c |x_j - x_{j-1}| ].

Writing m_j = f_j / kappa for the cost-free position at lead j, this is

    minimise  (1/2) sum_j (x_j - m_j)^2 + (c/kappa) sum_j |x_j - x_{j-1}|,

a one-dimensional total-variation problem, whose solution is piecewise constant.
For a signal that decays, f_j = s * phi^(j-1) with s > 0:

  Entering (position below the plateau). Trade today to a plateau p and hold it
  over leads 1..H, where sum_{j<=H} (m_j - p) = 2c/kappa and m_{H+1} <= p < m_H:
  the return earned on the plateau above its marginal lead pays the round trip.
  With G(H) = (1 - phi^H)/(1 - phi) - H phi^H this is

      H = min{ H >= 1 : G(H) >= 2c/s },

  and there is no entry when 2c/s >= 1/(1 - phi): the whole forecastable move
  s/(1 - phi) does not cover a round trip. The plateau is the mean of m_1..m_H
  less a constant, so today's trade puts weight 1/H on each of leads 1..H.

  Exiting (position above the cost-free target). A path that only falls costs
  the same whatever its shape, so the position follows m_j down: today's trade
  depends on lead 1 alone.

  Between the two: no trade.

So the weights depend on the cost through 2c/s, on how fast the signal decays,
and on whether the trade adds or reduces. As c -> 0, H -> 1 and every trade
depends on lead 1 alone.

This is the known-forecast solution. With a forecast that is revised, waiting
has option value: the no-trade band widens (width ~ c^(1/3) rather than c^(1/2);
de Lataillade et al. 2012, arXiv:1203.5957) and exits are delayed too.

The quadratic-cost weights of Garleanu and Pedersen (2013), z(1-z)^(j-1) with
mean lead 1 + 2c/alpha under our earlier calibration, are kept for comparison.
"""
import json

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
    ("Daily equity, 30 bp, fast signal", 30.0, 2.0, 0.02, 5.0, "day"),
    ("Hourly crypto (taker), 10 bp", 10.0, 0.6, 0.02, 24.0, "hour"),
]
N_MAX = 2000        # longest plateau searched


def ratio(c_bps, sigma_pct, ic):
    """2c/alpha with alpha = IC * sigma (both per interval, in bps)."""
    alpha_bps = ic * sigma_pct * 100.0
    return 2.0 * c_bps / alpha_bps


def decay(half_life):
    """Per-interval decay phi of the signal: phi^half_life = 1/2."""
    return 0.5 ** (1.0 / half_life)


def G(h, phi):
    """Return earned on a plateau of h leads above its marginal lead, per unit of s."""
    return (1.0 - phi ** h) / (1.0 - phi) - h * phi ** h


def plateau(r, phi):
    """Length H of the entry plateau for 2c/s = r, or None when there is no entry."""
    if r >= 1.0 / (1.0 - phi):
        return None
    for h in range(1, N_MAX + 1):
        if G(h, phi) >= r:
            return h
    return N_MAX


def entry_weights(h, n):
    """Weight of each lead in an entering trade: 1/H on leads 1..H."""
    return [1.0 / h if j <= h else 0.0 for j in range(1, n + 1)]


def combined_weights(h, n):
    """Half the volume enters (flat over the plateau), half exits (lead 1)."""
    w = [0.5 * x for x in entry_weights(h, n)]
    w[0] += 0.5
    return w


def weights(r, n):
    """Quadratic-cost comparison: w_j = z(1-z)^(j-1), j = 1..n, with 1 - z = r/(1+r)."""
    q = r / (1.0 + r)
    return [(1.0 - q) * q ** (j - 1) for j in range(1, n + 1)]


def _row(label, c, s, ic, hl, unit):
    r = ratio(c, s, ic)
    phi = decay(hl)
    alpha = ic * s * 100.0
    h1, h2 = plateau(r, phi), plateau(r / 2.0, phi)
    return dict(label=label, c=c, sigma=s, ic=ic, hl=hl, unit=unit, alpha=alpha,
                total=alpha / (1.0 - phi), trip=2.0 * c, h1=h1, h2=h2,
                w1=None if h1 is None else combined_weights(h1, h1)[0], gp1=weights(r, 1)[0])


def _selfcheck():
    # c -> 0: the plateau is one lead, so every trade depends on lead 1 alone
    assert plateau(0.0, decay(5.0)) == 1 and combined_weights(1, 3) == [1.0, 0.0, 0.0]
    # phi = 1/2: G(1) = 1/2, G(2) = 1.5 - 2/4 = 1, so 2c/s = 1 gives H = 2 and 2c/s = 0.4 gives H = 1
    assert G(1, 0.5) == 0.5 and G(2, 0.5) == 1.0
    assert plateau(1.0, 0.5) == 2 and plateau(0.4, 0.5) == 1
    # the whole forecastable move is s/(1 - phi) = 2s: no entry once a round trip costs that much
    assert plateau(2.0, 0.5) is None and plateau(1.99, 0.5) is not None
    # plateau condition by hand, phi = 1/2, H = 2: m = (1, 1/2), marginal lead m_3 = 1/4,
    # sum_{j<=2} (m_j - 1/4) = 3/4 + 1/4 = 1 = G(2)
    assert abs((1 - 0.25) + (0.5 - 0.25) - G(2, 0.5)) < 1e-15
    for h in (1, 2, 7, 50):
        assert abs(sum(entry_weights(h, 60)) - 1.0) < 1e-12 and abs(sum(combined_weights(h, 60)) - 1.0) < 1e-12


_selfcheck()


# ---------------------------------------------------------------------------
# What skill at each lead is worth when the forecast is revised (simulation).
#
# The weights above take the forecast as known. This measures the value of
# knowing more leads when it is not. The expected return s_t is an AR(1) with
# the preset's half-life and standard deviation alpha. Traders differ only in
# information:
#   L = 0      sees s_t and extrapolates:        f_j = phi^j s_t
#   L >= 1     also sees s_{t+1..t+L} exactly:   f_j = s_{t+j} (j <= L), then decays from s_{t+L}
#   only k     sees s_t and s_{t+k} alone; nearer leads by the AR(1) bridge between them
# Each step every trader solves the proportional-cost problem above for the
# forecast path he holds and makes its first trade (re-planning every step).
# Units: kappa = 1, so the cost-free position at lead j is f_j and net value
# per step is x s' - x^2/2 - c|dx|. The benchmark is alpha^2/2, the value of
# knowing the next step with no cost.
#
# The first trade is exact: with V_j the value of leads j.. as a function of the
# incoming position, V_j' = clip(G_j', -c, c) and G_j'(x) = (x - f_j) + V_{j+1}'(x),
# so the position is the previous one clamped to [lo, hi] with G_1'(lo) = -c and
# G_1'(hi) = +c. The functions are carried on a grid of positions.
# ---------------------------------------------------------------------------

def _band_edges(F, c, grid):
    """(lo, hi) of today's no-trade band for each forecast path in F (rows; columns are leads 1..N)."""
    import numpy as np
    X = grid[None, :]
    # Beyond the last lead the forecast is zero for good, so whatever is held is sold: V' = c sign(x).
    # Without this a finite horizon lets the trader enter without ever paying to leave.
    mu = np.repeat(c * np.sign(X), F.shape[0], axis=0)
    for j in range(F.shape[1] - 1, 0, -1):
        mu = np.clip(X - F[:, j:j + 1] + mu, -c, c)
    g = X - F[:, 0:1] + mu                                    # increasing in x, slope >= 1

    def cross(target):
        i = np.clip((g < target).sum(axis=1), 1, grid.size - 1)
        r = np.arange(g.shape[0])
        g0, g1 = g[r, i - 1], g[r, i]
        return grid[i - 1] + (target - g0) / (g1 - g0) * (grid[i] - grid[i - 1])
    return cross(-c), cross(c)


def _check_band():
    # phi = 1/2, s = 1, 2c = 1: the closed form gives H = 2 and plateau (1 + 1/2 - 1)/2 = 1/4;
    # the exit edge is the cost-free position at lead 1, which is 1.
    import numpy as np
    F = np.array([[0.5 ** j for j in range(40)]])
    lo, hi = _band_edges(F, 0.5, np.linspace(-3.0, 3.0, 2401))
    assert abs(lo[0] - 0.25) < 1e-3 and abs(hi[0] - 1.0) < 1e-3, (lo, hi)
    # no cost: the band collapses onto the cost-free position at lead 1
    lo, hi = _band_edges(F, 0.0, np.linspace(-3.0, 3.0, 2401))
    assert abs(lo[0] - 1.0) < 1e-3 and abs(hi[0] - 1.0) < 1e-3, (lo, hi)
    # a whole move of 2 against a round trip of 2.2: no entry, so the entry edge is at or below zero
    lo, hi = _band_edges(F, 1.1, np.linspace(-3.0, 3.0, 2401))
    assert lo[0] <= 3e-3, lo                               # zero to within one grid step


def lead_value(c_bps, sigma_pct, ic, half_life, known=(0, 1, 2, 3, 5, 10), only=(2, 3, 5), T=120000, seed=0):
    """Net value per step, as a share of alpha^2/2, for traders who know different leads.

    Returns rows (name, net, gross, cost, turnover, standard error of net), all but turnover as
    shares of alpha^2/2; turnover is mean |trade| in units of alpha.
    """
    import numpy as np
    _check_band()
    alpha = ic * sigma_pct * 100.0
    phi = decay(half_life)
    c = c_bps / alpha                                          # everything in units of alpha
    pad = max(max(known), max(only) if only else 0) + 2
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(T + pad) * (1.0 - phi * phi) ** 0.5
    s = np.empty(T + pad)
    s[0] = rng.standard_normal()
    for t in range(1, T + pad):
        s[t] = phi * s[t - 1] + e[t]
    N = int(min(300, max(24, 7 * half_life))) + pad
    grid = np.linspace(-7.0, 7.0, 561)
    tt = np.arange(T)
    lead = np.arange(1, N + 1)

    def paths(kind, k):
        F = np.empty((T, N))
        if kind == "known":
            for j in range(1, N + 1):
                F[:, j - 1] = s[tt + j] if j <= k else s[tt + k] * phi ** (j - k)
        else:                                                  # sees s_t and s_{t+k} only
            for j in range(1, N + 1):
                if j < k:
                    a = phi ** j * (1 - phi ** (2 * (k - j))) / (1 - phi ** (2 * k))
                    b = phi ** (k - j) * (1 - phi ** (2 * j)) / (1 - phi ** (2 * k))
                    F[:, j - 1] = a * s[tt] + b * s[tt + k]
                else:
                    F[:, j - 1] = s[tt + k] * phi ** (j - k)
        return F

    out = []
    for kind, k in [("known", k) for k in known] + [("only", k) for k in only]:
        F = paths(kind, k)
        lo = np.empty(T); hi = np.empty(T)
        for a in range(0, T, 4000):
            lo[a:a + 4000], hi[a:a + 4000] = _band_edges(F[a:a + 4000], c, grid)
        x = np.empty(T); prev = 0.0
        for t in range(T):
            prev = min(max(prev, lo[t]), hi[t])
            x[t] = prev
        dx = np.abs(np.diff(np.concatenate([[0.0], x])))
        gross, risk, cost = x * s[tt + 1], 0.5 * x * x, c * dx
        net = gross - risk - cost
        burn = min(2000, T // 10)
        b = net[burn:][: (T - burn) // 20 * 20].reshape(20, -1).mean(axis=1)
        name = ("extrapolates only" if k == 0 else f"knows leads 1-{k}" if k > 1 else "knows lead 1") \
            if kind == "known" else f"knows lead {k} only"
        out.append((name, 2 * net[burn:].mean(), 2 * (gross - risk)[burn:].mean(), 2 * cost[burn:].mean(),
                    dx[burn:].mean(), 2 * b.std(ddof=1) / 20 ** 0.5))
    return out


def _leads(h, unit):
    return "no entry" if h is None else f"{h} {unit}{'s' if h != 1 else ''}"


def page_body():
    rows = [_row(*p) for p in PRESETS]
    trs = "".join(
        f'<tr><td>{x["label"]}</td><td class="num">{x["c"]:g}</td><td class="num">{x["sigma"]:g}%</td>'
        f'<td class="num">{x["ic"]:g}</td><td class="num">{x["alpha"]:.1f}</td>'
        f'<td class="num">{x["hl"]:g} {x["unit"]}s</td>'
        f'<td class="num">{x["total"]:.0f} / {x["trip"]:.0f}</td>'
        f'<td class="num">{_leads(x["h1"], x["unit"])}</td><td class="num">{_leads(x["h2"], x["unit"])}</td>'
        f'<td class="num">{"&ndash;" if x["w1"] is None else format(x["w1"], ".0%")}</td>'
        f'<td class="num">{x["gp1"]:.0%}</td></tr>'
        for x in rows)
    presets_js = json.dumps([dict(label=p[0], c=p[1], sigma=p[2], ic=p[3], hl=p[4], unit=p[5]) for p in PRESETS])
    return f"""
    <h1>Horizon weights</h1>
    <p class="lede">Which forecast leads matter to a trader who pays to trade, approximately.</p>
    <p>A frictionless log-optimal trader uses only the next interval's predictive distribution, which is why the
      <a href="index.html">leaderboard</a> scores one step ahead (<a href="horizon-note.pdf">note</a>). With trading costs,
      later leads enter today's trade. This page works out which ones for a proportional cost: a fixed number of basis
      points per unit traded, as a spread or a fee is.</p>

    <div class="picker hw-picker">
      <label class="lab" for="hw-preset">Set-up</label><select id="hw-preset"></select>
      <label class="lab" for="hw-c">one-way cost (bp)</label><input id="hw-c" type="number" min="0" step="0.5">
      <label class="lab" for="hw-s">volatility per interval (%)</label><input id="hw-s" type="number" min="0.01" step="0.1">
      <label class="lab" for="hw-ic">signal IC</label><input id="hw-ic" type="number" min="0.001" step="0.005">
      <label class="lab" for="hw-hl">signal half-life (intervals)</label><input id="hw-hl" type="number" min="0.2" step="1">
      <label class="lab" for="hw-k">signal strength (multiples of typical)</label><input id="hw-k" type="number" min="0.1" step="0.5">
    </div>
    <p id="hw-summary" class="pick"></p>
    <div id="hw-chart" class="hw-chart" role="img" aria-label="Weight on each forecast lead when entering a position"></div>
    <p class="small muted">Bars: the weight on each lead in a trade that enters or adds to a position. A trade that reduces
      a position depends on lead 1 alone. Solid line: the quadratic-cost weights this page used before. Dashed line: equal
      weight on each of 48 leads, which is how a score pooled over a 48-step window (GIFT-Eval's hourly setting) weights
      them. Hover a bar for its value.</p>

    <h2>Presets</h2>
    <table class="lb"><thead><tr><th>set-up</th><th class="num">cost (bp)</th><th class="num">vol</th><th class="num">IC</th>
      <th class="num" title="expected return per interval at a typical signal, IC times volatility">alpha (bp)</th>
      <th class="num">half-life</th>
      <th class="num" title="the whole forecastable move at a typical signal, against the cost of a round trip, in bp">move / round trip</th>
      <th class="num" title="leads an entering trade depends on, at a typical signal">entry leads</th>
      <th class="num" title="the same at a signal twice as strong">at 2&times; signal</th>
      <th class="num" title="share of traded volume that depends on lead 1 alone: all exits plus 1/H of entries">lead 1</th>
      <th class="num" title="lead-1 weight under the quadratic-cost model">quadratic</th></tr></thead>
      <tbody>{trs}</tbody></table>
    <p class="small muted">The cost, volatility, IC and half-life columns are illustrative assumptions, not measurements.
      Edit them above.</p>

    <h2>Where the weights come from</h2>
    <p>The trader has quadratic risk aversion and pays <i>c</i> per unit traded. Suppose the expected return at each
      future lead is known today and decays geometrically from <i>s</i> at lead 1, halving every half-life. The optimal
      path of positions is then piecewise constant (Isichenko 2021, <a href="https://arxiv.org/abs/2110.15239">Costly
      Trading</a>), and there are three cases.</p>
    <ul>
      <li><b>Entering.</b> The trader moves at once to a plateau and holds it for <i>H</i> leads. <i>H</i> is where the
        return earned on the plateau, above what its last lead earns, pays for a round trip 2<i>c</i>. The plateau is
        the average cost-free position over those leads less a constant, so the trade puts equal weight
        1/<i>H</i> on leads 1 to <i>H</i> and none beyond.</li>
      <li><b>Exiting.</b> Selling down along a decaying signal costs the same whatever the path, so the position follows
        the cost-free one and today's trade depends on lead 1 alone.</li>
      <li><b>Otherwise</b> no trade. If the whole forecastable move <i>s</i>/(1&minus;&phi;) is less than 2<i>c</i> there
        is no entry at all.</li>
    </ul>
    <p>Over time as much is sold as bought. So half of the traded volume depends on lead 1 alone and the other half is
      spread evenly over the plateau. With no cost the plateau is one lead and every trade depends on lead 1.</p>
    <p>The plateau length depends on the cost only through 2<i>c</i>/<i>s</i>, and on the half-life. A stronger signal
      shortens it. A signal that decays quickly may never cover a round trip, and then no lead matters because there
      is no trade.</p>

    <h2>Against the quadratic-cost model</h2>
    <p>Gârleanu and Pedersen (2013) assume the cost grows with the square of the trade. Their trader always trades a
      little toward a target that weights lead <i>j</i> by <i>z</i>(1&minus;<i>z</i>)<sup><i>j</i>&minus;1</sup>, a
      geometric tail that never ends. An earlier version of this page matched that model to a proportional cost and
      reported its weights. They put far less on lead 1 than the proportional-cost solution does, and they need no
      half-life because the model has none to give: the last column of the table shows the difference.</p>
    <p>Measured market impact lies between the two: its cost grows roughly as the trade size to the power 3/2. Small
      trades are dominated by the proportional part and large ones by impact.</p>

    <h2>What the weights are not</h2>
    <ul>
      <li>They assume the forecast is known. A forecast that will be revised makes waiting worth something: the
        no-trade band widens, and exits are delayed as well as entries (de Lataillade, Deremble, Potters and Bouchaud
        2012, <a href="https://arxiv.org/abs/1203.5957">Optimal Trading with Linear Costs</a>). The lead-1 share in the
        table is therefore an upper bound.</li>
      <li>They are not one vector. They change with the strength of the signal and with whether the trade adds or
        reduces. The chart shows one signal strength at a time.</li>
      <li>They describe a policy for expected returns. How much a lead matters for ranking forecasters is its weight
        times how much of that lead can be forecast at all.</li>
      <li>With costs the trader needs the joint behaviour of the leads, such as the chance the signal reverses before
        the plateau ends. A weighted sum of per-lead scores does not contain that.</li>
      <li>Lead <i>j</i> means the return over the single interval <i>j</i> steps ahead. A pooled benchmark scores the
        level at step <i>j</i>, which bundles every interval up to <i>j</i>. The decision to enter at all compares the
        whole forecastable move with the round trip, and that move is a level forecast.</li>
    </ul>
    <script>window.HW_PRESETS = {presets_js};</script>
    <script>{HW_JS}</script>
"""


HW_CSS = """
    .hw-picker { display:grid; grid-template-columns:max-content 1fr; gap:6px 12px; align-items:center; max-width:560px; }
    .hw-picker input, .hw-picker select { max-width:260px; }
    .hw-chart { position:relative; margin:8px 0 4px; }
    .hw-chart svg { display:block; width:100%; height:auto; }
    .hw-tip { position:absolute; pointer-events:none; background:var(--panel); border:1px solid var(--border);
              border-radius:4px; padding:3px 7px; font-size:.8rem; color:var(--text); display:none; white-space:nowrap; }
"""

HW_JS = r"""
(function () {
  var P = window.HW_PRESETS, sel = document.getElementById('hw-preset');
  var ci = document.getElementById('hw-c'), si = document.getElementById('hw-s'), ii = document.getElementById('hw-ic');
  var hi = document.getElementById('hw-hl'), ki = document.getElementById('hw-k');
  var unit = 'interval';
  P.forEach(function (p, i) { var o = document.createElement('option'); o.value = i; o.textContent = p.label; sel.appendChild(o); });
  function load(i) { var p = P[i]; ci.value = p.c; si.value = p.sigma; ii.value = p.ic; hi.value = p.hl; ki.value = 1; unit = p.unit; draw(); }
  function pct(x) { return (100 * x).toFixed(x < 0.1 ? 1 : 0) + '%'; }
  function G(h, phi) { return (1 - Math.pow(phi, h)) / (1 - phi) - h * Math.pow(phi, h); }
  function plateau(r, phi) {
    if (r >= 1 / (1 - phi)) return null;
    for (var h = 1; h <= 2000; h++) if (G(h, phi) >= r) return h;
    return 2000;
  }
  function draw() {
    var c = +ci.value, s = +si.value, ic = +ii.value, hl = Math.max(0.05, +hi.value), k = Math.max(0.01, +ki.value);
    var alpha = ic * s * 100, sig = alpha * k, phi = Math.pow(0.5, 1 / hl);
    var r = sig > 0 ? 2 * c / sig : Infinity, H = plateau(r, phi);
    var rq = alpha > 0 ? 2 * c / alpha : 0, q = rq / (1 + rq);
    var box = document.getElementById('hw-chart'), sum = document.getElementById('hw-summary');
    var head = 'Expected return ' + sig.toFixed(1) + ' bp at lead 1, halving every ' + hl + ' ' + unit + 's: a whole move of ' +
      (sig / (1 - phi)).toFixed(0) + ' bp against a round trip of ' + (2 * c).toFixed(0) + ' bp. ';
    if (H === null) {
      sum.innerHTML = head + '<b>No entry</b>: the move does not cover the round trip, so no lead matters.';
      box.innerHTML = ''; return;
    }
    sum.innerHTML = head + 'An entering trade depends equally on leads <b>1 to ' + H + '</b>. An exiting trade depends on ' +
      'lead 1. Lead 1 alone decides <b>' + pct(0.5 + 0.5 / H) + '</b> of traded volume; the quadratic-cost model gave it ' +
      pct(1 - q) + '.';
    var n = Math.max(12, Math.min(Math.ceil(H * 1.35) + 2, 160));
    var w = [], g = []; for (var j = 1; j <= n; j++) { w.push(j <= H ? 1 / H : 0); g.push((1 - q) * Math.pow(q, j - 1)); }
    var W = 640, HH = 236, L = 40, B = 44, T = 8, R = 8, pw = (W - L - R) / n, ymax = Math.max(1 / H, g[0], 1 / 48) * 1.1;
    var y = function (v) { return T + (HH - T - B) * (1 - v / ymax); };
    var svg = '<svg viewBox="0 0 ' + W + ' ' + HH + '" xmlns="http://www.w3.org/2000/svg">';
    [0, 0.25, 0.5, 0.75, 1].forEach(function (f) { var v = f * ymax / 1.1, yy = y(v);
      svg += '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + yy + '" y2="' + yy + '" stroke="#e8e8e8"/>' +
             '<text x="' + (L - 6) + '" y="' + (yy + 4) + '" text-anchor="end" font-size="11" fill="#5a5a5a">' + pct(v) + '</text>'; });
    var line = '';
    for (var i = 0; i < n; i++) {
      var x = L + i * pw + 1, bw = Math.max(1, pw - 2), y0 = y(w[i]), h = Math.max(0, (HH - B) - y0);
      svg += '<rect class="hwb" data-i="' + i + '" x="' + x + '" y="' + y0 + '" width="' + bw + '" height="' + h + '" rx="' + Math.min(4, bw / 2) + '" fill="#4a3aff"/>';
      svg += '<rect class="hwh" data-i="' + i + '" x="' + (L + i * pw) + '" y="' + T + '" width="' + pw + '" height="' + (HH - T - B) + '" fill="transparent"/>';
      if (i === 0 || (i + 1) % Math.ceil(n / 12) === 0) svg += '<text x="' + (x + bw / 2) + '" y="' + (HH - B + 16) + '" text-anchor="middle" font-size="11" fill="#5a5a5a">' + (i + 1) + '</text>';
      line += (i ? ' L' : 'M') + (x + bw / 2).toFixed(1) + ' ' + y(g[i]).toFixed(1);
    }
    svg += '<path d="' + line + '" fill="none" stroke="#c2410c" stroke-width="2"/>';
    var ug = y(1 / 48), ue = L + Math.min(48, n) * pw;
    svg += '<line x1="' + L + '" x2="' + ue + '" y1="' + ug + '" y2="' + ug + '" stroke="#5a5a5a" stroke-width="2" stroke-dasharray="5 4"/>';
    svg += '<text x="' + (W - R) + '" y="' + (HH - 2) + '" text-anchor="end" font-size="11" fill="#5a5a5a">lead (' + unit + 's ahead)</text></svg>';
    box.innerHTML = svg + '<div class="hw-tip"></div>';
    var tip = box.querySelector('.hw-tip');
    box.querySelectorAll('.hwh').forEach(function (el) {
      el.addEventListener('mousemove', function (e) { var i = +el.getAttribute('data-i'), rb = box.getBoundingClientRect();
        tip.style.display = 'block'; tip.textContent = 'lead ' + (i + 1) + ': entry ' + pct(w[i]) + ', quadratic ' + pct(g[i]);
        tip.style.left = (e.clientX - rb.left + 12) + 'px'; tip.style.top = (e.clientY - rb.top - 28) + 'px'; });
      el.addEventListener('mouseleave', function () { tip.style.display = 'none'; });
    });
  }
  sel.addEventListener('change', function () { load(+sel.value); });
  [ci, si, ii, hi, ki].forEach(function (el) { el.addEventListener('input', draw); });
  sel.value = 5; load(5);
})();
"""
