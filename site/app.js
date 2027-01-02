const $ = (id) => document.getElementById(id);
const pct = (x, d = 0) => `${(100 * x).toFixed(d)}%`;
const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};
const svg = (tag, attrs, text) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
};
const load = async (name) => (await fetch(`data/${name}.json`, { cache: "no-cache" })).json();
const tile = (value, label) => el("div", { className: "tile" }, el("b", { textContent: value }), el("span", { textContent: label }));
const day = (iso) => new Date(`${iso}T12:00:00`).toLocaleDateString("en-US", { weekday: "long", month: "long", day: "numeric" });

function tip(target, text) {
  const box = $("tip");
  target.addEventListener("pointermove", (e) => {
    box.textContent = text;
    box.hidden = false;
    box.style.left = `${Math.min(e.clientX + 12, innerWidth - box.offsetWidth - 8)}px`;
    box.style.top = `${e.clientY + 14}px`;
  });
  target.addEventListener("pointerleave", () => { box.hidden = true; });
}

function drawSlate({ date, forecasts }) {
  $("slate-h").textContent = `Forecasts for ${day(date)}`;
  const label = (r) => (r.home ? `${r.opponent} at ${r.team}` : `${r.team} at ${r.opponent}`);
  const games = [...new Set(forecasts.map(label))];
  $("game").append(el("option", { value: "", textContent: "All games" }), ...games.map((g) => el("option", { value: g, textContent: g })));
  const max = Math.ceil(Math.max(...forecasts.map((r) => r.points_hi)) / 10) * 10;
  $("axis-max").textContent = max;
  const out = (r) => ["Out", "Doubtful"].includes(r.injury_status);
  const sorted = [...forecasts].sort((a, b) => out(a) - out(b) || b.points - a.points);
  let all = false;
  const render = () => {
    const q = $("search").value.trim().toLowerCase();
    const hits = sorted.filter((r) => (!$("game").value || label(r) === $("game").value) && r.player.toLowerCase().includes(q));
    const rows = (all || q ? hits : hits.slice(0, 20)).map((r) => {
      const bar = el("div", { className: "bar" });
      bar.style.left = pct(r.points_lo / max, 1);
      bar.style.width = pct((r.points_hi - r.points_lo) / max, 1);
      const dot = el("div", { className: "dot" });
      dot.style.left = pct(r.points / max, 1);
      const range = el("div", { className: "range" }, bar, dot);
      tip(range, `${r.player}\n${r.points} points\n80% range ${r.points_lo} to ${r.points_hi}`);
      const cell = (value, lo, hi) => el("td", { className: "num" }, `${value} `, el("span", { className: "sub", textContent: `(${lo}–${hi})` }));
      return el("tr", {},
        el("td", {}, `${r.player} `, el("span", { className: "sub", textContent: r.team })),
        el("td", { textContent: label(r) }),
        el("td", { className: "num" }, `${pct(r.p_play)} `, el("span", { className: "sub", textContent: ["Not listed", "No report", null, undefined].includes(r.injury_status) ? "" : r.injury_status })),
        cell(r.minutes.toFixed(1), r.minutes_lo.toFixed(0), r.minutes_hi.toFixed(0)),
        cell(r.points.toFixed(1), r.points_lo.toFixed(0), r.points_hi.toFixed(0)),
        el("td", {}, range));
    });
    $("slate").tBodies[0].replaceChildren(...rows);
    $("more").hidden = all || q || hits.length <= 20;
  };
  $("game").onchange = render;
  $("search").oninput = render;
  $("more").onclick = () => { all = true; render(); };
  render();
}

function drawLive({ days, total }) {
  if (!days.length) {
    $("live").append(el("p", { textContent: "No live forecast has been scored yet. Results appear after the first forecast games finish." }));
    return;
  }
  $("live").append(el("div", { className: "tiles" },
    tile(total.appearances.toLocaleString(), `player games scored since ${day(days[0].date)}`),
    tile(pct(total.minutes_coverage, 1), "of minutes inside the range (target 80%)"),
    tile(pct(total.points_coverage, 1), "of points inside the range (target 80%)"),
    tile(`${total.minutes_mae.toFixed(2)} / ${total.points_mae.toFixed(2)}`, "average miss, minutes / points")));
}

function coverageChart(months) {
  const W = 960, H = 260, L = 48, R = 80, T = 12, B = 32;
  const lo = 0.7, hi = 0.9;
  const x = (i) => L + (i * (W - L - R)) / Math.max(1, months.length - 1);
  const y = (v) => T + ((hi - v) * (H - T - B)) / (hi - lo);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Monthly coverage of the 80% ranges for minutes and points" });
  for (const v of [0.7, 0.75, 0.8, 0.85, 0.9]) {
    root.append(svg("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: v === 0.8 ? "var(--muted)" : "var(--line)", "stroke-width": 1 }));
    root.append(svg("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, pct(v)));
  }
  root.append(svg("text", { x: W - R + 8, y: y(0.8) + 4 }, "Target"));
  const name = (m) => new Date(`${m}-15T12:00:00`).toLocaleDateString("en-US", { month: "short", year: "2-digit" });
  months.forEach((m, i) => root.append(svg("text", { x: x(i), y: H - 8, "text-anchor": "middle" }, name(m.month))));
  for (const [key, color] of [["minutes", "var(--series-1)"], ["points", "var(--series-2)"]]) {
    const pts = months.map((m, i) => `${x(i)},${y(m[`${key}_coverage`])}`).join(" ");
    root.append(svg("polyline", { points: pts, fill: "none", stroke: color, "stroke-width": 2, "stroke-linejoin": "round" }));
    months.forEach((m, i) => root.append(svg("circle", { cx: x(i), cy: y(m[`${key}_coverage`]), r: 4, fill: color, stroke: "var(--surface)", "stroke-width": 2 })));
  }
  months.forEach((m, i) => {
    const hit = svg("rect", { x: x(i) - 30, y: T, width: 60, height: H - T, fill: "transparent" });
    tip(hit, `${name(m.month)}\nMinutes ${pct(m.minutes_coverage, 1)}\nPoints ${pct(m.points_coverage, 1)}\n${m.appearances.toLocaleString()} player games`);
    root.append(hit);
  });
  const key = (color, text) => {
    const swatch = el("i");
    swatch.style.background = color;
    return el("span", {}, swatch, text);
  };
  $("coverage-chart").append(el("div", { className: "legend" }, key("var(--series-1)", "Minutes"), key("var(--series-2)", "Points")), root);
}

function drawBacktest(b) {
  const m = b.model;
  $("back-note").textContent = `Each month from ${b.first_game} to ${b.last_game} was predicted by a model trained only on earlier games.`;
  $("back-tiles").append(
    tile(m.appearances.toLocaleString(), "player games predicted"),
    tile(pct(m.minutes_coverage, 1), "of minutes inside the range (target 80%)"),
    tile(pct(m.points_coverage, 1), "of points inside the range (target 80%)"));
  coverageChart(b.by_month);
  const row = (name, mins, pts) => el("tr", {}, el("td", { textContent: name }), el("td", { className: "num", textContent: mins.toFixed(2) }), el("td", { className: "num", textContent: pts.toFixed(2) }));
  const base = b.baseline_mae;
  $("baselines").append(
    el("thead", {}, el("tr", {}, el("th", { textContent: "Forecast" }), el("th", { className: "num", textContent: "Minutes" }), el("th", { className: "num", textContent: "Points" }))),
    el("tbody", {}, row("This model", m.minutes_mae, m.points_mae),
      row("This model without injury news", b.without_injury_news.minutes_mae, b.without_injury_news.points_mae),
      row("Last 10 games average", base.last_10_average.minutes, base.last_10_average.points),
      row("Season average", base.season_average.minutes, base.season_average.points)));
}

function drawDecisions(d) {
  const avg = d.gain_over["10-game average"], report = d.gain_over["10-game average + injury report"];
  const signed = (x) => `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(1)}`;
  const range = (g) => `${signed(g.points)} (${signed(g.low)} to ${signed(g.high)})`;
  const row = (name, points, gain) => el("tr", {}, el("td", { textContent: name }), el("td", { className: "num", textContent: points.toFixed(1) }), el("td", { className: "num", textContent: gain }));
  const p = d.points_per_lineup;
  $("decisions").append(
    el("thead", {}, el("tr", {}, el("th", { textContent: "How starters are picked" }), el("th", { className: "num", textContent: "Points per day" }), el("th", { className: "num", textContent: "Forecast's edge (95% interval)" }))),
    el("tbody", {}, row("Forecast", p.Forecast, "—"),
      row("10-game average, skipping injured players", p["10-game average + injury report"], range(report)),
      row("10-game average", p["10-game average"], range(avg)),
      row("Perfect hindsight", p["Best possible"], "—")));
  $("decisions-note").textContent = `Simulated: ${d.leagues * d.teams} drafted fantasy rosters over ${d.days} game days. Each starts ${d.starters} of its ${d.roster} players a day and is paid in real points.`;
}

function drawHealth({ monitoring, model, retraining }) {
  const alerts = monitoring.alerts || [];
  $("health").append(el("p", { textContent: alerts.length ? `⚠ ${alerts.length} open alert${alerts.length > 1 ? "s" : ""}` : "✓ No open alerts" }));
  if (alerts.length) $("health").append(el("ul", {}, ...alerts.map((a) => el("li", { textContent: a.detail }))));
  const last = retraining.at(-1);
  const checked = monitoring.checked_at ? new Date(monitoring.checked_at).toLocaleString() : "never";
  $("health").append(el("p", { className: "note", textContent: `Last check: ${checked}. Current model trained on games through ${model.trained_through}. Last training run: ${last ? `${last.date}, ${last.promoted ? "promoted" : "kept the old model"}` : "none"}.` }));
}

Promise.all(["slate", "live", "backtest"].map(load)).then(([slate, live, backtest]) => {
  drawSlate(slate);
  drawLive(live);
  drawBacktest(backtest);
  drawDecisions(backtest.decisions);
  drawHealth(live);
}).catch((error) => {
  console.error(error);
  $("intro").textContent = "The forecast data could not be loaded. Please try again later.";
});
