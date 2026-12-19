const NS = "http://www.w3.org/2000/svg";
export function svg(tag, attrs = {}, ...children) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...children);
  return node;
}

const label = (period) => (period.endsWith("FY") ? `full year ${period.slice(0, 4)}` : `Q${period.slice(5)} ${period.slice(0, 4)}`);
const title = (metric) => metric[0].toUpperCase() + metric.slice(1);

/** The promised range as a band. Beside it: the result, the range it replaced, or the last quarter. */
function rangeChart(p) {
  const values = [p.low, p.high, p.actual, p.before?.low, p.before?.high, p.last?.value].filter((v) => v != null);
  const min = Math.min(...values);
  const max = Math.max(...values);
  const pad = (max - min || Math.abs(max) * 0.05 || 1) * 0.12;
  const x = (v) => 14 + ((v - min + pad) / (max - min + 2 * pad)) * 472;
  const band = (low, high, attrs) => svg("rect", { x: x(low), width: Math.max(x(high) - x(low), 4), y: 11, height: 16, rx: 3, ...attrs });
  const note = (v, text) => {
    const at = x(v);
    const node = svg("text", { x: at, y: 46, "text-anchor": at < 70 ? "start" : at > 430 ? "end" : "middle" });
    node.textContent = text;
    return node;
  };
  const chart = svg("svg", { viewBox: "0 0 500 52", role: "img", "aria-label": `Guided ${p.text}. ${outcome(p).join(". ")}` });
  chart.append(svg("line", { x1: 14, x2: 486, y1: 19, y2: 19, stroke: "#bcd0c3" }));
  if (p.before) {
    chart.append(band(p.before.low, p.before.high, { fill: "none", stroke: "#4b6459", "stroke-dasharray": "4 3" }), note((p.before.low + p.before.high) / 2, "before"));
  }
  chart.append(band(p.low, p.high, { fill: "#8fb3a2" }), note((p.low + p.high) / 2, p.before ? "now" : "guided"));
  if (p.last) chart.append(svg("circle", { cx: x(p.last.value), cy: 19, r: 7, fill: "#e6f0e9", stroke: "#1d4fc4", "stroke-width": 2 }), note(p.last.value, label(p.last.period)));
  if (p.actual != null) {
    chart.append(svg("circle", { cx: x(p.actual), cy: 19, r: 8, fill: "#1d4fc4", stroke: "#e6f0e9", "stroke-width": 2 }));
    if (p.verdict !== "within") chart.append(note(p.actual, "result"));
  }
  return chart;
}

/** What the range implies against the last reported quarter. */
function implied(p) {
  const signed = (v, digits) => `${v >= 0 ? "+" : "\u2212"}${Math.abs(v).toFixed(digits)}`;
  const [low, high] = [p.low, p.high].map((v) =>
    p.unit === "percent" ? signed(v - p.last.value, 1) : signed((v / p.last.value - 1) * 100, 1),
  );
  const unit = p.unit === "percent" ? " points" : "%";
  return low === high ? `${low}${unit}` : `${low} to ${high}${unit}`;
}

function outcome(p) {
  if (p.actual_text) {
    const gap = p.unit === "percent" ? `${Math.abs(p.gap).toFixed(1)} points` : `${Math.abs(p.gap * 100).toFixed(1)}%`;
    const where = p.verdict === "within" ? "Inside the range" : `${title(p.verdict)} the range`;
    return [`Reported ${p.actual_text}`, `${where}, ${gap} ${p.gap >= 0 ? "above" : "below"} its midpoint`];
  }
  if (p.before) return [p.revision === "kept" ? "Kept" : title(p.revision), `Was ${p.before.text}`];
  if (p.last) return ["Not reported yet", `Implies ${implied(p)} against ${label(p.last.period)} (${p.last.text})`];
  return ["Not reported yet", "Nothing earlier to compare it with"];
}

export function guidanceView(data, el) {
  if (!data.promises.length) {
    return [el("p", {}, "No guidance found. It looks for wording such as \u201cfor Q3 we expect revenue between\u2026\u201d.")];
  }
  const rows = data.promises.map((p) => {
    const [head, detail] = outcome(p);
    return el(
      "div",
      { className: "promise" },
      el("div", { title: p.sentence }, el("b", {}, `${title(p.metric)}, ${label(p.period)}`), el("span", {}, `Guided ${p.text} on the Q${p.call.slice(-1)} call`)),
      rangeChart(p),
      el("div", {}, el("b", {}, head), el("span", {}, detail)),
    );
  });
  const head = el("tr", {}, el("th", { scope: "col" }, "Metric"), ...data.periods.map((p) => el("th", { scope: "col" }, label(p))));
  const body = Object.entries(data.results).map(([metric, by]) =>
    el("tr", {}, el("th", { scope: "row" }, title(metric)), ...data.periods.map((p) => el("td", {}, by[p] ?? "not stated"))),
  );
  const terms = [
    ["Guidance", "The range management says a future number will fall in. Investors price the stock on it long before the result arrives."],
    ["Beat and raise", "The result comes in above the range, and the full-year range goes up too. Traders watch for both, because a beat with no raise can mean the good quarter was borrowed from the next one."],
    ["Implied growth", "What the range means compared with the quarter just reported. Watch the season: a shop always sells more in December, so analysts also compare with the same quarter last year."],
    ["Midpoint", "The middle of the range. It is the usual yardstick for how far a result was from the promise."],
  ];
  return [
    el("div", {}, ...rows),
    el("h2", {}, "Reported numbers"),
    el("div", { className: "scroll" }, el("table", {}, el("thead", {}, head), el("tbody", {}, ...body))),
    el("h2", {}, "What the words mean"),
    el("dl", { className: "terms" }, ...terms.flatMap(([t, d]) => [el("dt", {}, t), el("dd", {}, d)])),
    el("p", { className: "lead" }, "Read by pattern, so a number phrased unusually can be missed. Adjusted and reported figures are not told apart."),
  ];
}
