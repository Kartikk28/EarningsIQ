import { svg } from "./guidance.js";

const pct = (v) => `${Math.round(v * 100)}%`;

/** One row per model: the estimate as a dot, its 95% interval as a line. */
function intervals(rows, { min, max, format, ticks, zero }) {
  const x = (v) => 190 + ((v - min) / (max - min)) * 340;
  const height = rows.length * 46 + 40;
  const chart = svg("svg", { viewBox: `0 0 620 ${height}`, role: "img", "aria-label": rows.map((r) => `${r.name}: ${format(r.value)}, 95% interval ${format(r.ci[0])} to ${format(r.ci[1])}`).join(". ") });
  for (const t of ticks) {
    const text = svg("text", { x: x(t), y: height - 8, "text-anchor": "middle" });
    text.textContent = format(t);
    chart.append(svg("line", { x1: x(t), x2: x(t), y1: 6, y2: height - 26, stroke: t === zero ? "#12322a" : "#dbe6de" }), text);
  }
  rows.forEach((r, i) => {
    const y = 28 + i * 46;
    const name = svg("text", { x: 0, y: y + 5, class: "strong" });
    name.textContent = r.name;
    const value = svg("text", { x: 618, y: y + 5, "text-anchor": "end", class: "strong" });
    value.textContent = format(r.value);
    chart.append(
      name,
      value,
      svg("line", { x1: x(r.ci[0]), x2: x(r.ci[1]), y1: y, y2: y, stroke: "#1d4fc4", "stroke-width": 2, "stroke-linecap": "round" }),
      svg("circle", { cx: x(r.value), cy: y, r: 6, fill: "#1d4fc4", stroke: "#fbfdfb", "stroke-width": 2 }),
    );
  });
  return chart;
}

/** Predicted against actual volatility, one dot per call, on log scales. */
function scatter(points, el) {
  const yearly = (v) => Math.exp(v) * Math.sqrt(252); // daily log volatility to a yearly rate
  const lo = Math.log(0.04 / Math.sqrt(252));
  const hi = Math.log(1.0 / Math.sqrt(252));
  const x = (v) => 56 + ((v - lo) / (hi - lo)) * 500;
  const y = (v) => 370 - ((v - lo) / (hi - lo)) * 350;
  const chart = svg("svg", { viewBox: "0 0 570 420", role: "img", "aria-label": `Predicted against actual volatility for ${points.length} calls. Dots follow the diagonal, with wide scatter.` });
  for (const t of [0.05, 0.1, 0.2, 0.4, 0.8]) {
    const v = Math.log(t / Math.sqrt(252));
    const bottom = svg("text", { x: x(v), y: 388, "text-anchor": "middle" });
    const side = svg("text", { x: 48, y: y(v) + 4, "text-anchor": "end" });
    bottom.textContent = side.textContent = pct(t);
    chart.append(svg("line", { x1: x(v), x2: x(v), y1: 20, y2: 370, stroke: "#e2ebe5" }), svg("line", { x1: 56, x2: 556, y1: y(v), y2: y(v), stroke: "#e2ebe5" }), bottom, side);
  }
  const axis = svg("text", { x: 306, y: 412, "text-anchor": "middle" });
  axis.textContent = "Predicted yearly volatility";
  const up = svg("text", { x: 56, y: 12 });
  up.textContent = "What happened";
  chart.append(svg("line", { x1: x(lo), y1: y(lo), x2: x(hi), y2: y(hi), stroke: "#4b6459" }), axis, up);
  const tip = el("div", { className: "tip", hidden: true });
  const figure = el("div", { className: "figure" }, chart, tip);
  for (const [p, a] of points) {
    const dot = svg("circle", { cx: x(p), cy: y(a), r: 4, fill: "#1d4fc4", "fill-opacity": 0.45 });
    dot.addEventListener("pointerenter", () => {
      const box = figure.getBoundingClientRect();
      const at = dot.getBoundingClientRect();
      tip.textContent = `predicted ${pct(yearly(p))}, was ${pct(yearly(a))}`;
      tip.style.left = `${at.left - box.left + 4}px`;
      tip.style.top = `${at.top - box.top}px`;
      tip.hidden = false;
    });
    dot.addEventListener("pointerleave", () => { tip.hidden = true; });
    chart.append(dot);
  }
  return figure;
}

const NAMES = [["baseline", "Price history"], ["baseline + tone", "plus tone"], ["baseline + words", "plus every word"]];

export function studyView(s, el) {
  const risk = NAMES.map(([k, name]) => ({ name, value: s.risk[k].r2, ci: s.risk[k].ci }));
  const drift = NAMES.map(([k, name]) => ({ name: k === "baseline" ? "First reaction" : name, value: s.return.drift_20[k].rank_corr, ci: s.return.drift_20[k].ci }));
  const two = (v) => v.toFixed(2).replace("-", "\u2212");
  return [
    el("p", { className: "lead" }, `Not in this data. I tested ${s.calls.toLocaleString("en")} real calls from ${s.companies} S&P 500 companies, learning on 2015 and 2016 and testing on the ${s.test} that came after.`),
    el(
      "div",
      { className: "cols" },
      el(
        "div",
        {},
        el("h2", {}, "How bumpy will the next month be?"),
        el("p", {}, `The stock's own past explains ${pct(s.risk.baseline.r2)} of it. Adding the words of the call does not improve that, and adding tone makes it slightly worse.`),
        el("div", { className: "figure" }, intervals(risk, { min: 0.4, max: 0.65, format: pct, ticks: [0.4, 0.5, 0.6] })),
        el("h2", {}, "Which way will it drift?"),
        el("p", {}, "How well each model ranks stocks by their next 20 days. Zero is a coin flip. The first reaction carries a little information; the words add nothing clear."),
        el("div", { className: "figure" }, intervals(drift, { min: -0.1, max: 0.3, format: two, ticks: [-0.1, 0, 0.1, 0.2, 0.3], zero: 0 })),
        el("p", { className: "lead" }, "Dots are estimates, lines are 95% intervals."),
      ),
      el(
        "div",
        {},
        el("h2", {}, "Each call in the test"),
        el("p", {}, "Predictions from price history alone. On the line means exactly right."),
        scatter(s.scatter, el),
      ),
    ),
    el("h2", {}, "Why believe a result that says no"),
    el("p", {}, "The plan was committed to the repository before any result existed, and the test ran once. Nothing is measured until the close of the day after the call, so the model never sees a price it could not have had."),
    el("p", {}, "It has limits. The test covers one calm year. The price list only has companies that were in the index in 2018, which leaves out the ones that failed. The words were counted, not understood, so a language model might still find something."),
    el("p", {}, el("a", { href: "https://github.com/Kartikk28/EarningsIQ/blob/main/research/PLAN.md" }, "Read the plan"), " or ", el("a", { href: "https://github.com/Kartikk28/EarningsIQ/blob/main/docs/research/event_study.json" }, "see every number"), "."),
  ];
}
