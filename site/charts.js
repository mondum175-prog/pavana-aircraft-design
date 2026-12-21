"use strict";

(() => {
  const D = window.PAVANA_DATA;
  const NS = "http://www.w3.org/2000/svg";
  const fmt = new Intl.NumberFormat("en-US");

  // ---------- small helpers ----------
  function el(name, attrs = {}, parent) {
    const node = document.createElementNS(NS, name);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (parent) parent.appendChild(node);
    return node;
  }

  function text(parent, x, y, str, cls, anchor = "start") {
    const t = el("text", { x, y, class: cls, "text-anchor": anchor }, parent);
    t.textContent = str;
    return t;
  }

  const tooltip = document.createElement("div");
  tooltip.className = "tooltip";
  tooltip.hidden = true;
  document.body.appendChild(tooltip);

  function bindTip(node, html) {
    const show = (e) => {
      tooltip.innerHTML = html;
      tooltip.hidden = false;
      move(e);
    };
    const move = (e) => {
      const pad = 14;
      const w = tooltip.offsetWidth;
      let x = e.clientX + pad;
      if (x + w > window.innerWidth - 8) x = e.clientX - w - pad;
      tooltip.style.left = `${x}px`;
      tooltip.style.top = `${e.clientY + pad}px`;
    };
    node.addEventListener("pointerenter", show);
    node.addEventListener("pointermove", move);
    node.addEventListener("pointerleave", () => { tooltip.hidden = true; });
    node.setAttribute("tabindex", "0");
    node.addEventListener("focus", () => {
      const r = node.getBoundingClientRect();
      show({ clientX: r.right, clientY: r.top });
    });
    node.addEventListener("blur", () => { tooltip.hidden = true; });
  }

  // Bar with rounded data-end, square at the baseline.
  function barPath(x0, x1, y, h, r = 4) {
    const dir = x1 >= x0 ? 1 : -1;
    const len = Math.abs(x1 - x0);
    const rr = Math.min(r, len, h / 2);
    const xe = x1;
    return [
      `M${x0},${y}`,
      `H${xe - dir * rr}`,
      `Q${xe},${y} ${xe},${y + rr}`,
      `V${y + h - rr}`,
      `Q${xe},${y + h} ${xe - dir * rr},${y + h}`,
      `H${x0}`,
      "Z"
    ].join(" ");
  }

  // ---------- horizontal bar chart ----------
  function hbar(container, rows, opts) {
    const width = container.clientWidth || 720;
    const narrow = width < 640;
    const labelW = narrow ? 0 : Math.min(320, width * 0.38);
    const rowH = narrow ? 64 : 52;
    const barH = 22;
    const top = 8;
    const axisH = 30;
    const right = 70;
    const height = top + rows.length * rowH + axisH;
    const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, width, height, class: "viz" });

    const [dMin, dMax] = opts.domain;
    const plotX0 = narrow && dMin < 0 ? 56 : labelW;
    const plotX1 = width - right;
    const xs = (v) => plotX0 + ((v - dMin) / (dMax - dMin)) * (plotX1 - plotX0);

    // grid + axis
    const ticks = narrow && opts.ticks.length > 5 ? opts.ticks.filter((_, i) => i % 2 === 0) : opts.ticks;
    for (const t of ticks) {
      const x = xs(t);
      el("line", { x1: x, x2: x, y1: top, y2: top + rows.length * rowH, class: t === 0 ? "axis-zero" : "grid" }, svg);
      text(svg, x, height - 8, opts.tickFormat(t), "tick", "middle");
    }

    rows.forEach((row, i) => {
      const y0 = top + i * rowH;
      const barY = narrow ? y0 + 30 : y0 + (rowH - barH) / 2;
      if (narrow) {
        text(svg, 0, y0 + 18, row.short || row.label, "label");
      } else {
        text(svg, 0, y0 + rowH / 2 - 3, row.label, "label");
        if (row.note) text(svg, 0, y0 + rowH / 2 + 15, row.note, "sublabel");
      }
      const x0 = xs(Math.max(dMin, 0));
      const x1 = xs(row.value);
      const p = el("path", { d: barPath(x0, x1, barY, barH), class: `bar s-${row.series || "ours"}${row.faded ? " faded" : ""}` }, svg);
      const valueX = row.value >= 0 ? x1 + 8 : x1 - 8;
      text(svg, valueX, barY + barH / 2 + 5, opts.valueFormat(row.value), "value", row.value >= 0 ? "start" : "end");
      // generous hit target
      const hit = el("rect", { x: 0, y: y0, width, height: rowH, class: "hit" }, svg);
      bindTip(hit, `<strong>${row.label}</strong><br>${opts.valueFormat(row.value)}${row.note ? `<br><span>${row.note}</span>` : ""}`);
      p.setAttribute("aria-hidden", "true");
    });

    container.replaceChildren(svg);
    // on very small screens, ease a long label down so it never runs off the page
    if (narrow) svg.querySelectorAll("text.label").forEach((t) => {
      const w = t.getComputedTextLength ? t.getComputedTextLength() : 0;
      if (w > width - 2) t.style.fontSize = `${Math.max(0.68, (width - 2) / w).toFixed(3)}em`;
    });
  }

  // ---------- line chart (convergence) ----------
  function lines(container, seriesList) {
    const width = container.clientWidth || 640;
    const height = 280;
    const m = { t: 12, r: 16, b: 40, l: 44 };
    const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, width, height, class: "viz" });
    const maxN = Math.max(...seriesList.map((s) => s.points.length));
    const yMin = 7, yMax = 11.5;
    const xs = (i) => m.l + (i / (maxN - 1)) * (width - m.l - m.r);
    const ys = (v) => m.t + (1 - (v - yMin) / (yMax - yMin)) * (height - m.t - m.b);

    for (let v = 7; v <= 11; v += 1) {
      el("line", { x1: m.l, x2: width - m.r, y1: ys(v), y2: ys(v), class: "grid" }, svg);
      text(svg, m.l - 8, ys(v) + 4, `${v}%`, "tick", "end");
    }
    for (let i = 0; i < maxN; i += 2) text(svg, xs(i), height - 18, String(i + 1), "tick", "middle");
    text(svg, (m.l + width - m.r) / 2, height - 2, "Search round", "tick", "middle");

    seriesList.forEach((s) => {
      const d = s.points.map((v, i) => `${i ? "L" : "M"}${xs(i)},${ys(v)}`).join(" ");
      el("path", { d, class: `line s-${s.series}${s.dashed ? " dashed" : ""}` }, svg);
      const last = s.points.length - 1;
      el("circle", { cx: xs(last), cy: ys(s.points[last]), r: 4.5, class: `dot s-${s.series}` }, svg);
    });

    // crosshair + tooltip
    const cross = el("line", { y1: m.t, y2: height - m.b, class: "crosshair", visibility: "hidden" }, svg);
    const overlay = el("rect", { x: m.l, y: m.t, width: width - m.l - m.r, height: height - m.t - m.b, class: "hit" }, svg);
    overlay.addEventListener("pointermove", (e) => {
      const r = svg.getBoundingClientRect();
      const px = ((e.clientX - r.left) / r.width) * width;
      const i = Math.max(0, Math.min(maxN - 1, Math.round(((px - m.l) / (width - m.l - m.r)) * (maxN - 1))));
      cross.setAttribute("x1", xs(i));
      cross.setAttribute("x2", xs(i));
      cross.setAttribute("visibility", "visible");
      const rowsHtml = seriesList
        .filter((s) => i < s.points.length)
        .map((s) => `<div><i class="sw sw-${s.series}"></i>${s.label}: <b>${s.points[i].toFixed(2)}%</b></div>`)
        .join("");
      tooltip.innerHTML = `<strong>Round ${i + 1}</strong>${rowsHtml || "<div>All searches stopped</div>"}`;
      tooltip.hidden = false;
      tooltip.style.left = `${Math.min(e.clientX + 14, window.innerWidth - tooltip.offsetWidth - 8)}px`;
      tooltip.style.top = `${e.clientY + 14}px`;
    });
    overlay.addEventListener("pointerleave", () => {
      tooltip.hidden = true;
      cross.setAttribute("visibility", "hidden");
    });

    container.replaceChildren(svg);
  }

  // ---------- tables ----------
  const STATUS = {
    pass: { icon: "✓", label: "Pass" },
    fail: { icon: "✕", label: "Fail" },
    na: { icon: "–", label: "Not assessed" }
  };
  const badge = (s) => `<span class="badge b-${s}"><span aria-hidden="true">${STATUS[s].icon}</span> ${STATUS[s].label}</span>`;

  function renderGates() {
    if (!document.getElementById("gateRows")) return;
    document.getElementById("gateRows").innerHTML = D.gates
      .map((g, i) => `<tr class="${g.trimmed === "fail" ? "row-fail" : ""}"><td>${i + 1}</td><th scope="row">${g.name}</th><td>${badge(g.wing)}</td><td>${badge(g.trimmed)}</td><td class="evidence">${g.detail}</td></tr>`)
      .join("");
    const count = (k) => D.gates.filter((g) => g[k] === "pass").length;
    document.getElementById("wingTotal").innerHTML = `<b>${count("wing")} of 8</b> <span class="muted">(3 not assessed)</span>`;
    document.getElementById("trimTotal").innerHTML = `<b>${count("trimmed")} of 8</b>`;
  }

  function renderData() {
    document.getElementById("datasetRows").innerHTML = D.dataset
      .map((r) => `<tr><th scope="row">${r.source}</th><td>${r.category}</td><td>${r.license}</td><td class="num">${fmt.format(r.records)}</td></tr>`)
      .join("") +
      `<tr class="total"><th scope="row">Total</th><td></td><td></td><td class="num">${fmt.format(D.dataset.reduce((a, r) => a + r.records, 0))}</td></tr>`;
    const b = D.beams;
    document.getElementById("beamStats").innerHTML = [
      ["Load and envelope cases", fmt.format(b.cases)],
      ["Feasible minimum-mass designs", fmt.format(b.feasible)],
      ["Lighter than our matched all-6061 design (internal baseline)", `${fmt.format(b.lighterThan6061)} of ${fmt.format(b.bothFeasible)}`]
    ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
    document.querySelectorAll("[data-asof]").forEach((n) => { n.textContent = D.asOf; });
  }

  function renderConvLegend() {
    if (!document.getElementById("convLegend")) return;
    document.getElementById("convLegend").innerHTML = D.convergence
      .map((s) => `<span><i class="sw sw-${s.series}${s.dashed ? " sw-dashed" : ""}"></i>${s.label}</span>`)
      .join("");
  }

  // ---------- draw ----------
  function drawCharts() {
    hbar(document.getElementById("chartWingAlone"), D.wingAlone, {
      domain: [0, 12], ticks: [0, 2, 4, 6, 8, 10, 12],
      tickFormat: (t) => `${t}%`, valueFormat: (v) => `${v.toFixed(2)}%`
    });
    hbar(document.getElementById("chartTrim"), D.trim.map((r) => ({ ...r, series: r.value > 0 ? "worse" : "ours" })), {
      domain: [-15, 25], ticks: [-15, -10, -5, 0, 5, 10, 15, 20, 25],
      tickFormat: (t) => `${t > 0 ? "+" : ""}${t}%`, valueFormat: (v) => `${v > 0 ? "+" : ""}${v.toFixed(1)}%`
    });
    const eq = document.getElementById("chartEqualMoment");
    if (eq) hbar(eq, D.equalMoment, {
      domain: [-12, 4], ticks: [-12, -8, -4, 0, 4],
      tickFormat: (t) => `${t > 0 ? "+" : ""}${t}%`, valueFormat: (v) => v === 0 ? "0%" : `${v > 0 ? "+" : ""}${v.toFixed(1)}%`
    });
    hbar(document.getElementById("chartViscous"), D.viscousFinest, {
      domain: [0, 0.016], ticks: [0, 0.004, 0.008, 0.012, 0.016],
      tickFormat: (t) => t.toFixed(3), valueFormat: (v) => v.toFixed(5)
    });
    hbar(document.getElementById("chartDataset"), D.dataset.map((r) => ({ label: r.source, value: r.records, series: r.source.startsWith("PAVANA") ? "ours" : "stock" })), {
      domain: [0, 120000], ticks: [0, 40000, 80000, 120000],
      tickFormat: (t) => `${t / 1000}k`, valueFormat: (v) => fmt.format(v)
    });
    const conv = document.getElementById("chartConvergence");
    if (conv) lines(conv, D.convergence);
  }

  renderGates();
  renderData();
  renderConvLegend();
  drawCharts();

  let resizeTimer;
  let lastW = window.innerWidth;
  window.addEventListener("resize", () => {
    if (window.innerWidth === lastW) return;
    lastW = window.innerWidth;
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(drawCharts, 150);
  });
})();
