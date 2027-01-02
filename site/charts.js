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
      text(svg, x, height - 8, opts.tickFormat(t), "tick", x < 16 ? "start" : "middle");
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

  // ---------- tables ----------
  function renderData() {
    document.getElementById("datasetRows").innerHTML = D.dataset
      .map((r) => `<tr><th scope="row">${r.source}</th><td>${r.category}</td><td>${r.license}</td><td class="num">${fmt.format(r.records)}</td></tr>`)
      .join("") +
      `<tr class="total"><th scope="row">Source total</th><td></td><td></td><td class="num">${fmt.format(D.dataset.reduce((a, r) => a + r.records, 0))}</td></tr><tr class="total"><th scope="row">Compiled records</th><td></td><td></td><td class="num">${fmt.format(D.compiledRecords)}</td></tr>`;
    const b = D.beams;
    document.getElementById("beamStats").innerHTML = [
      ["Load and envelope cases", fmt.format(b.cases)],
      ["Feasible minimum-mass designs", fmt.format(b.feasible)],
      ["Lighter than our matched all-6061 design (internal baseline)", `${fmt.format(b.lighterThan6061)} of ${fmt.format(b.bothFeasible)}`]
    ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
    document.querySelectorAll("[data-asof]").forEach((n) => { n.textContent = D.asOf; });
  }

  // ---------- draw ----------
  function drawCharts() {
    hbar(document.getElementById("chartViscous"), D.viscousFinest, {
      domain: [0, 0.016], ticks: [0, 0.004, 0.008, 0.012, 0.016],
      tickFormat: (t) => t.toFixed(3), valueFormat: (v) => v.toFixed(5)
    });
    hbar(document.getElementById("chartDataset"), D.dataset.map((r) => ({ label: r.source, value: r.records, series: r.source.startsWith("PAVANA") ? "ours" : "stock" })), {
      domain: [0, 120000], ticks: [0, 40000, 80000, 120000],
      tickFormat: (t) => `${t / 1000}k`, valueFormat: (v) => fmt.format(v)
    });
  }

  renderData();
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
