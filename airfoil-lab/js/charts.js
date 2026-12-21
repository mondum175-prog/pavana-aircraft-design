/* Minimal, crisp canvas charts with a hover read-out. */
(function () {
  "use strict";
  function niceStep(range, count) {
    var raw = range / Math.max(1, count), mag = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / mag;
    return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * mag;
  }
  function fmt(v, step) {
    var d = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
    return (Math.abs(v) < step / 1e6 ? 0 : v).toFixed(Math.min(d, 4));
  }

  function Chart(canvas, readout) {
    this.canvas = canvas; this.ctx = canvas.getContext("2d"); this.readout = readout; this.cfg = null; this.hover = null;
    var self = this;
    if ("ResizeObserver" in window) new ResizeObserver(function () { self.draw(); }).observe(canvas);
    canvas.addEventListener("pointermove", function (e) { var r = canvas.getBoundingClientRect(); self.hover = [e.clientX - r.left, e.clientY - r.top]; self.draw(); });
    canvas.addEventListener("pointerleave", function () { self.hover = null; self.draw(); });
  }

  Chart.prototype.set = function (cfg) { this.cfg = cfg; this.draw(); };

  Chart.prototype.draw = function () {
    var cfg = this.cfg; if (!cfg) return;
    var cv = this.canvas, r = cv.getBoundingClientRect(); if (!r.width) return;
    var dpr = Math.min(window.devicePixelRatio || 1, 2), W = r.width, H = r.height;
    if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
    var ctx = this.ctx; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
    var m = { l: 50, r: 14, t: 12, b: 38 };
    var x0 = cfg.x.min, x1 = cfg.x.max, y0 = cfg.y.min, y1 = cfg.y.max;
    if (cfg.y.auto) {
      var lo = Infinity, hi = -Infinity;
      cfg.series.forEach(function (s) { s.points.forEach(function (p) { if (isFinite(p[1])) { lo = Math.min(lo, p[1]); hi = Math.max(hi, p[1]); } }); });
      (cfg.hlines || []).forEach(function (h) { if (isFinite(h.y) && h.y > lo - (hi - lo) && h.y < hi + (hi - lo)) { lo = Math.min(lo, h.y); hi = Math.max(hi, h.y); } });
      if (!isFinite(lo)) { lo = -1; hi = 1; }
      var pad = (hi - lo) * 0.08 || 0.1; y0 = Math.min(cfg.y.min != null ? cfg.y.min : Infinity, lo - pad); y1 = Math.max(cfg.y.max != null ? cfg.y.max : -Infinity, hi + pad);
    }
    if (cfg.x.auto) {
      var xl = Infinity, xh = -Infinity;
      cfg.series.forEach(function (s) { s.points.forEach(function (p) { if (isFinite(p[0])) { xl = Math.min(xl, p[0]); xh = Math.max(xh, p[0]); } }); });
      var px = (xh - xl) * 0.06 || 0.001; x0 = Math.max(cfg.x.floor != null ? cfg.x.floor : -Infinity, xl - px); x1 = xh + px;
    }
    var pw = W - m.l - m.r, ph = H - m.t - m.b;
    function X(v) { return m.l + (v - x0) / (x1 - x0) * pw; }
    function Y(v) { return m.t + (1 - (v - y0) / (y1 - y0)) * ph; }
    var xs = niceStep(x1 - x0, W < 420 ? 4 : 6), ys = niceStep(y1 - y0, H < 240 ? 4 : 5);
    ctx.font = "500 11px 'IBM Plex Mono', monospace"; ctx.lineWidth = 1;
    // grid
    ctx.strokeStyle = "rgba(200, 190, 255, 0.10)"; ctx.fillStyle = "rgba(214, 206, 245, 0.72)";
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (var v = Math.ceil(x0 / xs) * xs; v <= x1 + 1e-9; v += xs) { var gx = Math.round(X(v)) + 0.5; ctx.beginPath(); ctx.moveTo(gx, m.t); ctx.lineTo(gx, m.t + ph); ctx.stroke(); ctx.fillText(cfg.x.fmt ? cfg.x.fmt(v) : fmt(v, xs), gx, m.t + ph + 7); }
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    for (v = Math.ceil(y0 / ys) * ys; v <= y1 + 1e-9; v += ys) { var gy = Math.round(Y(v)) + 0.5; ctx.beginPath(); ctx.moveTo(m.l, gy); ctx.lineTo(m.l + pw, gy); ctx.stroke(); ctx.fillText(fmt(v, ys), m.l - 8, gy); }
    // zero axes
    ctx.strokeStyle = "rgba(220, 212, 255, 0.35)";
    if (y0 < 0 && y1 > 0) { ctx.beginPath(); ctx.moveTo(m.l, Math.round(Y(0)) + 0.5); ctx.lineTo(m.l + pw, Math.round(Y(0)) + 0.5); ctx.stroke(); }
    if (x0 < 0 && x1 > 0) { ctx.beginPath(); ctx.moveTo(Math.round(X(0)) + 0.5, m.t); ctx.lineTo(Math.round(X(0)) + 0.5, m.t + ph); ctx.stroke(); }
    // axis labels
    ctx.fillStyle = "rgba(230, 224, 255, 0.9)"; ctx.font = "600 11px 'IBM Plex Mono', monospace";
    ctx.textAlign = "right"; ctx.textBaseline = "alphabetic"; ctx.fillText(cfg.x.label, m.l + pw, H - 4);
    ctx.save(); ctx.translate(12, m.t + 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(cfg.y.label, 0, 0); ctx.restore();
    ctx.save(); ctx.beginPath(); ctx.rect(m.l, m.t, pw, ph); ctx.clip();
    (cfg.hlines || []).forEach(function (h) {
      if (!isFinite(h.y) || h.y < y0 || h.y > y1) return;
      ctx.strokeStyle = h.color; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(m.l, Y(h.y)); ctx.lineTo(m.l + pw, Y(h.y)); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = h.color; ctx.font = "600 10.5px 'IBM Plex Mono', monospace"; ctx.textAlign = "left"; ctx.textBaseline = "bottom"; ctx.fillText(h.label, m.l + 6, Y(h.y) - 3);
    });
    cfg.series.forEach(function (s) {
      if (!s.points.length) return;
      ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 2; ctx.setLineDash(s.dash || []); ctx.lineJoin = "round";
      if (s.glow) { ctx.shadowColor = s.color; ctx.shadowBlur = 8; }
      ctx.beginPath(); s.points.forEach(function (p, i) { if (i) ctx.lineTo(X(p[0]), Y(p[1])); else ctx.moveTo(X(p[0]), Y(p[1])); }); ctx.stroke();
      ctx.shadowBlur = 0; ctx.setLineDash([]);
      if (s.dots) s.points.forEach(function (p) {
        var hollow = p[2] && p[2].hollow;
        ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), 2.8, 0, Math.PI * 2);
        if (hollow) { ctx.strokeStyle = "#ffc45c"; ctx.lineWidth = 1.4; ctx.fillStyle = "rgba(10,8,30,1)"; ctx.fill(); ctx.stroke(); }
        else { ctx.fillStyle = s.color; ctx.fill(); }
      });
    });
    (cfg.marks || []).forEach(function (k) {
      ctx.fillStyle = "#fff"; ctx.shadowColor = k.color || "#b69cff"; ctx.shadowBlur = 14;
      ctx.beginPath(); ctx.arc(X(k.x), Y(k.y), 5, 0, Math.PI * 2); ctx.fill(); ctx.shadowBlur = 0;
      ctx.strokeStyle = k.color || "#b69cff"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(X(k.x), Y(k.y), 8.5, 0, Math.PI * 2); ctx.stroke();
    });
    ctx.restore();
    // hover read-out
    if (this.hover && cfg.series.length) {
      var hx = this.hover[0], hy = this.hover[1];
      if (hx >= m.l && hx <= m.l + pw && hy >= m.t && hy <= m.t + ph) {
        var best = null, bd = Infinity;
        cfg.series.forEach(function (s) { if (s.noHover) return; s.points.forEach(function (p) { var d = Math.hypot(X(p[0]) - hx, Y(p[1]) - hy); if (d < bd) { bd = d; best = { p: p, s: s }; } }); });
        if (best && bd < 60) {
          var bx = X(best.p[0]), by = Y(best.p[1]);
          ctx.strokeStyle = "rgba(230, 222, 255, 0.35)"; ctx.setLineDash([3, 3]);
          ctx.beginPath(); ctx.moveTo(bx, m.t); ctx.lineTo(bx, m.t + ph); ctx.stroke(); ctx.setLineDash([]);
          ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(bx, by, 3.5, 0, Math.PI * 2); ctx.fill();
          var text = cfg.tip ? cfg.tip(best.p, best.s) : best.s.name + "  " + best.p[0].toFixed(3) + ", " + best.p[1].toFixed(3);
          ctx.font = "500 11px 'IBM Plex Mono', monospace";
          var tw = ctx.measureText(text).width + 16, tx = Math.min(Math.max(bx + 10, m.l), m.l + pw - tw), ty = Math.max(m.t + 2, by - 32);
          ctx.fillStyle = "rgba(14, 10, 40, 0.92)"; ctx.strokeStyle = "rgba(196, 181, 253, 0.5)"; ctx.lineWidth = 1;
          if (ctx.roundRect) { ctx.beginPath(); ctx.roundRect(tx, ty, tw, 22, 6); ctx.fill(); ctx.stroke(); } else { ctx.fillRect(tx, ty, tw, 22); }
          ctx.fillStyle = "#f4f1ff"; ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.fillText(text, tx + 8, ty + 11);
        }
      }
    }
  };

  window.Chart = Chart;
})();
