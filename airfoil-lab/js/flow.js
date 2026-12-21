/* Wind-tunnel view: animated particles, streamlines, pressure field and surface markers.
 * The airfoil is drawn pitched by alpha in a horizontal freestream (wind-tunnel convention).
 * Velocities come from the panel solution: two unit fields are tabulated on a body-frame grid
 * once per geometry (so changing alpha is instant), and points close to the surface use the
 * exact panel velocity.
 */
(function () {
  "use strict";
  var DEG = Math.PI / 180;
  var GX0 = -1.4, GX1 = 2.4, GY0 = -1.3, GY1 = 1.3, GNX = 200, GNY = 136;

  function lerp(a, b, t) { return a + (b - a) * t; }
  function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }

  // speed colour ramp: deep violet (slow) -> lavender -> cyan -> white (fast)
  var STOPS = [[0.0, [124, 77, 255]], [0.45, [178, 150, 255]], [0.72, [120, 220, 255]], [1.0, [240, 250, 255]]];
  function ramp(t) {
    t = clamp(t, 0, 1);
    for (var i = 1; i < STOPS.length; i++) if (t <= STOPS[i][0]) {
      var a = STOPS[i - 1], b = STOPS[i], k = (t - a[0]) / (b[0] - a[0]);
      return [Math.round(lerp(a[1][0], b[1][0], k)), Math.round(lerp(a[1][1], b[1][1], k)), Math.round(lerp(a[1][2], b[1][2], k))];
    }
    return STOPS[STOPS.length - 1][1];
  }
  var NB = 18, BUCKET_COLORS = [];
  for (var bi = 0; bi < NB; bi++) { var c = ramp(bi / (NB - 1)); BUCKET_COLORS.push("rgba(" + c[0] + "," + c[1] + "," + c[2] + ",0.78)"); }

  function FlowView(canvas, opts) {
    this.canvas = canvas; this.ctx = canvas.getContext("2d");
    this.opts = Object.assign({ particles: 900, smoke: true, streamlines: true, field: true, surfaceCp: false, markers: true, compactScale: 0.62, wideScale: 0.5, centerX: 0.47 }, opts || {});
    this.trail = document.createElement("canvas"); this.tctx = this.trail.getContext("2d");
    this.fieldCanvas = document.createElement("canvas"); this.fctx = this.fieldCanvas.getContext("2d");
    this.alpha = 0; this.solver = null; this.st = null; this.analysis = null;
    this.running = false; this.visible = true; this.spin = 0; this.spinStart = 0;
    this.grid = null; this.gridReady = false; this.gridJob = 0;
    this.streams = []; this.tmp = [0, 0, 0, 0]; this.tmp2 = [0, 0];
    this.lastT = 0; this.raf = 0; this.onFrame = null;
    var self = this;
    this._loop = function (t) { self.frame(t); };
    if ("ResizeObserver" in window) new ResizeObserver(function () { self.resize(); }).observe(canvas);
    window.addEventListener("resize", function () { self.resize(); });
    if ("IntersectionObserver" in window) new IntersectionObserver(function (es) { self.visible = es[0].isIntersecting; if (self.visible) self.kick(); }, { threshold: 0.01 }).observe(canvas);
    this.resize();
  }

  FlowView.prototype.resize = function () {
    var r = this.canvas.getBoundingClientRect(); if (!r.width) return;
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var W = Math.round(r.width * dpr), H = Math.round(r.height * dpr);
    if (W === this.canvas.width && H === this.canvas.height) return;
    this.canvas.width = W; this.canvas.height = H; this.trail.width = W; this.trail.height = H;
    this.dpr = dpr; this.W = W; this.H = H;
    var narrow = r.width < 640;
    this.S = narrow ? W * this.opts.compactScale : Math.min(W * this.opts.wideScale, H * 1.15);
    this.cx = W * (narrow ? 0.5 : this.opts.centerX); this.cy = H * 0.5;
    this.xd0 = (0 - this.cx) / this.S + 0.5; this.xd1 = (W - this.cx) / this.S + 0.5;
    this.yd0 = -(H - this.cy) / this.S; this.yd1 = this.cy / this.S;
    var n = Math.round(this.opts.particles * Math.min(1, (r.width * r.height) / (1100 * 480)));
    this.nParticles = Math.max(220, n);
    this.initParticles();
    this.buildField(); this.buildStreams(); this.draw();
  };

  FlowView.prototype.toPx = function (xd, yd) { return [this.cx + (xd - 0.5) * this.S, this.cy - yd * this.S]; };
  FlowView.prototype.bodyToDisplay = function (x, y) {
    var ca = Math.cos(this.alpha * DEG), sa = Math.sin(this.alpha * DEG);
    return [0.25 + (x - 0.25) * ca + y * sa, -(x - 0.25) * sa + y * ca];
  };

  FlowView.prototype.setDesign = function (solver, upperFn, lowerFn) {
    this.solver = solver;
    // surface tables for inside tests and separation effects
    var N = 400; this.tab = { yu: new Float32Array(N + 1), yl: new Float32Array(N + 1), N: N };
    for (var i = 0; i <= N; i++) { this.tab.yu[i] = upperFn(i / N); this.tab.yl[i] = lowerFn(i / N); }
    this.gridReady = false; this.startGrid();
    this.st = solver.strengths(this.alpha);
    this.buildField(); this.buildStreams(); this.draw();
  };

  FlowView.prototype.setCondition = function (alpha, analysis, mach) {
    this.alpha = alpha; this.analysis = analysis; this.mach = mach || 0;
    if (this.solver) this.st = this.solver.strengths(alpha);
    this.buildField(); this.buildStreams(); this.draw();
  };

  FlowView.prototype.startGrid = function () {
    var self = this, job = ++this.gridJob, solver = this.solver;
    var g = { ux: new Float32Array(GNX * GNY), vx: new Float32Array(GNX * GNY), uy: new Float32Array(GNX * GNY), vy: new Float32Array(GNX * GNY) };
    var row = 0, out = [0, 0, 0, 0];
    function work() {
      if (job !== self.gridJob) return;
      var t0 = performance.now();
      while (row < GNY && performance.now() - t0 < 7) {
        var y = GY0 + (GY1 - GY0) * row / (GNY - 1);
        for (var i = 0; i < GNX; i++) {
          var x = GX0 + (GX1 - GX0) * i / (GNX - 1), k = row * GNX + i;
          solver.unitVelocities(x, y, out);
          g.ux[k] = out[0]; g.vx[k] = out[1]; g.uy[k] = out[2]; g.vy[k] = out[3];
        }
        row++;
      }
      if (row < GNY) requestAnimationFrame(work);
      else { self.grid = g; self.gridReady = true; self.buildField(); self.buildStreams(); self.draw(); }
    }
    requestAnimationFrame(work);
  };

  FlowView.prototype.surfaceAt = function (x) {
    var t = this.tab; if (!t) return null;
    var f = clamp(x, 0, 1) * t.N, i = Math.min(t.N - 1, Math.floor(f)), k = f - i;
    return [lerp(t.yu[i], t.yu[i + 1], k), lerp(t.yl[i], t.yl[i + 1], k)];
  };

  /** velocity in display frame at display point (xd,yd); returns false if inside the body */
  FlowView.prototype.velocity = function (xd, yd, out) {
    var a = this.alpha * DEG, ca = Math.cos(a), sa = Math.sin(a);
    var x = 0.25 + (xd - 0.25) * ca - yd * sa, y = (xd - 0.25) * sa + yd * ca;
    var ub, vb;
    if (x > -0.002 && x < 1.002 && this.tab) {
      var s = this.surfaceAt(x);
      if (y < s[0] + 0.0005 && y > s[1] - 0.0005) return false;
    }
    var near = x > -0.08 && x < 1.08 && y > -0.2 && y < 0.24;
    if ((near || !this.gridReady) && this.solver && this.st) {
      this.solver.velocity(this.st, x, y, this.tmp2); ub = this.tmp2[0]; vb = this.tmp2[1];
    } else if (this.gridReady) {
      var fx = (x - GX0) / (GX1 - GX0) * (GNX - 1), fy = (y - GY0) / (GY1 - GY0) * (GNY - 1);
      if (fx < 0 || fy < 0 || fx >= GNX - 1 || fy >= GNY - 1) { ub = ca; vb = sa; }
      else {
        var i = fx | 0, j = fy | 0, tx = fx - i, ty = fy - j, k = j * GNX + i, g = this.grid;
        var w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
        var uxs = g.ux[k] * w00 + g.ux[k + 1] * w10 + g.ux[k + GNX] * w01 + g.ux[k + GNX + 1] * w11;
        var vxs = g.vx[k] * w00 + g.vx[k + 1] * w10 + g.vx[k + GNX] * w01 + g.vx[k + GNX + 1] * w11;
        var uys = g.uy[k] * w00 + g.uy[k + 1] * w10 + g.uy[k + GNX] * w01 + g.uy[k + GNX + 1] * w11;
        var vys = g.vy[k] * w00 + g.vy[k + 1] * w10 + g.vy[k + GNX] * w01 + g.vy[k + GNX + 1] * w11;
        ub = ca * uxs + sa * uys; vb = ca * vxs + sa * vys;
      }
    } else { ub = ca; vb = sa; }
    var sp = Math.hypot(ub, vb); if (sp > 2.6) { ub *= 2.6 / sp; vb *= 2.6 / sp; }
    out[0] = ub * ca + vb * sa; out[1] = -ub * sa + vb * ca;
    out[2] = x; out[3] = y;
    return true;
  };

  /** extra disturbance behind a separation point (dead-air region) */
  FlowView.prototype.separationFactor = function (x, y) {
    var an = this.analysis; if (!an) return 0;
    var f = 0, s;
    var su = an.upper.separation, sl = an.lower.separation;
    var sev = function (sx) { return Math.max(0.12, Math.min(1, (1 - sx) / 0.25)); };
    if (su != null && x > su - 0.01 && x < 1.9) {
      s = this.surfaceAt(Math.min(x, 1));
      var h = 0.012 + 0.5 * (x - su) * (1 + Math.max(0, an.alpha) * 0.06);
      var d = y - s[0];
      if (d > -0.01 && d < h) f = Math.max(f, (1 - d / h) * sev(su));
    }
    if (sl != null && x > sl - 0.01 && x < 1.9) {
      s = this.surfaceAt(Math.min(x, 1));
      var h2 = 0.012 + 0.4 * (x - sl), d2 = s[1] - y;
      if (d2 > -0.01 && d2 < h2) f = Math.max(f, (1 - d2 / h2) * sev(sl));
    }
    return f;
  };

  FlowView.prototype.initParticles = function () {
    var n = this.nParticles;
    this.px = new Float32Array(n); this.py = new Float32Array(n); this.life = new Float32Array(n);
    for (var i = 0; i < n; i++) this.respawn(i, true);
    this.tctx && this.tctx.clearRect(0, 0, this.W, this.H);
  };
  FlowView.prototype.respawn = function (i, anywhere) {
    var rows = 46, r = Math.floor(Math.random() * rows);
    var span = this.yd1 - this.yd0;
    this.py[i] = this.yd0 + span * (r + 0.5 + (Math.random() - 0.5) * 0.18) / rows;
    this.px[i] = anywhere ? lerp(this.xd0, this.xd1, Math.random()) : this.xd0 - Math.random() * 0.08;
    this.life[i] = 0;
  };

  FlowView.prototype.buildStreams = function () {
    this.streams = [];
    if (!this.solver || !this.W) return;
    var n = this.W / this.dpr < 640 ? 20 : 30, out = [0, 0, 0, 0];
    var span = this.yd1 - this.yd0;
    for (var k = 0; k < n; k++) {
      var y = this.yd0 + span * (k + 0.5) / n, x = this.xd0 - 0.02, pts = [x, y], steps = 0;
      while (x < this.xd1 + 0.02 && steps < 900) {
        var hs = Math.abs(x - 0.5) < 0.62 && Math.abs(y) < 0.3 ? 0.006 : 0.02;
        if (!this.velocity(x, y, out)) break;
        var sp = Math.hypot(out[0], out[1]) || 1e-3;
        var mx = x + 0.5 * hs * out[0] / sp, my = y + 0.5 * hs * out[1] / sp;
        if (!this.velocity(mx, my, out)) break;
        sp = Math.hypot(out[0], out[1]) || 1e-3;
        x += hs * out[0] / sp; y += hs * out[1] / sp; steps++;
        if (steps % 2 === 0) pts.push(x, y);
      }
      this.streams.push(pts);
    }
  };

  FlowView.prototype.buildField = function () {
    if (!this.W || !this.solver) return;
    var fw = Math.max(90, Math.round(this.W / this.dpr / 7)), fh = Math.round(fw * this.H / this.W);
    this.fieldCanvas.width = fw; this.fieldCanvas.height = fh;
    var img = this.fctx.createImageData(fw, fh), d = img.data, out = [0, 0, 0, 0], M = this.mach || 0;
    var beta = Math.sqrt(1 - M * M);
    for (var j = 0; j < fh; j++) for (var i = 0; i < fw; i++) {
      var xd = this.xd0 + (this.xd1 - this.xd0) * (i + 0.5) / fw, yd = this.yd1 - (this.yd1 - this.yd0) * (j + 0.5) / fh;
      var k = (j * fw + i) * 4;
      if (!this.velocity(xd, yd, out)) { d[k + 3] = 0; continue; }
      var cp = 1 - (out[0] * out[0] + out[1] * out[1]);
      if (M) cp = cp / (beta + (M * M / (1 + beta)) * cp / 2);
      if (cp >= 0) { var a = Math.min(1, cp) ; d[k] = 236; d[k + 1] = 72; d[k + 2] = 200; d[k + 3] = Math.round(170 * Math.pow(a, 0.8)); }
      else { var b = Math.min(1, -cp / 1.6); d[k] = 70; d[k + 1] = 140 + 80 * b; d[k + 2] = 255; d[k + 3] = Math.round(150 * Math.pow(b, 0.75)); }
    }
    this.fctx.putImageData(img, 0, 0);
  };

  FlowView.prototype.run = function () {
    if (!this.running) { this.running = true; this.spinStart = performance.now(); this.spin = 0; this.kick(); }
  };
  FlowView.prototype.pause = function () { this.running = false; this.draw(); };
  FlowView.prototype.resetTrails = function () { this.initParticles(); this.draw(); };
  FlowView.prototype.kick = function () {
    if (!this.raf && this.running && this.visible) { this.lastT = 0; this.raf = requestAnimationFrame(this._loop); }
  };

  FlowView.prototype.frame = function (t) {
    this.raf = 0;
    if (!this.running || !this.visible) return;
    var dt = this.lastT ? Math.min(0.05, (t - this.lastT) / 1000) : 0.016; this.lastT = t;
    var k = Math.min(1, (t - this.spinStart) / 1600); this.spin = 1 - Math.pow(1 - k, 3);
    this.step(dt);
    this.draw();
    if (this.onFrame) this.onFrame(this.spin);
    this.raf = requestAnimationFrame(this._loop);
  };

  FlowView.prototype.step = function (dt) {
    if (!this.solver) return;
    var ctx = this.tctx, n = this.nParticles, out = [0, 0, 0, 0];
    var speed = 0.62 * this.spin * dt * (this.opts.speed || 1);
    ctx.globalCompositeOperation = "destination-out";
    ctx.fillStyle = "rgba(0,0,0," + (0.085 + 0.06 * (1 - this.spin)) + ")";
    ctx.fillRect(0, 0, this.W, this.H);
    ctx.globalCompositeOperation = "lighter";
    if (!this.opts.smoke) return;
    var segs = []; for (var b = 0; b < NB; b++) segs.push([]);
    var S = this.S, cx = this.cx, cy = this.cy;
    for (var i = 0; i < n; i++) {
      var x = this.px[i], y = this.py[i];
      if (!this.velocity(x, y, out)) { this.respawn(i, false); continue; }
      var u = out[0], v = out[1], sf = this.separationFactor(out[2], out[3]);
      if (sf > 0) {
        var turb = sf * 0.9;
        u = u * (1 - 0.75 * sf) + (Math.random() - 0.5) * turb * 1.6;
        v = v * (1 - 0.6 * sf) + (Math.random() - 0.5) * turb * 1.6;
      }
      var nx = x + u * speed, ny = y + v * speed;
      if (nx > this.xd1 + 0.05 || ny < this.yd0 - 0.1 || ny > this.yd1 + 0.1) { this.respawn(i, false); continue; }
      var bucket = Math.min(NB - 1, Math.max(0, Math.round((Math.hypot(out[0], out[1]) - 0.45) / 1.25 * (NB - 1))));
      segs[bucket].push(cx + (x - 0.5) * S, cy - y * S, cx + (nx - 0.5) * S, cy - ny * S);
      this.px[i] = nx; this.py[i] = ny; this.life[i] += dt;
    }
    ctx.lineWidth = 1.2 * this.dpr; ctx.lineCap = "round";
    for (b = 0; b < NB; b++) {
      var sg = segs[b]; if (!sg.length) continue;
      ctx.strokeStyle = BUCKET_COLORS[b]; ctx.beginPath();
      for (var q = 0; q < sg.length; q += 4) { ctx.moveTo(sg[q], sg[q + 1]); ctx.lineTo(sg[q + 2], sg[q + 3]); }
      ctx.stroke();
    }
    ctx.globalCompositeOperation = "source-over";
  };

  FlowView.prototype.draw = function () {
    var ctx = this.ctx, W = this.W, H = this.H; if (!W || !this.solver) return;
    ctx.clearRect(0, 0, W, H);
    var on = this.running ? 1 : 0.55;
    if (this.opts.field && this.fieldCanvas.width) {
      ctx.save(); ctx.globalAlpha = 0.85 * (this.running ? 0.35 + 0.65 * this.spin : 0.6);
      ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
      ctx.drawImage(this.fieldCanvas, 0, 0, W, H); ctx.restore();
    }
    if (this.opts.streamlines) {
      ctx.save(); ctx.lineWidth = 1 * this.dpr; ctx.strokeStyle = "rgba(200, 190, 255," + (0.16 + 0.1 * on) + ")";
      ctx.beginPath();
      for (var s = 0; s < this.streams.length; s++) {
        var p = this.streams[s];
        for (var i = 0; i < p.length; i += 2) {
          var X = this.cx + (p[i] - 0.5) * this.S, Y = this.cy - p[i + 1] * this.S;
          if (i === 0) ctx.moveTo(X, Y); else ctx.lineTo(X, Y);
        }
      }
      ctx.stroke(); ctx.restore();
    }
    if (this.running) ctx.drawImage(this.trail, 0, 0);
    this.drawAirfoil(ctx);
  };

  FlowView.prototype.drawAirfoil = function (ctx) {
    var X = this.solver.X, Y = this.solver.Y, self = this, pts = [];
    for (var i = 0; i < X.length; i++) { var d = this.bodyToDisplay(X[i], Y[i]); pts.push(this.toPx(d[0], d[1])); }
    ctx.save();
    ctx.beginPath(); pts.forEach(function (p, i) { if (i) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]); }); ctx.closePath();
    var g = ctx.createLinearGradient(0, this.cy - 0.12 * this.S, 0, this.cy + 0.12 * this.S);
    g.addColorStop(0, "#2a2163"); g.addColorStop(0.55, "#120f33"); g.addColorStop(1, "#07061a");
    ctx.fillStyle = g; ctx.shadowColor = "rgba(150, 110, 255, 0.85)"; ctx.shadowBlur = 18 * this.dpr; ctx.fill();
    ctx.shadowBlur = 0; ctx.lineWidth = 1.6 * this.dpr; ctx.strokeStyle = "rgba(214, 200, 255, 0.95)"; ctx.stroke();
    var an = this.analysis;
    if (this.opts.surfaceCp && an) {
      ctx.lineWidth = 4 * this.dpr; ctx.lineCap = "round";
      for (i = 0; i < an.cp.length; i++) {
        var cp = an.cp[i], col;
        if (cp < 0) { var t = Math.min(1, -cp / 2); col = "rgba(" + Math.round(120 - 50 * t) + "," + Math.round(200 + 40 * t) + ",255,0.95)"; }
        else { var u = Math.min(1, cp); col = "rgba(240," + Math.round(140 - 70 * u) + ",220,0.95)"; }
        ctx.strokeStyle = col; ctx.beginPath(); ctx.moveTo(pts[i][0], pts[i][1]); ctx.lineTo(pts[i + 1][0], pts[i + 1][1]); ctx.stroke();
      }
    }
    if (this.opts.markers && an) {
      var st = this.bodyToDisplay(an.stag.x, an.stag.y), sp = this.toPx(st[0], st[1]);
      ctx.fillStyle = "#fff"; ctx.shadowColor = "#fff"; ctx.shadowBlur = 10 * this.dpr;
      ctx.beginPath(); ctx.arc(sp[0], sp[1], 3.2 * this.dpr, 0, Math.PI * 2); ctx.fill(); ctx.shadowBlur = 0;
      function mark(x, upper, color, label) {
        var s = self.surfaceAt(x), yb = upper ? s[0] : s[1], d = self.bodyToDisplay(x, yb), p = self.toPx(d[0], d[1]);
        var dir = upper ? -1 : 1, len = 14 * self.dpr;
        ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 1.4 * self.dpr;
        ctx.beginPath(); ctx.moveTo(p[0], p[1] + dir * 3 * self.dpr); ctx.lineTo(p[0], p[1] + dir * len); ctx.stroke();
        ctx.font = "600 " + Math.round(10.5 * self.dpr) + "px 'IBM Plex Mono', monospace"; ctx.textAlign = "center";
        ctx.fillText(label, p[0], p[1] + dir * (len + 5 * self.dpr) + (upper ? 0 : 8 * self.dpr));
      }
      if (an.upper.transition != null) mark(an.upper.transition, true, "rgba(125, 230, 255, 0.95)", "TR");
      if (an.lower.transition != null) mark(an.lower.transition, false, "rgba(125, 230, 255, 0.95)", "TR");
      if (an.upper.separation != null) mark(an.upper.separation, true, "rgba(255, 196, 92, 1)", "SEP");
      if (an.lower.separation != null) mark(an.lower.separation, false, "rgba(255, 196, 92, 1)", "SEP");
    }
    ctx.restore();
  };

  window.FlowView = FlowView;
})();
