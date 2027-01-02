/* Airfoil Lab application: editor, wind tunnel, results. */
(function () {
  "use strict";
  var A = window.Aero, HX = A.HANDLE_X, NH = HX.length;
  var $ = function (id) { return document.getElementById(id); };
  var fine = window.matchMedia("(pointer: fine)").matches;

  // ---------------- state ----------------
  var PRESETS = [
    { id: "0012", label: "NACA 0012", naca: [0, 0, 12] },
    { id: "2412", label: "NACA 2412", naca: [2, 4, 12] },
    { id: "4412", label: "NACA 4412", naca: [4, 4, 12] },
    { id: "0006", label: "NACA 0006", naca: [0, 0, 6] },
    { id: "6409", label: "NACA 6409", naca: [6, 4, 9] },
    { id: "4421", label: "NACA 4421", naca: [4, 4, 21] },
    { id: "sc", label: "Supercritical", wu: [0.16, 0.14, 0.18, 0.16, 0.2, 0.24], wl: [-0.15, -0.17, -0.22, -0.11, 0.0, 0.12] }
  ];
  var state = {
    hu: null, hl: null, name: "NACA 2412", preset: "2412", custom: false,
    naca: [2, 4, 12], alpha: 4, Re: 3e6, mach: 0.2, sym: false, vscale: window.innerWidth < 640 ? 2 : 1, compare: false, ran: false
  };
  var solver = null, analysis = null, baseSolver = null, sel = -1, hoverH = -1;
  var undoStack = [], redoStack = [];

  function wu() { return A.handlesToWeights(state.hu); }
  function wl() { return A.handlesToWeights(state.hl); }

  function nacaHandles(m, p, t) {
    var w = A.nacaWeights(m / 100, p / 10, t / 100);
    return { hu: A.weightsToHandles(w.upper), hl: A.weightsToHandles(w.lower) };
  }

  function fmtRe(re) { return re >= 1e6 ? (re / 1e6).toFixed(re < 1e7 ? 1 : 0) + " M" : Math.round(re / 1e3) + " k"; }
  function fmtPct(v, d) { return (v * 100).toFixed(d == null ? 1 : d) + "%"; }
  function fill(input) {
    var p = (input.value - input.min) / (input.max - input.min) * 100;
    input.style.setProperty("--fill", p + "%");
  }

  // ---------------- solve ----------------
  var solveQueued = false, idleTimer = 0;
  function rebuild(immediate) {
    if (immediate) return doRebuild();
    if (solveQueued) return; solveQueued = true;
    requestAnimationFrame(function () { solveQueued = false; doRebuild(); });
  }
  function doRebuild() {
    var u = wu(), l = wl();
    var t0 = performance.now();
    solver = new A.Solver(u, l, 80);
    var dt = performance.now() - t0;
    $("statSolve").textContent = dt < 10 ? dt.toFixed(1) : Math.round(dt);
    state.wu = u; state.wl = l;
    updateGeometry();
    drawEditor();
    analyze();
    clearTimeout(idleTimer);
    idleTimer = setTimeout(function () {
      flow.setDesign(solver, function (x) { return A.cstY(u, x); }, function (x) { return A.cstY(l, x); });
      flow.setCondition(state.alpha, analysis, state.mach);
      updateCharts();
      saveLocal();
    }, 180);
  }

  function analyze() {
    if (!solver) return;
    analysis = solver.analyze({ alpha: state.alpha, Re: state.Re, mach: state.mach });
    var mini = solver.analyze({ alpha: 4, Re: state.Re, mach: state.mach });
    $("miniCond").textContent = "α 4°, Re " + fmtRe(state.Re);
    $("mCl").textContent = mini.Cl.toFixed(3);
    $("mCd").textContent = mini.Cd.toFixed(4);
    $("mLD").textContent = mini.Cd > 0 ? Math.round(mini.LD) : "–";
    updateReadouts();
  }

  // ---------------- geometry readout ----------------
  function updateGeometry() {
    var g = A.geometryStats(state.wu, state.wl);
    $("gThick").textContent = fmtPct(g.tmax) + " at " + Math.round(g.xt * 100) + "%";
    $("gCamber").textContent = Math.abs(g.camber) < 0.0005 ? "0.0% (symmetric)" : fmtPct(g.camber) + " at " + Math.round(g.xc * 100) + "%";
    $("gRle").textContent = fmtPct(g.rLE, 2) + " c";
    $("gArea").textContent = (g.area).toFixed(4) + " c²";
    state.geo = g;
  }

  // ---------------- editor ----------------
  var ed = $("editor"), ectx = ed.getContext("2d"), tip = $("editorTip");
  var EV = { W: 0, H: 0, dpr: 1 };
  function edLayout() {
    var r = ed.getBoundingClientRect(); if (!r.width) return false;
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (ed.width !== Math.round(r.width * dpr) || ed.height !== Math.round(r.height * dpr)) { ed.width = Math.round(r.width * dpr); ed.height = Math.round(r.height * dpr); }
    EV.W = r.width; EV.H = r.height; EV.dpr = dpr;
    var padX = Math.max(22, r.width * 0.06);
    EV.x0 = padX; EV.c = r.width - 2 * padX;
    EV.sy = EV.c * state.vscale;
    var maxY = Math.max.apply(null, state.hu), minY = Math.min.apply(null, state.hl);
    var mid = (maxY + minY) / 2;
    EV.y0 = r.height * 0.5 + mid * EV.sy;
    return true;
  }
  function X(x) { return EV.x0 + x * EV.c; }
  function Y(y) { return EV.y0 - y * EV.sy; }
  function invY(py) { return (EV.y0 - py) / EV.sy; }

  function handlePos(i) { var up = i < NH, k = up ? i : i - NH; return [X(HX[k]), Y(up ? state.hu[k] : state.hl[k])]; }

  function drawEditor() {
    if (!state.wu || !edLayout()) return;
    var c = ectx, W = EV.W, H = EV.H;
    c.setTransform(EV.dpr, 0, 0, EV.dpr, 0, 0); c.clearRect(0, 0, W, H);
    // grid
    c.lineWidth = 1; c.font = "500 10.5px 'IBM Plex Mono', monospace"; c.textBaseline = "top"; c.textAlign = "center";
    for (var k = 0; k <= 10; k++) {
      var gx = Math.round(X(k / 10)) + 0.5;
      c.strokeStyle = k % 5 === 0 ? "rgba(200, 188, 255, 0.16)" : "rgba(200, 188, 255, 0.07)";
      c.beginPath(); c.moveTo(gx, 8); c.lineTo(gx, H - 22); c.stroke();
      if (k % 2 === 0 || W > 700) { c.fillStyle = "rgba(200, 192, 240, 0.55)"; c.fillText((k / 10).toFixed(1), gx, H - 17); }
    }
    var ystep = state.vscale > 1 ? 0.025 : 0.05;
    c.textAlign = "left"; c.textBaseline = "middle";
    for (var yv = -0.3; yv <= 0.3001; yv += ystep) {
      var gy = Math.round(Y(yv)) + 0.5; if (gy < 6 || gy > H - 24) continue;
      c.strokeStyle = Math.abs(yv) < 1e-6 ? "rgba(214, 202, 255, 0.3)" : "rgba(200, 188, 255, 0.07)";
      if (Math.abs(yv) < 1e-6) c.setLineDash([6, 5]);
      c.beginPath(); c.moveTo(X(-0.04), gy); c.lineTo(X(1.04), gy); c.stroke(); c.setLineDash([]);
      if (H < 320 && Math.round(Math.abs(yv) / ystep) % 2 === 1) continue;
      if (W > 520 && gy < 28) continue; // the legend sits here
      c.fillStyle = "rgba(200, 192, 240, 0.4)"; var yl = Math.abs(yv) < 1e-6 ? " 0" : (yv > 0 ? " " : "") + yv.toFixed(state.vscale > 1 ? 3 : 2); c.fillText(yl, 4, gy);
    }
    c.fillStyle = "rgba(200, 192, 240, 0.5)"; c.textAlign = "right"; c.textBaseline = "top";
    if (W > 520) c.fillText("x/c", W - 6, H - 17);
    if (state.vscale > 1) { c.textAlign = "right"; c.textBaseline = "top"; c.fillStyle = "rgba(255, 196, 92, 0.85)"; c.fillText("VERTICAL ×2", W - 8, 10); }
    // handle rails
    c.strokeStyle = "rgba(214, 202, 255, 0.1)"; c.setLineDash([2, 4]);
    HX.forEach(function (x) { c.beginPath(); c.moveTo(Math.round(X(x)) + 0.5, 10); c.lineTo(Math.round(X(x)) + 0.5, H - 24); c.stroke(); });
    c.setLineDash([]);
    // airfoil
    var g = A.contour(state.wu, state.wl, 120);
    c.beginPath();
    for (var i = 0; i < g.x.length; i++) { var px = X(g.x[i]), py = Y(g.y[i]); if (i) c.lineTo(px, py); else c.moveTo(px, py); }
    c.closePath();
    var grad = c.createLinearGradient(0, Y(0.1), 0, Y(-0.08));
    grad.addColorStop(0, "rgba(167, 139, 250, 0.42)"); grad.addColorStop(1, "rgba(76, 29, 149, 0.22)");
    c.fillStyle = grad; c.fill();
    c.save(); c.shadowColor = "rgba(167, 139, 250, 0.9)"; c.shadowBlur = 14; c.strokeStyle = "#e4dcff"; c.lineWidth = 2; c.stroke(); c.restore();
    // camber line
    c.beginPath();
    for (i = 0; i <= 100; i++) { var x = 0.5 * (1 - Math.cos(Math.PI * i / 100)); var ym = 0.5 * (A.cstY(state.wu, x) + A.cstY(state.wl, x)); if (i) c.lineTo(X(x), Y(ym)); else c.moveTo(X(x), Y(ym)); }
    c.strokeStyle = "rgba(255, 196, 92, 0.7)"; c.setLineDash([5, 4]); c.lineWidth = 1.2; c.stroke(); c.setLineDash([]);
    // max thickness marker
    var geo = state.geo;
    if (geo) {
      var tx = X(geo.xt), tyu = Y(A.cstY(state.wu, geo.xt)), tyl = Y(A.cstY(state.wl, geo.xt));
      c.strokeStyle = "rgba(126, 227, 255, 0.75)"; c.lineWidth = 1.2;
      c.beginPath(); c.moveTo(tx, tyu); c.lineTo(tx, tyl); c.moveTo(tx - 4, tyu); c.lineTo(tx + 4, tyu); c.moveTo(tx - 4, tyl); c.lineTo(tx + 4, tyl); c.stroke();
      c.fillStyle = "rgba(126, 227, 255, 0.95)"; c.font = "600 10.5px 'IBM Plex Mono', monospace"; c.textAlign = "left"; c.textBaseline = "middle";
      var tlx = tx + 8, tly = tyl - (tyl - tyu) * 0.28; // inside the section, clear of the control points
      c.fillText("t " + (geo.tmax * 100).toFixed(1) + "%", tlx, tly);
    }
    // control polygons
    [[state.hu, "rgba(212, 200, 255, 0.4)"], [state.hl, "rgba(142, 232, 255, 0.38)"]].forEach(function (pg) {
      c.beginPath(); c.moveTo(X(0), Y(0));
      for (var q = 0; q < NH; q++) c.lineTo(X(HX[q]), Y(pg[0][q]));
      c.lineTo(X(1), Y(0)); c.strokeStyle = pg[1]; c.lineWidth = 1; c.setLineDash([3, 4]); c.stroke(); c.setLineDash([]);
    });
    // handles
    var R = fine ? 6.5 : 8.5;
    for (i = 0; i < 2 * NH; i++) {
      var hp = handlePos(i), up = i < NH, active = i === sel || i === hoverH;
      c.beginPath(); c.arc(hp[0], hp[1], active ? R + 2 : R, 0, Math.PI * 2);
      c.fillStyle = up ? "#d4c8ff" : "#8ee8ff";
      c.save(); c.shadowColor = up ? "rgba(167, 139, 250, 1)" : "rgba(126, 227, 255, 1)"; c.shadowBlur = active ? 18 : 9; c.fill(); c.restore();
      c.lineWidth = 2; c.strokeStyle = "rgba(10, 8, 30, 0.9)"; c.stroke();
      if (i === sel && document.activeElement === ed) { c.beginPath(); c.arc(hp[0], hp[1], R + 6, 0, Math.PI * 2); c.strokeStyle = "rgba(255,255,255,0.8)"; c.lineWidth = 1.5; c.stroke(); }
    }
    // legend
    c.font = "600 10.5px 'IBM Plex Mono', monospace"; c.textAlign = "left"; c.textBaseline = "middle";
    var lx = 10, ly = 14;
    if (W > 520) [["#d4c8ff", "Upper points"], ["#8ee8ff", "Lower points"], ["rgba(255, 196, 92, 0.9)", "Camber line"]].forEach(function (it) {
      c.fillStyle = it[0]; c.beginPath(); c.arc(lx + 4, ly, 3.5, 0, Math.PI * 2); c.fill();
      c.fillStyle = "rgba(220, 212, 250, 0.75)"; c.fillText(it[1], lx + 12, ly); lx += c.measureText(it[1]).width + 30;
    });
  }

  function hit(px, py) {
    var best = -1, bd = fine ? 16 : 26;
    for (var i = 0; i < 2 * NH; i++) { var h = handlePos(i), d = Math.hypot(h[0] - px, h[1] - py); if (d < bd) { bd = d; best = i; } }
    return best;
  }
  function snapshot() { return { hu: state.hu.slice(), hl: state.hl.slice(), name: state.name, preset: state.preset, custom: state.custom, naca: state.naca.slice() }; }
  function pushUndo() { undoStack.push(snapshot()); if (undoStack.length > 80) undoStack.shift(); redoStack = []; updateUndo(); }
  function restore(s) { state.hu = s.hu.slice(); state.hl = s.hl.slice(); state.name = s.name; state.preset = s.preset; state.custom = s.custom; state.naca = s.naca.slice(); syncDesignUI(); rebuild(true); }
  function updateUndo() { $("undoBtn").disabled = !undoStack.length; $("redoBtn").disabled = !redoStack.length; }

  function setHandle(i, y) {
    var up = i < NH, k = up ? i : i - NH, minGap = 0.003;
    y = Math.max(-0.3, Math.min(0.3, y));
    var oldU = state.hu[k], oldL = state.hl[k];
    if (state.sym) {
      var v = Math.max(minGap / 2, Math.abs(y));
      state.hu[k] = v; state.hl[k] = -v;
    } else if (up) state.hu[k] = Math.max(y, state.hl[k] + minGap);
    else state.hl[k] = Math.min(y, state.hu[k] - minGap);
    // reject shapes whose surfaces cross anywhere
    var g = A.geometryStats(A.handlesToWeights(state.hu), A.handlesToWeights(state.hl));
    if (g.minThickness < 0.0008) { state.hu[k] = oldU; state.hl[k] = oldL; return false; }
    if (!state.custom) {
      state.custom = true; state.preset = null;
      if (/^NACA|^Supercritical/.test(state.name)) state.name = "My airfoil";
      syncDesignUI();
    }
    return true;
  }

  var drag = null;
  ed.addEventListener("touchstart", function (e) {
    var r = ed.getBoundingClientRect(), t = e.touches[0];
    if (hit(t.clientX - r.left, t.clientY - r.top) >= 0) e.preventDefault();
  }, { passive: false });
  ed.addEventListener("pointerdown", function (e) {
    var r = ed.getBoundingClientRect(), i = hit(e.clientX - r.left, e.clientY - r.top);
    if (i < 0) return;
    e.preventDefault();
    try { ed.setPointerCapture(e.pointerId); } catch (_) {}
    pushUndo(); drag = { i: i, id: e.pointerId, dy: handlePos(i)[1] - (e.clientY - r.top) }; sel = i;
    ed.classList.add("grabbing"); showTip(i); drawEditor();
  });
  ed.addEventListener("pointermove", function (e) {
    var r = ed.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
    if (drag && e.pointerId === drag.id) {
      if (setHandle(drag.i, invY(py + drag.dy))) rebuild();
      showTip(drag.i); return;
    }
    var h = hit(px, py);
    if (h !== hoverH) { hoverH = h; ed.classList.toggle("grab", h >= 0); drawEditor(); }
  });
  function endDrag(e) {
    if (!drag || (e && e.pointerId !== drag.id)) return;
    drag = null; ed.classList.remove("grabbing"); tip.hidden = true; drawEditor();
  }
  ed.addEventListener("pointerup", endDrag); ed.addEventListener("pointercancel", endDrag);
  ed.addEventListener("pointerleave", function () { if (!drag && hoverH >= 0) { hoverH = -1; ed.classList.remove("grab"); drawEditor(); } });
  function showTip(i) {
    var up = i < NH, k = up ? i : i - NH, h = handlePos(i);
    tip.hidden = false; tip.style.left = h[0] + "px"; tip.style.top = h[1] + "px";
    tip.textContent = (up ? "Upper" : "Lower") + " · x/c " + HX[k].toFixed(3) + " · y/c " + (up ? state.hu[k] : state.hl[k]).toFixed(4);
  }
  ed.addEventListener("focus", function () { if (sel < 0) sel = 0; drawEditor(); });
  ed.addEventListener("blur", function () { tip.hidden = true; drawEditor(); });
  ed.addEventListener("keydown", function (e) {
    var step = e.shiftKey ? 0.01 : 0.002;
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") { sel = (sel + (e.key === "ArrowRight" ? 1 : -1) + 2 * NH) % (2 * NH); showTip(sel); drawEditor(); e.preventDefault(); }
    else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      if (sel < 0) sel = 0;
      pushUndo();
      var cur = sel < NH ? state.hu[sel] : state.hl[sel - NH];
      if (setHandle(sel, cur + (e.key === "ArrowUp" ? step : -step))) rebuild();
      showTip(sel); e.preventDefault();
    }
  });
  document.addEventListener("keydown", function (e) {
    if (!(e.ctrlKey || e.metaKey) || e.key.toLowerCase() !== "z") return;
    var t = (e.target.tagName || "").toLowerCase(); if (t === "input" && e.target.type === "text") return;
    e.preventDefault(); if (e.shiftKey) redo(); else undo();
  });
  function undo() { if (!undoStack.length) return; redoStack.push(snapshot()); restore(undoStack.pop()); updateUndo(); }
  function redo() { if (!redoStack.length) return; undoStack.push(snapshot()); restore(redoStack.pop()); updateUndo(); }
  $("undoBtn").addEventListener("click", undo); $("redoBtn").addEventListener("click", redo);

  $("symBtn").addEventListener("click", function () {
    state.sym = !state.sym; this.setAttribute("aria-pressed", state.sym);
    if (state.sym) {
      pushUndo();
      for (var k = 0; k < NH; k++) { var t = Math.max(0.0015, (state.hu[k] - state.hl[k]) / 2); state.hu[k] = t; state.hl[k] = -t; }
      if (!state.custom || state.naca[0]) { state.custom = true; state.preset = null; if (/^NACA|^Supercritical/.test(state.name)) state.name = "My airfoil"; }
      syncDesignUI(); rebuild(true);
    }
  });
  $("vscaleBtn").addEventListener("click", function () { state.vscale = state.vscale > 1 ? 1 : 2; this.setAttribute("aria-pressed", state.vscale > 1); drawEditor(); });
  $("designName").addEventListener("input", function () { state.name = this.value || "My airfoil"; saveLocal(); });

  // presets + NACA sliders
  var presetBox = $("presets");
  PRESETS.forEach(function (p) {
    var b = document.createElement("button"); b.type = "button"; b.className = "chip"; b.textContent = p.label.replace("NACA ", ""); b.dataset.id = p.id;
    b.title = p.label; b.setAttribute("aria-pressed", "false");
    b.addEventListener("click", function () { pushUndo(); applyPreset(p); });
    presetBox.appendChild(b);
  });
  function applyPreset(p) {
    if (p.naca) { var h = nacaHandles(p.naca[0], p.naca[1], p.naca[2]); state.hu = h.hu; state.hl = h.hl; state.naca = p.naca.slice(); }
    else { state.hu = A.weightsToHandles(p.wu); state.hl = A.weightsToHandles(p.wl); }
    state.preset = p.id; state.custom = false; state.name = p.label; state.sym = false; $("symBtn").setAttribute("aria-pressed", "false");
    syncDesignUI(); rebuild(true);
  }
  ["nM", "nP", "nT"].forEach(function (id) {
    var el = $(id);
    el.addEventListener("pointerdown", function () { pushUndo(); });
    el.addEventListener("keydown", function () { pushUndo(); });
    el.addEventListener("input", function () {
      var m = +$("nM").value, p = +$("nP").value, t = +$("nT").value;
      state.naca = [m, p, t];
      var h = nacaHandles(m, m ? p : 0, t); state.hu = h.hu; state.hl = h.hl;
      var code = "" + m + (m ? p : 0) + (t < 10 ? "0" + t : t);
      state.name = "NACA " + code; state.custom = false;
      var match = PRESETS.filter(function (q) { return q.naca && q.naca[0] === m && (q.naca[1] === p || !m) && q.naca[2] === t; })[0];
      state.preset = match ? match.id : null;
      if (state.sym && m) { state.sym = false; $("symBtn").setAttribute("aria-pressed", "false"); }
      syncDesignUI(); rebuild();
    });
  });
  function syncDesignUI() {
    $("designName").value = state.name;
    var tag = $("designTag"); tag.textContent = state.custom ? "Custom" : "Preset"; tag.classList.toggle("custom", state.custom);
    Array.prototype.forEach.call(presetBox.children, function (b) { b.setAttribute("aria-pressed", String(b.dataset.id === state.preset && !state.custom)); });
    var m = state.naca[0], p = state.naca[1], t = state.naca[2];
    $("nM").value = m; $("nP").value = p || 4; $("nT").value = t;
    $("oM").textContent = m + "%"; $("oP").textContent = (m ? (p || 4) * 10 + "%" : "–"); $("oT").textContent = t + "%";
    $("nP").disabled = !m;
    var nc = $("nacaCode");
    if (state.custom || state.preset === "sc") { nc.textContent = state.preset === "sc" ? "Not a NACA shape" : "Custom shape"; nc.classList.add("dim"); }
    else { nc.textContent = "NACA " + m + (m ? p : 0) + (t < 10 ? "0" + t : t); nc.classList.remove("dim"); }
    ["nM", "nP", "nT"].forEach(function (id) { fill($(id)); });
  }

  // import / export / share
  function note(msg) { var n = $("fileNote"); n.textContent = msg; clearTimeout(note.t); note.t = setTimeout(function () { n.textContent = ""; }, 4000); }
  $("exportBtn").addEventListener("click", function () {
    var txt = A.toSelig(state.wu, state.wl, state.name, 80);
    var blob = new Blob([txt], { type: "text/plain" }), a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = (state.name || "airfoil").replace(/[^\w\-]+/g, "_").toLowerCase() + ".dat";
    document.body.appendChild(a); a.click(); setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 0);
    note("Saved " + a.download + " (161 points, Selig format).");
  });
  $("importBtn").addEventListener("click", function () { $("importFile").click(); });
  $("importFile").addEventListener("change", function () {
    var f = this.files[0]; if (!f) return;
    var rd = new FileReader();
    rd.onload = function () {
      try {
        var w = A.parseDat(String(rd.result));
        pushUndo();
        state.hu = A.weightsToHandles(w.upper); state.hl = A.weightsToHandles(w.lower);
        var first = String(rd.result).split(/\r?\n/)[0].trim();
        state.name = first && !/^[\d\s.\-+eE]+$/.test(first) ? first.slice(0, 40) : f.name.replace(/\.\w+$/, "");
        state.custom = true; state.preset = null; syncDesignUI(); rebuild(true);
        note("Imported " + f.name + ", fitted with CST curves.");
      } catch (err) { note(err.message || "That file could not be read."); }
    };
    rd.readAsText(f); this.value = "";
  });
  function encode() {
    var r = function (v) { return Math.round(v * 1e5); };
    return state.hu.map(r).concat(state.hl.map(r)).join(".") + "~" + encodeURIComponent(state.name);
  }
  function decode(s) {
    var parts = s.split("~"), nums = parts[0].split(".").map(Number);
    if (nums.length !== 2 * NH || nums.some(function (n) { return !isFinite(n); })) return null;
    return { hu: nums.slice(0, NH).map(function (n) { return n / 1e5; }), hl: nums.slice(NH).map(function (n) { return n / 1e5; }), name: parts[1] ? decodeURIComponent(parts[1]) : "Shared airfoil" };
  }
  $("shareBtn").addEventListener("click", function () {
    var url = location.origin + location.pathname + "?d=" + encode() + "&a=" + state.alpha + "#design";
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(url).then(function () { note("Link copied. Anyone who opens it gets this exact shape."); }, function () { note(url); });
    else note(url);
  });
  function saveLocal() { try { localStorage.setItem("airfoil-lab", JSON.stringify({ d: encode(), a: state.alpha, re: state.Re, m: state.mach })); } catch (_) {} }

  // ---------------- tunnel ----------------
  var flow = new FlowView($("tunnelCanvas"), { particles: 470 });
  var running = false;
  function setRunning(on) {
    running = on;
    if (on) { flow.run(); state.ran = true; } else flow.pause();
    ($("runBtn").querySelector(".fx-label") || $("runBtn")).textContent = on ? "Pause airflow" : (state.ran ? "Resume airflow" : "Run airflow test");
    $("runOverlay").classList.toggle("gone", on || state.ran);
    var chip = $("tunnelState");
    chip.innerHTML = on ? '<i class="live-dot"></i>Airflow on' : '<i class="live-dot idle"></i>' + (state.ran ? "Paused" : "Ready");
    updateReadouts();
  }
  $("runBtn").addEventListener("click", function () { setRunning(!running); });
  $("runOverlay").addEventListener("click", function () { setRunning(true); });
  $("resetFlow").addEventListener("click", function () { flow.resetTrails(); if (running) { flow.spinStart = performance.now(); } });
  $("toTunnel").addEventListener("click", function () { setTimeout(function () { if (!running) setRunning(true); }, 900); });
  flow.onFrame = function (spin) { if (spin < 1) updateReadouts(spin); else if (!updateReadouts.full) updateReadouts(1); };
  document.querySelectorAll("[data-layer]").forEach(function (b) {
    b.addEventListener("click", function () {
      var k = b.dataset.layer, on = b.getAttribute("aria-pressed") !== "true";
      b.setAttribute("aria-pressed", on); flow.opts[k] = on;
      if (k === "smoke" && !on) flow.tctx.clearRect(0, 0, flow.W, flow.H);
      flow.draw();
    });
  });

  function condChanged() {
    $("oAlpha").textContent = state.alpha.toFixed(1) + "°";
    $("oRe").textContent = fmtRe(state.Re);
    $("oMach").textContent = state.mach.toFixed(2);
    $("tunnelHud").textContent = "α " + state.alpha.toFixed(1) + "° · Re " + fmtRe(state.Re) + " · M " + state.mach.toFixed(2);
    ["alpha", "re", "mach"].forEach(function (id) { fill($(id)); });
    analyze();
    flow.setCondition(state.alpha, analysis, state.mach);
    scheduleCharts(); saveLocal();
  }
  $("alpha").addEventListener("input", function () { state.alpha = +this.value; condChanged(); });
  $("re").addEventListener("input", function () { var v = Math.pow(10, +this.value); state.Re = v >= 1e6 ? Math.round(v / 1e5) * 1e5 : Math.round(v / 1e4) * 1e4; condChanged(); });
  $("mach").addEventListener("input", function () { state.mach = +this.value; condChanged(); });

  function updateReadouts(spin) {
    var an = analysis; if (!an) return;
    var show = state.ran;
    var k = spin == null ? 1 : spin;
    updateReadouts.full = k >= 1;
    if (!show) {
      ["rCl", "rCd", "rLD", "rCm"].forEach(function (id) { $(id).textContent = "—"; });
      $("rCounts").innerHTML = "C<sub>d</sub>";
      $("statusLines").innerHTML = '<span class="status">Run the test to measure lift and drag.</span>';
      return;
    }
    $("rCl").textContent = (an.Cl * k).toFixed(3);
    $("rClNote").textContent = Math.abs(an.ClInviscid - an.Cl) > 0.005 ? "Cl · " + an.ClInviscid.toFixed(3) + " before stall correction" : "Cl";
    $("rCd").textContent = (an.Cd * k).toFixed(4);
    $("rLD").textContent = an.Cd > 0 ? (an.LD * k).toFixed(1) : "–";
    $("rCm").textContent = (an.Cm * k).toFixed(3);
    $("rCounts").innerHTML = "C<sub>d</sub> · " + Math.round(an.Cd * 1e4 * k) + " counts" + (an.separated ? " (lower bound)" : "");
    if (k < 1) return;
    var lines = [];
    var tu = an.upper.transition, tl = an.lower.transition;
    lines.push(["", "Transition to turbulence at " + (tu != null ? Math.round(tu * 100) + "%" : "none") + " chord on top, " + (tl != null ? Math.round(tl * 100) + "%" : "none") + " underneath"]);
    var su = an.upper.separation, sl = an.lower.separation;
    if (su != null && su < 0.92) lines.push(["warn", "Upper-surface flow separates at " + Math.round(su * 100) + "% chord. The wing is stalling, so real lift will be lower than shown."]);
    else if (su != null) lines.push(["warn", "Trailing-edge separation is starting on the upper surface (" + Math.round(su * 100) + "% chord)."]);
    if (sl != null) lines.push(["warn", "Lower-surface flow separates at " + Math.round(sl * 100) + "% chord."]);
    if (an.upper.laminarSeparation != null && (tu == null || Math.abs(an.upper.laminarSeparation - tu) < 0.02) && state.Re < 1e6) lines.push(["warn", "Laminar separation bubble near " + Math.round(an.upper.laminarSeparation * 100) + "% chord, typical at low Reynolds numbers."]);
    if (an.supersonic) lines.push(["warn", "Local flow goes supersonic (minimum Cₚ " + an.cpMin.toFixed(2) + " is past the critical " + an.cpCrit.toFixed(2) + "). Shocks would form here, so treat these numbers with care."]);
    if (su == null && sl == null) lines.push(["ok", "Flow stays attached on both surfaces."]);
    $("statusLines").innerHTML = lines.map(function (l) { return '<span class="status ' + l[0] + '">' + l[1] + "</span>"; }).join("");
  }

  // ---------------- charts ----------------
  var cpChart = new Chart($("cpChart")), clChart = new Chart($("clChart")), polarChart = new Chart($("polarChart"));
  var chartTimer = 0;
  function scheduleCharts() { clearTimeout(chartTimer); chartTimer = setTimeout(updateCharts, 60); }
  function splitCp(an) {
    var up = [], lo = [];
    for (var i = 0; i < an.cp.length; i++) (i > an.stagIndex ? up : lo).push([an.xm[i], -an.cp[i]]);
    lo.reverse();
    return { up: up, lo: lo };
  }
  function updateCharts() {
    if (!solver || !analysis) return;
    var an = analysis, s = splitCp(an), cmp = state.compare;
    if (cmp && !baseSolver) { var bw = A.nacaWeights(0, 0, 0.12); baseSolver = new A.Solver(bw.upper, bw.lower, 80); }
    var series = [
      { name: "Upper", points: s.up, color: "#cdbfff", width: 2.2, glow: true },
      { name: "Lower", points: s.lo, color: "#7ee3ff", width: 2.2, glow: true }
    ];
    if (cmp) {
      var ba = baseSolver.analyze({ alpha: state.alpha, Re: state.Re, mach: state.mach }), bs = splitCp(ba);
      series.unshift({ name: "NACA 0012 upper", points: bs.up, color: "rgba(170, 165, 200, 0.7)", width: 1.4, dash: [5, 4] }, { name: "NACA 0012 lower", points: bs.lo, color: "rgba(170, 165, 200, 0.7)", width: 1.4, dash: [5, 4] });
    }
    var hl = [];
    if (state.mach > 0.05 && isFinite(an.cpCrit)) hl.push({ y: -an.cpCrit, color: "rgba(255, 196, 92, 0.9)", label: "Critical  −Cₚ* = " + (-an.cpCrit).toFixed(2) });
    cpChart.set({
      x: { min: 0, max: 1, label: "x/c" }, y: { auto: true, label: "−Cp" }, series: series, hlines: hl,
      tip: function (p, sr) { return sr.name + " · x/c " + p[0].toFixed(3) + " · Cp " + (-p[1]).toFixed(3); }
    });
    document.querySelectorAll(".chart-card").forEach(function (c) { c.classList.toggle("comparing", cmp); });

    var pol = solver.polar({ Re: state.Re, mach: state.mach }, -8, 18, 1);
    var clPts = pol.map(function (p) { return [p.alpha, p.Cl, { hollow: p.sepX != null && p.sepX < 0.92 }]; });
    var clSeries = [{ name: "This design", points: clPts, color: "#b69cff", width: 2.2, dots: true, glow: true }];
    var polarPts = pol.filter(function (p) { return p.Cd > 0 && p.Cd < 0.08; }).map(function (p) { return [p.Cd, p.Cl, { hollow: p.sepX != null && p.sepX < 0.92, a: p.alpha }]; });
    var polSeries = [{ name: "This design", points: polarPts, color: "#b69cff", width: 2.2, dots: true, glow: true }];
    if (cmp) {
      var bp = baseSolver.polar({ Re: state.Re, mach: state.mach }, -8, 18, 1);
      clSeries.unshift({ name: "NACA 0012", points: bp.map(function (p) { return [p.alpha, p.Cl]; }), color: "rgba(170, 165, 200, 0.7)", width: 1.4, dash: [5, 4] });
      polSeries.unshift({ name: "NACA 0012", points: bp.filter(function (p) { return p.Cd > 0 && p.Cd < 0.08; }).map(function (p) { return [p.Cd, p.Cl, { a: p.alpha }]; }), color: "rgba(170, 165, 200, 0.7)", width: 1.4, dash: [5, 4] });
    }
    clChart.set({
      x: { min: -8, max: 18, label: "α (deg)", fmt: function (v) { return v.toFixed(0) + "°"; } }, y: { auto: true, label: "Cl" }, series: clSeries,
      marks: [{ x: state.alpha, y: an.Cl }],
      tip: function (p, sr) { return sr.name + " · α " + p[0].toFixed(0) + "° · Cl " + p[1].toFixed(3) + (p[2] && p[2].hollow ? " · separating" : ""); }
    });
    polarChart.set({
      x: { auto: true, floor: 0, label: "Cd" }, y: { auto: true, label: "Cl" }, series: polSeries,
      marks: an.Cd < 0.08 ? [{ x: an.Cd, y: an.Cl }] : [],
      tip: function (p, sr) { return sr.name + " · α " + (p[2] ? p[2].a : "") + "° · Cd " + p[0].toFixed(4) + " · Cl " + p[1].toFixed(3); }
    });
    $("resultsCond").textContent = state.name + " at Re " + fmtRe(state.Re) + ", Mach " + state.mach.toFixed(2) + ". The ringed point is α " + state.alpha.toFixed(1) + "°.";
  }
  $("compareBtn").addEventListener("click", function () { state.compare = !state.compare; this.setAttribute("aria-pressed", state.compare); updateCharts(); });

  // ---------------- hero preview ----------------
  (function hero() {
    var hv = new FlowView($("heroFlow"), { particles: 340, wideScale: 0.62, compactScale: 0.66, centerX: 0.5, markers: false });
    var w = A.nacaWeights(0.04, 0.4, 0.12), s = new A.Solver(w.upper, w.lower, 80);
    hv.setDesign(s, function (x) { return A.cstY(w.upper, x); }, function (x) { return A.cstY(w.lower, x); });
    hv.setCondition(6, s.analyze({ alpha: 6, Re: 3e6 }), 0);
    hv.run();
  })();

  // ---------------- boot ----------------
  function boot() {
    var q = new URLSearchParams(location.search), loaded = false;
    var saved = null; try { saved = JSON.parse(localStorage.getItem("airfoil-lab") || "null"); } catch (_) {}
    var d = q.get("d") ? decode(q.get("d")) : null;
    if (!d && saved && saved.d) { d = decode(saved.d); if (d) { state.Re = saved.re || state.Re; state.mach = saved.m != null ? saved.m : state.mach; state.alpha = saved.a != null ? saved.a : state.alpha; } }
    if (d) {
      state.hu = d.hu; state.hl = d.hl; state.name = d.name; state.custom = true; state.preset = null; loaded = true;
      var match = PRESETS.filter(function (p) { return p.label === d.name; })[0];
      if (match) { applyPreset(match); }
    }
    if (q.get("a") && isFinite(+q.get("a"))) state.alpha = Math.max(-8, Math.min(18, +q.get("a")));
    if (!loaded) applyPreset(PRESETS[1]);
    $("alpha").value = state.alpha; $("re").value = Math.log10(state.Re); $("mach").value = state.mach;
    $("vscaleBtn").setAttribute("aria-pressed", state.vscale > 1);
    syncDesignUI(); updateUndo();
    rebuild(true);
    condChanged();
    setRunning(false);
    if ("ResizeObserver" in window) new ResizeObserver(function () { drawEditor(); }).observe(ed);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(function () { drawEditor(); updateCharts(); });
  }
  boot();
})();
