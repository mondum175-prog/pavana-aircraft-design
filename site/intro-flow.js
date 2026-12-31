/* PAVANA landing airflow.
   Before the window opens, air streams across the screen and parts around it
   the way flow parts around a body in a wind tunnel: it speeds up over the
   shoulders, closes back together behind, and leaves a soft wake. The cursor
   stirs the stream as well. The window itself is cut out of this layer, so
   what you see through it is the same moving sky that sits behind the site,
   and opening the window carries you straight into it. */
(function () {
  "use strict";
  const intro = document.getElementById("intro");
  const canvas = intro && intro.querySelector(".intro-flow");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const trail = document.createElement("canvas");
  const tctx = trail.getContext("2d");
  const bg = document.createElement("canvas");
  const bctx = bg.getContext("2d");
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  let W = 0, H = 0, dpr = 1, parts = [], running = false, raf = 0, last = 0, t = 0;
  let hole = { ix: 37, iy: 22, round: 28, e: 0 };
  const mouse = { x: -1e4, y: -1e4, vx: 0, vy: 0 };

  function size() {
    dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    const w = canvas.clientWidth || window.innerWidth, h = canvas.clientHeight || window.innerHeight;
    W = Math.round(w * dpr); H = Math.round(h * dpr);
    for (const c of [canvas, trail, bg]) { c.width = W; c.height = H; }
    const g = bctx.createRadialGradient(W * 0.5, H * 0.48, 0, W * 0.5, H * 0.5, Math.hypot(W, H) * 0.62);
    g.addColorStop(0, "#1c2a3f");
    g.addColorStop(0.55, "#121c2b");
    g.addColorStop(1, "#090e16");
    bctx.fillStyle = g; bctx.fillRect(0, 0, W, H);
    const count = Math.min(1700, Math.round((W * H) / (dpr * dpr) / 700));
    parts = [];
    for (let i = 0; i < count; i++) parts.push(spawn({}, true));
  }

  function spawn(p, anywhere) {
    // most air enters from the left; some is seeded mid-stream so the wake never runs empty
    const mid = anywhere || Math.random() < 0.3;
    p.x = mid ? Math.random() * W : -Math.random() * 40 * dpr;
    p.y = Math.random() * H;
    if (mid && W) {
      const b = box();
      for (let k = 0; k < 8 && sdf(b, p.x, p.y) < 4 * dpr; k++) { p.x = Math.random() * W; p.y = Math.random() * H; }
    }
    p.life = (anywhere ? Math.random() : 1) * (200 + Math.random() * 500);
    p.seed = Math.random() * 6.283;
    return p;
  }

  // rounded box matching the window's clip-path
  function box() {
    const hx = Math.max(0, W * (0.5 - hole.ix / 100)), hy = Math.max(0, H * (0.5 - hole.iy / 100));
    const r = Math.min(hole.round * dpr, hx, hy);
    return { cx: W / 2, cy: H / 2, hx, hy, r };
  }
  function sdf(b, x, y) {
    const qx = Math.abs(x - b.cx) - (b.hx - b.r), qy = Math.abs(y - b.cy) - (b.hy - b.r);
    return Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0) - b.r;
  }

  const BUCKETS = 5;
  const paths = Array.from({ length: BUCKETS }, () => []);
  const colors = [
    "rgba(110, 170, 235, 0.30)", "rgba(140, 195, 250, 0.42)", "rgba(175, 215, 255, 0.55)",
    "rgba(210, 232, 255, 0.70)", "rgba(240, 248, 255, 0.88)"
  ];

  function step(dt) {
    const b = box();
    const U = 2.1 * dpr * dt;
    const L = Math.max(70 * dpr, b.hy * 0.55);
    for (const list of paths) list.length = 0;
    for (const p of parts) {
      let vx = U, vy = Math.sin(p.x * 0.0035 / dpr + t * 0.5 + p.seed) * 0.22 * U;
      const d = sdf(b, p.x, p.y);
      if (d < L * 4) {
        const e = 1.5 * dpr;
        let nx = sdf(b, p.x + e, p.y) - sdf(b, p.x - e, p.y);
        let ny = sdf(b, p.x, p.y + e) - sdf(b, p.x, p.y - e);
        const nl = Math.hypot(nx, ny) || 1; nx /= nl; ny /= nl;
        const w = Math.exp(-Math.max(d, 0) / L);
        const vn = vx * nx + vy * ny;
        vx -= nx * vn * w; vy -= ny * vn * w;           // slide around the body, never into it
        const boost = 1 + 0.85 * w;                      // faster over the shoulders
        vx *= boost; vy *= boost;
        if (p.x > b.cx) {                                // behind the body the stream closes back in
          const behind = Math.min(1, (p.x - b.cx) / Math.max(1, b.hx));
          const dy = p.y - b.cy, span = Math.max(b.hy, 40 * dpr);
          const close = Math.exp(-Math.max(0, p.x - b.cx - b.hx) / (span * 1.6)) * behind;
          vy -= Math.sign(dy) * Math.min(1, Math.abs(dy) / span) * 0.55 * U * close;
          // and a soft wake curls off the trailing side
          vy += Math.sin(p.y * 0.03 / dpr + t * 2.4 + p.x * 0.012 / dpr) * 0.9 * U * w * behind;
        }
      }
      // the cursor stirs a small eddy
      const mx = p.x - mouse.x, my = p.y - mouse.y, md = mx * mx + my * my, R = 110 * dpr;
      if (md < R * R * 4) {
        const k = Math.exp(-md / (R * R));
        vx += (-my / R) * 1.6 * U * k + mouse.vx * 0.04 * k;
        vy += (mx / R) * 1.6 * U * k + mouse.vy * 0.04 * k;
      }
      const x0 = p.x, y0 = p.y;
      p.x += vx; p.y += vy; p.life -= dt;
      if (p.x > W + 20 * dpr || p.y < -20 * dpr || p.y > H + 20 * dpr || p.life < 0 || sdf(b, p.x, p.y) < 0) { spawn(p, false); continue; }
      const s = Math.hypot(vx, vy) / U;
      const k = Math.max(0, Math.min(BUCKETS - 1, Math.floor((s - 0.75) * 3.2)));
      paths[k].push(x0, y0, p.x, p.y);
    }
  }

  function render() {
    // fade the trails toward transparent, then draw this frame's segments
    tctx.globalCompositeOperation = "destination-out";
    tctx.fillStyle = "rgba(0,0,0,0.09)";
    tctx.fillRect(0, 0, W, H);
    tctx.globalCompositeOperation = "lighter";
    tctx.lineWidth = 1.1 * dpr;
    tctx.lineCap = "round";
    for (let k = 0; k < BUCKETS; k++) {
      const a = paths[k];
      if (!a.length) continue;
      tctx.strokeStyle = colors[k];
      tctx.beginPath();
      for (let i = 0; i < a.length; i += 4) { tctx.moveTo(a[i], a[i + 1]); tctx.lineTo(a[i + 2], a[i + 3]); }
      tctx.stroke();
    }
    compose();
  }

  // lay the stream over the page with the window cut out at its current size
  function compose() {
    ctx.globalCompositeOperation = "source-over";
    ctx.clearRect(0, 0, W, H);
    ctx.drawImage(bg, 0, 0);
    ctx.drawImage(trail, 0, 0);
    const b = box();
    // a faint rim of light where the air meets the window
    ctx.lineWidth = 1.2 * dpr;
    ctx.strokeStyle = `rgba(200, 228, 255, ${(0.35 * (1 - hole.e)).toFixed(3)})`;
    rr(ctx, b); ctx.stroke();
    // cut the window out, so the live sky behind shows through
    ctx.globalCompositeOperation = "destination-out";
    rr(ctx, b); ctx.fill();
    ctx.globalCompositeOperation = "source-over";
    canvas.style.opacity = String(Math.max(0, Math.min(1, (0.92 - hole.e) / 0.5)));
  }
  function rr(c, b) {
    const x = b.cx - b.hx, y = b.cy - b.hy, w = b.hx * 2, h = b.hy * 2, r = b.r;
    c.beginPath();
    if (c.roundRect) c.roundRect(x, y, w, h, r); else c.rect(x, y, w, h);
  }

  // the air moves only while the window is still opening and motion isn't paused
  function flowing() { return hole.e < 0.995 && !document.documentElement.classList.contains("motion-paused"); }

  function frame(now) {
    raf = 0;
    const dt = last ? Math.min(2.5, (now - last) / 16.67) : 1;
    last = now; t += dt / 60;
    if (flowing()) { step(dt); render(); }
    if (running) raf = requestAnimationFrame(frame);
  }
  function play() { if (running) return; running = true; last = 0; raf = requestAnimationFrame(frame); }
  function stop() { running = false; if (raf) cancelAnimationFrame(raf); raf = 0; }

  window.addEventListener("intro-hole", () => { if (window.__introHole) hole = window.__introHole; if (!running || !flowing()) compose(); });
  window.addEventListener("resize", () => { size(); render(); });
  window.addEventListener("pointermove", (ev) => {
    const r = canvas.getBoundingClientRect();
    const x = (ev.clientX - r.left) * dpr, y = (ev.clientY - r.top) * dpr;
    mouse.vx = mouse.x > -1e3 ? x - mouse.x : 0; mouse.vy = mouse.y > -1e3 ? y - mouse.y : 0;
    mouse.x = x; mouse.y = y;
  }, { passive: true });
  document.addEventListener("pointerleave", () => { mouse.x = mouse.y = -1e4; });
  document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); else if (visible) play(); });

  let visible = true;
  new IntersectionObserver((es) => { visible = es[0].isIntersecting; if (visible && !document.hidden) play(); else stop(); }).observe(intro);
  size();
  if (window.__introHole) hole = window.__introHole;
  for (let i = 0; i < 90; i++) { step(1); render(); }   // start with the stream already flowing
  render();
  play();
  window.__introFlow = { get count() { return parts.length; }, get running() { return running; } };
})();
