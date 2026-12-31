"use strict";
// Interactive particle model of the A-71, built from the dimensions in its
// OpenVSP model (fuselage, main wing, tails, nacelles, pylons). Drag to spin;
// move the cursor through the model to disturb the particles. Plain WebGL, no
// libraries.
(function () {
  const canvas = document.getElementById("plane3d");
  if (!canvas) return;
  const gl = canvas.getContext("webgl", { alpha: true, antialias: false, premultipliedAlpha: false });
  if (!gl) { canvas.closest(".plane3d-card")?.classList.add("no-webgl"); return; }

  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ---------- geometry from the VSP3 model (metres; x aft, y right, z up) ----------
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;
  const pts = [], cps = [];
  // cp: an illustrative surface-pressure pattern (stagnation at noses and leading
  // edges, suction over the upper wing), used only for the reveal colouring
  const push = (x, y, z, cp = 0) => { pts.push(x, y, z); cps.push(cp); };

  function fuselage(x0, y0, z0, L, w, h, noseEnd, tailStart, tailRise, tailMin, n) {
    let made = 0;
    while (made < n) {
      const t = rnd(), th = rnd() * Math.PI * 2;
      let f = 1, dz = 0;
      if (t < noseEnd) { const u = 1 - t / noseEnd; f = Math.sqrt(1 - u * u); }
      else if (t > tailStart) { const u = (t - tailStart) / (1 - tailStart); f = 1 - (1 - tailMin) * Math.pow(u, 1.4); dz = tailRise * u * u; }
      if (rnd() > f) continue;
      let cp = -0.15;
      if (t < noseEnd) cp = Math.max(-0.45, 1 - 1.7 * t / noseEnd);
      else if (t > tailStart) cp = -0.1 + 0.35 * (t - tailStart) / (1 - tailStart);
      push(x0 + t * L, y0 + 0.5 * w * f * Math.cos(th), z0 + dz + 0.5 * h * f * Math.sin(th), cp);
      made++;
    }
  }

  // Lifting surface: list of segments {span, c0, c1}, quarter-chord sweep (deg),
  // dihedral (deg), thickness/chord. vertical: span goes up (+z) instead of +y.
  function surface(xLE, yRoot, zRoot, segs, sweep, dihedral, tc, n, opts = {}) {
    const total = segs.reduce((a, s) => a + s.span, 0);
    const area = segs.reduce((a, s) => a + s.span * (s.c0 + s.c1) / 2, 0);
    const tanS = Math.tan(sweep * Math.PI / 180), cd = Math.cos(dihedral * Math.PI / 180), sd = Math.sin(dihedral * Math.PI / 180);
    const xqc0 = xLE + 0.25 * segs[0].c0;
    for (const side of opts.mirror ? [1, -1] : [1]) {
      let s0 = 0;
      for (const seg of segs) {
        const m = Math.round(n * (seg.span * (seg.c0 + seg.c1) / 2) / area);
        for (let i = 0; i < m; i++) {
          const a = rnd(), s = s0 + a * seg.span, c = seg.c0 + (seg.c1 - seg.c0) * a;
          const xle = xqc0 + s * tanS - 0.25 * c;
          const u = (1 - Math.cos(rnd() * Math.PI)) / 2;
          const half = 5 * tc * (0.2969 * Math.sqrt(u) - 0.126 * u - 0.3516 * u * u + 0.2843 * u ** 3 - 0.1015 * u ** 4);
          const camber = (opts.camber || 0) * 4 * u * (1 - u);
          const upper = rnd() < 0.5;
          const nrm = (upper ? half : -half) + camber;
          const x = xle + u * c;
          let cp = upper && !opts.vertical ? -1.25 * Math.exp(-u * 5) - 0.25 * (1 - u) : 0.25 * (1 - u) - 0.25 * Math.exp(-u * 6);
          if (u < 0.015) cp = 1 - u * 40;
          if (opts.vertical) push(x, side * nrm * c, zRoot + s, cp * 0.5);
          else push(x, side * (yRoot + s * cd), zRoot + s * sd + nrm * c, cp);
        }
        s0 += seg.span;
      }
      void total;
    }
  }

  fuselage(0, 0, 0, 39.5, 4.0, 4.2, 0.12, 0.84, 1.1, 0.12, 9500);
  surface(13.7, 1.6, -1.3, [{ span: 0.4, c0: 9.55, c1: 9.55 }, { span: 6.88, c0: 9.55, c1: 5.73 }, { span: 12.8, c0: 5.73, c1: 2.39 }], 25, 5, 0.139, 4700, { mirror: true, camber: 0.012 });
  surface(34.6, 0.6, 1.2, [{ span: 1.96, c0: 4.25, c1: 2.55 }, { span: 3.64, c0: 2.55, c1: 1.49 }], 30, 0, 0.1, 1000, { mirror: true });
  surface(32.4, 0, 2.0, [{ span: 2.1, c0: 6.99, c1: 4.19 }, { span: 3.9, c0: 4.19, c1: 2.1 }], 35, 0, 0.1, 1700, { vertical: true });
  for (const y of [5.6, -5.6]) {
    fuselage(16.5, y, -2.4, 3.8, 2.1, 2.1, 0.16, 0.7, 0, 0.62, 1300);
    // pylon: thin plate between nacelle top and wing underside
    for (let i = 0; i < 160; i++) push(17.4 + rnd() * 2.6, y + (rnd() - 0.5) * 0.18, -1.4 + rnd() * 0.55, 0);
  }

  const N = pts.length / 3;
  // centre and scale to about unit half-length; display axes: X = aft, Y = up, Z = toward viewer (port side)
  let cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < N; i++) { cx += pts[i * 3]; cy += pts[i * 3 + 1]; cz += pts[i * 3 + 2]; }
  cx /= N; cy /= N; cz /= N;
  const S = 1 / 20;
  const home = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) {
    home[i * 3] = -(pts[i * 3] - cx) * S;      // nose to the right at yaw 0
    home[i * 3 + 1] = (pts[i * 3 + 2] - cz) * S;
    home[i * 3 + 2] = (pts[i * 3 + 1] - cy) * S;
  }

  const off = new Float32Array(N * 3), vel = new Float32Array(N * 3), energy = new Float32Array(N);
  const reveal = new Float32Array(N), cpA = Float32Array.from(cps);
  const pos = new Float32Array(N * 3), seedA = new Float32Array(N);
  for (let i = 0; i < N; i++) seedA[i] = rnd();

  // ---------- GL ----------
  const vs = `
    attribute vec3 aPos; attribute float aE; attribute float aR; attribute float aV; attribute float aCp;
    uniform mat3 uRot; uniform float uD, uF, uAspect, uSize;
    varying float vE; varying float vDepth; varying float vV; varying float vCp;
    void main() {
      vec3 p = uRot * aPos;
      float w = uD - p.z;
      gl_Position = vec4(uF * p.x / uAspect, uF * p.y, 0.0, w);
      gl_PointSize = uSize * (uD / w) * (0.75 + 0.5 * aR) * (1.0 + 0.9 * aE);
      vE = aE; vV = aV; vCp = aCp; vDepth = clamp(p.z * 0.6 + 0.5, 0.0, 1.0);
    }`;
  const fs = `
    precision mediump float;
    uniform vec3 uColor; uniform float uGain;
    varying float vE; varying float vDepth; varying float vV; varying float vCp;
    vec3 pressure(float cp) {
      // suction (negative) blue -> cyan -> green -> yellow -> red (stagnation)
      float t = clamp(cp * 0.6 + 0.55, 0.0, 1.0);
      vec3 a = mix(vec3(0.1, 0.25, 1.0), vec3(0.1, 0.9, 1.0), smoothstep(0.0, 0.3, t));
      a = mix(a, vec3(0.3, 1.0, 0.45), smoothstep(0.3, 0.5, t));
      a = mix(a, vec3(1.0, 0.9, 0.2), smoothstep(0.5, 0.7, t));
      return mix(a, vec3(1.0, 0.2, 0.15), smoothstep(0.7, 1.0, t));
    }
    void main() {
      vec2 c = gl_PointCoord - 0.5;
      float r = dot(c, c);
      if (r > 0.25) discard;
      float a = smoothstep(0.25, 0.0, r);
      vec3 hot = vec3(0.95, 0.98, 1.0);
      vec3 base = mix(uColor * (0.55 + 0.45 * vDepth), pressure(vCp) * (0.7 + 0.3 * vDepth), clamp(vV, 0.0, 1.0));
      vec3 col = mix(base, hot, clamp(vE * (1.0 - 0.7 * vV), 0.0, 1.0));
      gl_FragColor = vec4(col, a * (0.4 + 0.3 * vDepth + 0.3 * vE + 0.2 * vV) * uGain);
    }`;
  function sh(type, src) { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; }
  const prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, vs));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(prog);
  gl.useProgram(prog);
  const buf = (data, name, size, usage) => {
    const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, usage);
    const loc = gl.getAttribLocation(prog, name); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
    return b;
  };
  const posBuf = buf(pos, "aPos", 3, gl.DYNAMIC_DRAW);
  const eBuf = buf(energy, "aE", 1, gl.DYNAMIC_DRAW);
  const vBuf = buf(reveal, "aV", 1, gl.DYNAMIC_DRAW);
  buf(seedA, "aR", 1, gl.STATIC_DRAW);
  buf(cpA, "aCp", 1, gl.STATIC_DRAW);
  const U = (n) => gl.getUniformLocation(prog, n);
  const uColor = U("uColor"), uRot = U("uRot"), uD = U("uD"), uF = U("uF"), uAspect = U("uAspect"), uSize = U("uSize"), uGain = U("uGain");
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
  gl.disable(gl.DEPTH_TEST);

  const D = 3.2;
  let W = 1, H = 1, dpr = 1, F = 2.6;
  function resize() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    W = canvas.clientWidth; H = canvas.clientHeight;
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    gl.viewport(0, 0, canvas.width, canvas.height);
    // fit: model half-length ~1 should fill ~85% of the half-width (or height on narrow screens)
    F = Math.min(0.95 * (W / H) * (D - 0.6), 0.95 * (D - 0.6) / 0.5);
  }

  // ---------- interaction ----------
  const AUTO = reduceMotion ? 0 : 0.0028;
  let yaw = -0.65, pitch = 0.3, yawVel = AUTO, pitchVel = 0;
  let mode = "disintegrate";
  // click momentum: each click flings the model and moves to the next colour
  const palette = [[0.49, 0.78, 1.0], [1.0, 0.78, 0.32], [0.62, 1.0, 0.82], [0.78, 0.66, 1.0], [0.92, 0.95, 1.0]];
  let colorIdx = 0;
  const color = palette[0].slice();
  const pointer = { x: -1e4, y: -1e4, vx: 0, vy: 0, inside: false, down: false, lastMove: 0, dragged: false, downX: 0, downY: 0 };
  const shocks = []; // {x, y, t}

  function setPointer(e) { const r = canvas.getBoundingClientRect(); pointer.x = e.clientX - r.left; pointer.y = e.clientY - r.top; pointer.inside = true; }
  canvas.addEventListener("pointerenter", (e) => { setPointer(e); });
  canvas.addEventListener("pointerleave", () => { pointer.inside = false; pointer.x = pointer.y = -1e4; });
  canvas.addEventListener("pointerdown", (e) => {
    setPointer(e);
    pointer.down = true; pointer.dragged = false; pointer.downX = pointer.x; pointer.downY = pointer.y;
    canvas.setPointerCapture?.(e.pointerId);
  });
  canvas.addEventListener("pointerup", (e) => {
    if (pointer.down && !pointer.dragged) fling(pointer.x, pointer.y);
    pointer.down = false;
    canvas.releasePointerCapture?.(e.pointerId);
    if (e.pointerType !== "mouse") { pointer.inside = false; pointer.x = pointer.y = -1e4; }
  });
  canvas.addEventListener("pointercancel", () => { pointer.down = false; });
  canvas.addEventListener("pointermove", (e) => {
    const ox = pointer.x, oy = pointer.y;
    setPointer(e);
    if (ox > -1e3) { pointer.vx = pointer.x - ox; pointer.vy = pointer.y - oy; }
    pointer.lastMove = performance.now();
    if (pointer.down) {
      if (Math.hypot(pointer.x - pointer.downX, pointer.y - pointer.downY) > 6) pointer.dragged = true;
      if (pointer.dragged) { yawVel = pointer.vx * 0.006; pitchVel = pointer.vy * 0.004; }
    }
  });
  canvas.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fling(W / 2 + W * 0.1, H / 2); }
    if (e.key === "ArrowLeft") yawVel -= 0.03;
    if (e.key === "ArrowRight") yawVel += 0.03;
  });

  function fling(x, y) {
    const side = x < W / 2 ? -1 : 1;
    yawVel += side * (0.07 + 0.05 * Math.min(1, Math.abs(x - W / 2) / (W / 2)));
    pitchVel += (y < H / 2 ? -1 : 1) * 0.012;
    shocks.push({ x, y, t: performance.now() });
    colorIdx = (colorIdx + 1) % palette.length;
  }

  // toggle squash: the knob stretches as it slides, then lands round
  const sw = document.getElementById("planeModeSwitch");
  if (sw) {
    const labels = document.querySelectorAll(".plane3d-modes .mode-label");
    const set = (on) => {
      mode = on ? "reveal" : "disintegrate";
      sw.setAttribute("aria-checked", String(on));
      labels.forEach((l) => l.classList.toggle("is-on", (l.dataset.side === "on") === on));
      sw.classList.remove("squash"); void sw.offsetWidth; sw.classList.add("squash");
    };
    sw.addEventListener("click", () => set(sw.getAttribute("aria-checked") !== "true"));
    labels.forEach((l) => l.addEventListener("click", () => set(l.dataset.side === "on")));
  }

  // ---------- simulation ----------
  const R = new Float32Array(9);
  function rotation() {
    const cyw = Math.cos(yaw), syw = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    // rows of Rx(pitch) * Ry(yaw), stored column-major for GLSL
    const m = [cyw, 0, -syw, sp * syw, cp, sp * cyw, cp * syw, -sp, cp * cyw];
    R[0] = m[0]; R[1] = m[3]; R[2] = m[6];
    R[3] = m[1]; R[4] = m[4]; R[5] = m[7];
    R[6] = m[2]; R[7] = m[5]; R[8] = m[8];
  }
  // view-space vector -> model space (R^T v)
  const tmp = new Float32Array(3);
  function toModel(vx, vy, vz) {
    tmp[0] = R[0] * vx + R[1] * vy + R[2] * vz;
    tmp[1] = R[3] * vx + R[4] * vy + R[5] * vz;
    tmp[2] = R[6] * vx + R[7] * vy + R[8] * vz;
  }

  function step(now) {
    if (!pointer.down) {
      yawVel += ((document.documentElement.classList.contains("motion-paused") ? 0 : AUTO) - yawVel) * 0.012;
      pitchVel *= 0.92;
      pitch += (0.3 - pitch) * 0.008;
    } else if (pointer.dragged) { yawVel *= 0.8; pitchVel *= 0.8; }
    yaw += yawVel;
    pitch = Math.max(-1.2, Math.min(1.2, pitch + pitchVel));
    rotation();
    const target = palette[colorIdx];
    for (let c = 0; c < 3; c++) color[c] += (target[c] - color[c]) * 0.06;

    const radius = Math.max(44, Math.min(W, H) * 0.1) * (mode === "reveal" ? 1.6 : 1);
    const moving = pointer.inside && !pointer.dragged && now - pointer.lastMove < 100;
    const speed = Math.hypot(pointer.vx, pointer.vy);
    const sp = Math.min(1, speed / 18);
    const dirX = speed > 0 ? pointer.vx / speed : 0, dirY = speed > 0 ? -pointer.vy / speed : 0;
    while (shocks.length && now - shocks[0].t > 260) shocks.shift();
    const t = now * 0.001;

    for (let i = 0; i < N; i++) {
      const i3 = i * 3;
      const x = home[i3] + off[i3], y = home[i3 + 1] + off[i3 + 1], z = home[i3 + 2] + off[i3 + 2];
      pos[i3] = x; pos[i3 + 1] = y; pos[i3 + 2] = z;
      const rx = R[0] * x + R[3] * y + R[6] * z;
      const ry = R[1] * x + R[4] * y + R[7] * z;
      const rz = R[2] * x + R[5] * y + R[8] * z;
      const w = D - rz;
      const px = ((F * rx) / (W / H) / w * 0.5 + 0.5) * W;
      const py = (0.5 - (F * ry) / w * 0.5) * H;

      let e = energy[i], v = reveal[i];
      if (moving) {
        const dx = px - pointer.x, dy = py - pointer.y;
        const d2 = dx * dx + dy * dy;
        if (d2 < radius * radius) {
          const d = Math.sqrt(d2) || 1, fall = 1 - d / radius;
          if (mode === "disintegrate") {
            // blown into a plume along the cursor's path, spreading out and lifting
            const k = fall * (0.15 + 0.85 * sp);
            const nx = dx / d, ny = -dy / d, r = seedA[i];
            toModel((dirX * 0.016 + nx * 0.006) * k + (r - 0.5) * 0.005 * k,
                    (dirY * 0.016 + ny * 0.006) * k + 0.003 * k,
                    (rnd() - 0.5) * 0.014 * k);
            vel[i3] += tmp[0]; vel[i3 + 1] += tmp[1]; vel[i3 + 2] += tmp[2];
            e = Math.min(1, Math.max(e, 0.35 + 0.65 * k) + 0.3 * k);
          } else {
            // liquid reveal: paint the hidden pressure map onto the surface
            v = Math.min(1, v + Math.min(1, fall * 1.6) * 0.5);
            // a gentle ripple so the trail reads as fluid
            toModel(0, 0, Math.sin(d * 0.15 - t * 12) * 0.0012 * fall);
            vel[i3] += tmp[0]; vel[i3 + 1] += tmp[1]; vel[i3 + 2] += tmp[2];
          }
        }
      }
      for (const s of shocks) {
        // shockwave ring expanding from the click point
        const age = (now - s.t) / 260, ring = 40 + age * Math.max(W, H) * 0.45;
        const dx = px - s.x, dy = py - s.y, d = Math.hypot(dx, dy) || 1;
        const band = 1 - Math.abs(d - ring) / 36;
        if (band > 0) {
          const k = band * (1 - age) * 0.5;
          toModel(dx / d * 0.02 * k, -dy / d * 0.02 * k, (seedA[i] - 0.5) * 0.03 * k);
          vel[i3] += tmp[0]; vel[i3 + 1] += tmp[1]; vel[i3 + 2] += tmp[2];
          e = Math.min(1, e + 0.4 * k);
        }
      }

      // loose particles drift like dust, then a spring pulls them home
      if (e > 0.03) {
        const r = seedA[i] * 40;
        toModel(Math.sin(t * 1.6 + r) * 0.0005 * e, 0.0005 * e, Math.cos(t * 1.2 + r) * 0.0005 * e);
        vel[i3] += tmp[0]; vel[i3 + 1] += tmp[1]; vel[i3 + 2] += tmp[2];
      }
      // smooth return, no spring overshoot: velocity bleeds off, and the offset
      // eases back home once the particle has calmed down
      const calm = (1 - e) * (1 - e);
      vel[i3] *= 0.93; vel[i3 + 1] *= 0.93; vel[i3 + 2] *= 0.93;
      off[i3] += vel[i3]; off[i3 + 1] += vel[i3 + 1]; off[i3 + 2] += vel[i3 + 2];
      const ret = 0.004 + 0.05 * calm;
      off[i3] -= off[i3] * ret; off[i3 + 1] -= off[i3 + 1] * ret; off[i3 + 2] -= off[i3 + 2] * ret;
      energy[i] = e * 0.99;
      reveal[i] = v * 0.993;
    }
    pointer.vx *= 0.5; pointer.vy *= 0.5;
  }

  function draw() {
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, pos);
    gl.bindBuffer(gl.ARRAY_BUFFER, eBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, energy);
    gl.bindBuffer(gl.ARRAY_BUFFER, vBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, reveal);
    gl.uniform3fv(uColor, color);
    gl.uniformMatrix3fv(uRot, false, R);
    gl.uniform1f(uD, D); gl.uniform1f(uF, F); gl.uniform1f(uAspect, W / H);
    // the same points crowd together on a phone, so each one gets smaller and fainter
    const roomy = Math.min(1, W / 900);
    gl.uniform1f(uSize, 2.6 * dpr * (0.6 + 0.4 * roomy));
    gl.uniform1f(uGain, 0.25 + 0.75 * roomy);
    gl.drawArrays(gl.POINTS, 0, N);
  }

  let visible = true, raf = 0;
  function frame(now) { raf = 0; window.__plane3d.frames++; step(now); draw(); if (visible) raf = requestAnimationFrame(frame); }
  new IntersectionObserver((es) => {
    visible = es[0].isIntersecting;
    if (visible && !raf) raf = requestAnimationFrame(frame);
  }).observe(canvas);
  window.addEventListener("resize", resize);
  resize();
  raf = requestAnimationFrame(frame);

  // test hook
  window.__plane3d = { count: N, frames: 0, maxReveal: () => Math.max(...reveal) };
})();
