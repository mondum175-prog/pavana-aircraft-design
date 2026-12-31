/* PAVANA moving sky.
   The cloud photograph behind the whole site is drawn by a small WebGL shader
   that drifts it slowly downwind, lets the cloud banks billow through a gentle
   domain warp, and lays a faster layer of thin wisps over the top. The static
   CSS background stays underneath as the fallback until the first frame lands. */
(function () {
  "use strict";
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const canvas = document.createElement("canvas");
  canvas.id = "skyCanvas";
  canvas.setAttribute("aria-hidden", "true");
  const gl = canvas.getContext("webgl", { alpha: false, antialias: false, premultipliedAlpha: false, powerPreference: "low-power" });
  if (!gl) return;

  const vs = `attribute vec2 p; varying vec2 v; void main(){ v = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }`;
  const fs = `precision mediump float;
  varying vec2 v;
  uniform sampler2D T;
  uniform vec2 R;
  uniform float t, sy;
  float h(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
  float n(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(h(i), h(i + vec2(1.0, 0.0)), f.x), mix(h(i + vec2(0.0, 1.0)), h(i + vec2(1.0, 1.0)), f.x), f.y); }
  float fbm(vec2 p){ float a = 0.5, s = 0.0; for (int k = 0; k < 4; k++) { s += a * n(p); p = p * 2.03 + 17.1; a *= 0.5; } return s; }
  void main(){
    vec2 uv = v; uv.y = 1.0 - uv.y;
    float ra = R.x / R.y, ia = 1.7778 * 0.72;
    if (ra > ia) uv.y = (uv.y - 0.5) * ia / ra + 0.5; else uv.x = (uv.x - 0.5) * ra / ia + 0.5;
    uv = (uv - 0.5) / 1.12 + 0.5;                       // a little margin for the drift and warp
    uv.y += sy;                                        // slow scroll parallax
    uv.x += t * 0.006;                                // the whole sky drifts downwind
    vec2 q = vec2(fbm(uv * 3.0 + vec2(t * 0.020, 0.0)), fbm(uv * 3.0 + vec2(5.2, 1.3) - vec2(0.0, t * 0.016)));
    vec2 w = uv + (q - 0.5) * 0.03;                    // cloud banks billow in place
    vec3 c = texture2D(T, w).rgb;
    float wisp = fbm(vec2(uv.x * 3.2 - t * 0.022, uv.y * 7.0) + q * 1.4);
    c = mix(c, vec3(0.93, 0.96, 1.0), smoothstep(0.56, 0.86, wisp) * 0.16);
    c = mix(c, vec3(0.086, 0.122, 0.18), mix(0.5, 0.62, 1.0 - v.y));
    gl_FragColor = vec4(c, 1.0);
  }`;
  const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return gl.getShaderParameter(s, gl.COMPILE_STATUS) ? s : null; };
  const a = sh(gl.VERTEX_SHADER, vs), b = sh(gl.FRAGMENT_SHADER, fs);
  if (!a || !b) return;
  const prog = gl.createProgram();
  gl.attachShader(prog, a); gl.attachShader(prog, b); gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return;
  gl.useProgram(prog);
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, "p");
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  const uR = gl.getUniformLocation(prog, "R"), uT = gl.getUniformLocation(prog, "t"), uS = gl.getUniformLocation(prog, "sy");

  const img = new Image();
  img.decoding = "async";
  img.src = "assets/clouds.webp";
  img.onload = () => {
    // a power-of-two copy so the texture can repeat as it drifts,
    // and the photo is first made to tile seamlessly left to right: its right
    // end is feathered over its left end, so the drift never shows a seam
    const iw = img.naturalWidth, ih = img.naturalHeight, ov = Math.round(iw * 0.28), tw = iw - ov;
    const tile = document.createElement("canvas");
    tile.width = tw; tile.height = ih;
    const tc = tile.getContext("2d");
    tc.drawImage(img, 0, 0);
    const strip = document.createElement("canvas");
    strip.width = ov; strip.height = ih;
    const sc = strip.getContext("2d");
    sc.drawImage(img, tw, 0, ov, ih, 0, 0, ov, ih);
    sc.globalCompositeOperation = "destination-in";
    const fade = sc.createLinearGradient(0, 0, ov, 0);
    fade.addColorStop(0, "rgba(0,0,0,1)"); fade.addColorStop(1, "rgba(0,0,0,0)");
    sc.fillStyle = fade; sc.fillRect(0, 0, ov, ih);
    tc.drawImage(strip, 0, 0);
    const c2 = document.createElement("canvas");
    c2.width = 2048; c2.height = 1024;
    c2.getContext("2d").drawImage(tile, 0, 0, 2048, 1024);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, c2);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    document.body.prepend(canvas);
    start();
  };

  function start() {
    let W = 0, H = 0, raf = 0, last = 0, clock = 40;
    const size = () => {
      const scale = Math.min(window.devicePixelRatio || 1, 1.25) * (window.innerWidth > 1600 ? 0.7 : 0.8);
      W = Math.max(1, Math.round(window.innerWidth * scale));
      H = Math.max(1, Math.round(window.innerHeight * scale));
      if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; gl.viewport(0, 0, W, H); }
    };
    const draw = () => {
      gl.uniform2f(uR, W, H);
      gl.uniform1f(uT, clock);
      gl.uniform1f(uS, Math.min(0.045, window.scrollY * 0.000004));
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    };
    const frame = (now) => {
      raf = 0;
      const dt = last ? Math.min(0.1, (now - last) / 1000) : 0;
      last = now; if (!document.documentElement.classList.contains("motion-paused")) clock += dt;
      draw();
      if (!document.hidden) raf = requestAnimationFrame(frame);
    };
    size(); draw();
    document.documentElement.classList.add("sky-live");
    window.addEventListener("resize", () => { size(); if (reduce) draw(); });
    document.addEventListener("visibilitychange", () => { if (!document.hidden && !raf) { last = 0; raf = requestAnimationFrame(frame); } });
    raf = requestAnimationFrame(frame);
  }
})();
