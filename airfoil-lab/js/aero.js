/* Airfoil Lab aerodynamics core.
 *
 * Geometry: Kulfan CST (class/shape transformation), N1 = 0.5, N2 = 1, order 5 per surface.
 * Inviscid flow: Hess-Smith panel method (constant source per panel + one uniform vortex
 *   strength) with a Kutta condition at the trailing edge. Because the matrix does not
 *   depend on angle of attack, it is factored once and two unit solutions (freestream along
 *   x and along y) are superposed for any alpha.
 * Compressibility: Karman-Tsien correction of the surface Cp.
 * Stall: Kirchhoff flow model scales lift by the predicted separation point.
 * Boundary layer: Thwaites (laminar), Michel transition, Head entrainment (turbulent),
 *   Ludwieg-Tillmann skin friction, Squire-Young drag at the trailing edge.
 *
 * Works in the browser (window.Aero) and in Node (module.exports) so it can be tested.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.Aero = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  var TWO_PI = 2 * Math.PI;
  var ORDER = 5;
  var NW = ORDER + 1;
  // Control points sit where each Bernstein term has its peak influence, x = (i + 0.5) / 6.5.
  // A point's height is its weight times the class function there, so equal weights put every
  // point exactly on the curve and dragging one point bends the surface only near it.
  var HANDLE_X = [0, 1, 2, 3, 4, 5].map(function (i) { return (i + 0.5) / (ORDER + 1.5); });

  function binom(n, k) { var r = 1; for (var i = 1; i <= k; i++) r = r * (n - k + i) / i; return r; }
  var BIN = []; for (var b = 0; b < NW; b++) BIN.push(binom(ORDER, b));

  function basis(x) {
    var C = Math.sqrt(Math.max(x, 0)) * (1 - x), out = new Array(NW);
    for (var i = 0; i < NW; i++) out[i] = C * BIN[i] * Math.pow(x, i) * Math.pow(1 - x, ORDER - i);
    return out;
  }
  function cstY(w, x) { var bs = basis(x), s = 0; for (var i = 0; i < NW; i++) s += w[i] * bs[i]; return s; }

  // ---------- small dense linear algebra ----------
  function luFactor(A, n) {
    var piv = new Int32Array(n);
    for (var k = 0; k < n; k++) {
      var p = k, max = Math.abs(A[k * n + k]);
      for (var i = k + 1; i < n; i++) { var v = Math.abs(A[i * n + k]); if (v > max) { max = v; p = i; } }
      piv[k] = p;
      if (p !== k) for (var j = 0; j < n; j++) { var t = A[k * n + j]; A[k * n + j] = A[p * n + j]; A[p * n + j] = t; }
      var d = A[k * n + k] || 1e-300;
      for (i = k + 1; i < n; i++) {
        var f = (A[i * n + k] /= d);
        if (f !== 0) for (j = k + 1; j < n; j++) A[i * n + j] -= f * A[k * n + j];
      }
    }
    return { A: A, piv: piv, n: n };
  }
  function luSolve(lu, rhs) {
    var A = lu.A, n = lu.n, x = Float64Array.from(rhs), i, j;
    for (i = 0; i < n; i++) { var p = lu.piv[i]; if (p !== i) { var t = x[i]; x[i] = x[p]; x[p] = t; } }
    for (i = 1; i < n; i++) { var s = x[i]; for (j = 0; j < i; j++) s -= A[i * n + j] * x[j]; x[i] = s; }
    for (i = n - 1; i >= 0; i--) { s = x[i]; for (j = i + 1; j < n; j++) s -= A[i * n + j] * x[j]; x[i] = s / A[i * n + i]; }
    return x;
  }
  function solveDense(M, rhs, n) { return luSolve(luFactor(Float64Array.from(M), n), rhs); }

  // ---------- geometry ----------
  function classAt(x) { return Math.sqrt(x) * (1 - x); }
  function handlesToWeights(hy) { return hy.map(function (y, i) { return y / classAt(HANDLE_X[i]); }); }
  function weightsToHandles(w) { return w.map(function (v, i) { return v * classAt(HANDLE_X[i]); }); }

  function fitCST(xs, ys) {
    // least squares with a light ridge term for stability
    var M = new Float64Array(NW * NW), r = new Float64Array(NW);
    for (var k = 0; k < xs.length; k++) {
      var bs = basis(xs[k]);
      for (var i = 0; i < NW; i++) { r[i] += bs[i] * ys[k]; for (var j = 0; j < NW; j++) M[i * NW + j] += bs[i] * bs[j]; }
    }
    for (i = 0; i < NW; i++) M[i * NW + i] += 1e-9;
    return Array.from(solveDense(M, r, NW));
  }

  function naca4(m, p, t, n) {
    n = n || 120;
    var up = { x: [], y: [] }, lo = { x: [], y: [] };
    for (var k = 0; k <= n; k++) {
      var x = 0.5 * (1 - Math.cos(Math.PI * k / n));
      var yt = 5 * t * (0.2969 * Math.sqrt(x) - 0.126 * x - 0.3516 * x * x + 0.2843 * x * x * x - 0.1036 * x * x * x * x);
      var yc = 0, dyc = 0;
      if (m > 0 && p > 0 && p < 1) {
        if (x < p) { yc = m / (p * p) * (2 * p * x - x * x); dyc = 2 * m / (p * p) * (p - x); }
        else { yc = m / ((1 - p) * (1 - p)) * (1 - 2 * p + 2 * p * x - x * x); dyc = 2 * m / ((1 - p) * (1 - p)) * (p - x); }
      }
      var th = Math.atan(dyc);
      up.x.push(x - yt * Math.sin(th)); up.y.push(yc + yt * Math.cos(th));
      lo.x.push(x + yt * Math.sin(th)); lo.y.push(yc - yt * Math.cos(th));
    }
    return { upper: up, lower: lo };
  }

  function nacaWeights(m, p, t) {
    var g = naca4(m, p, t, 160);
    function clean(s) { var xs = [], ys = []; for (var i = 1; i < s.x.length; i++) if (s.x[i] > 1e-4 && s.x[i] < 1) { xs.push(s.x[i]); ys.push(s.y[i]); } return [xs, ys]; }
    var u = clean(g.upper), l = clean(g.lower);
    return { upper: fitCST(u[0], u[1]), lower: fitCST(l[0], l[1]) };
  }

  /** Parse a Selig or Lednicer .dat file into CST weights (least-squares fit). */
  function parseDat(text) {
    var pts = [];
    text.split(/\r?\n/).forEach(function (line) {
      var m = line.trim().split(/[\s,;]+/);
      if (m.length >= 2) { var x = parseFloat(m[0]), y = parseFloat(m[1]); if (isFinite(x) && isFinite(y) && x <= 1.5 && x >= -0.5) pts.push([x, y]); }
    });
    if (pts.length < 10) throw new Error("Could not find enough coordinate pairs in that file.");
    // normalise chord
    var xmin = Infinity, xmax = -Infinity, iLE = 0;
    pts.forEach(function (p, i) { if (p[0] < xmin) { xmin = p[0]; iLE = i; } if (p[0] > xmax) xmax = p[0]; });
    var c = xmax - xmin || 1;
    pts = pts.map(function (p) { return [(p[0] - xmin) / c, p[1] / c]; });
    var a, bb;
    // Lednicer: x rises then restarts; Selig: x falls to the LE then rises
    var jump = -1;
    for (var i = 1; i < pts.length; i++) if (pts[i][0] < pts[i - 1][0] - 0.5) { jump = i; break; }
    if (jump > 0) { a = pts.slice(0, jump); bb = pts.slice(jump); }
    else { a = pts.slice(0, iLE + 1); bb = pts.slice(iLE); }
    var yLE = pts[iLE] ? pts[iLE][1] : 0;
    pts = pts.map(function (p) { return [p[0], p[1] - yLE]; });
    function meanY(s) { var t = 0; s.forEach(function (p) { t += p[1]; }); return t / s.length; }
    var upper = meanY(a) > meanY(bb) ? a : bb, lower = upper === a ? bb : a;
    function fit(s) { var xs = [], ys = []; s.forEach(function (p) { if (p[0] > 1e-4 && p[0] < 0.9999) { xs.push(p[0]); ys.push(p[1] - yLE); } }); return fitCST(xs, ys); }
    return { upper: fit(upper), lower: fit(lower) };
  }

  /** Closed contour: TE -> lower -> LE -> upper -> TE (clockwise). n panels per surface. */
  function contour(wu, wl, n) {
    n = n || 80;
    var X = [], Y = [], k, x;
    for (k = n; k >= 0; k--) { x = 0.5 * (1 - Math.cos(Math.PI * k / n)); X.push(x); Y.push(cstY(wl, x)); }
    for (k = 1; k <= n; k++) { x = 0.5 * (1 - Math.cos(Math.PI * k / n)); X.push(x); Y.push(cstY(wu, x)); }
    return { x: X, y: Y };
  }

  function geometryStats(wu, wl) {
    var tmax = 0, xt = 0, cmax = 0, xc = 0, area = 0, prev = null, N = 400;
    for (var k = 0; k <= N; k++) {
      var x = 0.5 * (1 - Math.cos(Math.PI * k / N));
      var yu = cstY(wu, x), yl = cstY(wl, x), t = yu - yl, c = 0.5 * (yu + yl);
      if (t > tmax) { tmax = t; xt = x; }
      if (Math.abs(c) > Math.abs(cmax)) { cmax = c; xc = x; }
      if (prev) area += 0.5 * (t + prev.t) * (x - prev.x);
      prev = { x: x, t: t };
    }
    var ylMinT = Infinity;
    for (k = 1; k < 60; k++) { x = k / 60; ylMinT = Math.min(ylMinT, cstY(wu, x) - cstY(wl, x)); }
    return { tmax: tmax, xt: xt, camber: cmax, xc: xc, area: area, rLE: 0.5 * wu[0] * wu[0], rLEl: 0.5 * wl[0] * wl[0], minThickness: ylMinT };
  }

  // ---------- panel method ----------
  function Panels(X, Y) {
    var N = X.length - 1;
    this.N = N;
    this.x1 = new Float64Array(N); this.y1 = new Float64Array(N);
    this.xm = new Float64Array(N); this.ym = new Float64Array(N);
    this.L = new Float64Array(N); this.c = new Float64Array(N); this.s = new Float64Array(N);
    for (var j = 0; j < N; j++) {
      var dx = X[j + 1] - X[j], dy = Y[j + 1] - Y[j], L = Math.hypot(dx, dy) || 1e-12;
      this.x1[j] = X[j]; this.y1[j] = Y[j];
      this.xm[j] = 0.5 * (X[j] + X[j + 1]); this.ym[j] = 0.5 * (Y[j] + Y[j + 1]);
      this.L[j] = L; this.c[j] = dx / L; this.s[j] = dy / L;
    }
  }

  /** velocity at (x,y) induced by unit source (us,vs) and unit vortex (uv,vv) on panel j. */
  function induced(P, j, x, y, self, out) {
    var c = P.c[j], s = P.s[j], L = P.L[j];
    var dx = x - P.x1[j], dy = y - P.y1[j];
    var xl = dx * c + dy * s, yl = -dx * s + dy * c;
    var lg, beta;
    if (self) { lg = 0; beta = Math.PI; }
    else {
      var r1 = xl * xl + yl * yl, r2 = (xl - L) * (xl - L) + yl * yl;
      lg = 0.5 * Math.log((r1 + 1e-30) / (r2 + 1e-30));
      beta = Math.atan2(yl, xl - L) - Math.atan2(yl, xl);
      if (beta > Math.PI) beta -= TWO_PI; else if (beta < -Math.PI) beta += TWO_PI;
    }
    lg /= TWO_PI; beta /= TWO_PI;
    // source local (lg, beta); vortex local (beta, -lg)
    out[0] = lg * c - beta * s; out[1] = lg * s + beta * c;
    out[2] = beta * c + lg * s; out[3] = beta * s - lg * c;
  }

  function Solver(wu, wl, nPerSide) {
    var g = contour(wu, wl, nPerSide || 80);
    this.X = g.x; this.Y = g.y;
    var P = this.P = new Panels(g.x, g.y), N = P.N, n = N + 1;
    var A = new Float64Array(n * n), At = new Float64Array(N * n), tmp = [0, 0, 0, 0];
    for (var i = 0; i < N; i++) {
      var nx = -P.s[i], ny = P.c[i], tx = P.c[i], ty = P.s[i];
      var vsum = 0, vtsum = 0;
      for (var j = 0; j < N; j++) {
        induced(P, j, P.xm[i], P.ym[i], i === j, tmp);
        A[i * n + j] = tmp[0] * nx + tmp[1] * ny;
        At[i * n + j] = tmp[0] * tx + tmp[1] * ty;
        vsum += tmp[2] * nx + tmp[3] * ny;
        vtsum += tmp[2] * tx + tmp[3] * ty;
      }
      A[i * n + N] = vsum; At[i * n + N] = vtsum;
    }
    // Kutta row: Vt(first) + Vt(last) = 0
    for (j = 0; j <= N; j++) A[N * n + j] = At[0 * n + j] + At[(N - 1) * n + j];
    this.At = At;
    var lu = luFactor(A, n);
    var rx = new Float64Array(n), ry = new Float64Array(n);
    for (i = 0; i < N; i++) { rx[i] = P.s[i]; ry[i] = -P.c[i]; } // -(Vinf . n)
    rx[N] = -(P.c[0] + P.c[N - 1]); ry[N] = -(P.s[0] + P.s[N - 1]);
    this.solX = luSolve(lu, rx); this.solY = luSolve(lu, ry);
    // tangential velocity for each unit solution
    this.vtX = new Float64Array(N); this.vtY = new Float64Array(N);
    for (i = 0; i < N; i++) {
      var sx = P.c[i], sy = P.s[i];
      for (j = 0; j <= N; j++) { sx += At[i * n + j] * this.solX[j]; sy += At[i * n + j] * this.solY[j]; }
      this.vtX[i] = sx; this.vtY[i] = sy;
    }
  }

  Solver.prototype.strengths = function (alphaDeg) {
    var a = alphaDeg * Math.PI / 180, ca = Math.cos(a), sa = Math.sin(a), n = this.P.N + 1;
    var q = new Float64Array(n);
    for (var j = 0; j < n; j++) q[j] = ca * this.solX[j] + sa * this.solY[j];
    return { q: q, gamma: q[n - 1], ca: ca, sa: sa };
  };

  /** Body-frame velocity (per unit freestream) at a field point. */
  Solver.prototype.velocity = function (st, x, y, out) {
    var P = this.P, N = P.N, u = st.ca, v = st.sa, g = st.gamma, q = st.q;
    for (var j = 0; j < N; j++) {
      var c = P.c[j], s = P.s[j], L = P.L[j];
      var dx = x - P.x1[j], dy = y - P.y1[j];
      var xl = dx * c + dy * s, yl = -dx * s + dy * c;
      var r1 = xl * xl + yl * yl, r2 = (xl - L) * (xl - L) + yl * yl;
      var lg = 0.5 * Math.log((r1 + 1e-12) / (r2 + 1e-12)) / TWO_PI;
      var be = (Math.atan2(yl, xl - L) - Math.atan2(yl, xl));
      if (be > Math.PI) be -= TWO_PI; else if (be < -Math.PI) be += TWO_PI;
      be /= TWO_PI;
      var lu = q[j] * lg + g * be, lv = q[j] * be - g * lg;
      u += lu * c - lv * s; v += lu * s + lv * c;
    }
    out[0] = u; out[1] = v;
    return out;
  };

  /** Body-frame velocities of the two unit solutions (freestream along x, along y) at a point. */
  Solver.prototype.unitVelocities = function (x, y, out) {
    var P = this.P, N = P.N, qx = this.solX, qy = this.solY, gx = qx[N], gy = qy[N];
    var ux = 1, vx = 0, uy = 0, vy = 1;
    for (var j = 0; j < N; j++) {
      var c = P.c[j], s = P.s[j], L = P.L[j];
      var dx = x - P.x1[j], dy = y - P.y1[j];
      var xl = dx * c + dy * s, yl = -dx * s + dy * c;
      var r1 = xl * xl + yl * yl, r2 = (xl - L) * (xl - L) + yl * yl;
      var lg = 0.5 * Math.log((r1 + 1e-12) / (r2 + 1e-12)) / TWO_PI;
      var be = (Math.atan2(yl, xl - L) - Math.atan2(yl, xl));
      if (be > Math.PI) be -= TWO_PI; else if (be < -Math.PI) be += TWO_PI;
      be /= TWO_PI;
      var lu = qx[j] * lg + gx * be, lv = qx[j] * be - gx * lg;
      ux += lu * c - lv * s; vx += lu * s + lv * c;
      lu = qy[j] * lg + gy * be; lv = qy[j] * be - gy * lg;
      uy += lu * c - lv * s; vy += lu * s + lv * c;
    }
    out[0] = ux; out[1] = vx; out[2] = uy; out[3] = vy;
    return out;
  };

  function karmanTsien(cp0, M) {
    if (!M) return cp0;
    var b = Math.sqrt(1 - M * M), den = b + (M * M / (1 + b)) * cp0 / 2;
    return cp0 / Math.max(den, 0.25 * b); // guard the singularity at very strong suction
  }
  function cpCritical(M) {
    if (!M) return -Infinity;
    var g = 1.4;
    return 2 / (g * M * M) * (Math.pow((2 + (g - 1) * M * M) / (g + 1), g / (g - 1)) - 1);
  }

  // ---------- boundary layer ----------
  function thwaitesL(l) { return l >= 0 ? 0.22 + 1.57 * l - 1.8 * l * l : 0.22 + 1.402 * l + 0.018 * l / (l + 0.107); }
  function thwaitesH(l) { return l >= 0 ? 2.61 - 3.75 * l + 5.24 * l * l : 2.088 + 0.0731 / (l + 0.14); }
  function H1ofH(H) { return H <= 1.6 ? 3.3 + 0.8234 * Math.pow(H - 1.1, -1.287) : 3.3 + 1.5501 * Math.pow(H - 0.6778, -3.064); }
  function HofH1(H1) { H1 = Math.max(H1, 3.32); return H1 >= 5.3 ? 1.1 + 0.86 * Math.pow(H1 - 3.3, -0.777) : 0.6778 + 1.1538 * Math.pow(H1 - 3.3, -0.326); }

  /** March one surface. s: arc length from stagnation, ue: edge speed (>=0), x: chordwise position. */
  function marchSurface(s, ue, xs, Re, forcedTransition) {
    var n = s.length, res = { transition: null, separation: null, laminarSeparation: null, theta: 0, H: 0, ue: 0, x: xs, Hs: [], cf: [] };
    var integ = 0, theta = 0, H = 2.6, turbulent = false, H1 = 0, i;
    var dues = new Float64Array(n);
    for (i = 0; i < n; i++) {
      var a = Math.max(0, i - 1), b = Math.min(n - 1, i + 1);
      dues[i] = (ue[b] - ue[a]) / ((s[b] - s[a]) || 1e-9);
    }
    for (i = 1; i < n; i++) {
      var ds = s[i] - s[i - 1], u = Math.max(ue[i], 1e-4), u0 = Math.max(ue[i - 1], 0);
      if (!turbulent) {
        integ += 0.5 * (Math.pow(u0, 5) + Math.pow(u, 5)) * ds;
        var th2Re = 0.45 * integ / Math.pow(u, 6);
        theta = Math.sqrt(th2Re / Re);
        var lam = th2Re * dues[i];
        var lamC = Math.max(-0.09, Math.min(0.1, lam));
        H = thwaitesH(lamC);
        res.cf.push(2 * thwaitesL(lamC) / Math.max(Re * u * theta, 1e-9));
        var Rex = Re * u * s[i], Ret = Re * u * theta;
        var michel = 1.174 * (1 + 22400 / Math.max(Rex, 1)) * Math.pow(Math.max(Rex, 1), 0.46);
        var forced = forcedTransition != null && xs[i] >= forcedTransition;
        if (lam < -0.09 && i > 2) { res.laminarSeparation = xs[i]; }
        if ((Ret > michel && Rex > 1e4) || lam < -0.09 && i > 2 || forced) {
          turbulent = true; res.transition = xs[i]; H = 1.4; H1 = H1ofH(H);
        }
      } else {
        // Head's method, RK2 in (theta, Y = ue*theta*H1)
        var state = [theta, u0 * theta * H1];
        var f = function (sv, uu, du, st) {
          var th = Math.max(st[0], 1e-9), h1 = st[1] / (uu * th), hh = HofH1(h1);
          var Rt = Math.max(Re * uu * th, 10);
          var cf = 0.246 * Math.pow(10, -0.678 * hh) * Math.pow(Rt, -0.268);
          return [cf / 2 - (hh + 2) * th / uu * du, uu * 0.0306 * Math.pow(Math.max(h1 - 3, 1e-3), -0.6169), hh, cf];
        };
        var k1 = f(s[i - 1], Math.max(u0, 1e-4), dues[i - 1], state);
        var mid = [state[0] + ds * k1[0], state[1] + ds * k1[1]];
        var k2 = f(s[i], u, dues[i], mid);
        theta = Math.max(state[0] + 0.5 * ds * (k1[0] + k2[0]), 1e-9);
        var Y = state[1] + 0.5 * ds * (k1[1] + k2[1]);
        H1 = Y / (u * theta); H = HofH1(H1);
        res.cf.push(k2[3]);
        if (H > 2.5 && res.separation == null && xs[i] < 0.995) { res.separation = xs[i]; }
      }
      res.Hs.push(H);
    }
    res.theta = theta; res.H = Math.min(H, 2.5); res.ue = Math.max(ue[n - 1], 1e-3);
    return res;
  }

  Solver.prototype.analyze = function (opts) {
    var alpha = opts.alpha || 0, Re = opts.Re || 3e6, M = opts.mach || 0;
    var P = this.P, N = P.N, a = alpha * Math.PI / 180, ca = Math.cos(a), sa = Math.sin(a);
    var vt = new Float64Array(N), cp0 = new Float64Array(N), cp = new Float64Array(N);
    var Fx = 0, Fy = 0, Cm = 0, i;
    for (i = 0; i < N; i++) {
      vt[i] = ca * this.vtX[i] + sa * this.vtY[i];
      cp0[i] = 1 - vt[i] * vt[i];
      cp[i] = karmanTsien(cp0[i], M);
      var nx = -P.s[i], ny = P.c[i], L = P.L[i];
      Fx += -cp[i] * L * nx; Fy += -cp[i] * L * ny;
      Cm += cp[i] * L * ((P.xm[i] - 0.25) * ny - P.ym[i] * nx);
    }
    var Cl = Fy * ca - Fx * sa;
    // stagnation point: Vt changes sign from negative (lower) to positive (upper)
    var k = 0, best = Infinity;
    for (i = 0; i < N - 1; i++) if (vt[i] <= 0 && vt[i + 1] > 0) { var d = Math.abs(P.xm[i]); if (d < best) { best = d; k = i; } }
    var f = vt[k] / (vt[k] - vt[k + 1]);
    var sxs = P.xm[k] + f * (P.xm[k + 1] - P.xm[k]), sys = P.ym[k] + f * (P.ym[k + 1] - P.ym[k]);
    function build(indices, sign) {
      var s = [0], ue = [0], xs = [sxs], px = sxs, py = sys, acc = 0;
      indices.forEach(function (j) { acc += Math.hypot(P.xm[j] - px, P.ym[j] - py); px = P.xm[j]; py = P.ym[j]; s.push(acc); ue.push(Math.max(sign * vt[j], 0)); xs.push(P.xm[j]); });
      return { s: s, ue: ue, x: xs };
    }
    var upIdx = [], loIdx = [];
    for (i = k + 1; i < N; i++) upIdx.push(i);
    for (i = k; i >= 0; i--) loIdx.push(i);
    var su = build(upIdx, 1), sl = build(loIdx, -1);
    var bu = marchSurface(su.s, su.ue, su.x, Re, opts.tripUpper), bl = marchSurface(sl.s, sl.ue, sl.x, Re, opts.tripLower);
    function sy(b) { return 2 * b.theta * Math.pow(b.ue, (b.H + 5) / 2); }
    var Cd = sy(bu) + sy(bl);
    // Kirchhoff flow: once the boundary layer separates at x/c = f, lift scales by ((1 + sqrt f) / 2)^2
    var f = 1;
    if (bu.separation != null && Cl > 0) f = Math.min(f, bu.separation);
    if (bl.separation != null && Cl < 0) f = Math.min(f, bl.separation);
    var kirch = Math.pow((1 + Math.sqrt(Math.max(0, f))) / 2, 2), ClInv = Cl;
    Cl = Cl * kirch;
    var beta = Math.sqrt(1 - M * M);
    var cpMin = Infinity; for (i = 0; i < N; i++) cpMin = Math.min(cpMin, cp[i]);
    return {
      alpha: alpha, Cl: Cl, ClInviscid: ClInv, sepFraction: f, Cm: Cm, Cd: Cd, LD: Cd > 0 ? Cl / Cd : 0,
      cp: cp, cp0: cp0, vt: vt, xm: P.xm, ym: P.ym, stagIndex: k, stag: { x: sxs, y: sys },
      upper: bu, lower: bl, separated: bu.separation != null || bl.separation != null,
      cpCrit: cpCritical(M), supersonic: M > 0 && cpMin < cpCritical(M), cpMin: cpMin, beta: beta
    };
  };

  /** Lift curve and drag polar across a range of alpha. */
  Solver.prototype.polar = function (opts, a0, a1, step) {
    var out = [];
    for (var a = a0; a <= a1 + 1e-9; a += step) {
      var r = this.analyze({ alpha: a, Re: opts.Re, mach: opts.mach });
      out.push({ alpha: a, Cl: r.Cl, Cd: r.Cd, Cm: r.Cm, separated: r.separated, sepX: r.upper.separation });
    }
    return out;
  };

  function pointInPolygon(X, Y, x, y) {
    var inside = false;
    for (var i = 0, j = X.length - 1; i < X.length; j = i++) {
      if (((Y[i] > y) !== (Y[j] > y)) && (x < (X[j] - X[i]) * (y - Y[i]) / (Y[j] - Y[i]) + X[i])) inside = !inside;
    }
    return inside;
  }

  function toSelig(wu, wl, name, n) {
    n = n || 80;
    var lines = [name || "AIRFOIL LAB DESIGN"], k, x;
    for (k = n; k >= 0; k--) { x = 0.5 * (1 - Math.cos(Math.PI * k / n)); lines.push(" " + x.toFixed(6) + "  " + cstY(wu, x).toFixed(6)); }
    for (k = 1; k <= n; k++) { x = 0.5 * (1 - Math.cos(Math.PI * k / n)); lines.push(" " + x.toFixed(6) + "  " + cstY(wl, x).toFixed(6)); }
    return lines.join("\n") + "\n";
  }

  return {
    HANDLE_X: HANDLE_X, NW: NW, cstY: cstY, basis: basis,
    handlesToWeights: handlesToWeights, weightsToHandles: weightsToHandles,
    naca4: naca4, nacaWeights: nacaWeights, fitCST: fitCST, parseDat: parseDat,
    contour: contour, geometryStats: geometryStats, Solver: Solver,
    karmanTsien: karmanTsien, cpCritical: cpCritical, pointInPolygon: pointInPolygon, toSelig: toSelig
  };
});
