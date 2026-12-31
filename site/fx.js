"use strict";
// Site-wide motion: landing intro (clip-path fill), skeleton handoff, button to
// progress, genie scroll, and micro-interactions:
//  1. Magnetic buttons: a button leans toward the cursor and its label leans further.
//  2. Tab pill glide: a highlight pill glides between top-bar links; the front
//     edge moves first and the back edge catches up.
//  3. Velocity tilt: cards swing like a hanging sign with how fast the cursor moves.
(function () {
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  // Each site can override the selectors through window.FX_CONFIG.
  const C = Object.assign({
    magnets: ".btn, .topbar nav a",
    tilt: ".stat, .beat-card, .cand-tile, .figure-card, .trap-tile, .ref-panel article",
    skeleton: ".chart, .figure-card img, .table-shell, .render-row .figure-card",
    genie: "main > section, .footer",
    progress: '.hero-actions .btn[href^="#"]',
    progressLabel: "Flying there"
  }, window.FX_CONFIG || {});
  const finePointer = window.matchMedia("(hover: hover) and (pointer: fine)").matches;

  // ---------- 2. tab pill glide (also works on touch: follows the active section) ----------
  const nav = document.querySelector(".topbar nav");
  if (nav) {
    const links = [...nav.querySelectorAll('a[href^="#"]')];
    const pill = document.createElement("span");
    pill.className = "nav-glide";
    pill.setAttribute("aria-hidden", "true");
    nav.prepend(pill);
    let current = null, hovered = null, lastLeft = null;

    function place(link) {
      links.forEach((a) => a.classList.toggle("is-lit", a === link));
      if (!link) { pill.style.opacity = "0"; return; }
      const navBox = nav.getBoundingClientRect(), box = link.getBoundingClientRect();
      const left = box.left - navBox.left + nav.scrollLeft;
      // "right" is measured from the visible edge, even when the row scrolls
      const right = nav.clientWidth - (left + box.width);
      if (reduce || lastLeft === null) {
        pill.style.transition = "opacity .2s ease";
      } else if (left > lastLeft) {
        pill.style.transition = "right .22s cubic-bezier(.3,.7,.2,1), left .42s cubic-bezier(.3,.7,.2,1) .05s, opacity .2s ease";
      } else {
        pill.style.transition = "left .22s cubic-bezier(.3,.7,.2,1), right .42s cubic-bezier(.3,.7,.2,1) .05s, opacity .2s ease";
      }
      pill.style.left = left + "px";
      pill.style.right = right + "px";
      pill.style.top = (box.top - navBox.top) + "px";
      pill.style.height = box.height + "px";
      pill.style.opacity = "1";
      lastLeft = left;
    }
    const refresh = () => place(hovered || current);

    links.forEach((a) => {
      a.addEventListener("pointerenter", () => { hovered = a; refresh(); });
      a.addEventListener("focus", () => { hovered = a; refresh(); });
      a.addEventListener("blur", () => { hovered = null; refresh(); });
    });
    nav.addEventListener("pointerleave", () => { hovered = null; refresh(); });

    // scroll-spy: the pill rests on the section in view
    const sections = links.map((a) => document.querySelector(a.getAttribute("href"))).filter(Boolean);
    const spy = () => {
      const mid = window.innerHeight * 0.35;
      let best = null;
      for (const s of sections) { if (s.getBoundingClientRect().top <= mid) best = s; }
      const link = best ? links.find((a) => a.getAttribute("href") === "#" + best.id) : null;
      if (link !== current) {
        links.forEach((a) => a.classList.toggle("is-active", a === link));
        links.forEach((a) => { if (a === link) a.setAttribute("aria-current", "true"); else a.removeAttribute("aria-current"); });
        current = link;
        // on narrow screens the row scrolls, so bring the current section into view
        if (link && nav.scrollWidth > nav.clientWidth) nav.scrollTo({ left: link.offsetLeft - (nav.clientWidth - link.offsetWidth) / 2, behavior: reduce ? "auto" : "smooth" });
        refresh();
      }
    };
    window.addEventListener("scroll", spy, { passive: true });
    window.addEventListener("resize", () => { lastLeft = null; refresh(); });
    spy();
  }

  // ---------- pause switch for the clouds, the landing airflow and the 3D model ----------
  const motionBtn = document.getElementById("motionToggle");
  if (motionBtn) {
    const root = document.documentElement;
    const setPaused = (on) => {
      root.classList.toggle("motion-paused", on);
      motionBtn.textContent = on ? "Resume background motion" : "Pause background motion";
      try { localStorage.setItem("pavana-motion", on ? "paused" : "on"); } catch (e) { /* private mode */ }
    };
    let saved = null;
    try { saved = localStorage.getItem("pavana-motion"); } catch (e) { /* private mode */ }
    if (saved === "paused") setPaused(true);
    motionBtn.addEventListener("click", () => setPaused(!root.classList.contains("motion-paused")));
  }

  // ---------- landing intro: the window opens to fill the screen on the first scroll ----------
  const intro = document.getElementById("intro");
  if (intro) {
    // always open on the landing page: a reload should not drop you mid-page
    if (!location.hash && "scrollRestoration" in history) {
      history.scrollRestoration = "manual";
      window.scrollTo(0, 0);
    }
    const win = intro.querySelector(".intro-window");
    const words = [...intro.querySelectorAll(".intro-word")];
    const brand = intro.querySelector(".intro-brand");
    const cue = intro.querySelector(".intro-cue");
    // a simple, smooth ease in and out: no bounce
    const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
    let shown = 0, opened = false, araf = 0;
    const paint = (p) => {
      const e = ease(Math.min(1, Math.max(0, p)));
      const narrow = window.innerWidth < 700;
      const ix = (narrow ? 18 : 37) * (1 - e), iy = (narrow ? 26 : 22) * (1 - e);
      const round = 28 * (1 - e);
      win.style.clipPath = `inset(${iy.toFixed(2)}% ${ix.toFixed(2)}% ${iy.toFixed(2)}% ${ix.toFixed(2)}% round ${round.toFixed(1)}px)`;
      window.__introHole = { ix, iy, round, e, p };
      window.dispatchEvent(new Event("intro-hole"));
      // the name starts sized to sit wholly inside the closed window, then grows with it
      const name = brand.firstElementChild;
      const fit = name ? Math.min(1, (window.innerWidth * (1 - 2 * (narrow ? 18 : 37) / 100) * 0.84) / Math.max(1, name.offsetWidth)) : 0.72;
      brand.style.transform = `scale(${(fit + (1 - fit) * e).toFixed(4)})`;
      if (cue) cue.style.opacity = String(Math.max(0, 1 - p * 3));
    };
    // the landing holds still until the first scroll, then the window opens
    // outward to fill the screen in one smooth movement
    const open = (instant) => {
      if (opened) return;
      opened = true;
      intro.classList.add("is-open");
      if (instant) { shown = 1; paint(1); return; }
      const dur = 1300, t0 = performance.now(), from = shown;
      const tick = (now) => {
        shown = Math.min(1, from + (now - t0) / dur * (1 - from));
        paint(shown);
        araf = shown < 1 ? requestAnimationFrame(tick) : 0;
      };
      araf = requestAnimationFrame(tick);
    };
    const atTop = () => window.scrollY < 4;
    window.addEventListener("wheel", (ev) => {
      if (opened || !atTop() || ev.deltaY <= 0) return;
      ev.preventDefault(); open(false);
    }, { passive: false });
    let touchY = null;
    window.addEventListener("touchstart", (ev) => { touchY = ev.touches[0].clientY; }, { passive: true });
    window.addEventListener("touchmove", (ev) => {
      if (opened || !atTop() || touchY === null) return;
      if (touchY - ev.touches[0].clientY > 6) { ev.preventDefault(); open(false); }
    }, { passive: false });
    window.addEventListener("keydown", (ev) => {
      if (opened || !atTop()) return;
      if (["ArrowDown", "PageDown", " ", "Spacebar", "End"].includes(ev.key) && !/input|textarea|select/i.test(ev.target.tagName)) { ev.preventDefault(); open(false); }
    });
    if (cue) { cue.style.cursor = "pointer"; cue.addEventListener("click", () => open(false)); }
    // arriving by a link, or any scroll that gets past the guard, opens it at once
    window.addEventListener("scroll", () => { if (!opened && !atTop()) open(window.scrollY > window.innerHeight * 0.3); }, { passive: true });
    window.addEventListener("resize", () => paint(shown));
    if (location.hash || !atTop()) open(true); else paint(0);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => paint(shown));
    window.addEventListener("load", () => paint(shown));
  }

  // ---------- skeleton handoff: the shimmer itself reveals each chart ----------
  const skels = [...document.querySelectorAll(C.skeleton)];
  if (!reduce && "IntersectionObserver" in window) {
    skels.forEach((el) => el.classList.add("fx-skel"));
    const io = new IntersectionObserver((entries) => {
      for (const en of entries) {
        if (!en.isIntersecting) continue;
        en.target.classList.add("fx-skel-in");
        io.unobserve(en.target);
      }
    }, { rootMargin: "0px 0px -12% 0px" });
    skels.forEach((el) => io.observe(el));
  }

  // ---------- button to progress: the button becomes the bar, then turns back ----------
  document.querySelectorAll(C.progress).forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      const target = document.querySelector(btn.getAttribute("href"));
      if (!target || reduce) return;
      ev.preventDefault(); ev.stopPropagation();
      btn.dataset.progressLabel = C.progressLabel;
      const startY = window.scrollY;
      const endY = target.getBoundingClientRect().top + window.scrollY - 70;
      const dist = endY - startY, dur = Math.min(1400, 500 + Math.abs(dist) * 0.4);
      btn.classList.add("fx-progress");
      btn.style.setProperty("--p", "0");
      const t0 = performance.now();
      const run = (now) => {
        const t = Math.min(1, (now - t0) / dur);
        const k = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
        window.scrollTo(0, startY + dist * k);
        btn.style.setProperty("--p", String(t));
        if (t < 1) requestAnimationFrame(run);
        else setTimeout(() => btn.classList.remove("fx-progress"), 350);
      };
      requestAnimationFrame(run);
      history.replaceState(null, "", btn.getAttribute("href"));
    });
  });

  // ---------- genie scroll: sections squeeze while you scroll, settle when you arrive ----------
  const genie = [...document.querySelectorAll(C.genie)];
  if (!reduce && genie.length) {
    genie.forEach((g) => g.classList.add("fx-genie"));
    let lastY = window.scrollY, vel = 0, squeeze = 0, graf = 0;
    const gtick = () => {
      graf = 0;
      const y = window.scrollY;
      vel = vel * 0.7 + (y - lastY) * 0.3;
      lastY = y;
      const target = Math.max(-1, Math.min(1, vel / 60));
      squeeze += (target - squeeze) * 0.18;
      const vh = window.innerHeight;
      for (const g of genie) {
        const r = g.getBoundingClientRect();
        if (r.bottom < -50 || r.top > vh + 50) { g.style.scale = ""; g.style.rotate = ""; continue; }
        // sections away from the middle of the screen pinch harder, like a funnel
        const off = Math.max(-1, Math.min(1, ((r.top + Math.min(r.height, vh) / 2) - vh / 2) / vh));
        const a = Math.abs(squeeze) * (0.35 + 0.65 * Math.abs(off));
        const sx = 1 - 0.14 * a, sy = 1 + 0.05 * a;
        const tilt = -squeeze * off * 6;
        g.style.transformOrigin = squeeze > 0 ? "50% 0%" : "50% 100%";
        if (Math.abs(squeeze) < 0.002) { g.style.scale = ""; g.style.rotate = ""; }
        else { g.style.scale = `${sx.toFixed(4)} ${sy.toFixed(4)}`; g.style.rotate = `x ${tilt.toFixed(2)}deg`; }
      }
      if (Math.abs(squeeze) > 0.002 || Math.abs(vel) > 0.5) graf = requestAnimationFrame(gtick);
      else genie.forEach((g) => { g.style.scale = ""; g.style.rotate = ""; });
    };
    window.addEventListener("scroll", () => { if (!graf) graf = requestAnimationFrame(gtick); }, { passive: true });
  }

  if (reduce || !finePointer) return;

  // ---------- 1. magnetic buttons ----------
  const magnets = [...document.querySelectorAll(C.magnets)];
  magnets.forEach((el) => {
    // wrap the label so it can lean further than the button
    const label = document.createElement("span");
    label.className = "fx-label";
    while (el.firstChild) label.appendChild(el.firstChild);
    el.appendChild(label);
    el.classList.add("fx-magnet");
  });
  const PULL = 34; // px of reach outside the button
  let mx = -1e4, my = -1e4;
  function magnetFrame() {
    for (const el of magnets) {
      const r = el.getBoundingClientRect();
      const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
      const inside = mx > r.left - PULL && mx < r.right + PULL && my > r.top - PULL && my < r.bottom + PULL;
      const label = el.firstElementChild;
      if (inside) {
        const dx = (mx - cx) / (r.width / 2 + PULL), dy = (my - cy) / (r.height / 2 + PULL);
        el.style.transform = `translate(${dx * 6}px, ${dy * 5}px)`;
        label.style.transform = `translate(${dx * 4}px, ${dy * 3}px)`;
        el.classList.add("fx-pulled");
      } else if (el.classList.contains("fx-pulled")) {
        el.style.transform = ""; label.style.transform = "";
        el.classList.remove("fx-pulled");
      }
    }
  }

  // ---------- 3. velocity tilt ----------
  const cards = [...document.querySelectorAll(C.tilt)];
  const state = new Map(cards.map((c) => [c, { a: 0, v: 0, on: false }]));
  cards.forEach((c) => {
    c.classList.add("fx-tilt");
    c.addEventListener("pointerenter", () => { state.get(c).on = true; });
    c.addEventListener("pointerleave", () => { state.get(c).on = false; });
  });
  let lastX = null, velX = 0;

  let raf = 0;
  function tick() {
    raf = 0;
    magnetFrame();
    let moving = false;
    for (const [c, s] of state) {
      if (s.on) s.v += velX * 0.012;           // the cursor's speed pushes the card
      s.v += -s.a * 0.08;                       // spring back to level
      s.v *= 0.86;                              // damping: a couple of swings, then settle
      s.a = Math.max(-7, Math.min(7, s.a + s.v));
      if (Math.abs(s.a) > 0.02 || Math.abs(s.v) > 0.02) {
        c.style.transform = `rotate(${s.a.toFixed(2)}deg)`;
        moving = true;
      } else if (c.style.transform) { c.style.transform = ""; s.a = s.v = 0; }
    }
    velX *= 0.5;
    if (moving || Math.abs(velX) > 0.05) raf = requestAnimationFrame(tick);
  }
  window.addEventListener("pointermove", (e) => {
    if (e.pointerType !== "mouse") return;
    mx = e.clientX; my = e.clientY;
    if (lastX !== null) velX = Math.max(-60, Math.min(60, e.clientX - lastX));
    lastX = e.clientX;
    if (!raf) raf = requestAnimationFrame(tick);
  }, { passive: true });
  window.addEventListener("scroll", () => { if (!raf) raf = requestAnimationFrame(tick); }, { passive: true });
  document.addEventListener("pointerleave", () => { mx = my = -1e4; lastX = null; if (!raf) raf = requestAnimationFrame(tick); });
})();
