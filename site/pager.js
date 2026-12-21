// Section-by-section scrolling with eased animation, smooth nav links and reveal on entry.
(function () {
  var reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var root = document.documentElement;
  root.classList.add('js-pager');
  var sections = Array.prototype.slice.call(document.querySelectorAll('main > section'));
  var topbar = document.querySelector('.topbar');
  var navLinks = Array.prototype.slice.call(document.querySelectorAll('.topbar nav a'));
  var animating = false;

  function offset() { return topbar ? topbar.offsetHeight : 0; }
  function absTop(el) { var y = 0; while (el) { y += el.offsetTop; el = el.offsetParent; } return y; }
  function targetY(el) { return Math.max(0, absTop(el) - offset() + 1); }
  function rect(s) { var top = absTop(s) - window.scrollY; return { top: top, bottom: top + s.offsetHeight }; }
  function ease(t) { return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; }

  function animateTo(y, done) {
    if (reduce) { window.scrollTo(0, y); if (done) done(); return; }
    var start = window.scrollY, dist = y - start;
    var dur = Math.min(1100, Math.max(550, Math.abs(dist) * 0.45));
    var t0 = null; animating = true;
    root.style.scrollBehavior = 'auto';
    function step(ts) {
      if (t0 === null) t0 = ts;
      var k = Math.min(1, (ts - t0) / dur);
      window.scrollTo(0, start + dist * ease(k));
      if (k < 1) requestAnimationFrame(step);
      else { animating = false; root.style.scrollBehavior = ''; if (done) done(); }
    }
    requestAnimationFrame(step);
  }

  function currentIndex() {
    var probe = offset() + 4, idx = 0;
    sections.forEach(function (s, i) { if (rect(s).top <= probe) idx = i; });
    return idx;
  }

  function go(dir) {
    var i = currentIndex(), s = sections[i], r = rect(s);
    var vh = window.innerHeight;
    if (dir > 0) {
      // Tall section: page through it before moving on.
      if (r.bottom > vh + 8 && !(r.bottom - vh < vh * 0.4 && i < sections.length - 1)) { animateTo(window.scrollY + Math.min(vh - offset() - 60, r.bottom - vh)); return; }
      if (i < sections.length - 1) animateTo(targetY(sections[i + 1]));
      else animateTo(document.body.scrollHeight);
    } else {
      if (r.top < offset() - 8 && !(offset() - r.top < vh * 0.4 && i > 0)) { animateTo(Math.max(targetY(s), window.scrollY - (vh - offset() - 60))); return; }
      if (i > 0) {
        var prev = sections[i - 1], ph = prev.offsetHeight;
        // Land on the last screen of a tall previous section.
        var y = ph > vh - offset() ? targetY(prev) + ph - (vh - offset()) : targetY(prev);
        animateTo(y);
      } else animateTo(0);
    }
  }

  var fine = window.matchMedia('(pointer: fine)').matches;
  if (fine && !reduce) {
    var acc = 0, quietTimer = null, locked = false, misfires = 0, lastMoveAt = 0, enabled = true;
    window.addEventListener('wheel', function (e) {
      if (!enabled || e.ctrlKey) return; // pinch zoom or fallback mode
      var el = e.target.closest && e.target.closest('.table-shell, [data-free-scroll]');
      if (el && el.scrollHeight > el.clientHeight) return;
      e.preventDefault();
      // Any wheel activity (including trackpad momentum) keeps the gesture locked
      // until the wheel has been quiet for 220 ms after the animation ends.
      clearTimeout(quietTimer);
      quietTimer = setTimeout(function () { locked = false; acc = 0; }, 220);
      if (locked || animating) return;
      acc += e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
      if (Math.abs(acc) < 25) return;
      var now = Date.now();
      // Safety valve: if moves fire back-to-back faster than a person could ask, fall back to normal scrolling.
      misfires = now - lastMoveAt < 600 ? misfires + 1 : 0;
      lastMoveAt = now;
      if (misfires >= 4) { enabled = false; root.style.scrollBehavior = ''; return; }
      locked = true; go(acc > 0 ? 1 : -1); acc = 0;
    }, { passive: false });
    window.addEventListener('keydown', function (e) {
      var tag = (e.target.tagName || '').toLowerCase();
      if (tag === 'input' || tag === 'textarea' || e.target.isContentEditable) return;
      var down = ['PageDown', 'ArrowDown'].indexOf(e.key) >= 0 || (e.key === ' ' && !e.shiftKey);
      var up = ['PageUp', 'ArrowUp'].indexOf(e.key) >= 0 || (e.key === ' ' && e.shiftKey);
      if (!down && !up) return;
      e.preventDefault(); if (!animating) go(down ? 1 : -1);
    });
  }

  // Smooth animated jumps for every in-page link.
  document.addEventListener('click', function (e) {
    var a = e.target.closest && e.target.closest('a[href^="#"]');
    if (!a) return;
    var id = a.getAttribute('href').slice(1);
    var el = id ? document.getElementById(id) : null;
    if (!el && id !== 'top') return;
    e.preventDefault();
    var y = id === 'top' || !el ? 0 : targetY(el);
    if (el && el.classList.contains('pre-reveal')) el.classList.remove('pre-reveal');
    var sec = el && el.closest('main > section'); if (sec) sec.classList.remove('pre-reveal');
    animateTo(y, function () { if (history.replaceState) history.replaceState(null, '', '#' + (id || 'top')); });
  });

  // Reveal sections as they arrive.
  if ('IntersectionObserver' in window && !reduce) {
    sections.forEach(function (s, i) { if (i > 0 && s.getBoundingClientRect().top > window.innerHeight) s.classList.add('pre-reveal'); });
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) { if (en.isIntersecting) { en.target.classList.remove('pre-reveal'); io.unobserve(en.target); } });
    }, { threshold: 0.08 });
    sections.forEach(function (s) { io.observe(s); });
  }

  // Highlight the nav pill for the section in view.
  var map = navLinks.map(function (a) { var el = document.getElementById(a.getAttribute('href').slice(1)); return el ? { a: a, sec: el.closest('main > section') || el } : null; }).filter(Boolean);
  function mark() {
    var cur = sections[currentIndex()];
    map.forEach(function (m) { m.a.classList.toggle('is-active', m.sec === cur); });
  }
  window.addEventListener('scroll', mark, { passive: true }); mark();
})();
