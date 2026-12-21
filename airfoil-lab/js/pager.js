// Smooth animated nav-link jumps, reveal on entry and active nav highlighting. Scrolling itself is native.
(function () {
  var reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var root = document.documentElement;
  root.classList.add('js-pager');
  var sections = Array.prototype.slice.call(document.querySelectorAll('main > section'));
  var topbar = document.querySelector('.topbar');
  var navLinks = Array.prototype.slice.call(document.querySelectorAll('.topbar nav a'));
  var animating = false;

  function offset() { return topbar ? topbar.offsetHeight : 0; }
  function targetY(el) { return Math.max(0, el.getBoundingClientRect().top + window.scrollY - offset() + 1); }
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
    sections.forEach(function (s, i) { if (s.getBoundingClientRect().top <= probe) idx = i; });
    return idx;
  }

  // Normal wheel, trackpad and keyboard scrolling; only nav-link jumps are animated.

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
