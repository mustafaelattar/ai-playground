/* Light/dark switch shared by every page. Loaded in <head> so the saved choice applies before first paint. */
(function () {
  var d = document.documentElement, KEY = 'aip-theme';
  try { var t = localStorage.getItem(KEY); if (t === 'light' || t === 'dark') d.setAttribute('data-theme', t); } catch (e) {}
  var mq = window.matchMedia ? matchMedia('(prefers-color-scheme: dark)') : { matches: false };
  function cur() { return d.getAttribute('data-theme') || (mq.matches ? 'dark' : 'light'); }
  var SUN = '<svg viewBox="0 0 24 24" width="17" height="17" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4.2"/><path d="M12 2.5v2.2M12 19.3v2.2M2.5 12h2.2M19.3 12h2.2M5.3 5.3l1.6 1.6M17.1 17.1l1.6 1.6M5.3 18.7l1.6-1.6M17.1 6.9l1.6-1.6"/></svg>';
  var MOON = '<svg viewBox="0 0 24 24" width="17" height="17" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"><path d="M20 14.5A8.2 8.2 0 0 1 9.5 4a8.2 8.2 0 1 0 10.5 10.5z"/></svg>';
  var css = '.theme-tg{flex:none;display:inline-flex;align-items:center;justify-content:center;width:34px;height:32px;padding:0;margin:0;border:1px solid var(--line);border-radius:8px;background:var(--surface);color:var(--ink);cursor:pointer;vertical-align:middle}.theme-tg:hover{border-color:var(--muted)}.theme-tg:focus-visible{outline:2px solid var(--accent);outline-offset:2px}@media print{.theme-tg{display:none}}';
  var btns = [];
  function sync() {
    var dark = cur() === 'dark';
    btns.forEach(function (b) { b.innerHTML = dark ? SUN : MOON; var l = dark ? 'Switch to light mode' : 'Switch to dark mode'; b.title = l; b.setAttribute('aria-label', l); });
  }
  window.aipThemeBtn = function () {
    if (!document.getElementById('theme-tg-css')) { var s = document.createElement('style'); s.id = 'theme-tg-css'; s.textContent = css; document.head.appendChild(s); }
    var b = document.createElement('button'); b.type = 'button'; b.className = 'theme-tg';
    b.addEventListener('click', function () {
      var n = cur() === 'dark' ? 'light' : 'dark'; d.setAttribute('data-theme', n);
      try { localStorage.setItem(KEY, n); } catch (e) {}
      sync();
    });
    btns.push(b); sync(); return b;
  };
  if (mq.addEventListener) mq.addEventListener('change', sync);
  function fill() { document.querySelectorAll('[data-theme-slot]').forEach(function (el) { el.replaceWith(window.aipThemeBtn()); }); }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', fill); else fill();
})();
