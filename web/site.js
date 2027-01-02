// Lecture pages: formulas, copy buttons, the menu on small screens, and "where am I" in the sidebar.
(function () {
  // formulas: KaTeX is loaded from a CDN; without a connection the LaTeX source stays readable
  function math() {
    if (!window.renderMathInElement) return;
    document.querySelectorAll(".md").forEach(function (el) {
      renderMathInElement(el, {
        delimiters: [{ left: "$$", right: "$$", display: true }, { left: "$", right: "$", display: false }],
        throwOnError: false,
      });
    });
  }
  math();

  document.querySelectorAll(".code").forEach(function (box) {
    var b = document.createElement("button");
    b.className = "copy"; b.type = "button"; b.textContent = "Copy";
    b.addEventListener("click", function () {
      navigator.clipboard.writeText(box.querySelector("pre").textContent).then(function () {
        b.textContent = "Copied";
        setTimeout(function () { b.textContent = "Copy"; }, 1400);
      });
    });
    box.appendChild(b);
  });

  var side = document.querySelector(".side"), btn = document.querySelector(".menu-btn");
  if (side && btn) btn.addEventListener("click", function () {
    btn.setAttribute("aria-expanded", String(side.classList.toggle("open")));
  });

  var links = Array.prototype.slice.call(document.querySelectorAll(".sections a"));
  if (links.length) {
    var heads = links.map(function (a) { return document.getElementById(decodeURIComponent(a.hash.slice(1))); });
    var mark = function () {
      var i = -1;
      heads.forEach(function (h, k) { if (h && h.getBoundingClientRect().top < 120) i = k; });
      links.forEach(function (a, k) { a.classList.toggle("here", k === i); });
    };
    window.addEventListener("scroll", mark, { passive: true });
    mark();
  }

  // An animation plays while most of it is on screen and pauses when it leaves.
  var clips = document.querySelectorAll(".clip:not(.talk) video");
  var still = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (clips.length && !still && "IntersectionObserver" in window) {
    var watch = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) { var p = e.target.play(); if (p && p.catch) p.catch(function () {}); }
        else e.target.pause();
      });
    }, { threshold: 0.6 });
    Array.prototype.forEach.call(clips, function (v) {
      watch.observe(v);
      // It sits in the page like a figure: the player's controls show only while it is pointed at, touched or focused.
      v.controls = false; v.tabIndex = 0;
      v.addEventListener("pointerenter", function () { v.controls = true; });
      v.addEventListener("pointerleave", function (e) { if (e.pointerType === "mouse" && document.activeElement !== v) v.controls = false; });
      v.addEventListener("focus", function () { v.controls = true; });
      v.addEventListener("blur", function () { v.controls = false; });
    });
  }
})();
