// The table from the lectures, in the browser. Same rules as wm/world.py: a round gripper pushes
// round blocks, blocks push each other, walls stop everything. The pointer is the policy.
(function () {
  var canvas = document.getElementById("table");
  if (!canvas) return;
  var ctx = canvas.getContext("2d");
  var R_AGENT = 0.06, R_BLOCK = 0.085, SPEED = 0.035, RATE = 30;      // 30 table steps per second
  var START = [0.60, 0.90, 0.41, 0.35, 0.72, 0.49, 0.55, 0.65];       // the table from lecture 00
  var COLORS = ["#ec4647", "#009933", "#257de0"], GRIPPER = "#292b33", TABLE = "#f4f2ee";
  var s = START.slice(), action = [0, 0], target = null, keys = {}, running = false, last = 0, owed = 0;
  var seeEl = document.getElementById("sees"), doEl = document.getElementById("does");

  function clamp(v, lo, hi) { return Math.min(hi, Math.max(lo, v)); }

  // move disc i out of disc j by `share` of their overlap (j stays put)
  function shove(i, j, minDist, share) {
    var dx = s[i] - s[j], dy = s[i + 1] - s[j + 1], d = Math.max(Math.hypot(dx, dy), 1e-6), over = minDist - d;
    if (over <= 0) return [0, 0];
    return [dx / d * over * share, dy / d * over * share];
  }

  function step(a) {
    for (var half = 0; half < 2; half++) {
      s[0] = clamp(s[0] + a[0] * SPEED / 2, R_AGENT, 1 - R_AGENT);
      s[1] = clamp(s[1] + a[1] * SPEED / 2, R_AGENT, 1 - R_AGENT);
      var k, m, p;
      for (k = 2; k < 8; k += 2) { p = shove(k, 0, R_AGENT + R_BLOCK, 1); s[k] += p[0]; s[k + 1] += p[1]; }   // gripper shoves blocks
      for (var rep = 0; rep < 2; rep++) {                                                                      // blocks shove each other
        var push = [0, 0, 0, 0, 0, 0, 0, 0];
        for (k = 2; k < 8; k += 2) for (m = 2; m < 8; m += 2) if (k !== m) {
          p = shove(k, m, 2 * R_BLOCK, 0.5); push[k] += p[0]; push[k + 1] += p[1];
        }
        for (k = 2; k < 8; k++) s[k] += push[k];
      }
      for (k = 2; k < 8; k++) s[k] = clamp(s[k], R_BLOCK, 1 - R_BLOCK);                                        // walls stop blocks
      var back = [0, 0];
      for (k = 2; k < 8; k += 2) { p = shove(0, k, R_AGENT + R_BLOCK, 1); back[0] += p[0]; back[1] += p[1]; }  // a stuck block stops the gripper
      s[0] = clamp(s[0] + back[0], R_AGENT, 1 - R_AGENT);
      s[1] = clamp(s[1] + back[1], R_AGENT, 1 - R_AGENT);
    }
  }

  function policy() {
    var x = (keys.ArrowRight ? 1 : 0) - (keys.ArrowLeft ? 1 : 0), y = (keys.ArrowUp ? 1 : 0) - (keys.ArrowDown ? 1 : 0);
    if (x || y) return [x, y];
    if (!target) return [0, 0];
    return [clamp((target[0] - s[0]) / SPEED, -1, 1), clamp((target[1] - s[1]) / SPEED, -1, 1)];
  }

  function fmt(v) { return (v < 0 ? "\u2212" : "+") + Math.abs(v).toFixed(2); }

  function draw() {
    var w = canvas.clientWidth, dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(w * dpr)) { canvas.width = canvas.height = Math.round(w * dpr); }
    var px = canvas.width;
    ctx.fillStyle = TABLE; ctx.fillRect(0, 0, px, px);
    function disc(x, y, r, c) { ctx.beginPath(); ctx.arc(x * px, (1 - y) * px, r * px, 0, 6.2832); ctx.fillStyle = c; ctx.fill(); }
    for (var k = 0; k < 3; k++) disc(s[2 + 2 * k], s[3 + 2 * k], R_BLOCK, COLORS[k]);
    disc(s[0], s[1], R_AGENT, GRIPPER);
    var spans = seeEl.children;
    for (var i = 0; i < 4; i++) spans[i].textContent = fmt(s[2 * i]) + "  " + fmt(s[2 * i + 1]);
    doEl.firstElementChild.textContent = fmt(action[0]) + "  " + fmt(action[1]);
  }

  function frame(t) {
    owed = Math.min(owed + (t - last) / 1000 * RATE, 4); last = t;
    while (owed >= 1) { action = policy(); step(action); owed -= 1; }
    draw();
    var busy = target || keys.ArrowLeft || keys.ArrowRight || keys.ArrowUp || keys.ArrowDown;
    if (busy) requestAnimationFrame(frame); else { running = false; action = [0, 0]; draw(); }
  }
  function wake() { if (!running) { running = true; last = performance.now(); owed = 0; requestAnimationFrame(frame); } }

  function point(e) {
    var r = canvas.getBoundingClientRect();
    target = [clamp((e.clientX - r.left) / r.width, 0, 1), clamp(1 - (e.clientY - r.top) / r.height, 0, 1)];
    wake();
  }
  canvas.addEventListener("pointerdown", function (e) { canvas.setPointerCapture(e.pointerId); point(e); });
  canvas.addEventListener("pointermove", point);
  canvas.addEventListener("pointerleave", function () { target = null; });
  canvas.addEventListener("pointerup", function (e) { if (e.pointerType !== "mouse") target = null; });
  canvas.addEventListener("keydown", function (e) { if (e.key.indexOf("Arrow") === 0) { keys[e.key] = true; e.preventDefault(); wake(); } });
  canvas.addEventListener("keyup", function (e) { keys[e.key] = false; });
  canvas.addEventListener("blur", function () { keys = {}; });
  document.getElementById("reset").addEventListener("click", function () { s = START.slice(); action = [0, 0]; draw(); });
  window.addEventListener("resize", draw);
  draw();
})();
