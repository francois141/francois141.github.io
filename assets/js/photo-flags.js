// Profile picture fun: hovering the photo tilts it towards the pointer and pops
// a burst of little Stanford, Swiss and American flags out from around it.
(function () {
  "use strict";

  // The logo sits next to this script's folder: assets/js/ -> assets/img/.
  var scriptSrc = document.currentScript && document.currentScript.src;
  var LOGO_URL = scriptSrc ? new URL("../img/stanford-logo.svg", scriptSrc).href : "/assets/img/stanford-logo.svg";

  var FLAG_W = 22; // cloth width in CSS px at scale 1
  var FLAG_H = 14; // cloth height
  var POLE_H = 30; // pole length
  var WAVE_AMP = 2.2; // how far the free end of the cloth swings up and down
  var WAVE_PAD = 3; // headroom on the scratch canvas above and below the cloth
  var POLE_COLOR = "#8a8a8a"; // reads on both the light and the dark theme
  var KINDS = ["stanford", "swiss", "usa"];
  var FLAGS_PER_BURST = 26;

  var reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  var canvas = null; // full-viewport overlay, created on the first burst
  var ctx = null;
  var dpr = 1;
  var width = 0;
  var height = 0;
  var flags = []; // the flags currently in the air
  var sprites = null; // flat cloths by kind, pre-rendered
  var spriteRes = 0;
  var scratch = document.createElement("canvas"); // one waving cloth is assembled here
  var scratchCtx = scratch.getContext("2d");
  var logo = new Image(); // Stanford block S; a plain serif "S" stands in until it loads
  var rafId = null;
  var lastTime = 0;

  function rand(a, b) {
    return a + Math.random() * (b - a);
  }

  function newCloth(res) {
    var c = document.createElement("canvas");
    c.width = Math.round(FLAG_W * res);
    c.height = Math.round(FLAG_H * res);
    var g = c.getContext("2d");
    g.scale(res, res);
    return { canvas: c, g: g };
  }

  // Cardinal field with the Stanford logo in the middle.
  function stanfordCloth(res) {
    var cloth = newCloth(res);
    var g = cloth.g;
    g.fillStyle = "#8c1515";
    g.fillRect(0, 0, FLAG_W, FLAG_H);
    if (logo.complete && logo.naturalWidth > 0) {
      var h = FLAG_H * 0.88;
      var w = (h * logo.naturalWidth) / logo.naturalHeight;
      g.drawImage(logo, (FLAG_W - w) / 2, (FLAG_H - h) / 2, w, h);
    } else {
      g.fillStyle = "#ffffff";
      g.font = "bold " + FLAG_H * 0.86 + "px Georgia, 'Times New Roman', Times, serif";
      g.textAlign = "center";
      g.textBaseline = "alphabetic";
      var m = g.measureText("S");
      var ascent = m.actualBoundingBoxAscent || FLAG_H * 0.6;
      var descent = m.actualBoundingBoxDescent || 0;
      g.fillText("S", FLAG_W / 2, FLAG_H / 2 + (ascent - descent) / 2);
    }
    return cloth.canvas;
  }

  // Red field with a white cross: the cross spans 5/8 of the height and its
  // arms are 3/10 of that span thick.
  function swissCloth(res) {
    var cloth = newCloth(res);
    var g = cloth.g;
    g.fillStyle = "#da291c";
    g.fillRect(0, 0, FLAG_W, FLAG_H);
    var span = FLAG_H * 0.625;
    var arm = span * 0.3;
    g.fillStyle = "#ffffff";
    g.fillRect((FLAG_W - span) / 2, (FLAG_H - arm) / 2, span, arm);
    g.fillRect((FLAG_W - arm) / 2, (FLAG_H - span) / 2, arm, span);
    return cloth.canvas;
  }

  // Thirteen stripes and a blue canton; at this size the stars are white dots.
  function usaCloth(res) {
    var cloth = newCloth(res);
    var g = cloth.g;
    var stripe = FLAG_H / 13;
    for (var i = 0; i < 13; i++) {
      g.fillStyle = i % 2 === 0 ? "#b22234" : "#ffffff";
      g.fillRect(0, i * stripe, FLAG_W, stripe + 0.05);
    }
    var cw = FLAG_W * 0.42;
    var ch = stripe * 7;
    g.fillStyle = "#3c3b6e";
    g.fillRect(0, 0, cw, ch);
    g.fillStyle = "#ffffff";
    for (var row = 0; row < 3; row++) {
      for (var col = 0; col < 4; col++) {
        g.beginPath();
        g.arc(((col + 0.5) * cw) / 4, ((row + 0.5) * ch) / 3, 0.45, 0, Math.PI * 2);
        g.fill();
      }
    }
    return cloth.canvas;
  }

  // Pre-render the flat flags at 2x the largest on-screen size so they stay crisp.
  function buildSprites() {
    var res = Math.max(2, dpr * 2);
    spriteRes = res;
    sprites = { stanford: stanfordCloth(res), swiss: swissCloth(res), usa: usaCloth(res) };
    scratch.width = Math.round(FLAG_W * res);
    scratch.height = Math.round((FLAG_H + WAVE_PAD * 2) * res);
  }

  function resize() {
    if (!canvas) return;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    width = window.innerWidth;
    height = window.innerHeight;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    if (!sprites || spriteRes !== Math.max(2, dpr * 2)) buildSprites();
  }

  function ensureCanvas() {
    if (canvas) return true;
    var c = document.createElement("canvas");
    var g = c.getContext("2d");
    if (!g || !scratchCtx) return false;
    c.id = "photo-flags";
    c.setAttribute("aria-hidden", "true");
    c.style.cssText = "position:fixed;top:0;left:0;width:100%;height:100%;pointer-events:none;z-index:1000;";
    document.body.appendChild(c);
    canvas = c;
    ctx = g;
    resize();
    window.addEventListener("resize", resize);
    return true;
  }

  // Draws one flag with the top of its pole at (x, y).
  function paintFlag(src, x, y, scale, tilt, phase, alpha) {
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(tilt);
    ctx.scale(scale, scale);
    ctx.globalAlpha = alpha;

    // Pole with a small finial.
    ctx.strokeStyle = POLE_COLOR;
    ctx.fillStyle = POLE_COLOR;
    ctx.lineWidth = 1.2;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(0, POLE_H);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(0, -1.4, 1.5, 0, Math.PI * 2);
    ctx.fill();

    // Cloth: 1px slices of the sprite, each shifted by a travelling sine wave
    // whose amplitude grows away from the pole. It is assembled opaque on a
    // scratch canvas first, then composited once, so overlapping slices don't
    // show seams while the flag fades out.
    var res = spriteRes;
    var g = scratchCtx;
    g.setTransform(res, 0, 0, res, 0, 0);
    g.clearRect(0, 0, FLAG_W, FLAG_H + WAVE_PAD * 2);
    for (var d = 0; d < FLAG_W; d++) {
      var u = d / FLAG_W;
      var arg = d * 0.55 - phase;
      var dy = WAVE_PAD + Math.sin(arg) * WAVE_AMP * u;
      g.drawImage(src, d * res, 0, res, src.height, d, dy, 1.5, FLAG_H);
      // Fold shading from the wave's slope.
      var shade = Math.cos(arg) * u * 0.2;
      if (shade > 0.01) {
        g.fillStyle = "rgba(0,0,0," + shade.toFixed(3) + ")";
        g.fillRect(d, dy, 1, FLAG_H);
      }
    }
    ctx.drawImage(scratch, 0, 0, scratch.width, scratch.height, 0, 2 - WAVE_PAD, FLAG_W, FLAG_H + WAVE_PAD * 2);
    ctx.restore();
  }

  function frame(now) {
    var t = now / 1000;
    var dt = Math.min(t - lastTime, 0.05); // clamp so a background tab doesn't cause a jump
    lastTime = t;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    for (var i = flags.length - 1; i >= 0; i--) {
      var f = flags[i];
      f.life += dt;
      if (f.life >= f.maxLife) {
        flags.splice(i, 1);
        continue;
      }
      f.vy += 520 * dt; // gravity
      f.vx *= Math.exp(-0.8 * dt);
      f.x += f.vx * dt;
      f.y += f.vy * dt;
      f.tilt += f.spin * dt;
      f.phase += 9 * dt;
      var fade = Math.min(1, (f.maxLife - f.life) / 0.5); // fade out over the last half second
      paintFlag(sprites[f.kind], f.x, f.y, f.scale, f.tilt, f.phase, 0.95 * fade);
    }

    // The loop only runs while flags are in the air.
    rafId = flags.length ? window.requestAnimationFrame(frame) : null;
  }

  function throwFlags(rect) {
    if (!ensureCanvas()) return;
    var cx = rect.left + rect.width / 2;
    var cy = rect.top + rect.height / 2;
    for (var i = 0; i < FLAGS_PER_BURST; i++) {
      var angle = rand(0, Math.PI * 2);
      var speed = rand(170, 420);
      flags.push({
        kind: KINDS[Math.floor(Math.random() * KINDS.length)],
        // Start on the edge of the photo, so the flags pop out from around it.
        x: cx + Math.cos(angle) * rect.width * 0.5,
        y: cy + Math.sin(angle) * rect.height * 0.5,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed - 190,
        tilt: rand(-0.6, 0.6),
        spin: rand(-5, 5),
        scale: rand(0.9, 1.6),
        phase: rand(0, Math.PI * 2),
        life: 0,
        maxLife: rand(1.3, 2.1),
      });
    }
    if (rafId === null) {
      lastTime = performance.now() / 1000;
      rafId = window.requestAnimationFrame(frame);
    }
  }

  function init() {
    var img = document.querySelector(".profile img");
    if (!img) return;
    var lastBurst = 0;

    logo.onload = function () {
      if (sprites) buildSprites(); // swap the stand-in "S" for the real logo
    };
    logo.src = LOGO_URL;

    function celebrate() {
      if (reduceMotion.matches) return;
      var now = performance.now();
      if (now - lastBurst < 700) return;
      lastBurst = now;
      throwFlags(img.getBoundingClientRect());
    }

    img.style.willChange = "transform";
    img.addEventListener("pointerenter", celebrate);
    img.addEventListener("click", celebrate);

    img.addEventListener("pointermove", function (e) {
      if (reduceMotion.matches || e.pointerType === "touch") return;
      var r = img.getBoundingClientRect();
      var nx = (e.clientX - r.left) / r.width - 0.5; // -0.5 … 0.5 across the photo
      var ny = (e.clientY - r.top) / r.height - 0.5;
      img.style.transition = "transform 0.1s ease-out";
      img.style.transform =
        "perspective(700px) rotateX(" + (-ny * 16).toFixed(2) + "deg) rotateY(" + (nx * 16).toFixed(2) + "deg) scale(1.05)";
    });
    img.addEventListener("pointerleave", function () {
      // Spring back with a little overshoot.
      img.style.transition = "transform 0.6s cubic-bezier(0.34, 1.56, 0.64, 1)";
      img.style.transform = "";
    });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
