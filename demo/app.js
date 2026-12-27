/* planar_eq — Investor Demo 1 (Zero-dependency Canvas3D Split-Screen Viewer)
 * Renders strictly real PyTorch out-of-fold predictions and denoising trajectories
 * exported by scripts/export_investor_demo1.py.
 */
(() => {
  "use strict";

  const state = {
    tab: "fibrils",
    fibrils: null,
    flow: null,
    lasso: null,
    heroIdx: 0,
    geomMode: "helix",   // "helix" | "rungs"
    baseMode: "ext",     // "ext" | "raw"
    scatterOpen: false,
    // Shared synced 3D orbit camera
    camFibril: { yaw: 0.55, pitch: 0.22, zoom: 1.0, autoSpin: true, dragging: false },
    camFlow: { yaw: 0.38, pitch: 0.28, zoom: 1.05, autoSpin: true, dragging: false },
    camLasso: { yaw: 0.52, pitch: 0.35, zoom: 1.0, autoSpin: true, dragging: false },
    // Flow playback state
    seedIdx: 0,
    alphaIdx: 4,         // 0..4 => [0.0, 0.25, 0.5, 0.75, 1.0]
    stepIdx: 30,         // 0..30
    playing: true,
    speed: 1,
    lastFrameMs: 0,
    playAccum: 0,
    pauseHold: 0,
    // Lasso playback state (Demo 2)
    lassoPairIdx: 0,
    lassoStepIdx: 30,
    lassoPlaying: true,
    lassoSpeed: 1,
    lassoAccum: 0,
    lassoHold: 0,
    lassoShowRef: false,
  };

  const $ = (id) => document.getElementById(id);

  // =========================================================================
  // Math & 3D Projection Helpers (Right-handed, strictly preserves chirality)
  // =========================================================================
  function projectPoint(pt, cam, w, h, scalePx) {
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const x = pt[0], y = pt[1], z = pt[2];

    // Rotate around Y (yaw)
    const x1 = cy * x + sy * z;
    const z1 = -sy * x + cy * z;
    // Rotate around X (pitch)
    const y2 = cp * y - sp * z1;
    const z2 = sp * y + cp * z1;

    const fov = 3.6;
    const denom = Math.max(0.55, fov - z2);
    const persp = fov / denom;
    return {
      x: w * 0.5 + x1 * scalePx * cam.zoom * persp,
      y: h * 0.5 - y2 * scalePx * cam.zoom * persp,
      z: z2,
      s: persp,
    };
  }

  function resizeCanvasHiDPI(canvas) {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const tw = Math.max(10, Math.round(rect.width * dpr));
    const th = Math.max(10, Math.round(rect.height * dpr));
    if (canvas.width !== tw || canvas.height !== th) {
      canvas.width = tw;
      canvas.height = th;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w: rect.width, h: rect.height };
  }

  function buildPredictedHelixStrands(hero, predTwistDeg) {
    const g = hero.helix_geom;
    const n = g.sample_count;
    const totalLayers = g.layers_represented;
    const thetaRad = (predTwistDeg * Math.PI) / 180.0;
    const strands = [];
    for (let si = 0; si < 3; si++) {
      const [sx, sz] = g.seed_xz[si];
      const sy = g.seed_y[si];
      const pts = [];
      for (let k = 0; k < n; k++) {
        const frac = k / (n - 1);
        const layer = frac * (totalLayers - 1);
        const ang = layer * thetaRad;
        // Rodrigues rotation around +Y axis: (x, z) -> (cos a * x + sin a * z, -sin a * x + cos a * z)
        const c = Math.cos(ang), s = Math.sin(ang);
        const rx = c * sx + s * sz;
        const rz = -s * sx + c * sz;
        const ry = g.y0 + sy + frac * g.y_span;
        pts.push([rx, ry, rz]);
      }
      strands.push(pts);
    }
    return strands;
  }

  function drawSegmentsSorted(ctx, segs) {
    segs.sort((a, b) => a.z - b.z);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (let i = 0; i < segs.length; i++) {
      const sg = segs[i];
      ctx.beginPath();
      ctx.strokeStyle = sg.color;
      ctx.lineWidth = sg.width;
      if (sg.dash) ctx.setLineDash(sg.dash);
      else ctx.setLineDash([]);
      ctx.moveTo(sg.x1, sg.y1);
      ctx.lineTo(sg.x2, sg.y2);
      ctx.stroke();
    }
    ctx.setLineDash([]);
  }

  function drawAxisGuide(ctx, cam, w, h, scalePx, handSign) {
    const pBot = projectPoint([0, -1.02, 0], cam, w, h, scalePx);
    const pTop = projectPoint([0, 1.02, 0], cam, w, h, scalePx);
    ctx.save();
    ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 5]);
    ctx.beginPath();
    ctx.moveTo(pBot.x, pBot.y);
    ctx.lineTo(pTop.x, pTop.y);
    ctx.stroke();
    ctx.setLineDash([]);

    // Small helical direction ring near bottom
    const ringPts = [];
    const r = 0.48;
    const steps = 20;
    for (let i = 0; i <= steps; i++) {
      const a = (i / steps) * Math.PI * 1.45 * (handSign >= 0 ? 1 : -1);
      ringPts.push(projectPoint([r * Math.cos(a), -0.92 + 0.08 * (i / steps), r * Math.sin(a)], cam, w, h, scalePx));
    }
    ctx.strokeStyle = handSign >= 0 ? "rgba(245, 158, 11, 0.35)" : "rgba(56, 189, 248, 0.35)";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ringPts.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
    ctx.stroke();
    ctx.restore();
  }

  function drawFibrilCanvas(canvas, hero, predTwistDeg, accentRgb, isGoodSide) {
    const { ctx, w, h } = resizeCanvasHiDPI(canvas);
    ctx.clearRect(0, 0, w, h);
    const scalePx = Math.min(w, h) * 0.39;

    drawAxisGuide(ctx, state.camFibril, w, h, scalePx, hero.handedness);

    const segs = [];

    if (state.geomMode === "helix") {
      // 1. Predicted ghost helix (accent color)
      const predStrands = buildPredictedHelixStrands(hero, predTwistDeg);
      const trueStrands = hero.ext_bundle;
      const errAbs = Math.abs(predTwistDeg - hero.twist_deg);

      for (let si = 0; si < 3; si++) {
        const strand = predStrands[si];
        for (let k = 0; k < strand.length - 1; k++) {
          const p1 = projectPoint(strand[k], state.camFibril, w, h, scalePx);
          const p2 = projectPoint(strand[k + 1], state.camFibril, w, h, scalePx);
          const zm = 0.5 * (p1.z + p2.z);
          const depth = Math.max(0.25, Math.min(1, (zm + 1.15) / 2.2));
          segs.push({
            x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y, z: zm - 0.01,
            width: (isGoodSide ? 4.2 : Math.max(3.6, 5.2 - Math.min(errAbs, 1.5))) * (0.65 + 0.55 * depth),
            color: `rgba(${accentRgb[0]},${accentRgb[1]},${accentRgb[2]},${(0.30 + 0.62 * depth).toFixed(2)})`,
            dash: isGoodSide ? null : [6, 5],
          });
        }
      }

      // 2. True cryo-EM 3-strand cross-beta bundle (silver/white solid backbone)
      for (let si = 0; si < trueStrands.length; si++) {
        const strand = trueStrands[si];
        for (let k = 0; k < strand.length - 1; k++) {
          const p1 = projectPoint(strand[k], state.camFibril, w, h, scalePx);
          const p2 = projectPoint(strand[k + 1], state.camFibril, w, h, scalePx);
          const zm = 0.5 * (p1.z + p2.z);
          const depth = Math.max(0.25, Math.min(1, (zm + 1.15) / 2.2));
          const shade = Math.round(160 + 85 * depth);
          segs.push({
            x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y, z: zm,
            width: 3.1 * (0.65 + 0.5 * depth),
            color: `rgba(${shade},${shade + 5},${Math.min(255, shade + 10)},${(0.38 + 0.58 * depth).toFixed(2)})`,
            dash: null,
          });
        }
      }
      drawSegmentsSorted(ctx, segs);

      // Highlight top/bottom rung triangles for spatial depth readability
      for (const endIdx of [0, trueStrands[0].length - 1]) {
        const tri = trueStrands.map((st) => projectPoint(st[endIdx], state.camFibril, w, h, scalePx));
        ctx.save();
        ctx.strokeStyle = "rgba(226, 232, 240, 0.28)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(tri[0].x, tri[0].y);
        ctx.lineTo(tri[1].x, tri[1].y);
        ctx.lineTo(tri[2].x, tri[2].y);
        ctx.closePath();
        ctx.stroke();
        tri.forEach((p) => {
          ctx.fillStyle = "#f1f5f9";
          ctx.beginPath();
          ctx.arc(p.x, p.y, 2.8, 0, Math.PI * 2);
          ctx.fill();
        });
        ctx.restore();
      }
    } else {
      // Raw deposited C-alpha rungs straight from RCSB PDB
      const rungs = hero.real_rungs;
      for (let ri = 0; ri < rungs.length; ri++) {
        const chain = rungs[ri];
        const t = rungs.length > 1 ? ri / (rungs.length - 1) : 0.5;
        const rC = Math.round(accentRgb[0] * t + 226 * (1 - t));
        const gC = Math.round(accentRgb[1] * t + 232 * (1 - t));
        const bC = Math.round(accentRgb[2] * t + 240 * (1 - t));
        for (let k = 0; k < chain.length - 1; k++) {
          const p1 = projectPoint(chain[k], state.camFibril, w, h, scalePx * 1.12);
          const p2 = projectPoint(chain[k + 1], state.camFibril, w, h, scalePx * 1.12);
          const zm = 0.5 * (p1.z + p2.z);
          const depth = Math.max(0.2, Math.min(1, (zm + 1.1) / 2.2));
          segs.push({
            x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y, z: zm,
            width: 2.3 * (0.65 + 0.55 * depth),
            color: `rgba(${rC},${gC},${bC},${(0.32 + 0.65 * depth).toFixed(2)})`,
            dash: null,
          });
        }
      }
      drawSegmentsSorted(ctx, segs);
    }

    // Subtle PDB watermark badge bottom-right
    ctx.save();
    ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = "rgba(226, 232, 240, 0.45)";
    ctx.textAlign = "right";
    ctx.fillText(`PDB ${hero.pdb_id} · ${hero.num_rungs_total} rungs`, w - 12, h - 10);
    ctx.restore();
  }

  function drawFlowCanvas(canvas, pts, isGoodSide, targetSign) {
    const { ctx, w, h } = resizeCanvasHiDPI(canvas);
    ctx.clearRect(0, 0, w, h);
    const scalePx = Math.min(w, h) * 0.125;

    // Subtle halo floor ring
    const ringPts = [];
    for (let i = 0; i <= 40; i++) {
      const a = (i / 40) * Math.PI * 2;
      ringPts.push(projectPoint([1.9 * Math.cos(a), -1.25, 1.9 * Math.sin(a)], state.camFlow, w, h, scalePx));
    }
    ctx.save();
    ctx.strokeStyle = "rgba(148, 163, 184, 0.10)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ringPts.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
    ctx.stroke();
    ctx.restore();

    const proj = pts.map((p) => projectPoint(p, state.camFlow, w, h, scalePx));
    const n = proj.length;
    const segs = [];

    // Draw dark halo casing behind each segment so over/under-crossings are instantly legible!
    for (let i = 0; i < n; i++) {
      const p1 = proj[i];
      const p2 = proj[(i + 1) % n];
      const zm = 0.5 * (p1.z + p2.z);
      const depth = Math.max(0.18, Math.min(1, (zm + 2.2) / 4.4));
      let color;
      if (isGoodSide) {
        if (targetSign > 0) {
          // RH 3_1: emerald -> gold
          const r = Math.round(16 + 229 * depth);
          const g = Math.round(185 - 27 * depth);
          const b = Math.round(129 - 118 * depth);
          color = `rgb(${r},${g},${b})`;
        } else if (targetSign < 0) {
          // LH 3_1*: cyan -> deep sky
          const r = Math.round(14 + 42 * depth);
          const g = Math.round(165 + 56 * depth);
          const b = Math.round(233 + 15 * depth);
          color = `rgb(${r},${g},${b})`;
        } else {
          color = `rgba(52, 211, 153, ${(0.45 + 0.55 * depth).toFixed(2)})`;
        }
      } else {
        const r = Math.round(215 + 34 * depth);
        const g = Math.round(92 + 52 * depth);
        const b = Math.round(32 + 24 * depth);
        color = `rgba(${r},${g},${b},${(0.45 + 0.55 * depth).toFixed(2)})`;
      }

      // Background occlusion outline first
      segs.push({ x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y, z: zm - 0.002, width: 10.5 * p1.s, color: "#090e18", dash: null });
      segs.push({ x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y, z: zm, width: 5.4 * (0.65 + 0.55 * depth), color, dash: null });
    }
    drawSegmentsSorted(ctx, segs);

    // Subtle node beads
    for (let i = 0; i < n; i += 2) {
      const p = proj[i];
      ctx.fillStyle = "rgba(255,255,255,0.65)";
      ctx.beginPath();
      ctx.arc(p.x, p.y, 1.9 * p.s, 0, Math.PI * 2);
      ctx.fill();
    }

    // Time badge bottom-right
    const tVal = state.stepIdx / (state.flow.meta.num_steps);
    ctx.save();
    ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = "rgba(226, 232, 240, 0.5)";
    ctx.textAlign = "right";
    ctx.fillText(`t = ${tVal.toFixed(2)}`, w - 12, h - 10);
    ctx.restore();
  }

  function drawLassoCanvas(canvas, pts, oracle, isGoodSide, showOverlay, refPts) {
    const { ctx, w, h } = resizeCanvasHiDPI(canvas);
    ctx.clearRect(0, 0, w, h);
    // Normalize native Ångström coordinates cleanly into the camera's canonical radius (~[-2.5, 2.5])
    const coordDiv = state.lasso.meta.units === "Å" ? 3.5 : 1.0;
    const normPts = (arr) => arr.map((p) => [p[0] / coordDiv, p[1] / coordDiv, p[2] / coordDiv]);
    const scalePx = Math.min(w, h) * 0.105;
    const nRing = state.lasso.meta.n_ring;
    const cam = state.camLasso;

    const proj = normPts(pts).map((p) => projectPoint(p, cam, w, h, scalePx));

    // Optional real held-out PDB 1Q71 NMR Model 17 reference ghost overlay (right viewport)
    if (isGoodSide && refPts && state.lassoShowRef && showOverlay) {
      const rp = normPts(refPts).map((p) => projectPoint(p, cam, w, h, scalePx));
      ctx.save();
      ctx.strokeStyle = "rgba(192, 132, 252, 0.72)";
      ctx.lineWidth = 2.0;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      for (let i = 0; i < nRing; i++) {
        if (i === 0) ctx.moveTo(rp[i].x, rp[i].y);
        else ctx.lineTo(rp[i].x, rp[i].y);
      }
      ctx.closePath();
      ctx.stroke();
      ctx.beginPath();
      for (let i = nRing - 1; i < rp.length; i++) {
        if (i === nRing - 1) ctx.moveTo(rp[i].x, rp[i].y);
        else ctx.lineTo(rp[i].x, rp[i].y);
      }
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
    }

    // 1. Subtle translucent covalent ring disk (makes threading vs missing unmistakable!)
    if (showOverlay) {
      ctx.save();
      ctx.beginPath();
      for (let i = 0; i < nRing; i++) {
        const p = proj[i];
        if (i === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      }
      ctx.closePath();
      ctx.fillStyle = isGoodSide ? "rgba(16, 185, 129, 0.08)" : "rgba(249, 115, 22, 0.07)";
      ctx.fill();
      ctx.restore();
    }

    const segs = [];
    // 2. Covalent macrolactam ring (0..nRing-1 closed loop)
    for (let i = 0; i < nRing; i++) {
      const p1 = proj[i];
      const p2 = proj[(i + 1) % nRing];
      const zm = 0.5 * (p1.z + p2.z);
      const depth = Math.max(0.22, Math.min(1, (zm + 2.6) / 5.2));
      const shade = Math.round(165 + 82 * depth);
      segs.push({ x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y, z: zm - 0.004, width: 10.2 * p1.s, color: "#090e18", dash: null });
      segs.push({
        x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y, z: zm,
        width: 5.2 * (0.68 + 0.45 * depth),
        color: `rgba(${shade},${shade + 4},${Math.min(255, shade + 10)},0.96)`,
        dash: null,
      });
    }

    // 3. C-terminal tail (bridge ring[nRing-1] -> tail[0] -> ... -> tail[-1])
    for (let i = nRing - 1; i < proj.length - 1; i++) {
      const p1 = proj[i];
      const p2 = proj[i + 1];
      const zm = 0.5 * (p1.z + p2.z);
      const depth = Math.max(0.2, Math.min(1, (zm + 2.6) / 5.2));
      let color;
      if (isGoodSide) {
        const t = (i - (nRing - 1)) / Math.max(1, proj.length - nRing);
        const r = Math.round(16 + 18 * t + 14 * depth);
        const g = Math.round(185 + 26 * t);
        const b = Math.round(129 + 105 * t);
        color = `rgba(${r},${g},${b},${(0.62 + 0.38 * depth).toFixed(2)})`;
      } else {
        const isBad = oracle.category === "self_piercing_clash";
        const r = Math.round(isBad ? 228 + 20 * depth : 225 + 20 * depth);
        const g = Math.round(isBad ? 72 + 40 * depth : 138 + 38 * depth);
        const b = Math.round(isBad ? 48 + 20 * depth : 32 + 20 * depth);
        color = `rgba(${r},${g},${b},${(0.60 + 0.40 * depth).toFixed(2)})`;
      }
      segs.push({ x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y, z: zm - 0.002, width: 9.8 * p1.s, color: "#090e18", dash: null });
      segs.push({
        x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y, z: zm,
        width: 4.9 * (0.68 + 0.48 * depth),
        color,
        dash: null,
      });
    }

    drawSegmentsSorted(ctx, segs);

    // 4. Node beads (subtle white on ring, brighter on tail tip)
    for (let i = 0; i < proj.length; i += 2) {
      const p = proj[i];
      ctx.fillStyle = i < nRing ? "rgba(241,245,249,0.75)" : "rgba(255,255,255,0.65)";
      ctx.beginPath();
      ctx.arc(p.x, p.y, 1.8 * p.s, 0, Math.PI * 2);
      ctx.fill();
    }

    // 5. Real oracle overlays near/at t = 1.0
    if (showOverlay && oracle) {
      if (oracle.valid && oracle.pierce_points && oracle.pierce_points.length > 0) {
        const ppRaw = oracle.pierce_points[0];
        const pp = projectPoint([ppRaw[0] / coordDiv, ppRaw[1] / coordDiv, ppRaw[2] / coordDiv], cam, w, h, scalePx);
        ctx.save();
        ctx.strokeStyle = "#22d3ee";
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.arc(pp.x, pp.y, 11 * pp.s, 0, Math.PI * 2);
        ctx.stroke();
        ctx.fillStyle = "rgba(34, 211, 238, 0.25)";
        ctx.fill();
        ctx.beginPath();
        ctx.arc(pp.x, pp.y, 3.2 * pp.s, 0, Math.PI * 2);
        ctx.fillStyle = "#ecfeff";
        ctx.fill();
        ctx.restore();
      } else if (oracle.clash_pair) {
        const a0 = oracle.clash_pair[0];
        const a1 = oracle.clash_pair[1];
        const c1 = projectPoint([a0[0] / coordDiv, a0[1] / coordDiv, a0[2] / coordDiv], cam, w, h, scalePx);
        const c2 = projectPoint([a1[0] / coordDiv, a1[1] / coordDiv, a1[2] / coordDiv], cam, w, h, scalePx);
        const mx = 0.5 * (c1.x + c2.x);
        const my = 0.5 * (c1.y + c2.y);
        const pulse = 1.0 + 0.16 * Math.sin(performance.now() * 0.008);
        ctx.save();
        ctx.strokeStyle = "#ef4444";
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.arc(mx, my, 12 * pulse, 0, Math.PI * 2);
        ctx.stroke();
        ctx.fillStyle = "rgba(239, 68, 68, 0.28)";
        ctx.fill();
        // Red X mark inside clash reticle
        ctx.beginPath();
        ctx.moveTo(mx - 5, my - 5); ctx.lineTo(mx + 5, my + 5);
        ctx.moveTo(mx + 5, my - 5); ctx.lineTo(mx - 5, my + 5);
        ctx.stroke();
        ctx.restore();
      }
    }

    const tVal = state.lassoStepIdx / state.lasso.meta.num_steps;
    ctx.save();
    ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = "rgba(226, 232, 240, 0.5)";
    ctx.textAlign = "right";
    ctx.fillText(`t = ${tVal.toFixed(2)}`, w - 12, h - 10);
    ctx.restore();
  }

  // =========================================================================
  // UI Sync Helpers
  // =========================================================================
  function twistToPct(deg) {
    // Map [-4.5, +2.5] -> [0%, 100%]
    const clamped = Math.max(-4.5, Math.min(2.5, deg));
    return ((clamped + 4.5) / 7.0) * 100;
  }

  function fmtSignedDeg(v) {
    return `${v >= 0 ? "+" : ""}${v.toFixed(2)}°`;
  }

  function setBadge(el, predDeg, trueDeg) {
    const predRH = predDeg > 0;
    const trueRH = trueDeg > 0;
    const err = Math.abs(predDeg - trueDeg);
    const label = predRH ? "RIGHT-HANDED" : "LEFT-HANDED";
    if (predRH !== trueRH) {
      el.textContent = `✗ ${label} (WRONG SIGN)`;
      el.className = "hand-badge badge-err";
    } else if (err > 0.35) {
      el.textContent = `~ ${label} (±${err.toFixed(2)}°)`;
      el.className = "hand-badge badge-warn";
    } else {
      el.textContent = `✓ ${label} LOCK`;
      el.className = "hand-badge badge-ok";
    }
  }

  function updateFibrilUI() {
    if (!state.fibrils) return;
    const hero = state.fibrils.heroes[state.heroIdx];
    const m = state.fibrils.metrics;
    const useRaw = state.baseMode === "raw";
    const baseMetric = useRaw ? m.se3_raw : m.se3_ext;
    const hybMetric = m.hybrid_ext;

    // Header KPIs
    if (state.tab === "fibrils") {
      $("kpiLeftLabel").textContent = useRaw ? "SE(3) Error (raw)" : "SE(3) Error (ext)";
      $("kpiLeftVal").textContent = `${baseMetric.fold_mae_deg.toFixed(3)}°`;
      $("kpiRightLabel").textContent = "planar_eq Error";
      $("kpiRightVal").textContent = `${hybMetric.fold_mae_deg.toFixed(3)}°`;
      $("kpiExtraLabel").textContent = "Dataset";
      $("kpiExtraVal").textContent = `${state.fibrils.meta.num_pdbs} PDBs · ${state.fibrils.meta.num_stacks} stacks`;
    }

    const leftPred = useRaw ? hero.se3_raw_pred : hero.se3_ext_pred;
    const leftErr = useRaw ? hero.se3_raw_err : hero.se3_ext_err;
    const rightPred = hero.hybrid_ext_pred;
    const rightErr = hero.hybrid_ext_err;

    $("leftModelTitle").textContent = useRaw ? "SE(3) Baseline (raw stack)" : "SE(3) Baseline (ext bundle)";
    $("leftTrueTwist").textContent = fmtSignedDeg(hero.twist_deg);
    $("leftPredTwist").textContent = fmtSignedDeg(leftPred);
    $("leftPredTwist").className = "m-val " + ((leftPred > 0) !== (hero.twist_deg > 0) ? "val-danger" : "val-bad");
    $("leftErr").textContent = `${leftErr.toFixed(2)}°`;
    $("leftErr").className = "m-val " + (leftErr > 0.35 ? "val-danger" : "val-bad");
    $("leftMs").textContent = `${baseMetric.latency_ms_cpu.toFixed(2)} ms`;
    setBadge($("leftHandBadge"), leftPred, hero.twist_deg);

    $("rightTrueTwist").textContent = fmtSignedDeg(hero.twist_deg);
    $("rightPredTwist").textContent = fmtSignedDeg(rightPred);
    $("rightErr").textContent = `${rightErr.toFixed(2)}°`;
    $("rightMs").textContent = `${hybMetric.latency_ms_cpu.toFixed(2)} ms`;
    setBadge($("rightHandBadge"), rightPred, hero.twist_deg);

    // Gauges
    $("leftGaugeTrue").style.left = `${twistToPct(hero.twist_deg)}%`;
    $("leftGaugePred").style.left = `${twistToPct(leftPred)}%`;
    $("rightGaugeTrue").style.left = `${twistToPct(hero.twist_deg)}%`;
    $("rightGaugePred").style.left = `${twistToPct(rightPred)}%`;

    // Hero pills active class
    document.querySelectorAll(".hero-pill").forEach((b, i) => {
      b.classList.toggle("active", i === state.heroIdx);
    });

    // Footer info strip
    const handTxt = hero.handedness > 0 ? "Right-handed" : "Left-handed";
    $("heroTitle").textContent = `PDB ${hero.pdb_id}`;
    $("heroDisease").textContent = hero.disease;
    $("heroMeta").textContent = `${handTxt} · ${hero.num_rungs_total} rungs · ${hero.num_residues} res/chain · learned γ = ${(hero.learned_gamma ?? hybMetric.mean_gamma).toFixed(3)}`;
    $("heroNote").textContent = hero.note;

    if (state.scatterOpen) drawScatterPlots();
  }

  function updateFlowUI() {
    if (!state.flow) return;
    const sd = state.flow.seeds[state.seedIdx];
    const ar = sd.alphas[state.alphaIdx];
    const tVal = state.stepIdx / state.flow.meta.num_steps;

    if (state.tab === "flow") {
      $("kpiLeftLabel").textContent = "Uncond Match";
      $("kpiLeftVal").textContent = `${(state.flow.meta.benchmark_summary.unconditional.chirality_acc * 100).toFixed(1)}%`;
      $("kpiRightLabel").textContent = "planar_eq Match";
      $("kpiRightVal").textContent = `${(state.flow.meta.benchmark_summary["cfg_2.0"].chirality_acc * 100).toFixed(1)}%`;
      $("kpiExtraLabel").textContent = "Gain vs Uncond";
      $("kpiExtraVal").textContent = "14.9× lower Topo MSE";
    }

    $("alphaLabel").textContent = `${ar.target_label} (α = ${ar.alpha.toFixed(2)})`;
    $("tVal").textContent = `t = ${tVal.toFixed(2)}`;
    $("btnNextSeed").textContent = `Seed #${sd.seed} ↻`;
    $("flowEmbedSep").textContent = state.flow.meta.embed_sep_l2.toFixed(2);

    $("flowLeftWrithe").textContent = `${ar.writhe_uncond >= 0 ? "+" : ""}${ar.writhe_uncond.toFixed(2)}`;
    $("flowLeftMse").textContent = ar.topo_mse_uncond.toFixed(3);
    $("flowLeftTarget").textContent = ar.target_label;

    $("flowRightWrithe").textContent = `${ar.writhe_guided >= 0 ? "+" : ""}${ar.writhe_guided.toFixed(2)}`;
    $("flowRightMse").textContent = ar.topo_mse_guided.toFixed(4);
    $("flowRightRmse").textContent = ar.kabsch_rmse_guided !== null ? ar.kabsch_rmse_guided.toFixed(3) : "—";

    const lb = $("flowLeftBadge");
    const rb = $("flowRightBadge");
    if (ar.target_sign === 0) {
      lb.textContent = `UNCOND: ${sd.uncond_hand}`;
      lb.className = "hand-badge badge-warn";
      rb.textContent = "TRANSITION STATE";
      rb.className = "hand-badge badge-warn";
    } else {
      lb.textContent = ar.chirality_match_uncond ? `✓ ${sd.uncond_hand} (LUCK)` : `✗ WRONG (${sd.uncond_hand})`;
      lb.className = ar.chirality_match_uncond ? "hand-badge badge-warn" : "hand-badge badge-err";
      const gHand = ar.writhe_guided > 0 ? "RH 3₁" : "LH 3₁*";
      rb.textContent = ar.chirality_match_guided ? `✓ ${gHand} LOCK` : `✗ ${gHand}`;
      rb.className = ar.chirality_match_guided ? "hand-badge badge-ok" : "hand-badge badge-err";
    }
  }

  function catLabel(cat) {
    if (cat === "valid_threaded") return "VALID";
    if (cat === "self_piercing_clash") return "CLASH";
    if (cat === "unthreaded") return "UNTHREADED";
    if (cat === "double_pierced") return "2× PIERCED";
    return "BROKEN";
  }

  function catTileClass(cat) {
    if (cat === "valid_threaded") return "valid";
    if (cat === "self_piercing_clash") return "clash";
    if (cat === "unthreaded") return "unthreaded";
    return "other";
  }

  function updateLassoUI() {
    if (!state.lasso) return;
    const m = state.lasso.meta;
    const mb = m.methods.base_unguarded;
    const mc = m.methods.cfg_2_0 || m.methods["cfg_2.0"];
    const pair = state.lasso.pairs[state.lassoPairIdx];
    const bo = pair.base_oracle;
    const go = pair.guarded_oracle;
    const tVal = state.lassoStepIdx / m.num_steps;

    if (state.tab === "lasso") {
      $("kpiLeftLabel").textContent = "Un-guarded Yield";
      $("kpiLeftVal").textContent = `${(mb.valid_rate * 100).toFixed(1)}%`;
      $("kpiRightLabel").textContent = "planar_eq Yield";
      $("kpiRightVal").textContent = `${(mc.valid_rate * 100).toFixed(1)}%`;
      $("kpiExtraLabel").textContent = "Step-0 Diff";
      $("kpiExtraVal").textContent = `${m.zero_init_step0_max_diff.toExponential(1)} (zero_init)`;
    }

    $("lassoTVal").textContent = `t = ${tVal.toFixed(2)}`;
    $("lassoZeroDiff").textContent = m.zero_init_step0_max_diff.toExponential(1);

    const lb = $("lassoLeftBadge");
    if (bo.valid) {
      lb.textContent = "✓ VALID (LUCK)";
      lb.className = "hand-badge badge-warn";
    } else if (bo.category === "self_piercing_clash") {
      lb.textContent = "✗ INVALID: SELF-PIERCING";
      lb.className = "hand-badge badge-err";
    } else {
      lb.textContent = `✗ INVALID: ${catLabel(bo.category)}`;
      lb.className = "hand-badge badge-err";
    }
    $("lassoLeftCat").textContent = catLabel(bo.category);
    $("lassoLeftCat").className = "m-val " + (bo.valid ? "val-good" : "val-danger");
    $("lassoLeftPierce").textContent = String(bo.pierce_count);
    const u = m.units ? ` ${m.units}` : "";
    const dClash = m.d_clash_ang !== undefined ? m.d_clash_ang : 0.58;
    $("lassoLeftDist").textContent = `${bo.min_tail_ring_dist.toFixed(2)}${u}`;
    $("lassoLeftDist").className = "m-val " + (bo.min_tail_ring_dist < dClash ? "val-danger" : "val-bad");
    $("lassoLeftGap").textContent = `${bo.ring_gap.toFixed(2)}${u}`;

    const rb = $("lassoRightBadge");
    rb.textContent = go.valid ? "✓ VALID: THREADED LASSO" : `✗ ${catLabel(go.category)}`;
    rb.className = "hand-badge " + (go.valid ? "badge-ok" : "badge-err");
    $("lassoRightCat").textContent = catLabel(go.category);
    $("lassoRightCat").className = "m-val " + (go.valid ? "val-good" : "val-danger");
    $("lassoRightPierce").textContent = String(go.pierce_count);
    $("lassoRightDist").textContent = `${go.min_tail_ring_dist.toFixed(2)}${u}`;
    $("lassoRightDist").className = "m-val " + (go.min_tail_ring_dist < dClash ? "val-danger" : "val-good");
    $("lassoRightRmsd").textContent =
      go.rmsd_to_heldout_1q71_ang !== null && go.rmsd_to_heldout_1q71_ang !== undefined
        ? `${go.rmsd_to_heldout_1q71_ang.toFixed(2)} Å`
        : "—";

    const fmtBroken = (c) => (c.broken_ring > 0 ? ` · ${c.broken_ring} brk` : "");
    $("lassoLeftYieldTxt").textContent =
      `${mb.counts.valid_threaded}/${mb.n} valid · ${mb.counts.self_piercing_clash} clash · ${mb.counts.unthreaded} unthr${fmtBroken(mb.counts)}`;
    $("lassoRightYieldTxt").textContent =
      `${mc.counts.valid_threaded}/${mc.n} valid · ${mc.counts.self_piercing_clash} clash · ${mc.counts.unthreaded} unthr${fmtBroken(mc.counts)}`;

    // Highlight active pill & batch tiles
    document.querySelectorAll("#lassoPairPills .hero-pill").forEach((b, i) => {
      b.classList.toggle("active", i === state.lassoPairIdx);
    });
    document.querySelectorAll(".y-tile").forEach((tile) => {
      tile.classList.toggle("active-seed", Number(tile.dataset.batchIdx) === pair.batch_idx);
    });
  }

  // =========================================================================
  // Scatter Plot (Real 136-stack OOF results)
  // =========================================================================
  let scatterHitAreas = [];

  function drawOneScatter(canvas, predKey, colorHex, sideTag) {
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    const pad = { l: 42, r: 16, t: 16, b: 32 };
    const lo = -5.0, hi = 2.8;
    const clampVal = (v) => Math.max(lo + 0.08, Math.min(hi - 0.08, v));
    const xOf = (v) => pad.l + ((v - lo) / (hi - lo)) * (W - pad.l - pad.r);
    const yOf = (v) => H - pad.b - ((clampVal(v) - lo) / (hi - lo)) * (H - pad.t - pad.b);

    // Zero crosshair
    ctx.strokeStyle = "rgba(148,163,184,0.2)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(xOf(0), pad.t); ctx.lineTo(xOf(0), H - pad.b);
    ctx.moveTo(pad.l, yOf(0)); ctx.lineTo(W - pad.r, yOf(0));
    ctx.stroke();

    // Diagonal y = x
    ctx.strokeStyle = "rgba(226,232,240,0.4)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(xOf(lo), yOf(lo));
    ctx.lineTo(xOf(hi), yOf(hi));
    ctx.stroke();
    ctx.setLineDash([]);

    // Axes box
    ctx.strokeStyle = "#223047";
    ctx.strokeRect(pad.l, pad.t, W - pad.l - pad.r, H - pad.t - pad.b);

    // Points
    const pts = state.fibrils.scatter;
    for (const p of pts) {
      const x = xOf(p.twist_deg);
      const y = yOf(p[predKey]);
      const isRH = p.twist_deg > 0;
      ctx.beginPath();
      ctx.arc(x, y, p.is_hero ? 5.2 : 3.4, 0, Math.PI * 2);
      ctx.fillStyle = isRH ? "#f59e0b" : colorHex;
      ctx.globalAlpha = p.is_hero ? 1.0 : 0.72;
      ctx.fill();
      if (p.is_hero) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }
      ctx.globalAlpha = 1.0;
      scatterHitAreas.push({ canvas, sideTag, x, y, p, predKey });
    }

    // Labels
    ctx.fillStyle = "#93a4be";
    ctx.font = "11px ui-monospace, SFMono-Regular, monospace";
    ctx.textAlign = "center";
    ctx.fillText("True cryo-EM twist (deg/layer)", (pad.l + W - pad.r) * 0.5, H - 8);
    ctx.save();
    ctx.translate(14, (pad.t + H - pad.b) * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Predicted", 0, 0);
    ctx.restore();
  }

  function drawScatterPlots() {
    if (!state.fibrils) return;
    scatterHitAreas = [];
    const useRaw = state.baseMode === "raw";
    const keyL = useRaw ? "se3_raw_pred" : "se3_ext_pred";
    const mL = useRaw ? state.fibrils.metrics.se3_raw : state.fibrils.metrics.se3_ext;
    const mR = state.fibrils.metrics.hybrid_ext;
    $("scatterLeftLabel").textContent = `${mL.label} · R² = ${mL.oof_r2.toFixed(3)} · MAE = ${mL.oof_mae_deg.toFixed(3)}°`;
    $("scatterRightLabel").textContent = `Hybrid(ext) + planar_eq · R² = ${mR.oof_r2.toFixed(3)} · MAE = ${mR.oof_mae_deg.toFixed(3)}°`;
    drawOneScatter($("canvasScatterLeft"), keyL, "#f97316", "left");
    drawOneScatter($("canvasScatterRight"), "hybrid_ext_pred", "#10b981", "right");
  }

  function bindScatterHover(canvas) {
    const tip = $("scatterTooltip");
    canvas.addEventListener("mousemove", (e) => {
      const rect = canvas.getBoundingClientRect();
      const mx = ((e.clientX - rect.left) / rect.width) * canvas.width;
      const my = ((e.clientY - rect.top) / rect.height) * canvas.height;
      let best = null, bestD = 12;
      for (const h of scatterHitAreas) {
        if (h.canvas !== canvas) continue;
        const d = Math.hypot(h.x - mx, h.y - my);
        if (d < bestD) { bestD = d; best = h; }
      }
      if (!best) {
        tip.classList.add("hidden");
        return;
      }
      const p = best.p;
      tip.innerHTML =
        `<strong>${p.pdb_id}</strong> (${p.family} · ${p.polymorph})<br>` +
        `True: ${fmtSignedDeg(p.twist_deg)}<br>` +
        `SE(3) ext: ${fmtSignedDeg(p.se3_ext_pred)} (err ${p.se3_ext_err.toFixed(2)}°)<br>` +
        `planar_eq: ${fmtSignedDeg(p.hybrid_ext_pred)} (err ${p.hybrid_ext_err.toFixed(2)}°)`;
      tip.style.left = `${e.clientX + 14}px`;
      tip.style.top = `${e.clientY - 12}px`;
      tip.classList.remove("hidden");
    });
    canvas.addEventListener("mouseleave", () => tip.classList.add("hidden"));
  }

  // =========================================================================
  // Camera Orbit Binding (Synced Across Left + Right Viewports)
  // =========================================================================
  function bindSyncedOrbit(canvases, cam) {
    let lastX = 0, lastY = 0;
    for (const c of canvases) {
      c.addEventListener("pointerdown", (e) => {
        cam.dragging = true;
        cam.autoSpin = false;
        lastX = e.clientX;
        lastY = e.clientY;
        c.setPointerCapture(e.pointerId);
      });
      c.addEventListener("pointermove", (e) => {
        if (!cam.dragging) return;
        const dx = e.clientX - lastX;
        const dy = e.clientY - lastY;
        lastX = e.clientX;
        lastY = e.clientY;
        cam.yaw += dx * 0.011;
        cam.pitch = Math.max(-1.25, Math.min(1.25, cam.pitch + dy * 0.011));
      });
      c.addEventListener("pointerup", () => { cam.dragging = false; });
      c.addEventListener("pointercancel", () => { cam.dragging = false; });
      c.addEventListener("wheel", (e) => {
        e.preventDefault();
        cam.zoom = Math.max(0.6, Math.min(2.2, cam.zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
      }, { passive: false });
      c.addEventListener("dblclick", () => {
        cam.autoSpin = true;
        cam.zoom = 1.0;
        cam.pitch = 0.22;
      });
    }
  }

  // =========================================================================
  // Animation Loop
  // =========================================================================
  function tick(now) {
    const dt = state.lastFrameMs ? Math.min(0.05, (now - state.lastFrameMs) / 1000) : 0.016;
    state.lastFrameMs = now;

    if (state.tab === "fibrils" && state.fibrils) {
      if (state.camFibril.autoSpin && !state.camFibril.dragging) {
        state.camFibril.yaw += dt * 0.42;
      }
      const hero = state.fibrils.heroes[state.heroIdx];
      const predLeft = state.baseMode === "raw" ? hero.se3_raw_pred : hero.se3_ext_pred;
      drawFibrilCanvas($("canvasFibrilLeft"), hero, predLeft, [249, 115, 22], false);
      drawFibrilCanvas($("canvasFibrilRight"), hero, hero.hybrid_ext_pred, [16, 185, 129], true);
    } else if (state.tab === "flow" && state.flow) {
      if (state.camFlow.autoSpin && !state.camFlow.dragging) {
        state.camFlow.yaw += dt * 0.36;
      }
      if (state.playing) {
        if (state.stepIdx >= state.flow.meta.num_steps) {
          state.pauseHold += dt;
          if (state.pauseHold >= 1.5) {
            state.pauseHold = 0;
            state.stepIdx = 0;
            $("timeSlider").value = "0";
            updateFlowUI();
          }
        } else {
          state.playAccum += dt * 11 * state.speed;
          if (state.playAccum >= 1) {
            const inc = Math.floor(state.playAccum);
            state.playAccum -= inc;
            state.stepIdx = Math.min(state.flow.meta.num_steps, state.stepIdx + inc);
            $("timeSlider").value = String(state.stepIdx);
            updateFlowUI();
          }
        }
      }
      const sd = state.flow.seeds[state.seedIdx];
      const ar = sd.alphas[state.alphaIdx];
      drawFlowCanvas($("canvasFlowLeft"), sd.frames_uncond[state.stepIdx], false, ar.target_sign);
      drawFlowCanvas($("canvasFlowRight"), ar.frames_guided[state.stepIdx], true, ar.target_sign);
    } else if (state.tab === "lasso" && state.lasso) {
      if (state.camLasso.autoSpin && !state.camLasso.dragging) {
        state.camLasso.yaw += dt * 0.40;
      }
      if (state.lassoPlaying) {
        if (state.lassoStepIdx >= state.lasso.meta.num_steps) {
          state.lassoHold += dt;
          if (state.lassoHold >= 1.9) {
            state.lassoHold = 0;
            state.lassoStepIdx = 0;
            $("lassoTimeSlider").value = "0";
            updateLassoUI();
          }
        } else {
          state.lassoAccum += dt * 11 * state.lassoSpeed;
          if (state.lassoAccum >= 1) {
            const inc = Math.floor(state.lassoAccum);
            state.lassoAccum -= inc;
            state.lassoStepIdx = Math.min(state.lasso.meta.num_steps, state.lassoStepIdx + inc);
            $("lassoTimeSlider").value = String(state.lassoStepIdx);
            updateLassoUI();
          }
        }
      }
      const pair = state.lasso.pairs[state.lassoPairIdx];
      const showOverlay = state.lassoStepIdx >= state.lasso.meta.num_steps - 3;
      drawLassoCanvas($("canvasLassoLeft"), pair.base_frames[state.lassoStepIdx], pair.base_oracle, false, showOverlay, null);
      drawLassoCanvas($("canvasLassoRight"), pair.guarded_frames[state.lassoStepIdx], pair.guarded_oracle, true, showOverlay, pair.ref_1q71_aligned || null);
    }

    requestAnimationFrame(tick);
  }

  // =========================================================================
  // Populate Technical Diligence & Hero Pills
  // =========================================================================
  function populateStaticContent() {
    // Hero pills
    const pills = $("heroPills");
    pills.innerHTML = "";
    state.fibrils.heroes.forEach((h, i) => {
      const btn = document.createElement("button");
      btn.className = "hero-pill" + (i === state.heroIdx ? " active" : "");
      btn.innerHTML = (h.handedness > 0 ? '<span class="rh-dot" title="Right-handed fibril"></span>' : "") + h.short_label;
      btn.addEventListener("click", () => {
        state.heroIdx = i;
        updateFibrilUI();
      });
      pills.appendChild(btn);
    });

    // Diligence table
    const tbody = $("diligenceTable").querySelector("tbody");
    const m = state.fibrils.metrics;
    const rows = [
      { k: "se3_raw", hl: false },
      { k: "se3_ext", hl: false },
      { k: "hybrid_ext", hl: true },
      { k: "kauffman_only", hl: true },
    ];
    tbody.innerHTML = rows
      .map(({ k, hl }) => {
        const r = m[k];
        return `<tr class="${hl ? "hl" : ""}">
          <td>${r.label}</td>
          <td>${r.oof_mae_deg.toFixed(3)}°</td>
          <td>${r.oof_r2.toFixed(3)}</td>
          <td>${r.mean_gamma !== null ? r.mean_gamma.toFixed(3) : "—"}</td>
        </tr>`;
      })
      .join("");

    const ps = state.fibrils.meta.paired_significance;
    $("diligencePvals").textContent =
      `Wilcoxon p (Hybrid ext vs SE(3) ext): ${ps.hybrid_ext_vs_se3_ext_wilcoxon_p.toExponential(2)} | ` +
      `95% PDB-clustered CI: [${ps.hybrid_ext_vs_se3_ext_ci95[0].toFixed(3)}°, ${ps.hybrid_ext_vs_se3_ext_ci95[1].toFixed(3)}°] | ` +
      `Kauffman vs frozen q=1: p=${ps.kauffman_vs_hybrid_q1_wilcoxon_p.toExponential(2)}`;

    if (state.lasso) {
      const lp = $("lassoPairPills");
      lp.innerHTML = "";
      let clashCnt = 0, unthrCnt = 0, brkCnt = 0;
      state.lasso.pairs.forEach((p, idx) => {
        const b = document.createElement("button");
        b.className = "hero-pill" + (idx === state.lassoPairIdx ? " active" : "");
        let label;
        if (!p.guarded_oracle.valid) {
          label = `Resid #${p.seed}`;
        } else if (p.base_oracle.category === "self_piercing_clash") {
          clashCnt += 1;
          label = `Clash ${clashCnt}`;
        } else if (p.base_oracle.category === "unthreaded") {
          unthrCnt += 1;
          label = `Unthr ${unthrCnt}`;
        } else if (p.base_oracle.category === "broken_ring") {
          brkCnt += 1;
          label = `Broken ${brkCnt}`;
        } else {
          label = `Lucky`;
        }
        b.innerHTML = (!p.base_oracle.valid && p.guarded_oracle.valid ? '<span class="rh-dot"></span>' : "") + label;
        b.addEventListener("click", () => {
          state.lassoPairIdx = idx;
          state.lassoStepIdx = state.lasso.meta.num_steps;
          $("lassoTimeSlider").value = String(state.lassoStepIdx);
          state.lassoHold = 0;
          updateLassoUI();
        });
        lp.appendChild(b);
      });

      const gl = $("lassoGridLeft");
      const gr = $("lassoGridRight");
      gl.innerHTML = "";
      gr.innerHTML = "";
      const trajLookup = {};
      state.lasso.pairs.forEach((p, idx) => { trajLookup[p.batch_idx] = idx; });

      state.lasso.batch_matrix.forEach((row) => {
        const mkTile = (cat, minDist, pierce) => {
          const el = document.createElement("div");
          el.className = `y-tile ${catTileClass(cat)}` + (row.has_trajectory ? " has-traj" : "");
          el.dataset.batchIdx = String(row.idx);
          const unitTxt = state.lasso.meta.units ? ` ${state.lasso.meta.units}` : "";
          el.title = `Seed #${row.seed}: ${cat} | pierce=${pierce}, min_dist=${minDist.toFixed(2)}${unitTxt}` + (row.has_trajectory ? " (click to view 3D)" : "");
          if (row.has_trajectory) {
            el.addEventListener("click", () => {
              state.lassoPairIdx = trajLookup[row.idx];
              state.lassoStepIdx = state.lasso.meta.num_steps;
              $("lassoTimeSlider").value = String(state.lassoStepIdx);
              state.lassoHold = 0;
              updateLassoUI();
            });
          }
          return el;
        };
        gl.appendChild(mkTile(row.base_cat, row.base_min_dist, row.base_pierce));
        gr.appendChild(mkTile(row.guarded_cat, row.guarded_min_dist, row.guarded_pierce));
      });

      const lm = state.lasso.meta;
      const mb = lm.methods.base_unguarded;
      const mc = lm.methods["cfg_2.0"];
      const mult = mb.valid_rate > 0 ? (mc.valid_rate / mb.valid_rate).toFixed(2) : "—";
      const refRmsd = mc.mean_valid_rmsd_to_heldout_1q71_ang;
      $("diligenceLassoSummary").textContent =
        `Real RCSB PDB ${lm.pdb_id} (${lm.peptide_name}, ${lm.real_nmr_oracle_valid}/${lm.num_nmr_models} NMR models valid): ` +
        `same 64 held-out noise seeds jump from ${mb.counts.valid_threaded}/${mb.n} (${(mb.valid_rate * 100).toFixed(1)}%) → ` +
        `${mc.counts.valid_threaded}/${mc.n} (${(mc.valid_rate * 100).toFixed(1)}%, ${mult}× yield; ${mc.counts.self_piercing_clash} residual clashes).`;
      $("diligenceLassoFine").textContent =
        `Step-0 diff = ${lm.zero_init_step0_max_diff.toExponential(1)} | ` +
        (refRmsd !== null && refRmsd !== undefined ? `Held-out 1Q71 NMR RMSD = ${refRmsd.toFixed(2)} Å | ` : "") +
        `Diversity pairwise RMSD = ${lm.diversity_pairwise_rmsd_guarded_ang.toFixed(2)} Å (real NMR = ${lm.real_nmr_pairwise_rmsd_ang.toFixed(2)} Å) | ` +
        `||c_valid−c_unthr||=${lm.proto_sep_valid_vs_unthreaded.toFixed(2)}, ||c_valid−c_clash||=${lm.proto_sep_valid_vs_clash.toFixed(2)}.`;
    }
  }

  function switchTab(tab) {
    state.tab = tab;
    document.querySelectorAll(".tab-btn").forEach((b) => {
      const act = b.dataset.tab === tab;
      b.classList.toggle("active", act);
      b.setAttribute("aria-selected", String(act));
    });
    $("panel-fibrils").classList.toggle("active", tab === "fibrils");
    $("panel-flow").classList.toggle("active", tab === "flow");
    $("panel-lasso").classList.toggle("active", tab === "lasso");
    if (tab === "fibrils") {
      $("hookCopy").innerHTML =
        '<strong>Every 3D AI model today is topologically blind.</strong> Watch a standard <code>SE(3)</code> network misread real patient cryo-EM twist &amp; handedness — then drop in one <code>planar_eq</code> layer.';
      updateFibrilUI();
    } else if (tab === "flow") {
      $("hookCopy").innerHTML =
        '<strong>Same noise. Opposite handedness on demand.</strong> Drag the slider to steer a generative flow cleanly from left-handed <code>3₁*</code> to right-handed <code>3₁</code> with one drop-in layer.';
      updateFlowUI();
    } else {
      $("hookCopy").innerHTML =
        '<strong>Stop throwing away impossible peptides.</strong> Watch un-guarded generation emit self-piercing chains — then plug in <code>TopoAdaLNConditioner(zero_init=True)</code> with zero step-0 change.';
      updateLassoUI();
    }
  }

  function bindEvents() {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.addEventListener("click", () => switchTab(b.dataset.tab));
    });

    document.querySelectorAll("#geomModeToggle .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll("#geomModeToggle .seg-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state.geomMode = b.dataset.geom;
      });
    });

    document.querySelectorAll("#baselineToggle .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll("#baselineToggle .seg-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state.baseMode = b.dataset.base;
        updateFibrilUI();
      });
    });

    $("btnScatterToggle").addEventListener("click", () => {
      state.scatterOpen = !state.scatterOpen;
      $("scatterCard").classList.toggle("hidden", !state.scatterOpen);
      if (state.scatterOpen) {
        drawScatterPlots();
        $("scatterCard").scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    });
    $("btnScatterClose").addEventListener("click", () => {
      state.scatterOpen = false;
      $("scatterCard").classList.add("hidden");
    });

    // Flow controls
    $("alphaSlider").addEventListener("input", (e) => {
      state.alphaIdx = parseInt(e.target.value, 10);
      // Show locked result immediately if paused, else keep playing cleanly
      updateFlowUI();
    });
    $("timeSlider").addEventListener("input", (e) => {
      state.stepIdx = parseInt(e.target.value, 10);
      state.playing = false;
      $("btnPlayPause").textContent = "▶ Play";
      updateFlowUI();
    });
    $("btnPlayPause").addEventListener("click", () => {
      state.playing = !state.playing;
      state.pauseHold = 0;
      if (state.playing && state.stepIdx >= state.flow.meta.num_steps) {
        state.stepIdx = 0;
        $("timeSlider").value = "0";
      }
      $("btnPlayPause").textContent = state.playing ? "⏸ Pause" : "▶ Play";
    });
    $("btnSpeed").addEventListener("click", () => {
      const cycle = [0.5, 1, 2];
      state.speed = cycle[(cycle.indexOf(state.speed) + 1) % cycle.length];
      $("btnSpeed").textContent = `${state.speed}×`;
    });
    $("btnNextSeed").addEventListener("click", () => {
      state.seedIdx = (state.seedIdx + 1) % state.flow.seeds.length;
      state.stepIdx = state.flow.meta.num_steps;
      $("timeSlider").value = String(state.stepIdx);
      updateFlowUI();
    });

    // Lasso controls (Demo 2)
    $("lassoTimeSlider").addEventListener("input", (e) => {
      state.lassoStepIdx = parseInt(e.target.value, 10);
      state.lassoPlaying = false;
      $("btnLassoPlayPause").textContent = "▶ Play";
      updateLassoUI();
    });
    $("btnLassoPlayPause").addEventListener("click", () => {
      state.lassoPlaying = !state.lassoPlaying;
      state.lassoHold = 0;
      if (state.lassoPlaying && state.lassoStepIdx >= state.lasso.meta.num_steps) {
        state.lassoStepIdx = 0;
        $("lassoTimeSlider").value = "0";
      }
      $("btnLassoPlayPause").textContent = state.lassoPlaying ? "⏸ Pause" : "▶ Play";
    });
    $("btnLassoRef").addEventListener("click", (e) => {
      state.lassoShowRef = !state.lassoShowRef;
      e.currentTarget.style.borderColor = state.lassoShowRef ? "#c084fc" : "";
      e.currentTarget.style.color = state.lassoShowRef ? "#e9d5ff" : "";
    });
    $("btnLassoSpeed").addEventListener("click", () => {
      const cycle = [0.5, 1, 2];
      state.lassoSpeed = cycle[(cycle.indexOf(state.lassoSpeed) + 1) % cycle.length];
      $("btnLassoSpeed").textContent = `${state.lassoSpeed}×`;
    });

    // Diligence drawer
    const drawer = $("diligenceDrawer");
    const toggleDrawer = (force) => {
      const open = force !== undefined ? force : !drawer.classList.contains("open");
      drawer.classList.toggle("open", open);
      drawer.setAttribute("aria-hidden", String(!open));
    };
    $("btnDiligence").addEventListener("click", () => toggleDrawer());
    $("btnCloseDiligence").addEventListener("click", () => toggleDrawer(false));

    // Pitch mode
    $("btnPitchMode").addEventListener("click", () => {
      document.body.classList.toggle("pitch-mode");
    });
    window.addEventListener("keydown", (e) => {
      if (e.key === "p" || e.key === "P") {
        if (document.activeElement.tagName !== "INPUT") {
          document.body.classList.toggle("pitch-mode");
        }
      } else if (e.key === "Escape") {
        toggleDrawer(false);
      } else if (e.key === "1") {
        switchTab("fibrils");
      } else if (e.key === "2") {
        switchTab("flow");
      } else if (e.key === "3") {
        switchTab("lasso");
      }
    });

    bindSyncedOrbit([$("canvasFibrilLeft"), $("canvasFibrilRight")], state.camFibril);
    bindSyncedOrbit([$("canvasFlowLeft"), $("canvasFlowRight")], state.camFlow);
    bindSyncedOrbit([$("canvasLassoLeft"), $("canvasLassoRight")], state.camLasso);
    bindScatterHover($("canvasScatterLeft"));
    bindScatterHover($("canvasScatterRight"));
  }

  async function init() {
    bindEvents();
    try {
      const [fibRes, flowRes, lassoRes] = await Promise.all([
        fetch("./data/fibrils_demo.json"),
        fetch("./data/flow_slider.json"),
        fetch("./data/lasso_demo.json"),
      ]);
      if (!fibRes.ok || !flowRes.ok || !lassoRes.ok) {
        throw new Error(`HTTP ${fibRes.status}/${flowRes.status}/${lassoRes.status} loading demo data JSON.`);
      }
      state.fibrils = await fibRes.json();
      state.flow = await flowRes.json();
      state.lasso = await lassoRes.json();
      populateStaticContent();
      updateFibrilUI();
      updateFlowUI();
      updateLassoUI();
      requestAnimationFrame(tick);
    } catch (err) {
      const banner = $("errorBanner");
      banner.classList.remove("hidden");
      banner.innerHTML =
        `<strong>Could not load real demo data JSON.</strong> (${err.message})<br>` +
        `If you opened this file via <code>file://</code>, browsers block local JSON fetches. Launch locally with: ` +
        `<code>python -m http.server 8080 --directory demo</code> and open <code>http://localhost:8080</code>.`;
    }
  }

  init();
})();
