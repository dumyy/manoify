import { uiText } from "./language.js";
export const flags = {
  solid: true,
  points: true,
  project: false,
  surface: false,
  wire: false,
  bones: false,
  heat: false,
  contacts: false,
  touch: false,
  showTool: true,
  showPins: true,
  showTrack: false,
};
export const camera = { yaw: -0.32, pitch: 0.14, scale: 1, dx: 0, dy: 0 };
export function reset() {
  Object.assign(camera, { yaw: -0.32, pitch: 0.14, scale: 1, dx: 0, dy: 0 });
}
const colors = ["#ff8b74", "#ffcb69", "#61e7b8", "#60ccff", "#c897ff"];
const $ = (id) => document.getElementById(id);
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
function context(el) {
  const d = Math.min(2, devicePixelRatio * 1.5),
    w = el.clientWidth,
    h = el.clientHeight;
  if (!w || !h) return;
  if (el.width !== Math.round(w * d) || el.height !== Math.round(h * d)) {
    el.width = Math.round(w * d);
    el.height = Math.round(h * d);
  }
  const c = el.getContext("2d");
  c.setTransform(d, 0, 0, d, 0, 0);
  c.clearRect(0, 0, w, h);
  return { c, w, h };
}
function line(c, a, b, color, l = 1) {
  c.strokeStyle = color;
  c.lineWidth = l;
  c.beginPath();
  c.moveTo(...a.slice(0, 2));
  c.lineTo(...b.slice(0, 2));
  c.stroke();
}
function dot(c, p, r, fill, stroke) {
  c.beginPath();
  c.arc(p[0], p[1], r, 0, Math.PI * 2);
  c.fillStyle = fill;
  c.fill();
  if (stroke) {
    c.strokeStyle = stroke;
    c.lineWidth = 1.3;
    c.stroke();
  }
}
function highlight(c, xy) {
  dot(c, xy, 12, "#14162c88", "#fff");
  dot(c, xy, 6, "#ff5428", "#341e17");
}
function rawSide(c, loaded, ox, oy, width, height = width) {
  $("wipe").style.width = width + "px";
  $("wipe").style.height = height + "px";
  if ($("wipe").hidden) return;
  c.save();
  c.beginPath();
  c.rect(ox, oy, (width * Number($("split").value)) / 100, height);
  c.clip();
  c.drawImage(loaded, ox, oy, width, height);
  c.restore();
}
function skeleton(c, points, mono, valid = () => true, r = 4) {
  c.lineCap = "round";
  for (let k = 0; k < 5; k++) {
    const path = [0, 1 + 4 * k, 2 + 4 * k, 3 + 4 * k, 4 + 4 * k];
    for (let t = 1; t < 5; t++) {
      const a = path[t - 1],
        b = path[t];
      if (!valid(a) || !valid(b)) continue;
      line(c, points[a], points[b], "#09142490", 4);
      line(c, points[a], points[b], mono || colors[k], 2.25);
    }
  }
  points.forEach(
    (p, i) =>
      valid(i) && dot(c, p, r, mono || (!i ? "white" : colors[Math.floor((i - 1) / 4)]), "#152132"),
  );
}
function project([fx, fy, cx, cy], [x, y, z]) {
  return [(fx * x) / z + cx, (fy * y) / z + cy];
}
export function projected(f, state) {
  return state.j.map((p) => project(f.camera, p));
}

// The photo uses its own optical frame, never the movable 3D viewer.
function photoSurface(c, size, ox, oy, vertices, faces, K, pixels) {
  const alpha = Number($("opacity").value) / 100;
  if (!flags.surface || !alpha) return;
  const s = size / pixels;
  const screen = vertices.map((p) => {
    const [u, v] = project(K, p);
    return [ox + u * s, oy + v * s, -1 / p[2]];
  });
  c.save();
  c.beginPath();
  c.rect(ox, oy, size, size);
  c.clip();
  c.globalAlpha = alpha;
  paint(c, $("camera").clientWidth, $("camera").clientHeight, screen, faces, null, null, null, vertices);
  c.restore();
}
// Keep a small window of decoded images across playback, scrubbing and view changes.
const images = new Map();
let waiting = null;
function inputImage(src) {
  if (!src) return;
  let item = images.get(src);
  if (item) images.delete(src);
  else {
    const image = new Image();
    image.src = src;
    item = { image };
    item.pending = image.decode().catch(() => {
      item.image = null;
    }).then(() => {
      item.pending = null;
      if (waiting === item) item.refresh();
      item.refresh = null;
    });
  }
  images.set(src, item);
  if (images.size > 8) images.delete(images.keys().next().value);
  return item;
}
function inputSource(base, f, editing) {
  if (base.multi && f.views[0].image) {
    const selected = f.views.find((a) => a.camera === camera.source) || f.views[0];
    return { selected, src: selected.image };
  }
  const full = camera.whole && !editing && f.mapping?.preview;
  return { full, src: full || f.image };
}
export function prepareInput(base, f) {
  return inputImage(inputSource(base, f, false).src)?.pending;
}
export let map = null;
export function drawInput(base, f, state, editing, refresh) {
  const { selected, full, src } = inputSource(base, f, editing);
  const item = inputImage(src);
  // Never clear the last complete image while a new one is decoding.
  waiting = null;
  map = null;
  if (item?.pending) {
    waiting = item;
    item.refresh = refresh;
    return;
  }
  const ct = context($("camera"));
  if (!ct) return;
  const { c, w, h } = ct,
    loaded = item?.image,
    obs = editing || f.points;
  if (src && !loaded) {
    c.fillStyle = "#d75330";
    c.font = "14px sans-serif";
    c.fillText(uiText("此帧图像解码失败"), 20, h / 2);
    return;
  }
  if ((base.kind === "mesh" || base.kind === "3d") && loaded && !selected) {
    const scale = Math.min(w / loaded.naturalWidth, h / loaded.naturalHeight);
    const W = loaded.naturalWidth * scale, H = loaded.naturalHeight * scale;
    c.drawImage(loaded, (w-W)/2, (h-H)/2, W, H);
    if (base.kind === "3d" && f.camera && f.source_wh) {
      const [iw, ih] = f.source_wh;
      const screen = p => {
        const [u, v] = project(f.camera, p);
        return [(w-W)/2 + u*W/iw, (h-H)/2 + v*H/ih];
      };
      if (flags.points) skeleton(c, obs.map(screen), null, i => obs[i][3] > 0);
      if (flags.project && state.j.every(p => p[2] > 0))
        skeleton(c, state.j.map(screen), "#ffe36f");
      $("imSize").textContent = iw + " × " + ih;
      return;
    }
    $("imSize").textContent = base.sequence ? (base.tool ? uiText("相机坐标") : uiText("腕相对坐标")) : uiText("单图 · 模型坐标");
    return;
  }
  if (selected) {
    if (loaded) {
      const size = Math.min(w, h);
      c.drawImage(loaded, (w - size) / 2, (h - size) / 2, size, size);
      if (base.scene && selected.box && (flags.surface || rig.overlay)) {
        const cam = base.scene.cameras.find((a) => a.id === selected.camera);
        const toOptical = (p) => optical(cam, plus(p, f.display_origin));
        const [fx, fy, cx, cy] = cam.k,
          [mx, my, len] = selected.box;
        const K = [fx, fy, cx - mx + len / 2, cy - my + len / 2];
        const ox = (w - size) / 2,
          oy = (h - size) / 2;
        if (flags.surface) photoSurface(c, size, ox, oy, state.v.map(toOptical), base.faces, K, len);
        if (rig.overlay) {
          c.save();
          c.beginPath();
          c.rect(ox, oy, size, size);
          c.clip();
          const joints = state.j.map((p) => {
            const [x, y] = project(K, toOptical(p));
            return [ox + (size * x) / len, oy + (size * y) / len];
          });
          skeleton(c, joints, null, undefined, 3.2);
          c.restore();
        }
      }
      rawSide(c, loaded, (w - size) / 2, (h - size) / 2, size);
    }
    return;
  }
  let size = Math.min(w, h),
    scale,
    ox,
    oy;
  if (base.kind === "2d") {
    let rect, L;
    if (f.image) {
      if (full) {
        const [sw, sh] = f.mapping.source_wh;
        const [[s, , tx], [, , ty]] = f.mapping.source_to_crop;
        const fit = Math.min(w / sw, h / sh);
        const left = (w - sw * fit) / 2,
          top = (h - sh * fit) / 2;
        rect = [left, top, sw * fit, sh * fit];
        // Invert the source-to-crop transform before fitting the original frame on screen.
        L = f.mapping.crop_pixels;
        scale = fit / s;
        size = L * scale;
        ox = left - tx * scale;
        oy = top - ty * scale;
        $("imSize").textContent = sw + " × " + sh;
      } else {
        L = loaded.naturalWidth;
        scale = size / L;
        ox = (w - size) / 2;
        oy = (h - size) / 2;
        rect = [ox, oy, size, size];
        $("imSize").textContent = L + " × " + L;
      }
      c.save();
      c.beginPath();
      c.rect(...rect);
      c.clip();
      c.drawImage(loaded, ...rect);
      photoSurface(c, size, ox, oy, state.v, base.faces, f.camera, L);
    } else {
      const active = obs.filter((p) => p[2] > 0);
      const [cx, cy] = f.camera.slice(2);
      L = Math.max(cx * 2, cy * 2, ...active.flatMap((a) => a.slice(0, 2)), 1);
      scale = (size * 0.88) / L;
      ox = (w - L * scale) / 2;
      oy = (h - L * scale) / 2;
      $("imSize").textContent = "2D · px";
    }
    map = { scale, ox, oy };
    const to = ([x, y]) => [x * scale + ox, y * scale + oy];
    if (flags.points || editing)
      skeleton(c, obs.map(to), null, (i) => obs[i][2] > 0, clamp(size * 0.012, 3, 5.5));
    if (editing)
      obs.forEach((p, i) => {
        if (!p[2]) dot(c, to(p), 5, "#202634", "#ff7367");
      });
    if (flags.project) {
      const pr = projected(f, state).map(to);
      pr.forEach((p, i) => {
        if (obs[i][2]) line(c, p, to(obs[i]), "#fff9", 1.5);
      });
      skeleton(c, pr, "#ffe36f", undefined, 3);
    }
    if (f.image) rawSide(c, loaded, ...rect);
    if (obs[camera.joint]?.[2] > 0) {
      const target = to(obs[camera.joint]);
      const fitted = to(projected(f, state)[camera.joint]);
      highlight(c, target);
      line(c, target, fitted, "#fff", 1.8);
      dot(c, fitted, 3.5, "#4033a0", "white");
    }
    if (f.image) c.restore();
  } else {
    map = null;
    $("imSize").textContent = obs.length + " × 3";
    const good = obs.filter((p) => p[3] !== 0),
      r = bounds(good);
    const view = obs.map((p) => [
      w * 0.5 + ((p[0] - r.mid[0]) * size * 0.8) / r.L,
      h * 0.5 + ((p[1] - r.mid[1]) * size * 0.8) / r.L,
    ]);
    if (base.kind === "3d") {
      if (flags.points) skeleton(c, view, null, (i) => obs[i][3] > 0);
      if (obs[camera.joint]?.[3] > 0) highlight(c, view[camera.joint]);
      if (flags.project)
        skeleton(
          c,
          state.j.map((q) => base.tool ? q.map((x,k) => x - state.j[0][k]) : q).map((p) => [
            w * 0.5 + ((p[0] - r.mid[0]) * size * 0.8) / r.L,
            h * 0.5 + ((p[1] - r.mid[1]) * size * 0.8) / r.L,
          ]),
          "#ffe36f",
        );
    } else
      for (const [a, b, d] of base.faces) {
        if (flags.points) {
          line(c, view[a], view[b], "#8ad5f380");
          line(c, view[b], view[d], "#8ad5f380");
        }
      }
  }
}
function bounds(v) {
  const min = [Infinity, Infinity, Infinity],
    max = min.map((x) => -x);
  for (const p of v)
    for (let k = 0; k < 3; k++) {
      min[k] = Math.min(min[k], p[k]);
      max[k] = Math.max(max[k], p[k]);
    }
  return {
    min,
    max,
    mid: max.map((hi, i) => (hi + min[i]) / 2),
    L: Math.max(0.00001, ...max.map((hi, i) => hi - min[i])),
  };
}
function rotator() {
  const { yaw, pitch } = camera,
    co = Math.cos(yaw),
    si = Math.sin(yaw),
    a = Math.cos(pitch),
    b = Math.sin(pitch);
  return ([x, y, z]) => [x * co + z * si, y * a - b * (z * co - x * si), y * b + a * (z * co - x * si)];
}
const raster = () => ({ buffer: document.createElement("canvas") });
const modelRaster = raster(),
  photoRaster = raster();
let previous = null,
  weights;
function diff(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}
function cross(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function heatColor(e) {
  const stops = [
    [45, 141, 197],
    [78, 223, 209],
    [254, 211, 98],
    [244, 90, 67],
  ];
  const t = clamp(e * 3, 0, 2.99999),
    i = Math.floor(t),
    a = t - i;
  return stops[i].map((x, k) => x * (1 - a) + stops[i + 1][k] * a);
}
function errors(f, p) {
  if (p.length === 778) return p;
  if (previous !== f) {
    previous = f;
    weights = f.v.map(
      (v) =>
        f.j
          .map((x, i) => [i, Math.hypot(...diff(x, v))])
          .filter((a) => f.points[a[0]].at(-1) > 0)
          .sort((a, b) => a[1] - b[1])[0][0],
    );
  }
  return weights.map((i) => p[i]);
}
// Orthographic depth for the viewer, negative reciprocal depth for photos.
export function paint(c, w, h, verts, faces, f, err, limit, opticalVertices = null, colors = null) {
  const target = opticalVertices ? photoRaster : modelRaster;
  const { buffer } = target;
  const s = Math.min(2, 1400 / Math.max(w, h)),
    W = Math.ceil(w * s),
    H = Math.ceil(h * s);
  if (!target.depth || W !== buffer.width || H !== buffer.height) {
    buffer.width = W;
    buffer.height = H;
    target.depth = new Float32Array(W * H);
    target.bytes = buffer.getContext("2d").createImageData(W, H);
  }
  const { depth, bytes } = target;
  const pix = bytes.data;
  pix.fill(0);
  depth.fill(Infinity);
  const v = verts.map((p) => p.map((x) => x * s)),
    norms = v.map(() => [0, 0, 0]);
  let tri = [];
  for (const ids of faces) {
    const [a, b, d] = ids;
    if (opticalVertices && ids.some((i) => !(opticalVertices[i][2] > 1e-6))) continue;
    const p = v[a],
      ab = diff(v[b], p),
      ac = diff(v[d], p),
      N = cross(ab, ac);
    if (Math.abs(N[2]) < 1e-6) continue;
    const normal = opticalVertices
      ? cross(diff(opticalVertices[b], opticalVertices[a]), diff(opticalVertices[d], opticalVertices[a]))
      : N;
    for (const id of ids) for (let j = 0; j < 3; j++) norms[id][j] += normal[j];
    tri.push([a, b, d, ab, ac, N[2]]);
  }
  const hit = new Set(f && flags.contacts ? f.contacts : []);
  const heat = colors || (f && flags.heat ? errors(f, err).map((e) => heatColor(e / limit)) : null);
  const solid = opticalVertices || flags.solid;
  const ns = norms.map((n) => {
    const l = Math.hypot(...n) || 1;
    return n.map((x) => x / l);
  });
  for (const [a, b, d, ab, ac, det] of tri) {
    const p = v[a],
      q = v[b],
      r = v[d],
      A = ns[a],
      B = diff(ns[b], A),
      C = diff(ns[d], A);
    const top = Math.max(0, Math.floor(Math.min(p[1], q[1], r[1]))),
      bottom = Math.min(H - 1, Math.ceil(Math.max(p[1], q[1], r[1])));
    const left = Math.max(0, Math.floor(Math.min(p[0], q[0], r[0]))),
      right = Math.min(W - 1, Math.ceil(Math.max(p[0], q[0], r[0])));
    const inv = 1 / det,
      dir = det > 0 ? -1 : 1,
      contact = hit.has(a) || hit.has(b) || hit.has(d);
    const col = colors
      ? colors[a]
      : opticalVertices
        ? [62, 183, 171]
        : contact
          ? [255, 64, 62]
          : heat
            ? heat[a]
            : [216, 213, 206];
    for (let y = top; y <= bottom; y++) {
      let dy = y + 0.5 - p[1];
      for (let x = left; x <= right; x++) {
        const dx = x + 0.5 - p[0],
          u = (dx * ac[1] - dy * ac[0]) * inv,
          vv = (dy * ab[0] - dx * ab[1]) * inv;
        if (u < 0 || vv < 0 || u + vv > 1) continue;
        const id = y * W + x,
          z = p[2] + u * ab[2] + vv * ac[2];
        if (z >= depth[id]) continue;
        depth[id] = z;
        const edge = !opticalVertices && flags.wire && Math.min(u, vv, 1 - u - vv) < 0.027;
        if (!solid && !edge && !contact && !heat) {
          pix[id * 4 + 3] = 0;
          continue;
        }
        const ub = opticalVertices ? (u * q[2]) / z : u,
          uc = opticalVertices ? (vv * r[2]) / z : vv;
        const nx = (A[0] + ub * B[0] + uc * C[0]) * dir,
          ny = (A[1] + ub * B[1] + uc * C[1]) * dir,
          nz = (A[2] + ub * B[2] + uc * C[2]) * dir;
        const key = Math.max(0, -0.42 * nx - 0.62 * ny - 0.66 * nz);
        const fill = Math.max(0, 0.58 * nx - 0.25 * ny - 0.5 * nz);
        const bounce = Math.max(0, 0.45 * ny - 0.25 * nz);
        const rim = Math.pow(1 - Math.min(1, Math.abs(nz)), 2.2);
        const shine = 34 * Math.pow(Math.max(0, -0.22 * nx - 0.37 * ny - 0.905 * nz), 22);
        const shade = 0.42 + key * 0.68 + fill * 0.18 + bounce * 0.1;
        for (let j = 0; j < 3; j++) {
          const k =
            heat && !contact ? col[j] + u * (heat[b][j] - col[j]) + vv * (heat[d][j] - col[j]) : col[j];
          const val = edge
            ? flags.solid
              ? 45 + j * 23
              : 120 + j * 50
            : k * shade + shine + rim * (26 - j * 2);
          pix[4 * id + j] = val > 255 ? 255 : val < 0 ? 0 : val;
        }
        pix[4 * id + 3] = 255;
      }
    }
  }
  buffer.getContext("2d").putImageData(bytes, 0, 0);
  c.drawImage(buffer, 0, 0, w, h);
}
// Keep framing constant during playback. An edited frame gets a new vertex array.
const boxes = new WeakMap();
function clipBounds(frames) {
  return frames.flatMap(({ v }) => {
    if (!boxes.has(v)) {
      const { min, max } = bounds(v);
      boxes.set(
        v,
        Array.from({ length: 8 }, (_, i) => min.map((x, j) => (i & (1 << j) ? max[j] : x))),
      );
    }
    return boxes.get(v);
  });
}
export function hasMotion(base) {
  return (
    (base.kind === "2d" || (base.kind === "3d" && base.tool && base.coordinate_frame === "camera")) &&
    base.frames.length > 1 &&
    (!!base.sequence || base.coordinate_frame === "camera")
  );
}
function wristTrail(c, base, f, view) {
  const frames = base.frames;
  const current = frames.indexOf(f);
  c.save();
  c.lineCap = "round";
  let prev = view(frames[0].j[0]);
  for (let i = 1; i < frames.length; i++) {
    const next = view(frames[i].j[0]);
    if (frames[i].index - frames[i - 1].index === (base.sequence?.stride || 1)) {
      const past = i <= current;
      c.setLineDash(past ? [] : [3, 4]);
      line(c, prev, next, past ? "#ff5b36" : "#8a96a066", past ? 2 : 1.3);
    }
    prev = next;
  }
  c.setLineDash([]);
  dot(c, view(frames[0].j[0]), 4, "#142830", "#df4525");
  c.restore();
}
function touchColors(base, f) {
  if (!flags.touch || !base.interaction || f.observation == null) return null;
  const a = base.interaction, k = f.observation;
  if (a.visibility[k] < .5) return null;
  return a.probability[k].map(p => p < .5
    ? [80 + 350*p, 101 + 162*p, 130 - 128*p]
    : [255, 182 - 230*(p-.5), 66 - 68*(p-.5)]);
}
const toolCache = new WeakMap();
function transform(pose, [x,y,z]) {
  return [0,1,2].map(i => {
    const r = pose[i];
    return r[0]*x + r[1]*y + r[2]*z + r[3];
  });
}
function sceneBounds(base) {
  const tool = base.tool;
  if (!tool || !flags.showTool) return clipBounds(base.frames);
  if (!toolCache.has(tool)) {
    const corners = clipBounds([{v:tool.points}]);
    toolCache.set(tool,tool.poses.flatMap(pose => corners.map(p => transform(pose,p))));
  }
  return clipBounds(base.frames).concat(toolCache.get(tool));
}
function paintInteraction(ct, base, f, verts, view, err, scale) {
  const {c,w,h} = ct, i = base.frames.indexOf(f);
  const tool = i >= 0 && base.tool;
  const segment = base.grip?.find(g => i >= g.start && i < g.start + g.poses.length);
  const track = tool || segment;
  const k = tool ? i : i - (segment?.start || 0);
  if (track && flags.showTrack) {
    const pts = track.poses.map(p => view(transform(p,[0,0,0])));
    for (let t=1; t<pts.length; t++) {
      if (tool && base.frames[t].index - base.frames[t-1].index !== base.sequence.stride) continue;
      line(c,pts[t-1],pts[t],t<=k ? "#65eee0" : "#66ccdb66",1.8);
    }
    dot(c,pts[k],3,"#65eee0","#123932");
  }
  let colors = touchColors(base,f), mesh = verts, faces = base.faces;
  if (tool && flags.showTool) {
    const xyz = tool.points.map(p => view(transform(tool.poses[i],p)));
    if (tool.faces?.length) {
      mesh = verts.concat(xyz);
      faces = base.faces.concat(tool.faces.map(tri => tri.map(x => x + verts.length)));
      const tint = colors || (flags.heat ? errors(f,err).map(x=>heatColor(x/scale))
        : verts.map(()=>[216,213,206]));
      colors = tint.concat(xyz.map(()=>[50,166,159]));
    } else {
      c.fillStyle = "#61e7dfb0";
      for (const p of xyz) c.fillRect(p[0],p[1],2,2);
    }
  }
  if (flags.solid || flags.wire || flags.heat || flags.contacts || flags.touch || (tool && flags.showTool))
    paint(c,w,h,mesh,faces,f,err,scale,null,colors);
  if (segment && flags.showTool) {
    const anchors = segment.points.map(p=>view(transform(segment.poses[k],p)));
    for (let a=0; a<anchors.length; a++) {
      for (let b=0;b<a;b++) line(c,anchors[a],anchors[b],"#59e5eab0",1.4);
      dot(c,anchors[a],3,"#4fd9eb","#12353e");
    }
  }
  if (flags.showPins && base.interaction && i>=0)
    for (const j of base.interaction.anchors[i])
      if (j>=0) dot(c,verts[j],4.5,"#65ff9c","#092c21");
}
export function drawMesh(base, f, state, err, scale) {
  const ct = context($("mesh"));
  if (!ct) return;
  if (rig.show && (base.scene || base.tool || base.kind === "2d") && f.errors)
    return drawScene(ct, base, f, state, err, scale);
  const { c, w, h } = ct,
    turn = rotator();
  const R = base.multi && (f.views.find((a) => a.camera === camera.source) || f.views[0]).r;
  const rotate =
    R && f.views[0].image
      ? (p) => turn([0, 1, 2].map((i) => p[0] * R[0][i] + p[1] * R[1][i] + p[2] * R[2][i]))
      : turn;
  const moving = hasMotion(base) && camera.motion;
  const extent = moving ? sceneBounds(base) : f.v;
  const b = bounds(extent.map(rotate));
  const factor = moving
    ? camera.scale *
      Math.min(
        Math.max(1, w - 64) / Math.max(0.08, b.max[0] - b.min[0]),
        Math.max(1, h - 118) / Math.max(0.08, b.max[1] - b.min[1]),
      )
    : (Math.min(w, h) * 0.72 * camera.scale) / b.L;
  const view = (p) => {
    const [x, y, z] = rotate(p);
    return [
      w * (0.5 + camera.dx) + (x - b.mid[0]) * factor,
      h * (0.5 + camera.dy) + (y - b.mid[1]) * factor,
      (z - b.mid[2]) * factor,
    ];
  };
  const verts = state.v.map(view);
  if (moving) {
    const { mid, max } = bounds(extent);
    if (Math.abs(Math.sin(camera.pitch)) < 0.06) {
      // Looking along the floor plane. Use a 5 cm grid parallel to the screen.
      const [cx, cy] = view(mid),
        step = 0.05 * factor;
      if (step >= 8) {
        for (let x = cx % step; x < w; x += step) line(c, [x, 0], [x, h], "#ffffff0f", 0.8);
        for (let y = cy % step; y < h; y += step) line(c, [0, y], [w, y], "#ffffff0f", 0.8);
      }
    } else grid(c, view, [mid[0], max[1] + 0.012, mid[2]], 0.05);
    wristTrail(c, base, f, view);
  } else {
    // The scale follows the same projection as the displayed geometry.
    const mm = [5, 10, 20, 50, 100, 200].find((x) => (x * factor) / 1000 >= 36) || 200;
    const len = (mm * factor) / 1000;
    if (len < w / 3 && h > 170) {
      const x = w - 20 - len,
        y = h - 41;
      line(c, [x, y], [x + len, y], "#7d848d", 1.2);
      for (let i = 0; i <= 4; i++)
        line(c, [x + (i * len) / 4, y], [x + (i * len) / 4, y - (i % 4 ? 3 : 6)], "#7d848d", 1);
      c.font = "11px Consolas";
      c.fillStyle = "#8a9099";
      c.fillText(mm + " mm", x, y - 10);
    }
    const grad = c.createRadialGradient(0, 0, 0, 0, 0, w * 0.28);
    grad.addColorStop(0, "#000000b0");
    grad.addColorStop(1, "#00000000");
    c.save();
    c.translate(w * 0.5, h * 0.89);
    c.scale(1, 0.15);
    c.fillStyle = grad;
    c.fillRect(-w, -w, w * 2, w * 2);
    c.restore();
  }
  paintInteraction(ct, base, f, verts, view, err, scale);
  if (flags.bones) skeleton(c, state.j.map(view), null, undefined, 4);
  if (moving) dot(c, view(state.j[0]), 4, "#ffce78", "#44341a");
  if (state.j[camera.joint]) highlight(c, view(state.j[camera.joint]));
  const axes = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ]
    .map((a, i) => [rotate(a), i])
    .sort((a, b) => b[0][2] - a[0][2]);
  for (const [[x, y], i] of axes) {
    const col = ["#ff6b4a", "#5fd38d", "#5b9bff"][i],
      o = [44, h - 42],
      end = [44 + 23 * x, h - 42 + 23 * y];
    line(c, o, end, col, 1.6);
    dot(c, end, 3, col);
    c.font = "10px Consolas";
    c.fillStyle = col;
    c.fillText("XYZ"[i], 40 + 33 * x, h - 39 + 33 * y);
  }
}
export function chart(values, index) {
  const ct = context($("chart"));
  if (!ct) return;
  const { c, w, h } = ct,
    n = values.length,
    peak = Math.max(...values, 1e-9);
  for (let i = 0; i < 5; i++) line(c, [0, (h * i) / 4], [w, (h * i) / 4], "#ffffff0c");
  for (let i = 0; i <= 30; i++) line(c, [(w * i) / 30, 0], [(w * i) / 30, h], "#ffffff06");
  const point = (i) => [
    n === 1 ? w / 2 : 5 + ((w - 10) * i) / (n - 1),
    h - 7 - ((h - 15) * values[i]) / peak,
  ];
  if (n > 1) {
    c.beginPath();
    values.forEach((_, i) => c.lineTo(...point(i)));
    c.strokeStyle = "#d5d9de";
    c.lineWidth = 1.6;
    c.stroke();
    c.lineTo(w - 5, h);
    c.lineTo(5, h);
    c.closePath();
    const area = c.createLinearGradient(0, 0, 0, h);
    area.addColorStop(0, "#ffffff1f");
    area.addColorStop(1, "#ffffff00");
    c.fillStyle = area;
    c.fill();
    if (n <= 50) values.forEach((_, i) => dot(c, point(i), 2, "#d5d9de"));
  }
  const p = point(index);
  line(c, [p[0], 0], [p[0], h], "#ff5b36", 1.6);
  dot(c, p, 4, "#ff5b36", "#141619");
}

// Rig view uses metres and the original optical frame (+X right, +Y down, +Z forward).
export const rig = { show: false, labels: [], beam: true };
const plus = (p, q) => p.map((x, i) => x + q[i]);
const dot3 = (p, q) => p.reduce((s, x, i) => s + x * q[i], 0);
const cameraRay = (cam, u, v, z) => {
  const [fx, fy, cx, cy] = cam.k;
  const ray = [((u - cx) * z) / fx, ((v - cy) * z) / fy, z];
  return plus(
    cam.center,
    cam.r.map((row) => dot3(row, ray)),
  );
};
function optical(cam, p) {
  const delta = diff(p, cam.center);
  return [0, 1, 2].map((i) =>
    dot3(
      delta,
      cam.r.map((row) => row[i]),
    ),
  );
}

function sensor(f) {
  const k = [...f.camera],
    a = f.mapping?.source_to_crop;
  let size = f.mapping?.source_wh;
  if (a && size) {
    k[0] /= a[0][0];
    k[1] /= a[1][1];
    k[2] = (k[2] - a[0][2]) / a[0][0];
    k[3] = (k[3] - a[1][2]) / a[1][1];
  } else size = [Math.max(1, 2 * k[2]), Math.max(1, 2 * k[3])];
  return {
    id: "mono",
    center: [0, 0, 0],
    r: [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ],
    k,
    size,
  };
}
function label(c, x, y, text, fg, bg, edge) {
  c.save();
  c.font = "bold 11px Consolas, monospace";
  const w = c.measureText(text).width + 14;
  c.fillStyle = bg;
  c.strokeStyle = edge;
  c.lineWidth = 1;
  c.beginPath();
  c.roundRect(x - w / 2, y - 10, w, 20, 5);
  c.fill();
  c.stroke();
  c.textAlign = "center";
  c.textBaseline = "middle";
  c.fillStyle = fg;
  c.fillText(text, x, y + 1);
  c.restore();
  return w;
}
function rectangle(cam, z) {
  const [w, h] = cam.size;
  return [
    [0, 0],
    [w, 0],
    [w, h],
    [0, h],
  ].map(([x, y]) => cameraRay(cam, x, y, z));
}
function polygon(c, pts, fill, stroke) {
  c.beginPath();
  for (const [x, y] of pts) c.lineTo(x, y);
  c.closePath();
  c.fillStyle = fill;
  c.fill();
  if (stroke) {
    c.lineWidth = 1;
    c.strokeStyle = stroke;
    c.stroke();
  }
}
function grid(c, p, origin, spacing) {
  const xyz = (x, z) => p(plus(origin, [x * spacing, 0, z * spacing]));
  for (let i = -12; i <= 12; i++) {
    const col = i === 0 ? "#80abc759" : "#89b0c623";
    line(c, xyz(i, -12), xyz(i, 12), col, 0.8);
    line(c, xyz(-12, i), xyz(12, i), col, 0.8);
  }
}
function drawScene(ct, base, f, state, err, limit) {
  const { c, w, h } = ct,
    turn = rotator();
  const multi = !!base.scene;
  const cams = multi ? base.scene.cameras : [sensor(f)];
  const current = multi
    ? (f.views.find((v) => v.camera === camera.source) || f.views[0]).camera
    : "mono";
  const chosen = cams.find((x) => x.id === current),
    origin = f.display_origin || [0, 0, 0];
  const verts = state.v.map((p) => plus(p, origin));
  const wrist = plus(state.j[0], origin);
  const moving = hasMotion(base);
  const anchors = multi
    ? base.frames.map((v) => v.display_origin)
    : moving
      ? sceneBounds(base)
      : f.v;
  const world = [...cams.map((c) => c.center), ...anchors];
  const ref = multi ? 0.155 : Math.max(0.04, (moving ? base.frames[0] : f).j[0][2] * 0.25);
  const extent = world.concat(cams.flatMap((cam) => rectangle(cam, ref)));
  const corners = extent.map(turn);
  const center = bounds(corners).mid;
  const span = (k) => Math.max(...corners.map((p) => p[k])) - Math.min(...corners.map((p) => p[k]));
  const scale =
    camera.scale *
    Math.min(
      (w - 72) / Math.max(0.08, span(0)),
      (h - 137) / Math.max(0.1, span(1)),
      (Math.min(w, h) * 1.6) / bounds(extent).L,
    );
  const view = (p) => {
    const [x, y, z] = diff(turn(p), center);
    return [w * (0.5 + camera.dx) + x * scale, h * (0.485 + camera.dy) + y * scale, z * scale];
  };
  const midpoint = bounds(world).mid;
  const step = multi ? 0.1 : 0.05;
  c.save();
  grid(c, view, [midpoint[0], Math.max(...world.map((p) => p[1])) + 0.04, midpoint[2]], step);
  const z = optical(chosen, wrist)[2];
  if (rig.beam && z > 0) {
    const plane = rectangle(chosen, z).map(view);
    const lens = view(chosen.center);
    for (let i = 0; i < 4; i++) {
      polygon(c, [lens, plane[i], plane[(i + 1) % 4]], "#51e6c40b");
      line(c, lens, plane[i], "#78f9d85c");
    }
    c.setLineDash([4, 4]);
    polygon(c, plane, "#54dfc304", "#7ffadc77");
    c.setLineDash([]);
  }
  const pins = [];
  for (const [i, cam] of cams.entries()) {
    const available = !multi || f.views.some((v) => v.camera === cam.id);
    const active = chosen === cam;
    const color = active ? "#7af7d5" : available ? "#93c4ff" : "#8492a4";
    const [x, y] = view(cam.center);
    const end = rectangle(cam, ref).map(view);
    c.setLineDash(available ? [] : [3, 4]);
    polygon(c, end, active ? "#66ffcf48" : available ? "#739ff526" : "#919bad12", color);
    for (const pt of end) line(c, [x, y], pt, color, active ? 1.8 : 1.1);
    const [sw, sh] = cam.size;
    const cap = [
      [0.29, 0],
      [0.5, -0.22],
      [0.71, 0],
    ].map(([u, v]) => view(cameraRay(cam, sw * u, sh * v, ref)));
    polygon(c, cap, color);
    const axis = view(cameraRay(cam, cam.k[2], cam.k[3], ref * 1.6));
    line(c, [x, y], axis, color + "a0", 1.1);
    c.setLineDash([]);
    dot(c, [x, y], active ? 5 : 3.4, color, "#122231");
    pins.push({ x, y, num: i + 1, available, active, color, id: cam.id, axis });
  }
  if (moving) wristTrail(c, base, f, view);
  const mark = view(wrist);
  c.setLineDash([5, 4]);
  line(c, view(chosen.center), mark, "#ffce78", 1.5);
  c.setLineDash([]);
  paintInteraction(ct, base, f, verts.map(view), view, err, limit);
  if (flags.bones)
    skeleton(
      c,
      state.j.map((p) => view(plus(p, origin))),
      null,
      undefined,
      2,
    );
  dot(c, mark, 3, "#ffce78", "#4b391f");
  if (state.j[camera.joint]) highlight(c, view(plus(state.j[camera.joint], origin)));
  rig.labels = [];
  const taken = [[mark[0], mark[1]], [...view(plus(bounds(state.v).mid, origin))]];
  for (const { x, y, num, active, color, available, id, axis } of pins) {
    if (x < 0 || y < 0 || x > w || y > h) continue;
    const start = Math.atan2(y - axis[1], x - axis[0]);
    let lx, ly;
    for (let j = 0; j < 32; j++) {
      const a = start + j * 2.4,
        len = 25 + Math.floor(j / 8) * 13;
      lx = clamp(x + Math.cos(a) * len, 20, w - 20);
      ly = clamp(y + Math.sin(a) * len, 54, h - 66);
      if (
        taken.every(([u, v]) => Math.abs(lx - u) > 39 || Math.abs(ly - v) > 24) &&
        pins.every((p) => Math.hypot(p.x - lx, p.y - ly) > 15)
      )
        break;
    }
    taken.push([lx, ly]);
    line(c, [x, y], [lx, ly], color + "a0");
    label(
      c,
      lx,
      ly,
      String(num).padStart(2, "0"),
      active ? "#081a19" : color,
      active ? color : "#121e2ded",
      color,
    );
    rig.labels.push({ id, x, y, lx, ly, available });
  }
  const len = step * scale;
  if (len > 7 && len < w / 3) {
    line(c, [15, h - 52], [15 + len, h - 52], "#b7c9d8", 1.3);
    for (const x of [15, 15 + len]) line(c, [x, h - 55], [x, h - 49], "#b7c9d8", 1.3);
    c.fillStyle = "#b7c9d8";
    c.font = "11px Consolas";
    c.fillText(step * 100 + " cm", 21 + len, h - 49);
  }
  c.restore();
  const number = String(cams.indexOf(chosen) + 1).padStart(2, "0");
  const distance = Math.hypot(...diff(chosen.center, wrist));
  $("camDist").textContent = "CAM " + number + uiText("  ·  腕距 ") + distance.toFixed(3) + " m";
  const [fx, fy, cx, cy] = chosen.k;
  $("camDist").title =
    "fx " +
    fx.toFixed(2) +
    "   fy " +
    fy.toFixed(2) +
    "   cx " +
    cx.toFixed(2) +
    "   cy " +
    cy.toFixed(2) +
    " px";
  $("camParams").textContent =
    chosen.size.map((x) => Math.round(x)).join(" × ") +
    "  ·  " +
    (((Math.atan(cx / fx) + Math.atan((chosen.size[0] - cx) / fx)) * 180) / Math.PI).toFixed(1) +
    "°";
  $("camParams").title = uiText("传感器范围与水平视场角");
}
export function hitRig(x, y) {
  return (
    rig.labels.find((p) => Math.abs(x - p.lx) < 18 && Math.abs(y - p.ly) < 13) ||
    rig.labels.find((p) => Math.hypot(x - p.x, y - p.y) < 12)
  );
}
