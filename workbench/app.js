import {
  flags,
  camera,
  reset,
  drawInput,
  prepareInput,
  drawMesh,
  hasMotion,
  projected,
  chart,
  map,
  rig,
  hitRig,
} from "./view.js";
const $ = (id) => document.getElementById(id),
  all = (s) => [...document.querySelectorAll(s)];
const paths = {
  download: "M12 3v12m-5-5 5 5 5-5M4 15v6h16v-6",
  inspector: "M3 4h18v16H3zM15 4v16",
  split: "M3 5h18v14H3z M12 2v20 M6 12h3m6 0h3",
  sliders:
    "M3 7h3m4 0h11M3 17h11m4 0h3M6 7a2 2 0 1 0 4 0 2 2 0 1 0-4 0M14 17a2 2 0 1 0 4 0 2 2 0 1 0-4 0",
  cam: "M3 6h12v12H3z M15 10l6-4v12l-6-4z",
  grid: "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
  upload: "M12 16V3m-5 5 5-5 5 5M4 15v6h16v-6",
  down: "M12 3v13m-5-5 5 5 5-5M4 16v5h16v-5",
  chev: "m7 10 5 5 5-5",
  pic: "M3 3h18v18H3z M3 16l5-5 5 5 3-3 5 5 M15 8a1.5 1.5 0 1 0 3 0 1.5 1.5 0 0 0-3 0",
  refresh: "M4 4v6h6 M4 10a8.3 8.3 0 1 1 1 7",
  full: "M3 9V3h6m6 0h6v6m0 6v6h-6M9 21H3v-6",
  focus: "M3 9V3h6m6 0h6v6m0 6v6h-6M9 21H3v-6 M8 12a4 4 0 1 0 8 0 4 4 0 0 0-8 0",
  pen: "M4 16 16 4l4 4L8 20l-5 1z M14 6l4 4",
  cube: "M12 2 3 7v10l9 5 9-5V7z M3 7l9 5 9-5M12 12v10",
  wire: "M12 2 3 7v10l9 5 9-5V7z M3 7l9 5 9-5M12 12v10M3 17l9-15 9 15H3",
  nodes:
    "M2 17a3 3 0 1 0 6 0 3 3 0 0 0-6 0M16 6a3 3 0 1 0 6 0 3 3 0 0 0-6 0M7 15 17 8M13 11l4 5 M15 18a2 2 0 1 0 4 0 2 2 0 0 0-4 0",
  heat: "M5 21v-8m7 8V4m7 17V9",
  contact: "M2 12a6 6 0 1 0 12 0 6 6 0 1 0-12 0M10 12a6 6 0 1 0 12 0 6 6 0 1 0-12 0",
  orbit: "M2 12a10 5 0 1 0 20 0 10 5 0 1 0-20 0 M12 2a5 10 0 1 0 0 20 5 10 0 1 0 0-20",
  play: "M7 4l13 8-13 8z",
  pause: "M8 5v14M16 5v14",
  prev: "M5 5v14M19 5 8 12l11 7z",
  next: "M19 5v14M5 5l11 7-11 7z",
  pulse: "M2 12h5l3-8 4 16 3-8h5",
  layers: "m12 2 10 5-10 5L2 7zM2 12l10 5 10-5M2 17l10 5 10-5",
  x: "M5 5l14 14M5 19 19 5",
};
const icon = (k) =>
  '<svg aria-hidden="true" viewBox="0 0 24 24" fill="' +
  (k === "play" ? "currentColor" : "none") +
  '" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round"><path d="' +
  paths[k] +
  '"/></svg>';
all("[data-icon]").forEach((el) => el.insertAdjacentHTML("afterbegin", icon(el.dataset.icon)));
const bind = (id, fn) => ($(id).onclick = fn),
  wait = (ms) => new Promise((r) => setTimeout(r, ms));
let info,
  data,
  id,
  index = 0,
  pos = 0,
  last,
  editing = null,
  spin = false,
  busy = false,
  playing = null,
  timer,
  notice;
const frame = () => data.frames[index],
  seq = () => data.frames.length > 1,
  unit = () => (data.kind === "2d" ? "px" : "mm");
const isTrace = () => !seq() && data.trace.length && pos < data.trace.length - 1;
const state = () => (isTrace() ? data.trace[pos] : frame());
const count = () => (seq() ? data.frames.length : data.trace.length || 1);
const names = [
  "手腕",
  ...["拇指", "食指", "中指", "无名指", "小指"].flatMap((x) =>
    ["根部", "近端", "远端", "指尖"].map((j) => x + j),
  ),
];
function toast(text) {
  clearTimeout(notice);
  $("toast").textContent = text;
  $("toast").hidden = false;
  notice = setTimeout(() => ($("toast").hidden = true), 4300);
}
async function request(url, body) {
  const r = await fetch(
    url,
    body === undefined ? {} : { method: "POST", headers: { "X-Manoify": "1" }, body },
  );
  const out = await r.json();
  if (!r.ok || out.error) throw Error(out.error || "读取结果失败");
  return out;
}
function setBusy(b, label) {
  busy = b;
  $("processing").hidden = !b || label === "更新网格";
  $("taskName").textContent = label || "准备工作区";
  $("taskState").textContent = "";
  document.querySelector(".pair").inert = b;
  document.querySelector(".timeline").inert = b;
  document.querySelector("aside").inert = b;
  $("scene").disabled = b;
  for (const name of ["export", "rerun", "examples", "import", "fix", "reset", "pen", "applyEdit"])
    $(name).disabled = b || (!data && !["import", "examples"].includes(name));
  document.body.classList.toggle("running", b);
  document.querySelector(".rack").inert = b;
  $("progress").hidden = !b;
  $("status").textContent = label || (b ? "计算中" : data?.graspReplay ? "已载入回放" : data ? "拟合完成" : "等待输入");
  if (b) {
    stop();
    $("progress").firstElementChild.style.width = "2%";
  }
}
function sample(i) {
  return run({ name: "FreiHAND", sample: i, side: "right", steps: 180 }, "");
}
let beforeGrasp = null;
const nativeTrack = () => data?.sequence && data.kind === "3d";
const videoModes = {
  physical: "共享手型 + 时序 + 防自穿插",
  temporal: "共享手型 + 时序优化",
  smooth: "仅三维时序",
  direct: "原生输出 · 不拟合",
};
const pointModes = {temporal:"共享手型 + 时序优化",shared:"仅共享手型",independent:"逐帧独立"};
const graspNames = { stable: "抓握稳定", map: "接触预测", implicit: "隐式刚体", object: "物体防滑" };
const needsGeometry = mode => mode === "geometry" || mode === "object";
function touchOverlay(on) {
  flags.touch = on;
  $("touchMap").setAttribute("aria-pressed", String(on));
  if (on) {
    flags.heat = flags.contacts = false;
    for (const key of ["heat", "contacts"])
      document.querySelector('[data-flag="' + key + '"]').classList.remove("active");
  }
}
function graspSetup() {
  const native = nativeTrack();
  const temporal = ["temporal", "physical"].includes(data.sequence.mode);
  for (const opt of $("graspMode").options) {
    opt.disabled = (!info.tactohand && opt.value !== "geometry") ||
      (needsGeometry(opt.value) && native && !info.rgb) ||
      (!temporal && ["stable","implicit","object"].includes(opt.value));
  }
  if ($("graspMode").selectedOptions[0]?.disabled) $("graspMode").value = info.tactohand ? "map" : "geometry";
  const mode = $("graspMode").value;
  const object = needsGeometry(mode);
  const available = (info.tactohand || !native || info.rgb) && data.timeline;
  $("graspMode").hidden = $("analyze").hidden = $("graspMode").previousElementSibling.hidden = !available;
  $("objectFile").hidden = !available || !object || (data.sampleObject && !$("objectFile").files.length);
  $("analyze").textContent = mode === "geometry" ? "载入物体" :
    native && object ? "三维联合拟合" : "分析接触";
  $("analyze").disabled = !!editing || (object && !data.sampleObject && !$("objectFile").files.length);
  $("graspHint").textContent = !data.timeline ? "请从原视频运行接触分析。"
    : !available ? "请配置 TactoHand 与 ffprobe，或启用 RTMPose 接入物体轨迹。"
    : object ? (data.sampleObject && !$("objectFile").files.length
      ? "已匹配视频的内参、物体距离场与轨迹。"
      : mode === "geometry" ? "提供原片内参、物体网格或距离场及逐帧轨迹，仅显示，不加约束。"
      : "请提供对应原片的标定、物体距离场与逐帧轨迹。") +
      (native ? "RTMPose 仅估计腕部平移初值，保留原生三维姿态作为参考。" : "")
    : native && !temporal ? "仅显示热图。稳定抓握需选择共享手型与时序优化。"
    : mode === "implicit" ? "根据持续接触估计局部刚体，至少需 3 个非共线锚点。无物体外形。" +
      (native ? "仅腕相对运动，从网络原始姿态重新优化。" : "相机位移由单目估计。")
    : native && mode === "stable" ? "从网络原始姿态重新优化，保留三维约束。可能增加穿插，请复核。"
    : mode === "map" ? "仅标记接触概率，保留手部姿态。"
    : "稳定抓握时的指间距离。仅凭视频无法判断整手滑动。";
}
function graspPanel(f) {
  const a = data.interaction;
  $("graspPanel").hidden = !data.sequence;
  if (!data.sequence) return;
  $("graspSetup").hidden = !!(a || data.tool);
  $("graspResult").hidden = !a && !data.tool;
  $("contactStats").hidden = $("findContact").hidden = $("touchMap").hidden = !a;
  if (!a && !data.tool) return graspSetup();
  $("beforeGrasp").hidden = !beforeGrasp;
  $("beforeGrasp").disabled = !!editing;
  const measured = !!data.tool, inferred = !!data.grip?.length;
  $("showTool").hidden = $("showTrack").hidden = !(measured || inferred);
  $("showTool").textContent = measured ? "物体" : "刚体";
  $("showPins").hidden = !a?.anchors.some(row => row.some(v => v >= 0));
  $("objectLayers").hidden = $("showPins").hidden && $("showTool").hidden;
  if (!a) {
    $("toolNote").textContent = "标定物体 · 仅显示外形与轨迹，未约束手部。";
    return;
  }
  const obs = f.observation, ids = a.anchors[index].filter(v => v >= 0);
  $("toolNote").textContent = measured ? "青色为标定物体，绿点为防滑锚点。" :
    inferred ? "青线为接触点估计的刚体，绿点为手部锚点。" + (nativeTrack() ? "腕相对坐标。" : "相机位移为估计值。") :
    a.mode === "object" ? "未保存物体几何，仅显示已有接触记录。" :
    a.mode === "map" ? "仅显示预测概率，未约束手部姿态。" :
    a.mode === "implicit" ? "未找到足够的稳定接触点，保留原姿态。" : "绿点约束指间距离，无物体模型。";
  $("graspName").textContent = graspNames[a.mode];
  $("pinCount").textContent = ids.length ? ids.length + " 个锚点" : "未锁定";
  $("obsFrame").textContent = "预测源帧 " + a.source[obs];
  $("probCount").textContent = a.visibility[obs] < .5 ? "可见性低"
    : a.probability[obs].filter(x => x >= .5).length + " 点 ≥ 50%";
  $("touchStrip").innerHTML = data.frames.map((p,i) => {
    const k = p.observation;
    const cls = a.anchors[i].some(x => x >= 0) ? "pin" :
      a.visibility[k] >= .5 && a.probability[k].some(x => x >= .5) ? "touch" : "";
    return '<i class="' + cls + (i === index ? " now" : "") + '"></i>';
  }).join("");
  $("touchStrip").title = "橙色为接触候选，绿色为约束生效，白框为当前帧";
  $("findContact").disabled = !!editing;
  $("findContact").textContent = a.mode === "map" ? "定位接触" : "定位抓握";
}
$("graspMode").onchange = $("objectFile").onchange = graspSetup;
async function analyzeContact(mode, packet = "") {
  await run({id,mode},packet,true,true);
}
bind("analyze", () => {
  const mode = $("graspMode").value;
  return analyzeContact(mode, needsGeometry(mode) ? $("objectFile").files[0] || "" : "");
});
for (const key of ["showTool","showPins","showTrack"]) {
  bind(key, () => {
    flags[key] = !flags[key];
    $(key).setAttribute("aria-pressed",String(flags[key]));
    paint(true);
  });
}
bind("beforeGrasp", () => {
  stop();
  ({data, id} = beforeGrasp);
  beforeGrasp = null;
  if (data.sampleObject) for (const b of all(".rack [data-source]"))
    b.setAttribute("aria-current", String(b.dataset.source === "videoDemo"));
  touchOverlay(false);
  render();
  params();
});
bind("touchMap", () => {
  touchOverlay(!flags.touch);
  paint();
});
bind("findContact", () => {
  const a = data.interaction;
  const found = data.frames.findIndex((f,i) => a.mode === "map"
    ? a.visibility[f.observation] >= .5 && a.probability[f.observation].some(x => x >= .5)
    : a.anchors[i].some(x => x >= 0));
  if (found < 0) return toast(a.mode === "map" ? "没有高置信接触" : "未找到稳定抓握，未锁定锚点");
  jump(found);
});
async function run(opts, file, refit = false, contact = false) {
  if (busy) return;
  let live = [],
    lastStep = -1;
  const old = data,
    oi = index,
    op = pos,
    editBackup = editing;
  spin = false;
  $("spin").classList.remove("active");
  editing = null;
  camera.joint = null;
  setCompare(false);
  $("strip").hidden = $("playhead").hidden = $("jumps").hidden = $("worst").hidden = true;
  $("handGuide").toggleAttribute("hidden", true);
  $("locate").hidden = true;
  setBusy(true, contact ? "准备接触分析" : "读取输入");
  $("devices").hidden = true;
  const started = performance.now();
  $("filename").textContent = opts.name || old.name;
  tab("quality");
  try {
    const job = await (contact
      ? request("/interaction?options=" + encodeURIComponent(JSON.stringify(opts)), file)
      : refit
      ? request("/refit", JSON.stringify(opts))
      : request("/fit?options=" + encodeURIComponent(JSON.stringify(opts)), file));
    for (;;) {
      await wait(155);
      const s = await request("/status?id=" + job.id);
      if (s.done) break;
      $("status").textContent = s.message || "拟合中";
      $("taskName").textContent = s.message || "拟合中";
      const elapsed = Math.floor((performance.now() - started) / 1000);
      $("taskState").textContent = contact && s.progress === 6
        ? "正在本机推理 · " + elapsed + " 秒"
        : Math.round(s.progress) + "%" + (contact ? " · " + elapsed + " 秒" : "");
      $("progress").firstElementChild.style.width = s.progress + "%";
      if (s.preview) {
        $("processing").hidden = true;
        $("timelineTitle").textContent = "拟合中";
        $("error").textContent = "…";
        $("bars").innerHTML = "";
        $("legend").innerHTML = "";
        $("angle").textContent = $("cross").textContent = "—";
        $("angles").hidden = true;
        $("inputTools").hidden = true;
        data = { ...s.base, frames: [{ ...s.first, ...s.preview, contacts: [] }], trace: [] };
        index = pos = 0;
        $("filename").textContent = data.name;
        $("source").textContent = data.detector;
        $("viewTag").textContent = "STEP " + s.preview.step;
        $("inputTitle").textContent = "输入观测";
        $("inputTag").textContent = "2D";
        $("filemeta").textContent = "";
        $("imSize").textContent = "";
        $("details").textContent = s.message;
        $("summary").textContent = "正在尝试两种掌面朝向";
        $("ticks").textContent = "";
        if (s.preview.step <= lastStep) live = [];
        lastStep = s.preview.step;
        live.push(s.preview.loss);
        chart(live, live.length - 1);
        $("counter").textContent = s.preview.step + " / " + data.steps;
        drawInput(data, frame(), frame(), null, () => render());
        drawMesh(data, frame(), frame(), Array(21).fill(0), 5);
        $("loss").textContent = "Loss " + s.preview.loss.toFixed(5);
      }
    }
    data = await request("/result?id=" + job.id);
    if (!data.graspReplay && location.hash.startsWith("#grasp/"))
      history.replaceState(null, "", location.pathname + location.search);
    beforeGrasp = contact ? { data: old, id } : null;
    if (!contact) {
      $("objectFile").value = "";
      $("graspMode").value = data.sampleObject ? "object" : nativeTrack() ? "map" : "stable";
    }
    if (data.interaction || data.tool) {
      for (const key of ["showTool","showPins","showTrack"]) {
        flags[key] = key !== "showTrack";
        $(key).setAttribute("aria-pressed", String(flags[key]));
      }
    }
    touchOverlay(!!data.interaction);
    if (data.tool) rig.show = false;
    if (contact && data.tool) {
      for (const b of all(".rack [data-source]"))
        b.setAttribute("aria-current", String(data.sampleObject && b.dataset.source === "objectDemo"));
    }
    id = job.id;
    index = refit ? oi : opts.clip ? Math.floor(data.frames.length / 2) : 0;
    if (data.interaction) {
      const a = data.interaction;
      const hits = a.anchors.flatMap((ids,i) => ids.some(x => x >= 0) ? [i] : []);
      if (hits.length) index = hits[Math.floor(hits.length / 2)];
      else {
        const seen = data.frames.findIndex(f => a.visibility[f.observation] >= .5 &&
          a.probability[f.observation].some(x => x >= .5));
        if (seen >= 0) index = seen;
        if (a.mode !== "map") toast("没有稳定锚点，未启用抓握稳定或防滑");
      }
      rig.show = false;
    }
    pos = seq() ? index : count() - 1;
    if (!refit) {
      last = { opts, file };
      const key =
        opts.graspReplay ? "graspLibrary" : opts.sample != null
          ? "sample" + opts.sample
          : opts.clip
            ? "clip"
            : opts.name === "DexYCB_grasp.mp4"
              ? "videoDemo"
              : opts.name === "Dance_9465182.mp4"
                ? "gestureDemo"
                : "";
      for (const b of all(".rack [data-source]"))
        b.setAttribute("aria-current", String(b.dataset.source === key));
      // A video overlay has no meaning on re-imported observations without images.
      flags.surface = !!frame().image && (!!opts.video || (!old && location.hash === "#overlay"));
      flags.points = !flags.surface;
      flags.project = false;
      all("[data-flag]").forEach((b) => b.classList.toggle("active", flags[b.dataset.flag]));
      reset();
      camera.source = null;
      camera.whole = !nativeTrack() && !!frame().mapping?.preview;
      camera.motion = true;
      rig.show = false;
      rig.overlay = false;
      if (data.multi) camera.yaw = camera.pitch = 0;
      if (data.scene || (opts.sample != null && location.hash === "#camera")) {
        rig.show = true;
        rigPose();
      }
    }
    $("pen").classList.remove("active");
    return true;
  } catch (e) {
    data = old;
    index = oi;
    pos = op;
    editing = editBackup;
    toast(e.message);
    if (!data) $("filename").textContent = "请导入单手数据";
  } finally {
    setBusy(false);
    if (data) {
      render();
      params();
    }
  }
}
function showWhole(on) {
  camera.whole = on;
  render();
}
bind("whole", () => showWhole(true));
bind("detail", () => showWhole(false));
function setCompare(on) {
  $("compare").classList.toggle("active", on);
  $("compare").setAttribute("aria-pressed", String(on));
  $("wipe").hidden = !on;
}
bind("compare", () => {
  const on = $("wipe").hidden;
  if (on && !flags.surface && (data.multi || (!flags.points && !flags.project))) {
    $("photoMesh").click();
  }
  setCompare(on);
  paint();
});
$("split").oninput = () => {
  $("wipe").style.setProperty("--cut", $("split").value + "%");
  paint();
};

let peakJoint;
// Normalized to the hand illustration's 200 × 200 drawing space.
const jointMap = [
  [103, 176],
  [70, 153],
  [51, 136],
  [36, 121],
  [24, 109],
  [76, 102],
  [68, 70],
  [62, 51],
  [57, 36],
  [95, 94],
  [94, 59],
  [93, 34],
  [92, 15],
  [116, 98],
  [120, 68],
  [123, 47],
  [126, 30],
  [138, 111],
  [148, 90],
  [155, 75],
  [159, 61],
];
function residuals(bars, weights, mesh) {
  const peak = Math.max(...bars);
  peakJoint = bars.findIndex((e, i) => e === peak && weights[i] > 0);
  const selected = camera.joint;
  const valid = selected != null && weights[selected] > 0;
  const k = selected ?? peakJoint;
  const label = (i) => (mesh ? "顶点组 " + (i + 1) : names[i]);
  const value = (i) => (weights[i] > 0 ? bars[i].toFixed(2) + " " + unit() : "无有效观测");
  $("handGuide").toggleAttribute("hidden", mesh);
  const diagram = $("bars").parentElement;
  diagram.classList.toggle("groups", mesh);
  diagram.classList.toggle("mirror", !mesh && data.side === "left");
  diagram.title = mesh ? "按顶点编号分组，各组显示最大残差" : "点越大，当前帧的关节残差越大。点击定位";
  $("locate").hidden = mesh || !!editing || peakJoint < 0;
  $("locate").textContent = selected == null ? "定位最大值" : "取消定位";
  $("locate").title = selected == null ? "标出最大残差关节，也可以点击下方任意关节" : "清除当前关节标记";
  $("locate").classList.toggle("active", selected != null);
  $("legend").textContent = "";
  for (const caption of [
    mesh ? "顶点分组峰值" : k < 0 ? "关节残差" : (selected == null ? "最大 · " : "定位 · ") + label(k),
    k < 0 ? "—" : value(k),
  ]) {
    const s = document.createElement("span");
    s.textContent = caption;
    $("legend").append(s);
  }
  $("bars").replaceChildren(
    ...bars.map((e, i) => {
      const b = document.createElement(mesh ? "div" : "button");
      b.style.setProperty("--level", (e * 100) / (peak || 1) + "%");
      b.title = label(i) + " · " + value(i);
      if (i === peakJoint && selected == null) b.classList.add("peak");
      if (!mesh) {
        const [x, y] = jointMap[i];
        b.style.left = x / 2 + "%";
        b.style.top = y / 2 + "%";
        b.style.setProperty("--diameter", 4 + (e / (peak || 1)) * 7 + "px");
        b.disabled = !weights[i] || !!editing;
        b.onpointerenter = () => {
          $("legend").firstElementChild.textContent = label(i);
          $("legend").lastElementChild.textContent = value(i);
        };
        b.onpointerleave = () => {
          $("legend").firstElementChild.textContent =
            k < 0 ? "关节残差" : (selected == null ? "最大 · " : "定位 · ") + label(k);
          $("legend").lastElementChild.textContent = k < 0 ? "—" : value(k);
        };
        b.setAttribute("aria-label", b.title);
        b.setAttribute("aria-pressed", String(i === selected));
        b.onclick = (event) => {
          locate(i === selected ? null : i);
          if (event.detail === 0) $("bars").children[i].focus({ preventScroll: true });
        };
      }
      return b;
    }),
  );
  $("jointHint").hidden = selected == null;
  $("jointHint").textContent =
    selected == null ? "" : label(selected) + "  ·  " + value(selected) + "   ×";
  $("jointHint").classList.toggle("invalid", !valid);
}
function locate(i) {
  stop();
  camera.joint = i;
  render();
}
bind("jointHint", () => locate(null));
$("bars").onpointerdown = stop;
bind("locate", () => locate(camera.joint == null ? peakJoint : null));

function tickLabel(i, traced) {
  if (traced) return data.trace[i].step;
  return seq() ? data.frames[i].index : i + 1;
}
function updateTransport(xs, traced) {
  $("jumps").hidden = !traced;
  $("worst").hidden = !seq();
  $("review").hidden = $("exportMovie").hidden = !data.timeline;
  $("review").disabled = !!editing;
  $("begin").classList.toggle("active", pos === 0);
  $("end").classList.toggle("active", pos === xs.length - 1);
  for (const k of ["begin", "end", "worst"]) $(k).disabled = !!editing;
  const strip = $("strip");
  const multi = data.multi;
  const imageAt = (f) =>
    multi
      ? (camera.source == null ? f.views[0] : f.views.find((v) => v.camera === camera.source))?.image
      : f.mapping?.preview || f.image;
  const show = seq() && data.frames.some(imageAt);
  strip.hidden = $("playhead").hidden = !show;
  if (!show) {
    strip.replaceChildren();
    delete strip.dataset.key;
    return;
  }
  const n = xs.length;
  const width = strip.parentElement.clientWidth;
  const samples = Math.min(n, Math.max(3, Math.round(width / 62)));
  const key = [id, camera.source, samples].join("/");
  if (key !== strip.dataset.key) {
    strip.dataset.key = key;
    strip.replaceChildren();
    for (let k = 0; k < samples; k++) {
      const f = data.frames[Math.round((k * (n - 1)) / (samples - 1))];
      const src = imageAt(f);
      const cell = document.createElement(src ? "img" : "span");
      if (src) {
        cell.src = src;
        cell.alt = "源帧 " + f.index;
      } else cell.textContent = "缺帧";
      strip.append(cell);
    }
  }
  $("playhead").style.left = 5 + ((width - 10) * pos) / (n - 1) + "px";
}
function jump(i) {
  stop();
  go(i);
}
bind("begin", () => jump(0));
bind("end", () => jump(count() - 1));
bind("worst", () => {
  const means = data.frames.map((f) => f.mean);
  jump(means.indexOf(Math.max(...means)));
  tab("quality");
});
function paint(viewOnly = false) {
  if (!data || busy) return;
  let f = frame(),
    st = state();
  if (viewOnly !== true) drawInput(data, f, st, editing, paint);
  const err =
    st.errors || projected(f, st).map(([x, y], i) => Math.hypot(x - f.points[i][0], y - f.points[i][1]));
  let scale = unit() === "px" ? 5 : 10;
  drawMesh(data, f, st, err, scale);
  $("scale").hidden = !flags.heat && !flags.touch;
  $("scale").classList.toggle("touch", flags.touch);
  $("scale").textContent = flags.touch ? "接触概率 0 — 100%" : "0 — " + scale + " " + unit();
  return err;
}
function render() {
  if (!data || busy) return;
  const f = frame(),
    tr = isTrace(),
    is2 = data.kind === "2d",
    mesh = data.kind === "mesh",
    n = count();
  const photo = (is2 && f.image) || (data.scene && f.views?.some((v) => v.image && v.box));
  $("extent").hidden = !f.mapping?.preview || !!editing;
  $("whole").classList.toggle("active", camera.whole);
  $("detail").classList.toggle("active", !camera.whole);
  $("inputTag").classList.remove("fallback");
  $("compare").hidden = !photo || !!editing;
  if ($("compare").hidden) setCompare(false);
  const err = paint();
  graspPanel(f);
  $("mediaType").innerHTML = icon(data.multi ? "orbit" : seq() ? "cam" : is2 ? "pic" : "cube");
  $("filename").textContent = data.name;
  const devices = Object.entries(data.devices || {}).map(([stage, device]) => {
    const label = device?.startsWith("cuda") ? "GPU" : device === "cpu" ? "CPU" : "未知";
    return stage + " " + label;
  });
  $("devices").hidden = !devices.length;
  const label = devices.join(" · ");
  if ($("devices").textContent !== label) $("devices").textContent = label;
  $("filemeta").textContent =
    (data.side === "left" ? "左手" : "右手") +
    "  /  " +
    (seq() ? data.frames.length + " 帧" : "单帧") +
    "  /  " +
    (nativeTrack() ? (data.tool ? "MANO · 相机坐标" : "MANO · 腕相对") : mesh ? "Mesh" : is2 ? "2D → MANO" : "3D → MANO");
  $("inputTitle").textContent = data.multi ? "同步观测" : mesh && f.image ? "输入照片" : mesh ? "输入网格" : "输入观测";
  $("graspSwitch").hidden = !data.graspReplay;
  if (data.graspReplay) $("graspSwitch").value = data.graspReplay;
  $("detail").textContent = data.graspReplay ? "手物" : "手部";
  $("source").textContent = data.detector;
  $("inputTag").textContent = mesh
    ? (f.image ? (data.steps === 0 ? "原生参数 · 回放残差" : "单图 · 网格拟合残差") : "778 VERTICES")
    : f.points.filter((a) => a.at(-1) > 0).length + " / 21  " + (is2 ? "2D" : "3D");
  if (nativeTrack()) {
    $("inputTitle").textContent = data.graspReplay ? "手物回放" : f.image ? "视频输入" : "三维参考";
    $("inputTag").textContent = f.image ? (camera.whole ? "原片" : data.graspReplay ? "手物特写" : "跟踪框") : "网络原始关节";
  }
  $("viewTag").textContent = tr
    ? "STEP " + state().step
    : seq()
      ? "源帧 " + f.index
      : "778 V · " + data.faces.length + " F";
  $("pen").hidden = !is2;
  $("pen").classList.toggle("active", !!editing);
  $("editbar").hidden = !editing;
  $("applyEdit").textContent = data.interaction ? "重拟合并清除接触分析" : data.sequence ? "按修正点重拟合整段" : "按修正点拟合";
  $("camera").classList.toggle("editing", !!editing);
  $("viewhint").textContent = editing ? "拖动关键点 · 右键切换可见性" : "拖动旋转 · 滚轮缩放";
  const native = mesh && data.steps === 0;
  $("metric").textContent = native ? "参数回放差值" : mesh ? "平均顶点残差" : is2 ? "平均重投影误差" : "平均关节残差";
  if (nativeTrack()) $("metric").textContent = "相对原预测的关节偏移";
  const w = f.points.map((p) => (mesh ? 1 : p.at(-1)));
  const avg = tr ? err.reduce((s, x, i) => s + x * w[i], 0) / w.reduce((a, b) => a + b) : f.mean;
  $("error").innerHTML = avg.toFixed(2) + " <small>" + unit() + "</small>";
  let bars = err.map((e, i) => (w[i] ? e : 0));
  if (mesh)
    bars = Array.from({ length: 21 }, (_, i) =>
      Math.max(...err.slice(Math.floor((i * 778) / 21), Math.floor(((i + 1) * 778) / 21))),
    );
  if (native && Math.max(...bars) < 0.005) bars.fill(0);
  residuals(bars, w, mesh);
  for (const [key, x, u] of [
    ["cross", f.crossing, " mm"],
    ["angle", f.excess, "°"],
  ]) {
    $(key).textContent = tr ? "—" : x.toFixed(2) + u;
    $(key).className = x > 0.01 ? "warn" : "ok";
  }
  $("fix").disabled = tr || !info.refine || !!editing;
  $("fix").title = info.refine ? "限制位移的局部修正" : "缺少本地姿态先验";
  const row = (a, b) => '<div class="row">' + a + "<strong>" + b + "</strong></div>";
  $("details").innerHTML =
    row(
      "求解器",
      data.algorithm === "参数回放" ? data.algorithm : data.algorithm + " · " + data.steps + " 步",
    ) +
    row("输出", "MANO · 45D") +
    (is2 || data.predictor === "a2j" ? row("相机内参", data.calibrated ? "已提供" : "估算") : "") +
    row("处理耗时", data.seconds.toFixed(2) + " s") +
    (is2 ? row("平均观测权重", (w.reduce((a, b) => a + b, 0) / w.length).toFixed(2)) : "");
  $("summary").textContent = seq()
    ? "源帧 " + f.index + "  ·  " + (data.timeline ? data.timeline.fps.toFixed(1) + " fps · 采样步长 " + data.sequence.stride : data.fps ? data.fps.toFixed(1) + " fps" : "序列")
    : "21 个关节   /   778 个顶点   /   " + data.faces.length + " 个面";
  $("footnote").textContent = editing
    ? "拖动后点击「按修正点拟合」"
    : is2
      ? data.calibrated
        ? "单目拟合 · 深度存在歧义"
        : "内参为估算值 · 深度与尺度仅供参考"
      : data.predictor === "a2j" ? "腕深由掌部几何估算 · 残差单位 mm" : "三维坐标以米导出";
  if (data.sequence) {
    const { mode, sampled, missed } = data.sequence;
    const method = (nativeTrack() ? videoModes : pointModes)[mode];
    const skipped = sampled - data.frames.length;
    const src = data.frames.map((f) => f.index);
    $("details").innerHTML =
      row("视频拟合", method) +
      row("有效帧", data.frames.length + " / " + sampled) +
      (nativeTrack() ? row("姿态来源", data.detector) : row("相机内参", data.calibrated ? "已提供" : "估算")) +
      row(data.graspReplay ? "回放载入" : "处理耗时", data.seconds.toFixed(2) + " s") +
      row("源帧", f.index);
    $("footnote").textContent = editing
      ? "重拟合整段会重新求解姿态和手型"
      : skipped
        ? "跳过 " + skipped + " 帧 · 跟踪缺失 " + missed + " · 观测无效 " + (skipped - missed)
        : nativeTrack() && !data.tool ? method + " · 腕相对，无绝对位移" : method + " · " + (data.calibrated ? "相机已标定" : "估算内参");
    $("footnote").title =
      "跳过的源帧（从 0 开始） " +
      Array.from({ length: sampled }, (_, i) => i * data.sequence.stride)
        .filter((i) => !src.includes(i))
        .join(", ");
    $("viewTag").textContent = "源帧 " + f.index;
  } else $("footnote").title = "";
  const traced = !seq() && data.trace.length > 0;
  $("ticks").title = seq() ? "源帧编号 · 横轴按有效帧排列" : traced ? "优化步数" : "观测序号";
  $("timelineTitle").textContent = data.timeline ? "有效帧" : seq() ? "序列回放" : traced ? "拟合回放" : native ? "参数回放差值" : "观测残差";
  $("counter").textContent = seq()
    ? "第 " + (pos + 1) + " / " + n + " 帧"
    : traced
      ? data.trace[pos].step + " / " + data.steps + " 步"
      : "";
  $("loss").textContent =
    traced && f.changed
      ? "原始轨迹 · 已调整"
      : traced
        ? "Loss " + data.trace[pos].loss.toFixed(5)
        : "均值 " + avg.toFixed(2) + " " + unit();
  $("seek").max = n - 1;
  $("seek").value = pos;
  for (const k of ["play", "prev", "next", "seek", "rate"]) $(k).disabled = n <= 1 || !!editing;
  const xs = seq() ? data.frames.map((p) => p.mean) : traced ? data.trace.map((s) => s.loss) : bars;
  updateTransport(xs, traced);
  chart(xs, n === 1 ? 0 : pos);
  const total = xs.length - 1;
  $("ticks").innerHTML = Array.from(
    { length: Math.min(total + 1, 7) },
    (_, i) =>
      "<span>" +
      tickLabel(Math.round((total * i) / Math.max(1, Math.min(total, 6))), traced) +
      "</span>",
  ).join("");
  $("seek").setAttribute("aria-valuetext", $("counter").textContent);
  $("export").disabled = tr || !!editing;
  $("export").title = tr ? "回到最后一步后导出" : "导出最终结果";
  $("pen").disabled = tr;
  $("rerun").disabled = !!editing;
  $("rerun").lastChild.textContent = data.graspReplay ? "重新载入" : "重新拟合";
  $("rerun").title = data.graspReplay ? "恢复示例的已保存结果" : "重新求解原始输入";
  const refittable = data.graspReplay && info.graspGallery?.some(
    item => item.key === data.graspReplay && item.refit
  ) && $("videoPredictor").options.length;
  $("videoOptions").hidden = (!data.timeline && !refittable) || !!editing;
  $("inputTools").hidden = (mesh && !photo) || (nativeTrack() && !!f.image);
  $("inputTools").classList.toggle("photosOnly", mesh);
  $("photoMesh").hidden = !photo;
  $("photoMesh").setAttribute("aria-pressed", String(flags.surface));
  $("opacityBar").hidden = !photo || !flags.surface;
  $("imSize").hidden = mesh || !$("opacityBar").hidden;

  $("angles").hidden = !data.multi || (!f.views[0].image && !data.scene);
  if (data.multi) {
    const views = f.views,
      allViews = [...new Set(data.frames.flatMap((f) => f.views.map((v) => v.camera)))].sort();
    const active = views.find((v) => v.camera === camera.source) || views[0];
    $("viewTag").textContent = "源帧 " + f.index;
    $("inputTag").textContent = f.views[0].image
      ? "CAM " + (1 + allViews.indexOf(active.camera)) + " · " + active.camera
      : "融合网格";
    if (camera.source != null && camera.source !== active.camera) {
      $("inputTag").textContent = "所选机位缺帧 · 显示 CAM " + (1 + allViews.indexOf(active.camera));
      $("inputTag").classList.add("fallback");
    }
    if (photo && data.scene?.anchor === "reference" && flags.surface)
      $("inputTag").textContent += " · 参考腕定位";
    $("angles").innerHTML = "";
    allViews.forEach((v, i) => {
      const el = document.createElement("button");
      el.textContent = String(i + 1).padStart(2, "0");
      el.disabled = !views.some((a) => a.camera === v);
      el.classList.toggle("active", active.camera === v);
      el.title = "相机 " + v;
      el.onclick = () => {
        camera.source = v;
        if (!rig.show) view(0, 0);
        render();
      };
      $("angles").append(el);
    });
    $("footnote").textContent = "共享手型 + 弱时序 · 腕相对世界坐标";
    $("filemeta").textContent = data.frames.length + " 帧 / 多视角融合";
    $("metric").textContent = "相对融合网格的残差";
    $("details").innerHTML =
      row("求解器", "LM + L-BFGS") +
      row("本帧机位", views.length) +
      row("输出", "MANO · 45D") +
      row("处理耗时", data.seconds.toFixed(2) + " s");
  }
  document.querySelector("[data-tab=params]").disabled = tr || !!editing;
  const moving = hasMotion(data);
  $("framing").hidden = !moving || rig.show;
  $("framing").value = camera.motion ? "motion" : "follow";
  if (moving && camera.motion && !rig.show && !editing) {
    const wrist = f.j[0],
      start = data.frames[0].j[0];
    const delta = wrist.map((x, i) => x - start[i]);
    $("viewhint").textContent = "距起点 " + (Math.hypot(...delta) * 100).toFixed(1) + " cm";
    $("footnote").textContent =
      "相机坐标估计 · 腕点偏移 XYZ  " +
      delta.map((v) => (100 * v).toFixed(1)).join(" / ") +
      " cm" +
      (data.sequence?.sampled > data.frames.length
        ? " · 跳过 " + (data.sequence.sampled - data.frames.length) + " 帧"
        : "");
  }
  $("scene").hidden = !data.scene && !is2 && !data.tool;
  $("scene").classList.toggle("active", rig.show);
  $("right").classList.toggle("rig", rig.show);
  $("scene").setAttribute("aria-pressed", String(rig.show));
  $("rigHUD").hidden = !rig.show;
  $("overlay").hidden = !data.scene || !f.views[0].image;
  $("overlay").classList.toggle("active", !!rig.overlay);
  if (rig.show) {
    $("viewTag").textContent = data.scene
      ? data.scene.anchor === "reference"
        ? "参考腕定位"
        : "输入腕定位"
      : data.calibrated
        ? f.mapping
          ? "单目 · 已知内参"
          : "单目 · 画幅估算"
        : "单目 · 估算内参";
    $("footnote").textContent = data.scene
      ? "绿为当前机位 · 蓝为可选 · 灰为缺帧或未参与 · 点编号切换"
      : "虚线连接光心与手腕 · 单目距离为拟合估计";
  }
  if (tr || editing) tab("quality");
}
function stop() {
  playing = null;
  clearTimeout(timer);
  $("play").innerHTML = icon("play");
}
function go(i) {
  if (busy || !data || editing) return;
  pos = Math.min(count() - 1, Math.max(0, i));
  if (seq()) index = pos;
  render();
  if (!$("params").hidden) params();
}
function play() {
  if (!data || busy || editing || count() <= 1) return;
  if (playing) return stop();
  playing = advance;
  $("play").innerHTML = icon("pause");
  let next = performance.now();
  async function advance(i) {
    // A pause, seek or new playback invalidates a pending decode. Check again
    // after each await in case the user switched cameras or crop modes.
    while (playing === advance && seq()) {
      const pending = prepareInput(data, data.frames[i]);
      if (!pending) break;
      await pending;
    }
    if (playing !== advance) return;
    go(i);
    schedule();
  }
  function schedule() {
    if (pos >= count() - 1) return stop();
    if (seq()) {
      for (let i = pos + 1; i <= pos + 3 && i < count(); i++) prepareInput(data, data.frames[i]);
    }
    const gap = data.sequence
      ? (data.frames[pos + 1].index - data.frames[pos].index) / data.sequence.stride
      : 1;
    next += (1000 * gap) / (seq() ? data.fps || 12 : 8) / parseFloat($("rate").value);
    timer = setTimeout(() => advance(pos + 1), Math.max(1, next - performance.now()));
  }
  if (pos === count() - 1) advance(0);
  else schedule();
}
bind("play", play);
bind("prev", () => {
  stop();
  go(pos - 1);
});
bind("next", () => {
  stop();
  go(pos + 1);
});
$("seek").oninput = (e) => {
  stop();
  go(+e.target.value);
};
document.onkeydown = (e) => {
  if (document.querySelector("dialog[open]") || ["INPUT", "SELECT", "BUTTON"].includes(e.target.tagName))
    return;
  if (e.code === "Space") {
    e.preventDefault();
    play();
  }
  if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
    stop();
    go(pos + (e.key === "ArrowRight" ? 1 : -1));
  }
};
$("opacity").oninput = () => {
  $("opacityValue").textContent = $("opacity").value + "%";
  if (data && !busy) drawInput(data, frame(), state(), editing, paint);
};
all("[data-flag]").forEach(
  (btn) =>
    (btn.onclick = () => {
      const key = btn.dataset.flag;
      if (["heat", "contacts"].includes(key)) touchOverlay(false);
      flags[key] = !flags[key];
      if (!flags.solid && !flags.wire && !flags.bones) flags[key] = true;
      if (key === "contacts" && flags[key] && data && !frame().contacts.length)
        toast("当前帧未检测到非相邻区域穿插");
      if (key === "heat" && flags[key])
        toast(data.kind === "mesh" ? "显示对应顶点残差" : "按最近有效关节的残差着色");
      btn.classList.toggle("active", flags[key]);
      if (!flags.surface && (data.multi || (!flags.points && !flags.project))) setCompare(false);
      if (key === "surface") return render();
      paint();
    }),
);
all("[data-big]").forEach(
  (btn) =>
    (btn.onclick = () => {
      const pane = $(btn.dataset.big);
      pane.classList.toggle("large");
      pane.parentElement.classList.toggle("focus");
    }),
);
const mesh = $("mesh");
function rigPose() {
  camera.yaw = data.scene ? 1.49 : 1.13;
  camera.pitch = data.scene ? 0.74 : 0.33;
}
$("framing").onchange = () => {
  camera.motion = $("framing").value === "motion";
  view();
  render();
};
bind("scene", () => {
  if (busy || !data) return;
  rig.show = !rig.show;
  if (!rig.show) rig.overlay = false;
  view();
  if (!rig.show && data.multi) view(0, 0);
  render();
});
bind("beam", () => {
  rig.beam = !rig.beam;
  $("beam").classList.toggle("active", rig.beam);
  paint(true);
});
bind("overlay", () => {
  rig.overlay = !rig.overlay;
  render();
});
let startDrag = null;
let press = null;
mesh.onpointerdown = (e) => {
  press = [e.clientX, e.clientY];
  mesh.setPointerCapture(e.pointerId);
  startDrag = [e.clientX, e.clientY, e.shiftKey || e.button === 2];
};
mesh.oncontextmenu = (e) => e.preventDefault();
mesh.onpointerup = (e) => {
  if (
    !press ||
    busy ||
    !rig.show ||
    !data?.scene ||
    Math.hypot(e.clientX - press[0], e.clientY - press[1]) > 5
  )
    return;
  const pin = hitRig(e.offsetX, e.offsetY);
  if (!pin) return;
  if (!pin.available) {
    toast("此机位本帧没有参与融合");
    return;
  }
  camera.source = pin.id;
  render();
};
mesh.onpointermove = (e) => {
  const pin = rig.show && data?.scene && hitRig(e.offsetX, e.offsetY);
  mesh.style.cursor = startDrag
    ? "grabbing"
    : pin
      ? pin.available
        ? "pointer"
        : "not-allowed"
      : "grab";
  mesh.title = pin ? pin.id + (pin.available ? " · 切换机位" : " · 本帧未参与") : "";
  if (!startDrag) return;
  const [x, y, pan] = startDrag,
    dx = e.clientX - x,
    dy = e.clientY - y;
  if (pan) {
    camera.dx += dx / mesh.clientWidth;
    camera.dy += dy / mesh.clientHeight;
  } else {
    camera.yaw += dx * 0.012;
    camera.pitch -= dy * 0.012;
  }
  startDrag = [e.clientX, e.clientY, pan];
  paint(true);
};
mesh.onlostpointercapture = () => (startDrag = null);
mesh.onwheel = (e) => {
  e.preventDefault();
  camera.scale = Math.max(0.25, Math.min(4, camera.scale * Math.exp(-e.deltaY * 0.001)));
  paint(true);
};
function view(a, b) {
  spin = false;
  $("spin").classList.remove("active");
  reset();
  if (rig.show) rigPose();
  if (a != null) {
    camera.yaw = a;
    camera.pitch = b;
  }
  paint();
}
bind("home", () => view());
mesh.ondblclick = () => view();
bind("front", () => view(0, 0));
bind("sideview", () => view(Math.PI / 2, 0));
bind("spin", () => {
  spin = !spin;
  $("spin").classList.toggle("active", spin);
  function loop() {
    if (!spin) return;
    camera.yaw += 0.018;
    paint(true);
    requestAnimationFrame(loop);
  }
  if (spin) loop();
});
function tab(group) {
  for (const key of ["quality", "params"]) $(key).hidden = key !== group;
  all(".tab").forEach((b) => b.classList.toggle("selected", b.dataset.tab === group));
  if (group === "params") {
    stop();
    params();
  }
}
all(".tab").forEach((el) => (el.onclick = () => tab(el.dataset.tab)));
async function change(changes) {
  if (busy || !data || isTrace()) return;
  stop();
  setBusy(true, "更新网格");
  try {
    const before = frame().crossing;
    data.frames[index] = await request("/edit", JSON.stringify({ id, index, ...changes }));
    if (data.frames[index].updated_grip) {
      data.grip = data.frames[index].updated_grip;
      delete data.frames[index].updated_grip;
    }
    data.frames[index].changed = !changes.reset;
    if (changes.refine)
      toast("穿插交线 " + before.toFixed(2) + " → " + frame().crossing.toFixed(2) + " mm");
  } catch (e) {
    toast(e.message);
  } finally {
    setBusy(false);
    render();
    params();
  }
}
bind("fix", () => change({ refine: true }));
bind("reset", () => change({ reset: true }));
$("joint").innerHTML = ["食指", "中指", "小指", "无名指", "拇指"]
  .flatMap((n) => ["根部", "中段", "末段"].map((p) => "<option>" + n + " · " + p + "</option>"))
  .join("");
function params() {
  if (!data || busy) return;
  const k = $("group").value,
    f = frame(),
    isPose = k === "pose",
    start = isPose ? $("joint").selectedIndex * 3 : 0;
  $("joint").hidden = !isPose;
  const locked = (k === "shape" && data.sequence && !["independent","direct","smooth"].includes(data.sequence.mode)) ||
    (k === "translation_m" && nativeTrack());
  const [hint, a, hi, step] = {
    shape: [locked ? "整段共用同一手型 · 只读" : "十维手型系数 · 修改仅应用于当前帧", f.shape, 4, 0.01],
    pose: ["相对 MANO 均值的局部轴角偏移 · 弧度", f.pose.slice(start, start + 3), 3.15, 0.01],
    rotate: ["按相机坐标轴增量旋转 · 松开后应用并归零", [0, 0, 0], 90, 1],
    translation_m: [nativeTrack() && !data.tool ? "以腕为原点 · 未估计绝对位移" : "腕部三维坐标 · 米", f.translation_m, 1.5, 0.001],
  }[k];
  $("paramHint").textContent = hint;
  const el = $("sliders");
  el.innerHTML = "";
  a.forEach((v, i) => {
    const limit = Math.max(hi, Math.abs(v)),
      row = document.createElement("div");
    row.innerHTML =
      '<div class="row">' +
      (k === "shape" ? "β " + (i + 1) : "XYZ"[i]) +
      "<strong>" +
      v.toFixed(3) +
      '</strong></div><input type="range" min="' +
      -limit +
      '" max="' +
      limit +
      '" step="' +
      step +
      '" value="' +
      v +
      '">';
    const range = row.querySelector("input");
    range.disabled = !!locked;
    range.oninput = () => (row.querySelector("strong").textContent = (+range.value).toFixed(3));
    range.onchange = () => {
      const values = [...(k === "rotate" ? a : f[k])];
      values[i + start] = +range.value;
      change({ [k]: values });
    };
    el.append(row);
  });
}
$("group").onchange = $("joint").onchange = params;
let point = -1;
const cam = $("camera");
function coords(e) {
  const r = cam.getBoundingClientRect();
  return [(e.clientX - r.left - map.ox) / map.scale, (e.clientY - r.top - map.oy) / map.scale];
}
cam.oncontextmenu = (e) => e.preventDefault();
cam.onpointerdown = (e) => {
  if (!editing || busy || !map) return;
  const [x, y] = coords(e),
    dist = editing.map((p) => Math.hypot(p[0] - x, p[1] - y));
  if (Math.min(...dist) * map.scale > 20) return;
  const k = dist.indexOf(Math.min(...dist));
  if (e.button === 2) {
    editing[k][2] = editing[k][2] ? 0 : 1;
    paint();
    return;
  }
  point = k;
  cam.setPointerCapture(e.pointerId);
};
cam.onpointermove = (e) => {
  if (point >= 0 && editing) {
    editing[point] = [...coords(e), 1];
    paint();
  }
};
cam.onlostpointercapture = () => (point = -1);
bind("pen", () => {
  stop();
  camera.joint = null;
  editing = editing ? null : structuredClone(frame().points);
  render();
});
bind("cancelEdit", () => {
  editing = null;
  render();
});
bind("applyEdit", () => run({ id, index, points: editing }, null, true));
bind("export", () => ($("menu").hidden = !$("menu").hidden));
async function openMovie() {
  if (!data?.timeline || busy || editing) return;
  stop();
  $("menu").hidden = true;
  try {
    const { review } = await import("./review.js");
    review({ data, id, index, jump, request, icon, refine: info.refine });
  } catch (e) {
    toast(e.message);
  }
}
bind("review", openMovie);
bind("exportMovie", openMovie);
document.addEventListener("click", (e) => {
  if (!e.target.closest(".drop")) $("menu").hidden = true;
});
all("[data-save]").forEach(
  (b) =>
    (b.onclick = () => {
      const a = document.createElement("a");
      a.href = "/export?id=" + id + "&frame=" + index + "&ext=" + b.dataset.save;
      a.download = data.name.replace(/\.[^.]+$/, "") + "_mano." + b.dataset.save;
      a.click();
      $("menu").hidden = true;
    }),
);
async function runInput(opts, file) {
  const { sampleAction, ...input } = opts;
  if (!await run(input, file)) return;
  if (sampleAction !== undefined) last.opts.sampleAction = sampleAction;
  if (sampleAction) {
    if (!data.sampleObject) {
      toast("未匹配到标定物体，已保留手部拟合结果");
      return;
    }
    if (sampleAction === "object" && !["physical", "temporal"].includes(data.sequence.mode)) {
      toast("当前有效帧不足，未启用联合防滑");
      return;
    }
    await analyzeContact(sampleAction);
  }
}
async function configureGrasp(key, previous = null) {
  if (busy) return;
  stop();
  $("library").close();
  setBusy(true, "读取抓握原片");
  try {
    const res = await fetch("/video-sample?grasp=" + encodeURIComponent(key));
    if (!res.ok) throw Error("未找到原片或对应物体数据");
    const file = new File([await res.blob()], "DexYCB_" + key + ".mp4", {type:"video/mp4"});
    const predictor = previous?.predictor;
    const tracking = previous?.sequence.method;
    $("upload").showModal();
    choose(file, {
      side: previous?.side ?? (info.detectors.length ? "auto" : "right"),
      predictor: Array.from($("videoPredictor").options).some(o => o.value === predictor)
        ? predictor : $("videoPredictor").value,
      tracking: info.detectors.includes(tracking) ? tracking : info.detectors[0] || "fixed",
      stride: previous?.sequence.stride || 1,
      videoFit: previous?.sequence.mode,
      sampleAction: "object",
    });
  } catch (e) {
    toast(e.message);
  } finally {
    setBusy(false);
  }
}
bind("rerun", () => last && runInput(last.opts, last.file));
bind("videoOptions", () => {
  if (data?.graspReplay) return configureGrasp(data.graspReplay, data);
  if (!last?.opts.video || busy) return;
  stop();
  $("upload").showModal();
  choose(last.file, last.opts);
});
bind("examples", () => {
  stop();
  if (busy) return;
  $("library").showModal();
});
bind("import", () => {
  stop();
  $("upload").showModal();
});
all("[data-close]").forEach((el) => (el.onclick = () => el.closest("dialog").close()));
new ResizeObserver(() => {
  if (data && !busy) render();
}).observe($("mesh"));
new ResizeObserver(() => {
  if (data && !busy) render();
}).observe($("camera"));

let selected = null,
  url,
  video = false,
  roi,
  baseImage,
  origin = null;
let candidates = [],
  generation = 0,
  photos = false;
const crop = $("crop");
function drawCrop() {
  if (!baseImage) return;
  const c = crop.getContext("2d"),
    w = crop.width,
    h = crop.height;
  c.drawImage(baseImage, 0, 0, w, h);
  if (roi) {
    const [x, y, a, b] = roi;
    c.fillStyle = "#02182088";
    c.beginPath();
    c.rect(0, 0, w, h);
    c.rect(x * w, y * h, a * w, b * h);
    c.fill("evenodd");
  }
  const scale = Math.max(w / 480, h / 270);
  function box([x, y, a, b], active, label) {
    c.strokeStyle = active ? "#64f8c5" : "#bcd6ff";
    c.lineWidth = scale * (active ? 2 : 1.5);
    c.strokeRect(x * w, y * h, a * w, b * h);
    if (label) {
      c.fillStyle = c.strokeStyle;
      c.fillRect(x * w, y * h, 18 * scale, 18 * scale);
      c.fillStyle = "#0c202a";
      c.font = "bold " + 13 * scale + "px Arial";
      c.fillText(label, x * w + 5 * scale, y * h + 14 * scale);
    }
  }
  candidates.forEach((item, i) => {
    const active = roi === item.roi;
    $("candidates").children[i].setAttribute("aria-pressed", String(active));
    if (!active) box(item.roi, false, String(i + 1));
  });
  const idx = candidates.findIndex((b) => b.roi === roi);
  if (roi) box(roi, true, idx >= 0 ? String(idx + 1) : "");
}
function selectHand(index) {
  const hand = candidates[index];
  roi = hand.roi;
  $("hand").value = hand.side;
  $("start").disabled = false;
  $("detectStatus").textContent = "已选 " + (index + 1) + " / " + candidates.length + " · 可修改手别";
  drawCrop();
}
function manual() {
  generation++;
  $("start").disabled = false;
  $("detectStatus").textContent = roi ? "手动框选 · 请确认手别" : "使用全图 · 请确认手别";
  drawCrop();
}
async function findHands() {
  const ticket = ++generation,
    method = $("detector").value;
  candidates = [];
  roi = null;
  $("candidates").replaceChildren();
  drawCrop();
  $("start").disabled = true;
  $("detectStatus").textContent = "正在检测…";
  try {
    const result = await request("/detect?method=" + method, selected);
    if (ticket !== generation) return;
    if (result.size[0] !== crop.width || result.size[1] !== crop.height)
      throw Error("图像方向不一致，请转存为 PNG");
    candidates = result.boxes;
    if (!candidates.length) {
      $("detectStatus").textContent = "未检出手，请换模型或手动框选";
      return;
    }
    candidates.forEach(({ side, score }, i) => {
      const button = document.createElement("button");
      button.textContent =
        i +
        1 +
        " · " +
        (side === "left" ? "左手" : "右手") +
        " · " +
        (method === "mediapipe" ? "手别 " : "检测 ") +
        Math.round(score * 100) +
        "%";
      button.onclick = () => selectHand(i);
      $("candidates").append(button);
    });
    selectHand(0);
  } catch (e) {
    if (ticket === generation) $("detectStatus").textContent = "检测失败，可手动框选 · " + e.message;
  }
}
$("detector").onchange = findHands;
function setupPreview(im, w, h) {
  crop.width = w;
  crop.height = h;
  baseImage = im;
  $("previewBox").hidden = false;
  $("detectTools").hidden = !photos;
  if (photos) findHands();
  else drawCrop();
}
function photoOptions() {
  const direct = !$("predictorField").hidden && $("predictor").value !== "rtmpose";
  $("steps").parentElement.hidden = direct;
  const a2j = direct && $("predictor").value === "a2j";
  $("intrinsics").hidden = direct && !a2j;
  if (!$("predictorField").hidden) {
    $("advice").textContent = a2j
      ? "A2J+ 仅支持右手。请框紧整只手，模型会自动扩框。可填写原图内参，腕深由掌部几何估算。"
      : direct
      ? "单图三维输出不含绝对深度。HaMeR 和 WiLoR 原生参数仅支持右手。"
      : "选择手框并核对手别。未提供内参时估算焦距和光心。";
  }
}
$("predictor").onchange = photoOptions;
function videoOptions(mode) {
  if (!video) return;
  const native = $("videoPredictor").value !== "rtmpose";
  const modes = native ? videoModes : pointModes;
  $("steps").parentElement.hidden = $("intrinsics").hidden = native;
  $("videoFit").replaceChildren(...Object.entries(modes).map(([value,label]) => new Option(label,value)));
  $("videoFit").value = Object.hasOwn(modes,mode) ? mode : native ? "physical" : "temporal";
  videoAdvice();
}
function videoAdvice() {
  if (!video) return;
  const native = $("videoPredictor").value !== "rtmpose";
  const tracked = $("tracking").value !== "fixed";
  if (!$("sampleActionField").hidden) {
    const action = $("sampleAction");
    const temporal = ["physical", "temporal"].includes($("videoFit").value);
    const geometry = !native || info.rgb;
    action.options[0].disabled = !geometry || !info.tactohand || !temporal;
    action.options[1].disabled = !geometry;
    if (action.selectedOptions[0]?.disabled) action.value = geometry ? "geometry" : "";
    $("advice").textContent = (tracked ? "缺失帧跳过。" : "请确认手别并框选整段手部。") +
      (action.value === "object" ? "拟合后使用 TactoHand、标定物体与轨迹联合防滑。"
        : action.value === "geometry" ? "拟合后显示标定物体和轨迹，不加防滑约束。"
        : "仅处理手部，可在拟合后追加接触分析。") +
      (native && action.value ? "RTMPose 仅估计腕部平移初值。" : "") +
      (!temporal ? "联合防滑需要共享手型与时序优化。" : "");
    return;
  }
  $("advice").textContent = (tracked ? "自动跟踪一只手，缺失帧跳过。" : "固定框需覆盖整段动作，请确认手别。") +
    (native ? "三维姿态以腕为原点，不使用二维点。少于 3 个有效帧时保留原生输出。"
     : "RTMPose 使用二维重投影，可估算腕部位移或接入标定物体。") +
    "最多 256 个采样帧、128 MB。";
}
$("videoPredictor").onchange = () => videoOptions();
$("sampleAction").onchange = $("videoFit").onchange = videoAdvice;
function trackingMode() {
  const auto = video && info?.videoTracking && $("tracking").value !== "fixed";
  $("autoSide").hidden = !auto;
  if (auto) $("hand").value = "auto";
  else if ($("hand").value === "auto") $("hand").value = "right";
  $("boxHint").textContent = auto
    ? "可框选首帧指定目标，后续自动跟踪"
    : "拖动可重新框选，请保留手腕和指尖";
  $("uncrop").textContent = auto ? "自动选手" : "使用全图";
  videoAdvice();
}
$("tracking").onchange = trackingMode;
function choose(file, previous = null) {
  if (!file) return;
  const ticket = ++generation;
  if (url) URL.revokeObjectURL(url);
  selected = file;
  roi = null;
  baseImage = null;
  origin = null;
  candidates = [];
  $("chosen").textContent = file.name;
  $("previewBox").hidden = true;
  video = file.type.startsWith("video/") || /\.(mp4|webm|mov)$/i.test(file.name);
  const rgb = video || file.type.startsWith("image/") || /\.(png|jpe?g|webp)$/i.test(file.name);
  $("predictorField").hidden = !rgb || video || !info.predictors?.length;
  $("videoPredictorField").hidden = !video;
  $("sampleActionField").hidden = !video || previous?.sampleAction === undefined;
  if (!$("sampleActionField").hidden) $("sampleAction").value = previous.sampleAction;
  if (info.hands?.length === 0 || (rgb && !info.rgb && (video ? !$("videoPredictor").options.length : !info.predictors?.length))) {
    $("start").disabled = true;
    $("advice").textContent = info.hands?.length === 0
      ? "请设置 MANO_DIR 指向授权模型目录并重启工作台。"
      : "请配置可用的预测模型。也可直接导入 JSON、NPZ 或 OBJ。";
    return;
  }
  photos = !!(rgb && !video && $("detector").options.length);
  $("start").disabled = photos;
  $("strideField").hidden = !video;
  $("unitField").hidden = rgb;
  $("stride").value = 1;
  $("advice").textContent = rgb
    ? (photos
        ? "点击候选框选择一只手。镜像照片请核对左右手。"
        : video
          ? "视频全程使用同一手框。"
          : "请框选单只手。") + "未提供内参时估算焦距与光心，深度和尺度仅供参考。"
    : "JSON / NPZ 支持 points、joints_3d、mano_vertices。文件中的手别、单位、内参优先。OBJ 需为标准 MANO 顺序的 778 个顶点。";
  $("videoFields").hidden = !(video && info?.videoTracking);
  photoOptions();
  if (previous) {
    $("tracking").value = previous.tracking;
    $("videoPredictor").value = previous.predictor || "rtmpose";
    roi = previous.roi || null;
  }
  videoOptions(previous?.videoFit);
  trackingMode();
  if (!rgb) return;
  if (video && info?.videoTracking) {
    $("start").disabled = true;
    $("advice").textContent = "正在本机读取首帧…";
    request("/video-preview?name=" + encodeURIComponent(file.name), file)
      .then(async (result) => {
        if (ticket !== generation) return;
        const im = new Image();
        im.src = result.image;
        await im.decode();
        if (ticket !== generation) return;
        setupPreview(im, im.naturalWidth, im.naturalHeight);
        $("stride").value = previous?.stride || Math.max(1, Math.ceil(result.count / 256));
        trackingMode();
        if (previous) $("hand").value = previous.side;
        if (result.count) $("boxHint").textContent = result.count + " 帧 · " + $("boxHint").textContent;
        $("start").disabled = false;
      })
      .catch((err) => {
        if (ticket === generation) $("advice").textContent = "视频预览失败 · " + err.message;
      });
    return;
  }
  url = URL.createObjectURL(file);
  if (video) {
    const v = $("movie");
    v.onerror = () => {
      if (ticket === generation) $("boxHint").textContent = "浏览器暂不支持预览，可直接在本机解码";
    };
    v.onloadeddata = () => {
      if (ticket !== generation) return;
      setupPreview(v, v.videoWidth, v.videoHeight);
      $("stride").value = Math.max(1, Math.ceil((v.duration * 30) / 256));
    };
    v.src = url;
  } else {
    const im = new Image();
    im.onload = () => {
      if (ticket === generation) setupPreview(im, im.naturalWidth, im.naturalHeight);
    };
    im.onerror = () => {
      if (ticket === generation) $("advice").textContent = "无法预览图片，请检查文件格式。";
    };
    im.src = url;
  }
}
const place = (e) => {
  const r = crop.getBoundingClientRect();
  return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height].map((x) =>
    Math.min(1, Math.max(0, x)),
  );
};
crop.onpointerdown = (e) => {
  crop.setPointerCapture(e.pointerId);
  origin = place(e);
};
crop.onpointermove = (e) => {
  if (!origin) return;
  const [x, y] = place(e),
    [a, b] = origin;
  if (Math.min(Math.abs(x - a), Math.abs(y - b)) < 0.01) return;
  roi = [Math.min(x, a), Math.min(y, b), Math.abs(x - a), Math.abs(y - b)];
  manual();
};
crop.onpointerup = (e) => {
  if (!origin) return;
  const [x, y] = place(e);
  if (Math.hypot(x - origin[0], y - origin[1]) < 0.01) {
    const i = candidates.findIndex(
      ({ roi: [a, b, w, h] }) => x >= a && x <= a + w && y >= b && y <= b + h,
    );
    if (i >= 0) selectHand(i);
  }
  origin = null;
};
crop.onlostpointercapture = () => {
  origin = null;
};
bind("uncrop", () => {
  roi = null;
  manual();
});
$("file").onchange = (e) => choose(e.target.files[0]);
document.ondragover = (e) => e.preventDefault();
document.ondrop = (e) => {
  e.preventDefault();
  if (busy) return;
  $("library").close();
  if (!$("upload").open) $("upload").showModal();
  choose(e.dataTransfer.files[0]);
};
bind("start", () => {
  if (!selected) {
    $("file").click();
    return;
  }
  const opt = {
    side: $("hand").value,
    name: selected.name,
    steps: +$("steps").value,
    video,
    stride: +$("stride").value,
    unit: $("unit").value,
  };
  if (video) {
    opt.tracking = $("tracking").value;
    opt.predictor = $("videoPredictor").value;
    opt.videoFit = $("videoFit").value;
    if (!$("sampleActionField").hidden) opt.sampleAction = $("sampleAction").value;
  }
  const values = all("#intr input").map((i) => i.value);
  if (!$("intrinsics").hidden && values.some(Boolean)) {
    if (values.some((x) => !x) || +values[0] <= 0 || +values[1] <= 0) {
      $("intrinsics").open = true;
      $("advice").textContent = "请完整填写内参，焦距必须为正。";
      return;
    }
    opt.camera = values.map(Number);
  }
  if (roi) opt.roi = roi;
  if (!$("predictorField").hidden) opt.predictor = $("predictor").value;
  $("upload").close();
  runInput(opt, selected);
});
bind("allSources", () => $("examples").click());
bind("inspectorToggle", () => {
  const collapsed = document.querySelector(".studio").classList.toggle("noAside");
  $("inspectorToggle").setAttribute("aria-pressed", String(!collapsed));
});
const divider = $("splitter");
function resizePair(value) {
  const min = Math.min(50, Math.max(30, 29500 / divider.parentElement.clientWidth));
  const ratio = Math.min(100 - min, Math.max(min, value));
  divider.parentElement.style.setProperty("--left", ratio + "%");
  divider.setAttribute("aria-valuenow", String(Math.round(ratio)));
  divider.setAttribute("aria-valuemin", String(Math.round(min)));
  divider.setAttribute("aria-valuemax", String(Math.round(100 - min)));
}
new ResizeObserver(() => resizePair(+divider.getAttribute("aria-valuenow"))).observe(
  divider.parentElement,
);
divider.onpointerdown = (e) => divider.setPointerCapture(e.pointerId);
divider.onpointermove = (e) => {
  if (!divider.hasPointerCapture(e.pointerId)) return;
  const box = divider.parentElement.getBoundingClientRect();
  resizePair((100 * (e.clientX - box.left)) / box.width);
};
divider.ondblclick = () => resizePair(50);
divider.onkeydown = (e) => {
  if (!["ArrowLeft", "ArrowRight", "Home"].includes(e.key)) return;
  e.preventDefault();
  e.stopPropagation();
  resizePair(
    e.key === "Home" ? 50 : +divider.getAttribute("aria-valuenow") + (e.key === "ArrowLeft" ? -3 : 3),
  );
};
function rackSources() {
  for (const [id, mark, label] of [
    ["gestureDemo", "nodes", "手势"],
    ["videoDemo", "cam", "视频"],
    [$("graspLibrary").hidden ? "objectDemo" : "graspLibrary", "contact", "手物"],
    ["clip", "orbit", "多机位"],
  ]) {
    if ($(id).hidden) continue;
    const b = document.createElement("button");
    b.title = id === "graspLibrary" ? "手物抓握回放" : $(id).innerText.trim();
    b.dataset.source = id;
    b.innerHTML = icon(mark) + label;
    b.onclick = () => id === "graspLibrary" ? $("examples").click() : $(id).click();
    $("rackVideos").append(b);
  }
  document.querySelector(".rack").hidden =
    !$("rackVideos").childElementCount && !$("rackPhotos").childElementCount;
}
async function init() {
  setBusy(true);
  info = await request("/info");
  for (const [key,label] of Object.entries(info.videoPredictors || {}))
    $("videoPredictor").add(new Option(label,key));
  if (info.rgb) $("videoPredictor").add(new Option("RTMPose · 2D","rtmpose"));
  const hasVideo = $("videoPredictor").options.length > 0;
  if (info.hands?.length === 0) {
    $("advice").textContent = "请设置 MANO_DIR 指向授权模型目录并重启工作台。可先下载二维点示例查看格式。";
  } else if (!hasVideo && !info.predictors?.length) {
    $("advice").textContent = "可导入 JSON、NPZ 或 OBJ。使用照片或视频时请先配置预测模型。";
  }
  if (info.gestureSample && info.videoTracking && hasVideo) {
    $("gestureDemo").hidden = false;
    bind("gestureDemo", async () => {
      $("library").close();
      setBusy(true, "读取手势近景");
      try {
        const res = await fetch("/gesture-sample");
        if (!res.ok) throw Error("读取手势视频失败");
        const file = new File([await res.blob()], "Dance_9465182.mp4", { type: "video/mp4" });
        $("upload").showModal();
        choose(file);
      } catch (e) {
        toast(e.message);
      } finally {
        setBusy(false);
        render();
      }
    });
  }
  if (info.rgb) $("predictor").add(new Option("RTMPose · 2D", "rtmpose"));
  const labels = {hamer:"HaMeR", wilor:"WiLoR", mobrecon:"MobRecon", graphormer:"Mesh Graphormer", a2j:"A2J-Transformer+ · 3D 关节"};
  for (const key of info.predictors || []) $("predictor").add(new Option(labels[key], key));
  for (const key of info.detectors || [])
    $("detector").add(new Option(key === "mediapipe" ? "MediaPipe" : "WiLoR", key));
  $("gpu").textContent = "MANO · " + info.device.replace("NVIDIA GeForce ", "");
  $("gpu").title = info.devicePolicy ? "工作台设备策略 " + info.devicePolicy + "，各阶段设备见检查面板" : "MANO 求解设备";
  for (const i of info.rgb ? info.samples : []) {
    const btn = document.createElement("button");
    btn.innerHTML =
      '<img src="/sample?id=' +
      i +
      '" alt="单手示例">' +
      ["手背 · 展开", "掌心 · 展开", "手物交互", "指尖弯曲"][i];
    btn.onclick = () => {
      $("library").close();
      sample(i);
    };
    $("gallery").append(btn);
    if (info.rgb) {
      const quick = document.createElement("button");
      const name = btn.textContent.trim();
      quick.title = "FreiHAND · " + name;
      quick.dataset.source = "sample" + i;
      quick.append(btn.querySelector("img").cloneNode(), document.createTextNode(name.split(" · ")[0]));
      quick.onclick = () => btn.click();
      $("rackPhotos").append(quick);
    }
  }
  setBusy(false);
  if (info.clip) {
    $("clip").hidden = false;
    bind("clip", () => {
      $("library").close();
      run({ clip: true, side: "right", name: "DexYCB · 20200928_155212" }, "");
    });
  }
  if (info.videoTracking) {
    for (const key of info.detectors || []) {
      $("tracking").add(new Option(key === "wilor" ? "WiLoR 自动跟踪" : "MediaPipe 自动跟踪", key));
    }
    $("tracking").value = info.detectors.includes("wilor") ? "wilor" : info.detectors[0] || "fixed";
  }
  if (info.videoSample && hasVideo && info.detectors?.length) {
    $("videoDemo").hidden = false;
    async function exampleVideo() {
      $("library").close();
      setBusy(true, "读取示例视频");
      try {
        const res = await fetch("/video-sample");
        if (!res.ok) throw Error("本地示例视频无法读取");
        const file = new File([await res.blob()], "DexYCB_grasp.mp4", { type: "video/mp4" });
        setBusy(false);
        const predictor = $("videoPredictor").value;
        await run(
          {
            name: file.name,
            side: "auto",
            video: true,
            tracking: info.detectors.includes("wilor") ? "wilor" : info.detectors[0],
            predictor,
            videoFit: predictor === "rtmpose" ? "temporal" : "physical",
            stride: Number(new URLSearchParams(location.search).get("stride")) || 1,
            steps: 180,
          },
          file,
        );
      } catch (e) {
        setBusy(false);
        render();
        toast(e.message);
      }
    }
    bind("videoDemo", exampleVideo);
    if (info.objectSample && info.rgb) {
      $("objectDemo").hidden = false;
      bind("objectDemo", () => configureGrasp("drill"));
    }
  }
  const gallery = info.graspGallery || [];
  async function replay(item) {
    $("library").close();
    const ok = await run({ name: item.label, graspReplay: item.key }, "");
    if (ok) history.replaceState(null, "", "#grasp/" + item.key);
  }
  for (const item of gallery) {
    const btn = document.createElement("button");
    const image = new Image();
    image.alt = "";
    image.src = item.cover;
    btn.append(image, document.createTextNode(item.label));
    btn.onclick = () => replay(item);
    $("graspGallery").append(btn);
    $("graspSwitch").add(new Option(item.label, item.key));
  }
  $("graspSwitch").onchange = () => replay(gallery[$("graspSwitch").selectedIndex]);
  $("graspLibrary").hidden = !gallery.length;
  rackSources();
  $("examples").hidden = document.querySelector(".rack").hidden;
  const entry = gallery.find(item => location.hash === "#grasp/" + item.key);
  if (entry || (gallery.length && location.hash === "#grasp")) {
    await replay(entry || gallery[0]);
    return;
  }
  if (location.hash === "#grasp" && !$("objectDemo").hidden) {
    await $("objectDemo").onclick();
    return;
  }
  if (location.hash === "#video" && !$("videoDemo").hidden) {
    await $("videoDemo").onclick();
    if (new URLSearchParams(location.search).has("review")) await openMovie();
    return;
  }
  if (info.detectors?.includes("wilor")) $("detector").value = "wilor";
  if (location.hash === "#mediapipe" && info.detectors?.includes("mediapipe")) {
    $("detector").value = "mediapipe";
    $("filename").textContent = "请导入本地输入";
    $("upload").showModal();
    if (info.samples.length) {
      const photo = await fetch("/sample?id=" + info.samples[0]);
      if (photo.ok) {
        const blob = await photo.blob();
        if (!selected && $("upload").open)
          choose(new File([blob], "FreiHAND.jpg", { type: "image/jpeg" }));
      }
    }
  } else if (info.clip && location.hash === "#rig") $("clip").click();
  else if (info.samples.length && info.rgb) sample(info.samples[0]);
  else {
    $("filename").textContent = "请导入本地输入";
    $("upload").showModal();
  }
}
init().catch((e) => {
  setBusy(false, "加载失败");
  toast(e.message);
});
