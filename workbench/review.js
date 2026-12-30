import { uiText } from "./language.js";
const $ = (id) => document.getElementById(id);
const dialog = $("screening");
const player = $("reviewPlayer");
const seek = $("movieSeek");
const layout = $("movieLayout");
const fill = $("movieFill");
const kinds = {
  fit: [uiText("已拟合"), "#197458"],
  skip: [uiText("未采样"), "#9ca09a"],
  miss: [uiText("跟踪缺失"), "#c23923"],
  invalid: [uiText("关键点无效"), "#833a68"],
  filled: [uiText("插值"), "#e5911e"],
  held: [uiText("保持"), "#467bb5"],
};
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

export function review({ data, id, index, jump, request, icon, refine }) {
  const { seconds, states, fps, timed } = data.timeline;
  const last = states.length - 1;
  const duration = seconds[last] + 1 / fps;
  const offsets = seconds.map((time) => time / duration);
  offsets.push(1);
  const slots = new Map(data.frames.map((f, k) => [f.index, k]));
  const cache = new Map();
  let current = data.frames[index].index;
  let active, movie, raf, pending, objectURL;
  const native = data.kind === "3d";
  layout.options[0].textContent = native ? uiText("原片 / 网络原生 / 当前结果") : uiText("原片 / 网格 / 叠加");
  layout.options[1].disabled = native || !refine;
  layout.disabled = native;
  if (native || !refine) layout.value = "overlay";
  $("reviewName").textContent = data.name;
  seek.max = 100000;
  dialog.showModal();
  $("movieLayout").focus();

  function frameAt(secondsElapsed) {
    let lo = 0,
      hi = last;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (seconds[mid] <= secondsElapsed + 0.00001) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  }
  function drawTrack() {
    const canvas = $("sourceMap");
    const w = (canvas.width = Math.max(1, canvas.clientWidth * 2));
    canvas.height = 60;
    const ctx = canvas.getContext("2d");
    const count = Object.fromEntries(Object.keys(kinds).map((key) => [key, 0]));
    for (let i = 0; i <= last; i++) {
      count[states[i]]++;
      const x = Math.round(w * offsets[i]);
      const width = Math.max(1, Math.round(w * offsets[i + 1]) - x);
      ctx.fillStyle = kinds[states[i]][1];
      ctx.fillRect(x, 0, width > 6 ? width - 2 : width, 42);
      const preview = movie?.filled[i] ? "filled" : movie?.heldFrom?.[i] != null ? "held" : null;
      if (preview) {
        count[preview]++;
        ctx.fillStyle = kinds[preview][1];
        ctx.fillRect(x, 46, width, 14);
      }
    }
    const legend = $("movieLegend");
    legend.replaceChildren();
    for (const [key, [label, color]] of Object.entries(kinds)) {
      const cell = document.createElement("span");
      cell.style.setProperty("--swatch", color);
      cell.textContent = label + " " + count[key];
      legend.append(cell);
    }
    const note = document.createElement("span");
    note.textContent =
      (timed ? uiText("原片时间") : uiText("估算时间")) +
      " · " +
      fps.toFixed(2) +
      " fps · " +
      states.length +
      uiText(" 帧 · 每 ") +
      data.sequence.stride +
      uiText(" 帧采样");
    legend.append(note);
  }
  const observer = new ResizeObserver(drawTrack);
  observer.observe($("sourceTrack"));
  function show(i) {
    current = i;
    const percent = 0.5 * (offsets[i] + offsets[i + 1]);
    seek.value = Math.round(100000 * percent);
    $("movieHead").style.left = 100 * percent + "%";
    $("movieIndex").textContent = uiText("源帧 ") + i + " / " + last + "   ·   " + seconds[i].toFixed(3) + " s";
    const held = movie?.heldFrom?.[i];
    const label =
      kinds[states[i]][0] + (movie?.filled[i] ? uiText(" · 插值") : held != null ? uiText(" · 保持帧 ") + held : "");
    $("movieMark").textContent = label;
    seek.setAttribute("aria-valuetext", uiText("源帧 ") + i + " " + label);
    $("movieEdit").disabled = !slots.has(i);
  }
  function position(i) {
    player.pause();
    show(Math.min(last, Math.max(0, i)));
    if (player.readyState >= 1 && objectURL) {
      player.currentTime =
        seconds[current] + Math.min(0.001, ((offsets[current + 1] - offsets[current]) * duration) / 4);
    }
  }
  function refresh() {
    if (player.paused || !dialog.open) return;
    const i = frameAt(player.currentTime);
    if (i !== current) show(i);
    raf = requestAnimationFrame(refresh);
  }
  function pause() {
    cancelAnimationFrame(raf);
    $("moviePlay").innerHTML = icon("play");
  }
  player.onpause = pause;
  player.onended = () => show(last);
  player.onplaying = () => {
    cancelAnimationFrame(raf);
    $("moviePlay").innerHTML = icon("pause");
    refresh();
  };
  $("moviePlay").onclick = () => {
    if (!objectURL || player.readyState < 1) return;
    if (!player.paused) return player.pause();
    if (current === last) position(0);
    player.play().catch((e) => {
      if (e.name !== "AbortError") failure(e);
    });
  };
  player.onclick = () => $("moviePlay").click();
  $("moviePrev").onclick = () => position(current - 1);
  $("movieNext").onclick = () => position(current + 1);
  $("movieSpeed").onchange = () => (player.playbackRate = Number($("movieSpeed").value));
  seek.oninput = () => position(frameAt((Number(seek.value) / 100000) * duration));
  dialog.onkeydown = (e) => {
    if (e.target.tagName === "SELECT") return;
    if (!["ArrowRight", "ArrowLeft", " "].includes(e.key)) return;
    e.preventDefault();
    if (e.key === " ") $("moviePlay").click();
    else position(current + (e.key === "ArrowRight" ? 1 : -1));
  };
  function release() {
    pause();
    player.pause();
    player.removeAttribute("src");
    player.load();
    if (objectURL) URL.revokeObjectURL(objectURL);
    objectURL = null;
    if (pending) request("/review-cancel?" + pending, "").catch(() => {});
    pending = null;
  }
  $("movieEdit").onclick = () => {
    if (slots.has(current)) {
      dialog.close();
      jump(slots.get(current));
    }
  };
  $("closeMovie").onclick = () => dialog.close();
  dialog.onclose = () => {
    active = null;
    observer.disconnect();
    release();
    cache.clear();
    movie = null;
    for (const el of dialog.querySelectorAll("button, select, input, video")) {
      el.onclick =
        el.onchange =
        el.oninput =
        el.onloadeddata =
        el.onpause =
        el.onplaying =
        el.onended =
        el.onerror =
          null;
    }
    dialog.onkeydown = dialog.onclose = null;
  };
  function failure(e) {
    $("movieWait").hidden = false;
    $("movieProgress").hidden = true;
    $("movieState").textContent = e.message;
  }
  $("saveMovie").onclick = () => {
    if (!objectURL) return;
    const a = document.createElement("a");
    a.href = objectURL;
    a.download =
      data.name.replace(/\.[^.]+$/, "") +
      "-" +
      layout.value +
      (fill.value === "1" ? "-continuous" : "-hold") +
      ".mp4";
    a.click();
  };
  async function prepare() {
    const token = (active = {});
    release();
    movie = null;
    $("saveMovie").disabled = $("moviePlay").disabled = true;
    $("movieWait").hidden = $("movieProgress").hidden = false;
    $("movieProgress").removeAttribute("value");
    $("movieState").textContent = uiText("准备原片");
    $("movieInfo").textContent =
      fill.value === "1"
        ? uiText("短间隔插值，长间隔与片尾保持上次拟合。首个有效帧前仅显示原片。")
        : uiText("网格保持至下次拟合。首个有效帧前仅显示原片。");
    drawTrack();
    show(current);
    const key = layout.value + "/" + fill.value;
    try {
      if (!cache.has(key)) {
        const { version } = await request(
          "/review?id=" + id + "&layout=" + layout.value + "&fill=" + fill.value +
            "&lang=" + (document.documentElement.lang === "en" ? "en" : "zh"),
          "",
        );
        const query = "id=" + id + "&version=" + version;
        if (active !== token) {
          if (!dialog.open) request("/review-cancel?" + query, "").catch(() => {});
          return;
        }
        pending = query;
        let status;
        while (active === token) {
          status = await request("/review-status?" + query);
          if (active !== token) return;
          if (status.done) break;
          $("movieState").textContent =
            uiText(status.message) + (status.total ? "   " + status.current + " / " + status.total : "");
          if (status.total) $("movieProgress").value = status.current / status.total;
          await sleep(190);
        }
        if (active !== token) return;
        pending = null;
        const response = await fetch("/review.mp4?" + query);
        if (!response.ok) throw Error(uiText("读取 MP4 失败，请重新生成"));
        const blob = await response.blob();
        if (active !== token) return;
        cache.set(key, { ...status, blob });
      }
      movie = cache.get(key);
      objectURL = URL.createObjectURL(movie.blob);
      $("saveMovie").disabled = false;
      const names = native ? [uiText("原生"), uiText("当前")] : movie.metrics.length === 1 ? [uiText("拟合")] : [uiText("初始"), uiText("拟合"), uiText("精修")];
      $("movieInfo").textContent =
        uiText("仅统计 ") +
        slots.size +
        uiText(" 个拟合帧　·　") +
        movie.metrics
          .map(
            ({ px, mm, shift }, i) =>
              names[i] +
              "  " +
              (native ? uiText("偏移 ") + (shift.reduce((a,b)=>a+b,0)/shift.length).toFixed(2) + " mm" :
                (px.reduce((a, b) => a + b, 0) / px.length).toFixed(2) + " px") +
              uiText("  /  穿插 ") +
              mm.filter((v) => v > 0.01).length +
              uiText(" 帧"),
          )
          .join("　　") +
        uiText("　·　插值、保持和对照精修不写入标注");
      drawTrack();
      show(current);
      player.onloadeddata = () => {
        if (active !== token) return;
        $("movieWait").hidden = true;
        $("moviePlay").disabled = false;
        $("movieSpeed").onchange();
        position(current);
      };
      player.onerror = () => {
        if (active === token && objectURL) failure(Error(uiText("浏览器无法播放 H.264，请导出 MP4 查看")));
      };
      player.src = objectURL;
    } catch (e) {
      if (active === token) failure(e);
    }
  }
  layout.onchange = fill.onchange = prepare;
  prepare();
}
