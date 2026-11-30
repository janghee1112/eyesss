import { EyeSession } from "./session.js";

const get = id => document.getElementById(id);
const video = get("video");
const preview = get("preview");
const previewMessage = get("preview-message");
const action = get("action");
const stateLabel = get("eye-state");
const guide = get("guide");
const elapsed = get("elapsed");
const progress = get("timer-progress");
const cameraStatus = get("camera-status");
const segments = Array.from(get("count-track").children);
const canvas = document.createElement("canvas");
const ctx = canvas.getContext("2d", { alpha: false });

const FINISH_TEXT = "잠깐 화면에서 눈을 떼고 쉬어보세요.";
const WINDOW_MS = 3000;
const MAX_FRAME_AGE_MS = 500;
const MIN_SAMPLE_INTERVAL_MS = 75;
const MAX_QUEUED_FRAMES = 2;

let session = new EyeSession();
let sessionId = null;
let run = 0;
let mode = "idle";
let stream = null;
let controller = null;
let encoding = false;
const queuedFrames = [];
let frameRequest = null;
let watchdog = null;
let finishTimer = null;
let lastCaptured = -Infinity;
let lastUpdate = 0;
let lastFresh = 0;
let notice = "";
let noticeUntil = 0;
let previousCount = 0;

function updateText(node, text) {
  if (node.textContent !== text) node.textContent = text;
}

function showStatus(name, kind, message) {
  updateText(stateLabel, name);
  get("eye-indicator").dataset.state = kind;
  updateText(guide, message);
}

function showElapsed(ms) {
  updateText(elapsed, (Math.floor(ms / 10) / 100).toFixed(2));
  progress.value = Math.min(2000, ms);
}

function showCount(count) {
  previousCount = count;
  updateText(get("count"), count + " / 5");
  segments.forEach((segment, index) => segment.classList.toggle("done", index < count));
}

function stopCapture() {
  run++;
  if (frameRequest !== null) {
    if (video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(frameRequest);
    else cancelAnimationFrame(frameRequest);
  }
  frameRequest = null;
  if (controller) controller.abort();
  controller = null;
  queuedFrames.length = 0;
  encoding = false;
  clearInterval(watchdog);
  clearTimeout(finishTimer);
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null;
  video.pause();
  video.srcObject = null;
  preview.dataset.active = "false";
  previewMessage.hidden = false;
  cameraStatus.dataset.active = "false";
  updateText(cameraStatus, "꺼짐");
}

function stop(message = "다시 시작하면 성공 횟수는 0회부터 세어요.") {
  stopCapture();
  mode = "idle";
  showElapsed(0);
  showStatus("중단됨", "idle", message);
  updateText(previewMessage, "카메라가 꺼졌어요.");
  action.disabled = false;
  action.classList.remove("secondary");
  updateText(action, "다시 시작");
}

function completed() {
  stopCapture();
  mode = "finished";
  updateText(previewMessage, FINISH_TEXT);
  showStatus("휴식 완료", "complete", "눈 감기 동작을 5회 마쳤어요.");
  action.classList.remove("secondary");
  action.disabled = true;
  updateText(action, "완료");
  finishTimer = setTimeout(() => {
    updateText(previewMessage, "휴식을 마쳤어요.");
    action.disabled = false;
    updateText(action, "다시 시작");
  }, WINDOW_MS);
}

function display(result, reason = "") {
  showElapsed(result.elapsedMs);
  if (previousCount !== result.count) showCount(result.count);
  if (result.completed) {
    completed();
    return;
  }
  const now = performance.now();
  if (result.event === "success" || result.event === "short") {
    notice = result.event === "success" ? "1회 성공했어요." : "다음에는 2초 이상 감아 주세요.";
    noticeUntil = now + 1150;
  }
  if (result.state === "unknown") {
    noticeUntil = 0;
    showStatus("인식 불가", "unknown", reason || "얼굴과 양쪽 눈이 보이게 정면을 바라봐 주세요.");
  } else if (result.state === "mixed") {
    noticeUntil = 0;
    showStatus("한쪽 눈 감김", "mixed", "양쪽 눈이 함께 감긴 시간만 재요.");
  } else if (result.state === "closed") {
    let instruction = "눈을 감은 채 유지해 주세요.";
    if (result.needsOpen) instruction = "동작을 시작하려면 먼저 눈을 떠 주세요.";
    else if (result.elapsedMs >= 2000) instruction = "2초가 지났어요. 이제 눈을 떠 주세요.";
    showStatus("감음", "closed", instruction);
  } else {
    showStatus("뜸", "open", now < noticeUntil ? notice : "준비되면 눈을 감아 주세요.");
  }
}

function unknown(message) {
  display(session.update("unknown", lastUpdate), message);
}

function scheduleFrame(id) {
  if (id !== run || mode !== "active") return;
  if (video.requestVideoFrameCallback) {
    frameRequest = video.requestVideoFrameCallback((_, frame) => sample(id, frame.mediaTime * 1000));
  } else {
    frameRequest = requestAnimationFrame(() => sample(id, video.currentTime * 1000));
  }
}

function sample(id, capturedAt) {
  frameRequest = null;
  if (id !== run || mode !== "active") return;
  scheduleFrame(id);
  if (encoding || !Number.isFinite(capturedAt) || capturedAt - lastCaptured < MIN_SAMPLE_INTERVAL_MS ||
      video.readyState < 2 || !video.videoWidth) return;
  lastCaptured = capturedAt;
  const frame = { capturedAt, started: performance.now(), jpeg: null };
  try {
    const scale = Math.min(1, 960 / video.videoWidth, 720 / video.videoHeight);
    const w = Math.round(video.videoWidth * scale);
    const h = Math.round(video.videoHeight * scale);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    ctx.drawImage(video, 0, 0, w, h);
    // Keep recent snapshots under load. The session observes original camera
    // timestamps, including any gap caused by dropping an old snapshot.
    if (queuedFrames.length === MAX_QUEUED_FRAMES) queuedFrames.shift();
    queuedFrames.push(frame);
    encoding = true;
    canvas.toBlob(blob => {
      if (id !== run) return;
      encoding = false;
      if (!blob) {
        stop("영상을 분석할 수 없어요. 카메라를 다시 시작해 주세요.");
        return;
      }
      frame.jpeg = blob;
      sendNext(id);
    }, "image/jpeg", 0.87);
  } catch {
    stop("영상을 분석할 수 없어요. 카메라를 다시 시작해 주세요.");
  }
}

async function sendNext(id) {
  if (id !== run || mode !== "active" || controller || !queuedFrames[0]?.jpeg) return;
  const { capturedAt, started, jpeg } = queuedFrames.shift();
  if (performance.now() - started > MAX_FRAME_AGE_MS) {
    lastUpdate = capturedAt;
    unknown("영상 처리가 늦어졌어요. 다시 눈을 뜨고 정면을 봐 주세요.");
    sendNext(id);
    return;
  }
  const request = new AbortController();
  controller = request;
  const timeout = setTimeout(() => request.abort(), 2500);
  try {
    const response = await fetch("/api/frame", {
      method: "POST", headers: {
        "Content-Type": "image/jpeg",
        "X-Eye-Session": sessionId,
        "X-Eye-Captured-At": String(capturedAt / 1000),
      },
      body: jpeg, signal: request.signal,
      cache: "no-store"
    });
    if (!response.ok) throw new Error("server");
    const data = await response.json();
    if (id !== run || mode !== "active") return;
    lastUpdate = capturedAt;
    if (!["open", "closed", "mixed", "unknown"].includes(data.state)) throw new Error("response");
    if (performance.now() - started > MAX_FRAME_AGE_MS) {
      unknown("영상 처리가 늦어졌어요. 다시 눈을 뜨고 정면을 봐 주세요.");
    } else {
      lastFresh = performance.now();
      const result = session.update(data.state, capturedAt, data.uncertain_closed === true, data.masked === true);
      display(result, data.reason);
    }
  } catch (error) {
    if (id !== run) return;
    if (request.signal.aborted) {
      lastUpdate = capturedAt;
      unknown("영상 응답을 기다리고 있어요. 화면이 돌아오면 먼저 눈을 떠 주세요.");
    } else {
      stop("영상을 분석할 수 없어요. 로컬 서버를 확인하고 다시 시작해 주세요.");
    }
  } finally {
    clearTimeout(timeout);
    if (request === controller) controller = null;
    sendNext(id);
  }
}

function cameraError(error) {
  if (error.name === "NotAllowedError" || error.name === "SecurityError")
    return "카메라 접근 권한이 필요해요. 브라우저와 Mac의 카메라 권한을 확인하고 다시 시작해 주세요.";
  if (error.name === "NotFoundError") return "연결된 카메라가 없어요. 카메라를 확인해 주세요.";
  if (error.name === "NotReadableError") return "카메라를 열 수 없어요. 다른 앱에서 사용 중인지 확인해 주세요.";
  return "카메라를 시작하지 못했어요. 연결 상태를 확인하고 다시 시도해 주세요.";
}

async function start() {
  stopCapture();
  sessionId = crypto.randomUUID();
  const id = run;
  session = new EyeSession();
  lastCaptured = -Infinity;
  lastUpdate = 0;
  noticeUntil = 0;
  showCount(0);
  showElapsed(0);
  mode = "starting";
  updateText(previewMessage, "카메라를 연결하고 있어요.");
  showStatus("준비 중", "idle", "브라우저에서 카메라 사용을 허용해 주세요.");
  action.disabled = false;
  action.classList.add("secondary");
  updateText(action, "시작 취소");
  if (!navigator.mediaDevices?.getUserMedia) {
    stop("카메라를 지원하는 Safari나 Chrome에서 로컬 주소로 열어 주세요.");
    return;
  }
  try {
    const activeStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "user" }, width: { ideal: 960 }, height: { ideal: 720 }, frameRate: { ideal: 24 } },
      audio: false
    });
    if (id !== run) {
      activeStream.getTracks().forEach(track => track.stop());
      return;
    }
    stream = activeStream;
    const track = stream.getVideoTracks()[0];
    track.addEventListener("ended", () => {
      if (id === run) stop("카메라 연결이 끊겼어요. 카메라를 확인하고 다시 시작해 주세요.");
    }, { once: true });
    video.srcObject = stream;
    await video.play();
    if (id !== run) return;
    mode = "active";
    lastFresh = performance.now();
    cameraStatus.dataset.active = "true";
    updateText(cameraStatus, "사용 중");
    preview.dataset.active = "true";
    previewMessage.hidden = true;
    updateText(action, "휴식 중단");
    showStatus("확인 중", "unknown", "먼저 눈을 뜨고 정면을 바라봐 주세요.");
    watchdog = setInterval(() => {
      if (id === run && performance.now() - lastFresh > MAX_FRAME_AGE_MS)
        unknown("새 영상이 도착하지 않았어요. 연결을 확인하고 눈을 떠 주세요.");
    }, 250);
    scheduleFrame(id);
  } catch (error) {
    if (id === run) stop(cameraError(error));
  }
}

action.addEventListener("click", () => {
  if (mode === "active" || mode === "starting") stop();
  else start();
});
function stopHidden() {
  if (mode === "active" || mode === "starting")
    stop("화면을 떠나 카메라를 껐어요. 다시 시작할 수 있어요.");
}
document.addEventListener("visibilitychange", () => { if (document.hidden) stopHidden(); });
window.addEventListener("pagehide", stopHidden);
