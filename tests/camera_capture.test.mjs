import assert from "node:assert/strict";
import { test } from "node:test";

test("camera capture remains bounded, chronological and fresh while inference is busy", async t => {
  const elements = new Map();
  function element(id) {
    if (!elements.has(id)) elements.set(id, {
      dataset: {}, children: [], classList: { add() {}, remove() {} },
      addEventListener(name, callback) { this[name] = callback; }
    });
    return elements.get(id);
  }
  const settle = () => new Promise(resolve => setImmediate(resolve));
  const video = element("video");
  t.after(() => { if (video.srcObject) element("action").click(); });
  let nextFrame;
  Object.assign(video, {
    readyState: 4, videoWidth: 960, videoHeight: 640, pause() {}, async play() {},
    requestVideoFrameCallback(fn) { nextFrame = fn; return 1; },
    cancelVideoFrameCallback() { nextFrame = null; }
  });
  const canvas = {
    getContext: () => ({ drawImage() {} }),
    toBlob(callback) { callback(new Blob([String(video.currentTime)])); }
  };
  const track = { addEventListener() {}, stop() {} };
  const stream = { getVideoTracks: () => [track], getTracks: () => [track] };
  let wall = 0;
  t.mock.method(performance, "now", () => wall);
  const sent = [];
  t.mock.method(globalThis, "fetch", (_url, options) => new Promise(resolve => {
    sent.push({ options, reply: state => resolve({ ok: true, json: async () => ({ state }) }) });
  }));
  function install(target, name, value) {
    const old = Object.getOwnPropertyDescriptor(target, name);
    Object.defineProperty(target, name, { configurable: true, value });
    t.after(() => old ? Object.defineProperty(target, name, old) : delete target[name]);
  }
  install(globalThis, "document", { getElementById: element, createElement: () => canvas, addEventListener() {} });
  install(globalThis, "window", { addEventListener() {} });
  install(navigator, "mediaDevices", { getUserMedia: async () => stream });
  await import("../demo_web/app.js");
  const action = element("action");
  action.click();
  await settle();
  function capture(ms) {
    wall = ms;
    video.currentTime = ms / 1000;
    assert.ok(nextFrame, "the capture callback must be armed independently of the HTTP response");
    const cb = nextFrame;
    nextFrame = null;
    cb(wall, { mediaTime: video.currentTime });
  }

  for (const ms of [0, 100, 200, 300]) capture(ms);
  assert.equal(sent.length, 1);
  assert.equal(sent[0].options.headers["X-Eye-Captured-At"], "0");
  assert.equal(sent[0].options.headers["X-Eye-Glasses"], undefined);
  sent[0].reply("open");
  await settle();
  assert.equal(await sent[1].options.body.text(), "0.2");
  sent[1].reply("open");
  await settle();
  assert.equal(await sent[2].options.body.text(), "0.3");
  sent[2].reply("open");
  await settle();

  for (const ms of [400, 500, 600]) capture(ms);
  wall = 1101;
  sent[3].reply("closed");
  await settle();
  assert.equal(sent.length, 4, "discard queued snapshots older than 500 ms");
  assert.equal(element("eye-state").textContent, "인식 불가");

  capture(1200);
  capture(1300);
  action.click();
  assert.ok(sent[4].options.signal.aborted);
  action.click();
  await settle();
  capture(0);
  assert.equal(sent[5].options.headers["X-Eye-Glasses"], undefined);
  sent[5].reply("open");
  sent[4].reply("closed");
  await settle();
  assert.equal(sent.length, 6, "previous camera sessions cannot send their buffered frames");
  assert.equal(element("eye-state").textContent, "뜸");
});
