import assert from "node:assert/strict";
import { test } from "node:test";
import { EyeSession } from "../demo_web/session.js";

test("uncertain glasses frames preserve a hold when bilateral closure promptly returns", () => {
  const s = new EyeSession();
  s.update("open", 0);
  for (let t = 100; t <= 1300; t += 100) s.update("closed", t);
  assert.equal(s.update("mixed", 1400, true).elapsedMs, 1300);
  assert.equal(s.update("mixed", 1500, true).elapsedMs, 1300);
  assert.equal(s.update("closed", 1600).elapsedMs, 1500);
  for (let t = 1700; t <= 2100; t += 100) s.update("closed", t);
  assert.equal(s.update("open", 2200).count, 1);
});

test("uncertain glasses frames cannot extend a 1.9-second hold on reopening", () => {
  const s = new EyeSession();
  s.update("open", 0);
  for (let t = 100; t <= 1900; t += 100) s.update("closed", t);
  s.update("mixed", 2000, true);
  s.update("mixed", 2100, true);
  const result = s.update("open", 2200);
  assert.equal(result.event, "short");
  assert.equal(result.count, 0);
});

test("uncertain glasses frames never start a clock or bridge a prolonged wink", () => {
  const s = new EyeSession();
  s.update("open", 0);
  for (let t = 100; t <= 3100; t += 100) {
    assert.equal(s.update("mixed", t, true).elapsedMs, 0);
  }
  assert.equal(s.update("open", 3200).count, 0);
  for (let t = 3300; t <= 4400; t += 100) s.update("closed", t);
  for (let t = 4500; t <= 4800; t += 100) s.update("mixed", t, true);
  for (let t = 4900; t <= 6200; t += 100) s.update("closed", t);
  assert.equal(s.update("open", 6300).count, 0);
});

// Keep the observed frames continuous. The last timestamp belongs to reopening.
function exercise(session, start, duration, interval = 75) {
  session.update("open", start - 1);
  for (let dt = 0; dt < duration; dt += interval) session.update("closed", start + dt);
  return session.update("open", start + duration);
}

for (const ms of [300, 1000, 1800, 1999, 2000, 2200, 3000, 5000]) {
  test(`reopening after ${ms} ms`, () => {
    const result = exercise(new EyeSession(), 100, ms);
    assert.equal(result.count, Number(ms >= 2000));
    assert.equal(result.event, ms >= 2000 ? "success" : "short");
  });
}
test("wait for reopening and count it only once", () => {
  const s = new EyeSession();
  s.update("open", 0);
  let r;
  for (let t = 100; t <= 2300; t += 100) r = s.update("closed", t);
  assert.equal(r.elapsedMs, 2200);
  assert.equal(r.count, 0);
  assert.equal(s.update("open",2400).count, 1);
  assert.equal(s.update("open",2500).event, null);
});
test("loss, tracking gap or initial closed eyes cannot earn a success", () => {
  for (const reason of ["loss", "gap", "initial"]) {
    const s = new EyeSession();
    if (reason !== "initial") s.update("open", 1);
    for (let t=100; t<=2000; t+=100) s.update("closed", t);
    if (reason === "loss") assert.equal(s.update("unknown", 2050).event, "lost");
    for (let t=reason === "gap" ? 2400 : 2100; t<=5000; t+=100) s.update("closed", t);
    assert.equal(s.update("open",5100).count,0);
  }
});
test("five distinct successes complete exactly once and failures keep progress", () => {
  const s = new EyeSession();
  for (let i=0; i<5; ++i) {
    const base = i * 9000 + 100;
    const r = exercise(s, base, 2000);
    assert.equal(r.count,i+1);
    assert.equal(r.completed,i===4);
    assert.equal(r.event,i===4?'complete':'success');
    assert.equal(exercise(s, base+3000,300).count,i+1);
  }
  assert.equal(exercise(s, 50000,5000).event,null);
});
test("a two-second capture interval at a fractional media timestamp", () => {
  const s = new EyeSession();
  s.update("open", 0);
  for (let i=101; i<2000101; i+=100000) s.update("closed", i/1e6*1000);
  assert.equal(s.update("open", 2000101/1e6*1000).event, "success");
});

test("a sustained wink never starts the timer, including before both eyes close", () => {
  const s = new EyeSession();
  s.update("open", 0);
  for (let t = 100; t <= 3200; t += 100) {
    const r = s.update("mixed", t);
    assert.equal(r.elapsedMs, 0);
    assert.equal(r.count, 0);
  }
  assert.equal(s.update("closed", 3300).elapsedMs, 0);
  for (let t = 3400; t <= 5000; t += 100) s.update("closed", t);
  assert.equal(s.update("open", 5100).event, "short");
});

test("the first reopening stops the clock and both eyes must reopen to count", () => {
  for (const duration of [1800, 2000, 2200]) {
    const s = new EyeSession();
    s.update("open", 0);
    for (let t = 100; t < 100 + duration; t += 100) s.update("closed", t);
    for (let t = 100 + duration; t < 1000 + duration; t += 100) {
      assert.equal(s.update("mixed", t).count, 0);
    }
    assert.equal(s.update("open", 1000 + duration).count, Number(duration >= 2000));
    assert.equal(s.update("open", 1100 + duration).event, null);
  }
});

test("two short bilateral holds separated by a wink cannot add up to two seconds", () => {
  const s = new EyeSession();
  s.update("open", 0);
  for (let t = 100; t <= 1200; t += 100) s.update("closed", t);
  s.update("mixed", 1300);
  for (let t = 1400; t <= 2500; t += 100) s.update("closed", t);
  assert.equal(s.update("open", 2600).count, 0);
});

test("a lone bilateral prediction during a wink never shows a running timer", () => {
  const s = new EyeSession();
  s.update("open", 0);
  s.update("mixed", 100);
  assert.equal(s.update("closed", 200).state, "mixed");
  assert.equal(s.update("mixed", 300).elapsedMs, 0);
  assert.equal(s.update("open", 400).event, null);
  s.update("closed", 500);
  const confirmed = s.update("closed", 600);
  assert.equal(confirmed.state, "closed");
  assert.equal(confirmed.elapsedMs, 100);
});

test("losing the face or skipping observations while waiting for both eyes cancels the hold", () => {
  for (const loss of ["unknown", "gap"]) {
    const s = new EyeSession();
    s.update("open", 0);
    for (let t = 100; t <= 2200; t += 100) s.update("closed", t);
    s.update("mixed", 2300);
    if (loss === "unknown") s.update("unknown", 2390);
    assert.equal(s.update("open", loss === "unknown" ? 2450 : 2600).count, 0);
  }
});

test("one short gap between confirmed masked closures preserves the hold without adding time", () => {
  const session = new EyeSession();
  for (const duration of [1800, 2200, 3000, 3000, 3000, 3000, 3000]) {
    const start = (session.lastTime ?? 0) + 200;
    session.update("open", start - 100, false, true);
    for (const offset of [0, 100, 200, 300]) session.update("closed", start + offset, false, true);
    const resumed = session.update("closed", start + 533, false, true);
    assert.equal(resumed.elapsedMs, 300);
    for (let offset = 600; offset < duration; offset += 100) {
      session.update("closed", start + offset, false, true);
    }
    const previousCount = session.count;
    const reopened = session.update("open", start + duration, false, true);
    assert.equal(reopened.count, previousCount + Number(duration === 3000));
    assert.equal(reopened.completed, reopened.count === 5);
  }
});

test("mask gap grace requires an active hold and masked bilateral closure on both sides", () => {
  for (const [before, after, maskedBefore, maskedAfter, interval] of [
    ["closed", "closed", true, false, 233],
    ["closed", "closed", false, true, 233],
    ["closed", "mixed", true, true, 233],
    ["closed", "open", true, true, 233],
    ["closed", "unknown", true, true, 233],
    ["mixed", "closed", true, true, 233],
    ["closed", "closed", true, true, 251]
  ]) {
    const session = new EyeSession();
    session.update("open", 0, false, maskedBefore);
    session.update("closed", 100, false, maskedBefore);
    session.update(before, 200, false, maskedBefore);
    assert.equal(session.update(after, 200 + interval, false, maskedAfter).elapsedMs, 0);
  }
});

test("a second gap in the same masked hold cancels the repetition", () => {
  const session = new EyeSession();
  session.update("open", 0, false, true);
  session.update("closed", 100, false, true);
  session.update("closed", 200, false, true);
  assert.equal(session.update("closed", 433, false, true).elapsedMs, 100);
  assert.equal(session.update("closed", 666, false, true).event, "lost");
  for (let time = 766; time <= 3166; time += 100) session.update("closed", time, false, true);
  assert.equal(session.update("open", 3266, false, true).count, 0);
});
