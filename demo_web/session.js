// Only continuous observations from this camera session can earn a repetition.
const MAX_GAP_MS = 210;
const MAX_MASK_GAP_MS = 250;
const HOLD_MS = 2000;
const TARGET = 5;
const UNCERTAIN_LIMIT_MS = 260;

export class EyeSession {
  constructor() {
    this.count = 0;
    this.armed = false;
    this.pendingClosedAt = null;
    this.closedAt = null;
    this.skippedGapMs = 0;
    this.uncertainAt = null;
    this.longestHoldMs = null;
    this.lastTime = null;
    this.lastMasked = false;
    this.state = "unknown";
  }

  snapshot(event = null) {
    return {
      state: this.state,
      elapsedMs: this.closedAt === null ? 0 : (this.uncertainAt ?? this.lastTime) - this.closedAt - this.skippedGapMs,
      count: this.count,
      completed: this.count === TARGET,
      needsOpen: !this.armed && this.state === "closed",
      event
    };
  }

  endHold(timestampMs) {
    const observedMs = timestampMs - this.closedAt - this.skippedGapMs;
    this.longestHoldMs = Math.max(this.longestHoldMs ?? 0, observedMs);
    this.closedAt = null;
    this.skippedGapMs = 0;
  }

  update(state, timestampMs, uncertainClosed = false, masked = false) {
    if (this.count === TARGET) return this.snapshot();
    if (!Number.isFinite(timestampMs)) throw new TypeError("Invalid camera timestamp");
    if (!["open", "closed", "mixed", "unknown"].includes(state)) throw new TypeError("Invalid eye state");
    if (this.lastTime !== null && timestampMs < this.lastTime) return this.snapshot();
    if (timestampMs === this.lastTime && state !== "unknown") return this.snapshot();

    let event = null;
    const intervalMs = this.lastTime === null ? 0 : timestampMs - this.lastTime;
    const gap = intervalMs > MAX_GAP_MS;
    // Preserve an active masked hold across one brief missed observation.
    // Both surrounding frames must show both eyes closed. The gap earns no time.
    const maskGap = gap && intervalMs <= MAX_MASK_GAP_MS && masked && this.lastMasked &&
      this.state === "closed" && state === "closed" && this.closedAt !== null &&
      this.uncertainAt === null && this.skippedGapMs === 0;
    if (maskGap) this.skippedGapMs = intervalMs;
    if ((gap && !maskGap) || state === "unknown") {
      if (this.closedAt !== null || this.longestHoldMs !== null) event = "lost";
      this.armed = false;
      this.pendingClosedAt = null;
      this.closedAt = null;
      this.skippedGapMs = 0;
      this.uncertainAt = null;
      this.longestHoldMs = null;
    }
    this.lastTime = timestampMs;
    this.lastMasked = masked;
    // An ambiguous glasses observation can preserve an existing hold only
    // when confirmed bilateral closure returns promptly on the other side.
    const timely = this.uncertainAt === null || timestampMs - this.uncertainAt <= UNCERTAIN_LIMIT_MS;
    if (state === "mixed" && uncertainClosed && this.closedAt !== null && timely) {
      this.uncertainAt ??= timestampMs;
      return this.snapshot();
    }
    if (this.uncertainAt !== null) {
      if (state !== "closed" || !timely) this.endHold(this.uncertainAt);
      this.uncertainAt = null;
    }
    if (state === "closed" && this.armed && this.closedAt === null) {
      if (this.pendingClosedAt === null) {
        this.pendingClosedAt = timestampMs;
        return this.snapshot();
      }
      // Confirm consecutive bilateral observations, timing from the first one.
      this.closedAt = this.pendingClosedAt;
    }
    this.pendingClosedAt = null;
    this.state = state;
    if (state !== "closed" && this.closedAt !== null) {
      // The first eye to reopen ends the continuous bilateral hold.
      this.endHold(timestampMs);
    }
    if (state === "open") {
      if (this.longestHoldMs !== null) {
        // Media timestamps can differ from an exact boundary by a floating-point ulp.
        const heldMicroseconds = Math.round(this.longestHoldMs * 1000);
        if (heldMicroseconds >= HOLD_MS * 1000) {
          this.count++;
          event = this.count === TARGET ? "complete" : "success";
        } else {
          event = "short";
        }
      }
      this.longestHoldMs = null;
      this.armed = true;
    }
    return this.snapshot(event);
  }
}
