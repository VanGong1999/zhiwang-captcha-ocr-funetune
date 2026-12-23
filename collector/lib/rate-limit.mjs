export class SlidingWindowLimiter {
  constructor({ windowMs, max, minGapMs = 0 }) {
    this.windowMs = windowMs;
    this.max = max;
    this.minGapMs = minGapMs;
    this.times = [];
  }

  prune(now) {
    while (this.times.length && now - this.times[0] >= this.windowMs) this.times.shift();
  }

  waitMs(now) {
    this.prune(now);
    let wait = 0;
    if (this.times.length >= this.max) {
      wait = Math.max(wait, this.times[0] + this.windowMs - now);
    }
    if (this.times.length && this.minGapMs > 0) {
      wait = Math.max(wait, this.times[this.times.length - 1] + this.minGapMs - now);
    }
    return Math.max(0, wait);
  }

  tryAcquire(now) {
    if (this.waitMs(now) > 0) return false;
    this.times.push(now);
    return true;
  }
}
