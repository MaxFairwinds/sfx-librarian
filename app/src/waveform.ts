// Canvas waveform: draws precomputed peaks and a playhead; a click seeks.
export class Waveform {
  peaks: number[] = [];
  duration = 0;
  time = 0;
  /** Stretches (from, to, in seconds) marked as having something unwanted in them. */
  shade: [number, number][] = [];
  onSeek: (t: number) => void = () => {};
  private ctx: CanvasRenderingContext2D;
  private drawn: unknown[] = [];

  constructor(private canvas: HTMLCanvasElement) {
    this.ctx = canvas.getContext("2d")!;
    new ResizeObserver(() => this.draw()).observe(canvas);
    canvas.addEventListener("mousedown", (e) => {
      if (e.button !== 0 || !this.duration) return;
      e.preventDefault();
      const b = canvas.getBoundingClientRect();
      this.onSeek(Math.max(0, Math.min(1, (e.clientX - b.left) / b.width)) * this.duration);
    });
  }

  set(peaks: number[], duration: number) {
    this.peaks = peaks; this.duration = duration; this.time = 0; this.shade = [];
    this.draw();
  }

  draw() {
    const { canvas, ctx } = this;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    // Asked for on every frame: nothing is painted again unless what it shows has changed.
    const now = [this.peaks, this.duration, this.time, this.shade, w, h, dpr];
    if (now.every((v, i) => v === this.drawn[i])) return;
    this.drawn = now;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const css = getComputedStyle(canvas);
    const colWave = css.getPropertyValue("--wave").trim(), colPlayed = css.getPropertyValue("--accent").trim();
    if (this.duration) {
      ctx.fillStyle = css.getPropertyValue("--shade").trim();
      for (const [a, b] of this.shade) ctx.fillRect(a / this.duration * w, 0, (b - a) / this.duration * w, h);
    }
    const mid = h / 2;
    const n = this.peaks.length;
    if (n) {
      const playedX = this.duration ? this.time / this.duration * w : 0;
      for (let x = 0; x < w; x++) {
        // max of the peaks that fall into this pixel column
        const a = Math.floor(x / w * n), b = Math.max(a + 1, Math.floor((x + 1) / w * n));
        let v = 0;
        for (let i = a; i < b && i < n; i++) if (this.peaks[i] > v) v = this.peaks[i];
        const bar = Math.max(0.5, v * (mid - 2));
        ctx.fillStyle = x < playedX ? colPlayed : colWave;
        ctx.fillRect(x, mid - bar, 1, bar * 2);
      }
    }
    if (this.duration) {
      ctx.fillStyle = css.getPropertyValue("--cursor").trim();
      ctx.fillRect(Math.round(this.time / this.duration * w), 0, 1, h);
    }
  }
}
