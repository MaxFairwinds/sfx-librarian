// Canvas waveform: draws precomputed peaks, a playhead and one selectable region.
export interface Region { start: number; end: number }

export class Waveform {
  peaks: number[] = [];
  duration = 0;
  time = 0;
  region: Region | null = null;
  onSeek: (t: number) => void = () => {};
  onRegion: (r: Region | null, final: boolean) => void = () => {};
  private ctx: CanvasRenderingContext2D;
  private dragFrom: number | null = null;
  private dragging = false;

  constructor(private canvas: HTMLCanvasElement) {
    this.ctx = canvas.getContext("2d")!;
    new ResizeObserver(() => this.draw()).observe(canvas);
    canvas.addEventListener("mousedown", (e) => this.down(e));
    window.addEventListener("mousemove", (e) => this.move(e));
    window.addEventListener("mouseup", (e) => this.up(e));
    canvas.addEventListener("dblclick", () => this.setRegion(null, true));
  }

  set(peaks: number[], duration: number) {
    this.peaks = peaks; this.duration = duration; this.time = 0; this.region = null;
    this.draw();
  }

  setRegion(r: Region | null, final: boolean) {
    this.region = r;
    this.onRegion(r, final);
    this.draw();
  }

  private timeAt(e: MouseEvent): number {
    const b = this.canvas.getBoundingClientRect();
    return Math.max(0, Math.min(1, (e.clientX - b.left) / b.width)) * this.duration;
  }

  private down(e: MouseEvent) {
    if (e.button !== 0 || !this.duration) return;
    this.dragFrom = this.timeAt(e);
    this.dragging = false;
  }

  private move(e: MouseEvent) {
    if (this.dragFrom === null) return;
    const t = this.timeAt(e);
    const px = Math.abs(t - this.dragFrom) / this.duration * this.canvas.getBoundingClientRect().width;
    if (!this.dragging && px < 4) return;
    this.dragging = true;
    this.setRegion({ start: Math.min(t, this.dragFrom), end: Math.max(t, this.dragFrom) }, false);
  }

  private up(e: MouseEvent) {
    if (this.dragFrom === null) return;
    const from = this.dragFrom;
    this.dragFrom = null;
    if (this.dragging) {
      this.dragging = false;
      this.onRegion(this.region, true);
      if (this.region) this.onSeek(this.region.start);
    } else {
      this.onSeek(from === 0 ? 0 : this.timeAt(e));
    }
  }

  draw() {
    const { canvas, ctx } = this;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const css = getComputedStyle(canvas);
    const colWave = css.getPropertyValue("--wave").trim(), colPlayed = css.getPropertyValue("--accent").trim();
    const mid = h / 2;
    if (this.region && this.duration) {
      const x0 = this.region.start / this.duration * w, x1 = this.region.end / this.duration * w;
      ctx.fillStyle = css.getPropertyValue("--region").trim();
      ctx.fillRect(x0, 0, Math.max(1, x1 - x0), h);
    }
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
