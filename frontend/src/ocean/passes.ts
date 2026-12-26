import { CatmullRomCurve3, Matrix4, PerspectiveCamera, Vector3 } from "three";

export type Kind = "far" | "medium" | "close" | "pair" | "pod";
export interface Pass { kind: Kind; curve: CatmullRomCurve3; length: number; speed: number; size: number; enter: number; leave: number; start: number }

/** The next kinds, in an order where nothing repeats and close passes stay events. */
const DECK: Kind[] = ["close", "pod", "far", "pair", "pod", "medium", "far", "pod", "close", "medium", "pod", "far", "pair", "pod", "medium"];
/** The pod is long: these places along it are checked, in metres from the male. */
const PLACES = [-13, -8, -3, 2, 6, 9.6];
const between = (a: number, b: number) => a + Math.random() * (b - a);

export class Director {
  private i = 0; private side = Math.random() < 0.5 ? 1 : -1; private m = new Matrix4(); private v = new Vector3(); private words = { x: -2, y: -2, roof: 1 }; ready = false;
  constructor(private cam: PerspectiveCamera, private home: Vector3) {}

  /** Where the words are on screen, from -1 to 1: left of x and below y. */
  clear(x: number, y: number, roof: number) { this.words = { x, y, roof }; }

  /** The orcas try many ways across and take the one that crosses the words least. */
  private pod(now: number, gap: number, form?: number): Pass {
    let best: Pass | undefined, least = Infinity;
    for (let i = 0; i < 48 && least > 0; i++) { const p = this.make(now, gap, "pod", form), c = this.crossing(p); if (c < least) { least = c; best = p; } }
    return best!;
  }
  private crossing(p: Pass) {
    let bad = 0; const w = this.words;
    for (let k = 0; k <= 44; k++) for (const o of PLACES) {
      const u = k / 44 + o / p.length; if (u < 0 || u > 1) continue; const q = p.curve.getPointAt(u);
      for (const [dy, dx] of [[-2.4, -3], [-2.4, 3], [o < -2 && o > -9 ? 4.6 : 2.9, 0]]) { this.v.set(q.x + dx, q.y + dy, q.z); if (this.v.distanceTo(this.cam.position) > 40) continue; this.v.applyMatrix4(this.m); if (Math.abs(this.v.x) > 1 || this.v.z > 1) continue; if (this.v.x < w.x && this.v.y < w.y) bad += 1; else if (this.v.y > w.roof) bad += 0.4; }
    }
    return bad;
  }

  /** now: scene time. gap: seconds of open water wanted before the whale is visible again. */
  next(now: number, gap: number, force?: Kind, form?: number): Pass {
    let kind = force ?? DECK[this.i++ % DECK.length]; if (kind === "pod" && !this.ready) kind = "medium"; if (Math.random() < 0.72) this.side *= -1;
    this.cam.updateMatrixWorld(); this.m.multiplyMatrices(this.cam.projectionMatrix, this.cam.matrixWorldInverse);
    return kind === "pod" ? this.pod(now, gap, form) : this.make(now, gap, kind, form);
  }
  private make(now: number, gap: number, kind: Kind, form?: number): Pass {
    if (kind === "pod" && Math.random() < 0.5) this.side *= -1; const s = this.side, pod = kind === "pod";
    const tan = Math.tan((this.cam.fov * Math.PI) / 360), half = (d: number) => tan * this.cam.aspect * d;
    const d = kind === "far" ? between(20, 25) : kind === "close" ? between(8.6, 10.5) : kind === "pair" ? between(15, 19) : pod ? between(13, 16.5) : between(13, 18);
    const y = kind === "far" ? between(2.5, 7.5) : kind === "close" ? between(1.5, 3.5) : pod ? between(2.2, 9) : between(1.8, 5.8);
    const rise = pod ? between(-1, 1) : between(-1.6, 1.6), slant = pod ? between(-0.12, 0.30) : between(-0.30, 0.42), arc = between(-3, 4);
    // Three shapes: straight across, out of the haze towards the camera, or away into the haze.
    const shape = form ?? (kind === "far" ? 0 : Math.random() * (kind === "close" ? 0.62 : 1));
    const h = half(d) + (pod ? 16 : 11), P = (x: number, dy: number, z: number) => new Vector3(this.home.x + s * x, this.home.y + dy, this.home.z - Math.max(z, 7.5));
    const pts = shape < 0.5 ? [P(-h * 1.35, y - rise, d + slant * h + arc), P(-h * 0.45, y - rise * .4, d + slant * h * .4), P(h * 0.45, y + rise * .4, d - slant * h * .3), P(h * 1.45, y + rise, d - slant * h * .5 + arc)]
      : shape < 0.8 ? [P(-half(62) * .55, y + 5, 74), P(-half(34) * .42, y + 2.4, 40), P(half(d) * .15, y, d + 2), P(h * 1.25, y - .6, d - 1.5)]
        : [P(-h * 1.3, y - .8, d - 1.5), P(-half(d) * .15, y, d + 2), P(half(34) * .45, y + 2, 40), P(half(66) * .6, y + 4.5, 78)];
    const curve = new CatmullRomCurve3(pts, false, "centripetal"), length = curve.getLength(), size = pod ? 7.7 : kind === "pair" ? 13.6 : between(12.2, 14.4);
    const speed = pod ? between(2.4, 2.8) : kind === "far" ? between(1.9, 2.4) : kind === "close" ? between(1.35, 1.6) : between(1.6, 2.0);
    // When is it really in sight? Inside the frame, and not yet lost in the haze.
    let enter = -1, leave = 0; const parts = pod ? [-13.5, ...PLACES] : [-0.45 * size, 0, 0.45 * size];
    for (let k = 0; k <= 240; k++) {
      const u = k / 240, p = curve.getPointAt(u), f = curve.getTangentAt(u); let seen = false;
      for (const o of parts) { this.v.copy(p).addScaledVector(f, o); const far = this.v.distanceTo(this.cam.position); this.v.applyMatrix4(this.m); if (Math.abs(this.v.x) < 1 && Math.abs(this.v.y) < 1.05 && this.v.z < 1 && far < 34) seen = true; }
      if (seen) { if (enter < 0) enter = (u * length) / speed; leave = (u * length) / speed; }
    }
    return { kind, curve, length, speed, size, enter, leave, start: now + gap - Math.max(enter, 0) };
  }
}
