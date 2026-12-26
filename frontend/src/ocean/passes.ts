import { CatmullRomCurve3, Matrix4, PerspectiveCamera, Vector3 } from "three";

export type Kind = "far" | "medium" | "close" | "pair" | "pod";
export interface Pass { kind: Kind; curve: CatmullRomCurve3; length: number; speed: number; size: number; enter: number; leave: number; start: number }

/** The next kinds, in an order where nothing repeats and close passes stay events. */
const DECK: Kind[] = ["close", "pod", "far", "pair", "pod", "medium", "far", "pod", "close", "medium", "pod", "far", "pair", "pod", "medium"];
/** Animals are long: these places along them are checked, in metres from the middle, with their height above and below. */
const POD_PLACES = [-13, -8, -3, 2, 6, 9.6];
const reach = (kind: Kind, size: number): [number, number, number][] => kind === "pod"
  ? POD_PLACES.map((o) => [o, -2.4, o < -2 && o > -9 ? 4.6 : 2.9])
  : [-0.52, -0.3, 0, 0.25, 0.48].map((k) => [k * size, -0.14 * size, (kind === "pair" ? 0.26 : 0.12) * size]);
type Path = Omit<Pass, "enter" | "leave" | "start">;
const between = (a: number, b: number) => a + Math.random() * (b - a);

export class Director {
  private i = 0; private side = Math.random() < 0.5 ? 1 : -1; private m = new Matrix4(); private v = new Vector3(); private words = { x: -2, y: -2, roof: 1, floor: -2 }; ready = false;
  constructor(private cam: PerspectiveCamera, private home: Vector3) {}

  /** Where the words are on screen, from -1 to 1: left of x, between y and floor. The menu is above roof. */
  clear(x: number, y: number, roof: number, floor = -1) { this.words = { x, y, roof, floor }; }

  /** How much of a path hides behind the words. */
  private crossing(p: Path) {
    let bad = 0; const w = this.words, n = 80, pts = p.curve.getSpacedPoints(n), spots = reach(p.kind, p.size);
    for (let k = 0; k <= n; k += 2) for (const [o, low, high] of spots) {
      const i = Math.round(k + (o / p.length) * n); if (i < 0 || i > n) continue; const q = pts[i];
      for (const dy of [low, 0, high]) {
        this.v.set(q.x, q.y + dy, q.z); if (this.v.distanceTo(this.cam.position) > 44) continue; this.v.applyMatrix4(this.m);
        if (Math.abs(this.v.x) > 1.02 || this.v.z > 1) continue;
        if (this.v.x < w.x && this.v.y < w.y && this.v.y > w.floor) bad += 1; else if (this.v.y > w.roof) bad += 0.3;
      }
    }
    return bad;
  }

  /** now: scene time. gap: seconds of open water wanted before the animal is visible again. */
  next(now: number, gap: number, force?: Kind, form?: number): Pass {
    let kind = force ?? DECK[this.i++ % DECK.length]; if (kind === "pod" && !this.ready) kind = "medium"; if (Math.random() < 0.72) this.side *= -1;
    this.cam.updateMatrixWorld(); this.m.multiplyMatrices(this.cam.projectionMatrix, this.cam.matrixWorldInverse);
    // Many ways across are tried. The first that leaves the words alone is taken, or else the best one.
    let best: Path | undefined, least = Infinity;
    for (let i = 0; i < 70 && least > 0; i++) { const p = this.path(kind, form), c = this.crossing(p); if (c < least) { least = c; best = p; } }
    return this.timed(best!, now, gap);
  }
  /** One way across, whatever it hides. */
  make(now: number, gap: number, kind: Kind, form?: number): Pass { return this.timed(this.path(kind, form), now, gap); }
  private path(kind: Kind, form?: number): Path {
    if (Math.random() < 0.4) this.side *= -1; const s = this.side, pod = kind === "pod", w = this.words;
    const tan = Math.tan((this.cam.fov * Math.PI) / 360), half = (d: number) => tan * this.cam.aspect * d;
    const d = kind === "far" ? between(20, 25) : kind === "close" ? between(8.6, 10.5) : kind === "pair" ? between(15, 19) : pod ? between(13, 16.5) : between(13, 18);
    const y = kind === "far" ? between(-2, 10.5) : kind === "close" ? between(1.5, 3.8) : pod ? between(-1.5, 9.5) : between(-1.5, 8.5);
    const rise = pod ? between(-1, 1) : between(-1.6, 1.6), slant = pod ? between(-0.12, 0.30) : between(-0.30, 0.42), arc = between(-3, 4);
    // Three shapes: straight across, out of the haze towards the camera, or away into the haze.
    const shape = form ?? (kind === "far" ? 0 : Math.random() * (kind === "close" ? 0.62 : 1));
    const h = half(d) + (pod ? 16 : 11), P = (x: number, dy: number, z: number) => new Vector3(this.home.x + s * x, this.home.y + dy, this.home.z - Math.max(z, 7.5));
    const pts = shape < 0.5 ? [P(-h * 1.35, y - rise, d + slant * h + arc), P(-h * 0.45, y - rise * .4, d + slant * h * .4), P(h * 0.45, y + rise * .4, d - slant * h * .3), P(h * 1.45, y + rise, d - slant * h * .5 + arc)]
      : shape < 0.8 ? [P(-half(62) * .55, y + 5, 74), P(-half(34) * .42, y + 2.4, 40), P(half(d) * .15, y, d + 2), P(h * 1.25, y - .6, d - 1.5)]
        : [P(-h * 1.3, y - .8, d - 1.5), P(-half(d) * .15, y, d + 2), P(half(34) * .45, y + 2, 40), P(half(66) * .6, y + 4.5, 78)];
    // Beside the words: between the haze and the right edge, seen partly from the front or from behind.
    if (form === undefined && w.x > -1 && w.x < 0.75 && (kind === "close" || Math.random() < 0.6)) {
      const a = between(w.x + 0.12, 0.95), b = between(w.x + 0.25, 1), X = (k: number, dy: number, z: number) => new Vector3(this.home.x + k, this.home.y + dy, this.home.z - z);
      const near = d + (kind === "close" ? between(0.5, 3) : 0), e = half(near) + (pod ? 17 : 11.5);
      pts.splice(0, 4, X(half(74) * a, y + 5, 74), X(half(38) * b, y + 2.4, 38), X(half(near + 5) * between(0.72, 1), y + 0.4, near + 5), X(e, y - 0.6, near + between(-1, 2)));
      if (Math.random() < 0.5) pts.reverse();
    }
    const curve = new CatmullRomCurve3(pts, false, "centripetal"), length = curve.getLength(), size = pod ? 7.7 : kind === "pair" ? 13.6 : between(12.2, 14.4);
    const speed = pod ? between(2.4, 2.8) : kind === "far" ? between(1.9, 2.4) : kind === "close" ? between(1.35, 1.6) : between(1.6, 2.0);
    return { kind, curve, length, speed, size };
  }
  private timed(p: Path, now: number, gap: number): Pass {
    const { curve, length, speed, size } = p;
    // When is it really in sight? Inside the frame, and not yet lost in the haze.
    let enter = -1, leave = 0; const parts = p.kind === "pod" ? [-13.5, ...POD_PLACES] : [-0.45 * size, 0, 0.45 * size];
    for (let k = 0; k <= 240; k++) {
      const u = k / 240, at = curve.getPointAt(u), f = curve.getTangentAt(u); let seen = false;
      for (const o of parts) { this.v.copy(at).addScaledVector(f, o); const far = this.v.distanceTo(this.cam.position); this.v.applyMatrix4(this.m); if (Math.abs(this.v.x) < 1 && Math.abs(this.v.y) < 1.05 && this.v.z < 1 && far < 34) seen = true; }
      if (seen) { if (enter < 0) enter = (u * length) / speed; leave = (u * length) / speed; }
    }
    return { ...p, enter, leave, start: now + gap - Math.max(enter, 0) };
  }
}
