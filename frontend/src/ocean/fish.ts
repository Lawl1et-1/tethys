import { CatmullRomCurve3, DoubleSide, Float32BufferAttribute, InstancedBufferAttribute, InstancedBufferGeometry, Mesh, PerspectiveCamera, ShaderMaterial, Vector3, Vector4, type IUniform } from "three";
import type { Pass } from "./passes";
import { COMMON } from "./shaders";

const COUNT = 640, STEP = 0.12;

/** One slim fish, a metre long, nose at +x: a lofted body, a forked tail and two small fins. */
function body() {
  const S = [-.40, -.33, -.20, -.04, .12, .26, .37, .45, .5], H = [.018, .028, .062, .094, .104, .092, .066, .036, .005], R = 6, p: number[] = [], n: number[] = [], i: number[] = [];
  S.forEach((x, k) => { for (let a = 0; a < R; a++) { const t = (a / R) * 2 * Math.PI, y = Math.cos(t), z = Math.sin(t); p.push(x, y * H[k] - .006, z * H[k] * .46); n.push(0, y * .46, z); } });
  for (let k = 0; k < S.length - 1; k++) for (let a = 0; a < R; a++) { const b = (a + 1) % R, q = k * R; i.push(q + a, q + R + a, q + b, q + b, q + R + a, q + R + b); }
  const fin = (...v: [number, number][]) => { const o = p.length / 3; for (const [x, y] of v) { p.push(x, y, 0); n.push(0, .1, 1); } for (let k = 1; k < v.length - 1; k++) i.push(o, o + k, o + k + 1); };
  fin([-.38, 0], [-.56, .105], [-.47, .012]); fin([-.38, 0], [-.47, -.012], [-.56, -.115]); fin([.06, .078], [-.02, .125], [-.08, .070]); fin([-.12, -.064], [-.19, -.094], [-.24, -.044]);
  return { p, n, i };
}

const VERTEX = /* glsl */ `
  ${COMMON}
  attribute vec4 home, kind; uniform vec3 uC0, uC1, uC2, uBox; uniform vec4 uHead[5], uTail[5]; uniform vec3 uGo[5]; uniform float uFear; uniform vec2 uCorner; uniform float uRoof, uShow, uSplit;
  varying vec3 vCol, vN, vP; varying float vSide, vBeam;
  /** Where fish i is, s seconds from now. The turn runs through the school: those at one side start it. */
  vec3 at(vec3 c, float s) {
    float t = uTime + s, lag = home.x * .17 + home.z * .11 + home.w * .10, q = t - lag;
    float a = q * .40 + 1.05 * sin(q * .173) + .55 * sin(q * .41 + 1.3);
    vec3 turn = vec3(2.0 * cos(a), .38 * sin(q * .31) + .16 * sin(q * .67), 1.5 * sin(a)) + vec3(.42 * cos(a * 2. + 1.), 0., .34 * sin(a * 2. + 1.));
    // The outline breathes: long and thin, then round. Now and then it parts in two and joins again.
    float w = .34 * sin(t * .19) + .16 * sin(t * .47 + home.x), e = 1. + w; vec3 o = home.xyz * uBox * (1. + .38 * sin(home.x * 3.1 + home.y * 4. + t * .23) * sin(home.z * 3.7 - home.y * 2. - t * .17) + .75 * pow(kind.y, 14.)); float k = .5 * t * .11; o.xz = mat2(cos(k), sin(k), -sin(k), cos(k)) * o.xz;
    o *= vec3(e, 1. / sqrt(e), 1. / sqrt(e)); o.y += .30 * sin(o.x * .9 + t * .5) + .16 * sin(o.z * 1.7 - t * .7);
    float half2 = smoothstep(-.22, .22, home.x + home.y * .5) * 2. - 1.; o += half2 * uSplit * vec3(1.25, .55, .35);
    o += .075 * vec3(sin(t * (1.1 + kind.x) + kind.y * 40.), sin(t * (.9 + kind.y) + kind.z * 40.), sin(t * (1. + kind.z) + kind.x * 40.));
    // Hunters near: the ball bursts, every fish at its own distance, and gathers again later.
    o *= 1. + uFear * (.35 + 1.15 * kind.z); vec3 p = c + turn + o;
    // Water makes room for a whale: the school opens around its body and closes behind the tail.
    for (int j = 0; j < 5; j++) { if (uHead[j].w <= 0.) continue;
      vec3 A = uHead[j].xyz + uGo[j] * s, B = uTail[j].xyz + uGo[j] * s, ab = B - A; float h = clamp(dot(p - A, ab) / dot(ab, ab), 0., 1.); vec3 r = p - (A + ab * h); float d = max(length(r), .05), R = mix(uHead[j].w, uTail[j].w, h);
      p += r / d * (pow(d * d * d + R * R * R, 1. / 3.) - d); }
    return p;
  }
  void main() {
    vec3 a = at(uC0, -${STEP}), c = at(uC1, 0.), b = at(uC2, ${STEP}), vel = b - a, acc = b - 2. * c + a; float len = mix(.18, .28, kind.w);
    vec4 e = viewMatrix * vec4(c, 1.); float z = max(-e.z, .1); vec2 sc = vec2(projectionMatrix[0][0], projectionMatrix[1][1]);
    // Keep clear of the words: a fish that would cross them is led above or beside them, and under the menu.
    vec2 q = e.xy * sc / z, m = len * sc / z; vec2 g = q - uCorner - m; float up = smoothstep(-.05, .05, g.y - g.x), out1 = max(g.x, g.y), add = .045 * log(1. + exp(min((.05 - out1) / .045, 40.)));
    q += add * 1.45 * vec2(1. - up, up); float over = q.y + m.y - uRoof; q.y -= .04 * log(1. + exp(min((over + .03) / .04, 40.)));
    bool bad = (q.x - m.x < uCorner.x && q.y - m.y < uCorner.y) || q.y + m.y > uRoof;
    c += vec3((q * z / sc) - e.xy, 0.) * mat3(viewMatrix);
    vec3 f = normalize(vel + vec3(1e-5, 0., 0.)); f = normalize(f * vec3(1., .75, 1.)); vec3 side = normalize(cross(f, vec3(0., 1., 0.))), top = cross(side, f);
    // Fish lean into a turn; the tilt is what makes a flank catch the sun.
    float roll = clamp(dot(acc, side) / (${(STEP * STEP).toFixed(4)}) * .85, -1.05, 1.05) + (kind.x - .5) * .34 + .16 * sin(uTime * (1.3 + kind.y) + kind.z * 50.); float cr = cos(roll), sr = sin(roll); vec3 T = top * cr + side * sr, Z = side * cr - top * sr;
    // The tail beats fast, harder in a turn; the wave grows from the nose to the fork.
    float speed = length(vel) / ${(STEP * 2).toFixed(2)}, x = position.x, beat = uTime * (19. + 9. * kind.y) + kind.z * 80. + x * 6.5, amp = (1. + .35 * uFear) * mix(.012, .105, pow(clamp(.5 - x, 0., 1.06), 1.7)) * clamp(.55 + speed * .35, .5, 1.25);
    vec3 l = position; l.z += amp * sin(beat); float bend = -amp * 6.5 * cos(beat) * .5; vec3 n = normalize(vec3(bend, normal.y, normal.z));
    float small = bad ? 0. : uShow; vec3 p = c + (f * l.x + T * l.y + Z * l.z) * len * small;
    vN = f * n.x + T * n.y + Z * n.z; vP = p; vSide = position.y; vBeam = beam(c, .6); vCol = vec3(kind.x, x, 0.);
    gl_Position = projectionMatrix * viewMatrix * vec4(p, 1.);
  }`;

const FRAGMENT = /* glsl */ `
  ${COMMON}
  varying vec3 vCol, vN, vP; varying float vSide, vBeam;
  void main() {
    vec3 to = vP - cameraPosition; float dist = length(to); vec3 v = to / dist, n = normalize(vN); if (dot(n, v) > 0.) n = -n;
    float down = max(-vP.y, 0.); vec3 fall = exp(-BETA * down * vec3(.55, .75, .8)) * mix(vec3(1.), vec3(.03, .06, .10), uDepth);
    // Dark back, silver flank, pale belly. Silver shows whatever water it faces.
    float back = smoothstep(.012, .046, vSide), belly = smoothstep(-.02, -.06, vSide); vec3 skin = mix(vec3(.30, .34, .35), vec3(.016, .028, .034), back) + belly * .10;
    float ndl = dot(n, uSun), lit = max(ndl * .75 + .25, 0.); vec3 sky = vec3(.30, .66, .92) * fall * 1.7, bounce = vec3(.030, .125, .270) * mix(1., .16, uDepth);
    vec3 col = skin * (vec3(3.3, 3., 2.6) * fall * lit * mix(.45, 1.25, clamp(vBeam * .6, 0., 1.)) + mix(bounce, sky, smoothstep(-.75, 1., n.y)));
    vec3 h = normalize(uSun - v); float s = max(dot(n, h), 0.), silver = 1. - back * .85;
    col = mix(col, water(reflect(v, n)) * 1.15, .34 * silver); col += fall * vec3(.95, 1., 1.) * silver * (pow(s, 14.) * .34 + pow(s, 70.) * 2.8) * (.5 + .7 * clamp(vBeam * .6, 0., 1.5));
    vec3 T = exp(-BETA * dist * .56 - pow(dist / 38., 4.)); gl_FragColor = vec4(col * T + water(v) * (1. - T), min(dist, 46.));
  }`;

interface Visit { from: Vector3; spot: Vector3; to: Vector3; start: number; come: number; go: number; away: number; drift: Vector3; path: CatmullRomCurve3; back: CatmullRomCurve3; meets: boolean }
const ease = (x: number) => { x = Math.max(0, Math.min(1, x)); return x * x * x * (x * (x * 6 - 15) + 10); };

export class School {
  readonly mesh: Mesh<InstancedBufferGeometry, ShaderMaterial>; readonly log: { at: number; until: number; meets: boolean }[] = [];
  private visit?: Visit; private skipped = true; private show = 0; private corner = { x: -2, y: -2 }; private v = new Vector3(); private free = true;
  constructor(shared: Record<string, IUniform>, private cam: PerspectiveCamera, private eye: Vector3) {
    const g = new InstancedBufferGeometry(), b = body(), home: number[] = [], kind: number[] = [], r = Math.random;
    g.setAttribute("position", new Float32BufferAttribute(b.p, 3)); g.setAttribute("normal", new Float32BufferAttribute(b.n, 3)); g.setIndex(b.i); g.instanceCount = COUNT;
    while (home.length < COUNT * 4) { const x = r() * 2 - 1, y = r() * 2 - 1, z = r() * 2 - 1, d = Math.hypot(x, y, z); if (d < 1 && r() < 1.05 - d * .92) { home.push(x, y, z, r()); kind.push(r(), r(), r(), r()); } }
    g.setAttribute("home", new InstancedBufferAttribute(new Float32Array(home), 4)); g.setAttribute("kind", new InstancedBufferAttribute(new Float32Array(kind), 4));
    const V = () => new Vector3(), W = () => new Vector4();
    this.mesh = new Mesh(g, new ShaderMaterial({ vertexShader: VERTEX, fragmentShader: FRAGMENT, side: DoubleSide, uniforms: { ...shared, uC0: { value: V() }, uC1: { value: V() }, uC2: { value: V() }, uBox: { value: new Vector3(2.9, 1.35, 2.0) }, uHead: { value: [W(), W(), W(), W(), W()] }, uTail: { value: [W(), W(), W(), W(), W()] }, uGo: { value: [V(), V(), V(), V(), V()] }, uFear: { value: 0 }, uCorner: { value: { x: -2, y: -2 } }, uRoof: { value: 1 }, uShow: { value: 0 }, uSplit: { value: 0 } } }));
    this.mesh.frustumCulled = false; this.mesh.visible = false;
  }

  /** Where the words are, in screen units (-1 to 1): everything left of x and below y belongs to them. */
  clear(x: number, y: number, roof: number) { this.corner = { x, y }; this.free = 1 - x > 0.75 || roof - y > 0.85; const u = this.mesh.material.uniforms; Object.assign(u.uCorner.value, this.corner); u.uRoof.value = roof; }

  private spot(x: number, y: number, d: number) { const t = Math.tan((this.cam.fov * Math.PI) / 360); return new Vector3(x * t * this.cam.aspect, y * t, -1).normalize().multiplyScalar(d).applyEuler(this.cam.rotation).add(this.eye); }

  /** The whale has just left. Let the school drift in, and sometimes wait for the next whale. */
  plan(now: number, gap: number, p: Pass, force = false) {
    if (!this.free || (this.visit && now < this.visit.away)) return; if (!force && !this.skipped && Math.random() < 0.4) { this.skipped = true; return; } this.skipped = false;
    const side = 1 - this.corner.x > 0.75, r = Math.random, x = side ? Math.max(this.corner.x + 0.42, 0.40 + r() * 0.16) : (r() - 0.5) * 0.7, y = side ? -0.02 + r() * 0.26 : this.corner.y + 0.42;
    let spot = this.spot(x, y, 15 + r() * 3.5), stay = now + Math.max(gap - 1.5, 9), meets = false;
    if (p.kind !== "close") for (let k = 12; k < 92; k++) { // does the next whale swim where the school may hang?
      const u = k / 100, q = p.curve.getPointAt(u), d = q.distanceTo(this.eye), n = this.v.copy(q).project(this.cam); if (d < 13.5 || d > 27 || n.x < this.corner.x + 0.28 || n.x > 0.66 || n.y < -0.35 || n.y > 0.6) continue;
      spot = q.clone(); stay = p.start + (u * p.length) / p.speed + 6; meets = true; break; }
    const far = (a: number, b: number) => this.spot(a, b, 50), sx = r() < 0.5 ? 0.1 : 0.55, from = far(sx, 0.16 + r() * 0.12), to = far(0.65 - sx, 0.14 + r() * 0.12), drift = new Vector3((r() - 0.5) * 0.10, 0.012, (r() - 0.5) * 0.10), end = spot.clone().addScaledVector(drift, stay - now - 10);
    const bow = (a: Vector3, b: Vector3, s: number) => new CatmullRomCurve3([a, a.clone().lerp(b, 0.5).add(new Vector3(s, 0.5, 0)), b]);
    this.visit = { from, spot, to, start: now - 2, come: now + 8, go: stay, away: stay + 13, drift, path: bow(from, spot, r() * 3), back: bow(end, to, r() * 3), meets }; this.log.push({ at: now, until: stay + 8, meets }); if (this.log.length > 60) this.log.shift();
  }

  private centre(t: number, out: Vector3) {
    const v = this.visit!; if (t < v.come) { v.path.getPoint(ease((t - v.start) / (v.come - v.start)), out); } else out.copy(v.spot);
    const d = Math.max(0, Math.min(t, v.go) - v.come), k = Math.min(d / 4, 1); out.addScaledVector(v.drift, d * k); if (t > v.go) { const u = ease((t - v.go) / (v.away - v.go)); out.lerp(v.back.getPoint(u, this.v), Math.min(1, u * 8)); }
    return out;
  }

  /** Move the school to time t. bodies: whales in the water, nose, tail and velocity. */
  update(t: number, dt: number, allowed: boolean, bodies: { on: boolean; at: Vector3; dir: Vector3; size: number; speed: number; hunter: boolean }[]) {
    const v = this.visit, u = this.mesh.material.uniforms, on = !!v && t > v.start && t < v.away; this.show += ((allowed ? 1 : 0) - this.show) * (1 - Math.exp(-dt * 5)); this.mesh.visible = on && this.show > 0.01; if (!this.mesh.visible) return;
    this.centre(t - STEP, u.uC0.value); this.centre(t, u.uC1.value); this.centre(t + STEP, u.uC2.value); u.uShow.value = this.show; const s = 0.5 + 0.5 * Math.sin(t * 0.26 + 0.6); u.uSplit.value = Math.pow(s, 5);
    let near = 99; for (const b of bodies) if (b.on && b.hunter) near = Math.min(near, this.v.copy(b.at).addScaledVector(b.dir, b.size * 0.8).distanceTo(u.uC1.value) - b.size * 0.3);
    const fear = Math.max(0, Math.min(1, (10 - near) / 6)), was = u.uFear.value; u.uFear.value += (fear - was) * (1 - Math.exp(-dt * (fear > was ? 1.7 : 0.33)));
    bodies.forEach((b, i) => { const k = (b.size / 13.5) * (b.hunter ? 1.75 : 1); u.uHead.value[i].set(b.at.x + b.dir.x * b.size * .36, b.at.y + b.dir.y * b.size * .36, b.at.z + b.dir.z * b.size * .36, b.on ? 2.9 * k : 0); u.uTail.value[i].set(b.at.x - b.dir.x * b.size * .42, b.at.y - b.dir.y * b.size * .42, b.at.z - b.dir.z * b.size * .42, 1.9 * k); u.uGo.value[i].copy(b.dir).multiplyScalar(b.speed); });
  }
}
