import {
  AdditiveBlending, BufferAttribute, BufferGeometry, Color, CustomBlending, HalfFloatType, LinearFilter, LinearMipmapLinearFilter, Mesh, NoBlending, MirroredRepeatWrapping, OneFactor, ZeroFactor,
  NoColorSpace, OrthographicCamera, PerspectiveCamera, PlaneGeometry, Points, RedFormat, RepeatWrapping, RGBAFormat, Scene, ShaderMaterial, SRGBColorSpace,
  Texture, Vector2, Vector3, WebGLRenderer, WebGLRenderTarget, type IUniform,
} from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/examples/jsm/libs/meshopt_decoder.module.js";
import { School } from "./fish";
import { Director, type Kind, type Pass } from "./passes";
import { COMMON, TILE, WAVES } from "./shaders";
import type { OceanState } from "./state";
import { ORCA, POD, unpack } from "./orca";
import { maps, prepare, SKIN_F, Whale } from "./whale";

const DEPTH = 13; // the diver hangs thirteen metres down
const FULL = /* glsl */ `varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }`;

/** Sunlight bent by the waves: a fine sheet of light is moved to where the rays land. Where the sheet folds, it is bright. */
const CAUSTIC_V = /* glsl */ `
  uniform float uTime; varying vec2 vA, vB; ${WAVES}
  void main() { vec2 p = position.xy * ${(TILE * 1.3).toFixed(2)}; vec3 w = waves(p, uTime); vec2 q = p - w.yz * 5.4; vA = p; vB = q;
    gl_Position = vec4(q / ${(TILE / 2).toFixed(1)}, 0., 1.); }`;
const CAUSTIC_F = /* glsl */ `
  varying vec2 vA, vB;
  void main() { float a = length(dFdx(vA)) * length(dFdy(vA)), b = length(dFdx(vB)) * length(dFdy(vB)); gl_FragColor = vec4(min(a / max(b, 1e-6), 9.) * .85, 0., 0., 1.); }`;
const WAVE_F = /* glsl */ `uniform float uTime; varying vec2 vUv; ${WAVES} void main() { gl_FragColor = vec4(waves(vUv * ${TILE.toFixed(1)}, uTime), 1.); }`;

/** Water in every direction and, above, the moving surface seen from below. */
const BACK_F = /* glsl */ `
  ${COMMON}
  uniform sampler2D uWaves; uniform mat4 uRay; varying vec2 vUv;
  vec3 slope(vec2 p, float l) { vec3 a = textureLod(uWaves, p / ${TILE.toFixed(1)}, l).xyz, b = textureLod(uWaves, p.yx / ${(TILE * 2.7).toFixed(1)} + .21, l * .7).xyz; return a * .8 + vec3(b.x, b.z, b.y) * .75; }
  void main() {
    vec4 h = uRay * vec4(vUv * 2. - 1., 1., 1.); vec3 d = normalize(h.xyz / h.w - cameraPosition), col = water(d);
    if (d.y > .015) {
      float t = -cameraPosition.y / d.y; vec3 p = cameraPosition + d * t;
      float l = clamp(log2(t * .045 / max(d.y, .06)) - 1.1, 0., 6.);
      vec3 w = slope(p.xz, l); vec3 n = normalize(vec3(-w.y, -1., -w.z) * vec3(1.25, 1., 1.25) * vec3(-1., 1., -1.));
      // Inside Snell's window the sky shows; outside it the surface mirrors the deep.
      float c = -dot(d, n), eta = 1.215, k = 1. - eta * eta * (1. - c * c), open = smoothstep(.0, .34, k);
      vec3 r = eta * d + (eta * c - sqrt(max(k, 0.))) * n; r = normalize(r);
      vec3 airSun = normalize(vec3(uSun.x * 1.30, uSun.y * .80, uSun.z * 1.30)); float s = max(dot(r, airSun), 0.);
      vec3 sky = vec3(.34, .68, .95) * (.55 + .5 * smoothstep(.0, .9, r.y)) + vec3(1., .97, .86) * (pow(s, 9.) * .9 + pow(s, 90.) * 6. + pow(s, 700.) * 26.);
      vec3 m = water(reflect(d, n)) * 1.15 + vec3(.003, .024, .070) * smoothstep(.02, .30, length(w.yz));
      float fres = pow(1. - clamp(c, 0., 1.), 5.);
      vec3 surf = mix(m, sky, open * (1. - fres * .85)); vec3 T = exp(-BETA * t * vec3(.62, .80, .85)); surf *= mix(vec3(.78, .82, .88), vec3(.05, .12, .2), uDepth);
      col = mix(col, surf + col * .35, T * smoothstep(.015, .16, d.y));
    }
    gl_FragColor = vec4(col, 46.);                                                            // alpha carries distance, for the light shafts
  }`;

/** Light shafts: walk along each line of sight and add the sunlight that the waves let through. */
const SHAFT_F = /* glsl */ `
  ${COMMON}
  uniform sampler2D uZ; uniform mat4 uRay; uniform vec3 uEye; uniform float uSteps, uFrame; varying vec2 vUv;
  void main() {
    vec4 a = uRay * vec4(vUv * 2. - 1., 1., 1.); vec3 d = normalize(a.xyz / a.w - uEye); float far = min(texture2D(uZ, vUv).a, 46.);
    if (d.y > .001) far = min(far, -uEye.y / d.y);
    float j = fract(52.9829189 * fract(dot(gl_FragCoord.xy + uFrame * 5.588238, vec2(.06711056, .00583715))));
    float sum = 0., total = 0.; const float N = 36.;
    for (float i = 0.; i < N; i++) {
      if (i >= uSteps) break;
      float u = (i + j) / uSteps, t = far * u * (.35 + .65 * u), dt = far / uSteps * (.35 + 1.3 * u); vec3 p = uEye + d * t;
      float down = max(-p.y, 0.), w = exp(-.052 * t - .066 * down) * dt; sum += pow(max(beam(p, .15 + t * .03), 0.), 1.45) * w; total += w;
    }
    float g = max(dot(d, uSun), 0.), phase = .10 + .50 * pow(g, 4.) + 1.0 * pow(g, 14.);
    gl_FragColor = vec4(max(sum - total * .55, 0.) * phase, total, 0., 1.);
  }`;

const FINAL_F = /* glsl */ `
  uniform sampler2D uImage, uShaft; uniform vec2 uTexel; uniform float uDim, uDepth, uFrame; varying vec2 vUv;
  float ign(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(.06711056, .00583715)))); }
  void main() {
    vec3 c = texture2D(uImage, vUv).rgb; float s = 0., w = 0.;
    for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) { float k = exp(-float(x * x + y * y) * .62); s += texture2D(uShaft, vUv + vec2(x, y) * 1.5 * uTexel).r * k; w += k; }
    c += vec3(.075, .240, .380) * (s / w) * .112 * mix(1., .12, uDepth);
    c *= mix(1.10, .93, clamp(uDim * 2. - 1., 0., 1.)); c = c * (2.51 * c + .03) / (c * (2.43 * c + .59) + .14);                       // film curve
    vec2 q = vUv - .5; c *= 1. - dot(q, q) * .42; c *= uDim;
    c = mix(c * 12.92, 1.055 * pow(max(c, vec3(0.)), vec3(1. / 2.4)) - .055, step(.0031308, c));
    vec2 f = gl_FragCoord.xy + 17. * mod(uFrame, 61.); vec3 r = vec3(ign(f), ign(f + 47.3), ign(f + 91.7)) + vec3(ign(f + 13.1), ign(f + 71.9), ign(f + 29.5)) - 1.;
    gl_FragColor = vec4(c + r * 1.35 / 255., 1.);                                             // dither: no colour steps
  }`;

const SNOW_V = /* glsl */ `
  ${COMMON}
  attribute vec4 seed; uniform vec3 uBox; uniform float uPx, uFocus, uSize, uGain; varying float vA, vSoft, vS; varying vec3 vC;
  void main() {
    vec3 p = position * uBox; float t = uTime;
    p += vec3(.10, -.018 - .03 * seed.x, .05) * t + .22 * vec3(sin(t * .31 * (.6 + seed.y) + seed.z * 40.), sin(t * .23 + seed.w * 50.), cos(t * .27 * (.6 + seed.x) + seed.y * 40.));
    vec3 o = cameraPosition + vec3(0., 0., -uBox.z * .5); p = mod(p - o + uBox * .5, uBox) - uBox * .5 + o;
    vec4 v = viewMatrix * vec4(p, 1.); float z = -v.z; gl_Position = projectionMatrix * v;
    float r = uSize * (.45 + 1.5 * seed.x * seed.x * seed.x), sharp = r / max(z, .1), blur = .0024 * abs(z - uFocus) / max(z, .15);
    float px = (sharp + blur) * uPx; gl_PointSize = clamp(px, 1.6, 90.); vSoft = clamp(blur / (sharp + blur), 0., 1.); vS = seed.w;
    float area = sharp / (sharp + blur); float L = beam(p, .6);
    vA = uGain * area * area * exp(-.06 * z) * smoothstep(.25, .9, z) * smoothstep(uBox.z, uBox.z * .8, z) * min(1., px / 1.6) * (.35 + .8 * L) * exp(-.03 * max(-p.y, 0.)) * mix(1., .22, uDepth);
    if (p.y > -.2 || z < .2) vA = 0.; vC = mix(vec3(.45, .85, 1.), vec3(.85, 1., .98), seed.y);
  }`;
const SNOW_F = /* glsl */ `
  varying float vA, vSoft, vS; varying vec3 vC;
  void main() {
    vec2 q = gl_PointCoord * 2. - 1.; float a = atan(q.y, q.x), r = length(q) * (1. + (1. - vSoft) * .28 * sin(a * 2. + vS * 40.) + (1. - vSoft) * .18 * sin(a * 5. + vS * 90.));
    float m = mix(exp(-r * r * 4.), smoothstep(1., .62, r) * (.75 + .35 * smoothstep(.3, .95, r)), vSoft * .85); if (r > 1. || vA < .0015) discard;
    gl_FragColor = vec4(vC * m * vA, 1.);
  }`;

export interface Stats { fps: number; ms: number[]; ratio: number; frames: number; level: number; kind: string; passes: { at: number; kind: string; gap: number }[] }
/** What gives way first when frames run late: particles and shaft samples. The canvas never goes below the page size. */
const LEVELS = [{ steps: 30, snow: 1, scale: 0.5 }, { steps: 22, snow: 0.7, scale: 0.5 }, { steps: 16, snow: 0.45, scale: 0.4 }, { steps: 11, snow: 0.3, scale: 0.33 }];

export class OceanScene {
  readonly stats: Stats = { fps: 0, ms: [], ratio: 1, frames: 0, level: 0, kind: "", passes: [] };
  private r: WebGLRenderer; private scene = new Scene(); private cam = new PerspectiveCamera(52, 1, 0.15, 160); private flat = new OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private sun = new Vector3(0.33, 0.70, -0.68).normalize();
  private u: Record<string, IUniform> = { uTime: { value: 0 }, uDepth: { value: 0 }, uDim: { value: 1 }, uSun: { value: this.sun }, uCaustic: { value: null }, uFrame: { value: 0 } };
  private caustic: WebGLRenderTarget; private skin: WebGLRenderTarget; private waves: WebGLRenderTarget; private image: WebGLRenderTarget; private shaft: WebGLRenderTarget;
  private quads: Record<"waves" | "back" | "shaft" | "final", Mesh<PlaneGeometry, ShaderMaterial>>; private sheet: Mesh<PlaneGeometry, ShaderMaterial>; private stage = new Scene();
  private snow: Points<BufferGeometry, ShaderMaterial>[] = []; private count: number[] = [];
  private mother?: Whale; private calf?: Whale; private director: Director; private school: School; private orcas: Whale[] = []; private count5 = 4; private bodies = POD.map(() => ({ on: false, at: new Vector3(), dir: new Vector3(1, 0, 0), size: 1, speed: 0, hunter: false })); private pass?: Pass; private base = new Vector3(0, -DEPTH, 0);
  private raf = 0; private last = 0; private clock = 0; private speed = 1; private drawn = 0; private slow = 0; private seen = 0; private warm = 0;
  private mouse = new Vector2(); private eye = new Vector2(); private want: OceanState; private maxRatio: number; private stopped = false; private onSettle?: () => void;

  constructor(private canvas: HTMLCanvasElement, initial: OceanState, private still: boolean, private files = `${import.meta.env.BASE_URL}ocean/`) {
    this.want = initial;
    this.r = new WebGLRenderer({ canvas, antialias: false, alpha: false, depth: false, stencil: false, powerPreference: "high-performance" });
    this.r.outputColorSpace = SRGBColorSpace; this.r.autoClear = false;
    this.maxRatio = this.stats.ratio = Math.max(1, Math.min(devicePixelRatio || 1, 1.5));
    this.u.uDepth.value = initial.depth; this.u.uDim.value = initial.scene === "home" ? 1 : 0.5;
    const tile = (n: number, one: boolean) => { const t = new WebGLRenderTarget(n, n, { type: HalfFloatType, format: one ? RedFormat : RGBAFormat, minFilter: LinearMipmapLinearFilter, magFilter: LinearFilter, generateMipmaps: true, depthBuffer: false }); t.texture.wrapS = t.texture.wrapT = RepeatWrapping; return t; };
    this.caustic = tile(512, true); this.waves = tile(256, false); this.waves.texture.anisotropy = 4; this.u.uCaustic.value = this.caustic.texture;
    this.image = new WebGLRenderTarget(4, 4, { type: HalfFloatType, samples: 4, resolveDepthBuffer: false });
    this.shaft = new WebGLRenderTarget(4, 4, { type: HalfFloatType, depthBuffer: false });
    this.skin = new WebGLRenderTarget(2048, 1024, { minFilter: LinearMipmapLinearFilter, magFilter: LinearFilter, generateMipmaps: true, depthBuffer: false }); this.skin.texture.wrapS = this.skin.texture.wrapT = MirroredRepeatWrapping; this.skin.texture.anisotropy = 4;
    const plane = new PlaneGeometry(2, 2), quad = (f: string, uniforms: Record<string, IUniform>) => { const m = new Mesh(plane, new ShaderMaterial({ vertexShader: FULL, fragmentShader: f, uniforms: { ...this.u, ...uniforms }, depthTest: false, depthWrite: false, blending: NoBlending })); m.frustumCulled = false; return m; };
    const ray = { value: this.cam.matrixWorld.clone() };
    this.quads = {
      waves: quad(WAVE_F, {}), back: quad(BACK_F, { uWaves: { value: this.waves.texture }, uRay: ray }),
      shaft: quad(SHAFT_F, { uZ: { value: this.image.texture }, uRay: ray, uEye: { value: this.cam.position }, uSteps: { value: LEVELS[0].steps } }),
      final: quad(FINAL_F, { uImage: { value: this.image.texture }, uShaft: { value: this.shaft.texture }, uTexel: { value: new Vector2() } }),
    };
    this.sheet = new Mesh(new PlaneGeometry(1, 1, 210, 210), new ShaderMaterial({ vertexShader: CAUSTIC_V, fragmentShader: CAUSTIC_F, uniforms: this.u, depthTest: false, depthWrite: false, blending: AdditiveBlending, transparent: true })); this.sheet.frustumCulled = false;
    const once = quad(SKIN_F, {}); this.one(once, this.skin); once.material.dispose();
    // Drawn after the whale and only where nothing hides it.
    const back = this.quads.back.material; back.vertexShader = FULL.replace("0., 1.)", "1., 1.)"); back.depthTest = true; this.quads.back.renderOrder = 1; this.scene.add(this.quads.back);
    for (const [n, box, size, gain, focus] of [[70, [5, 4, 4], 0.0022, 0.55, 9], [2200, [20, 13, 15], 0.0055, 0.85, 9], [4200, [54, 26, 40], 0.0110, 0.95, 12]] as [number, [number, number, number], number, number, number][]) this.addSnow(n, box, size, gain, focus);
    this.director = new Director(this.cam, this.base); this.school = new School(this.u, this.cam, this.base); this.scene.add(this.school.mesh);
    this.resize(); this.aim(0); addEventListener("resize", this.resize); document.addEventListener("visibilitychange", this.wake); if (!still) addEventListener("pointermove", this.move, { passive: true });
  }

  private addSnow(n: number, box: [number, number, number], size: number, gain: number, focus: number) {
    const g = new BufferGeometry(), p = new Float32Array(n * 3).map(() => Math.random()), s = new Float32Array(n * 4).map(() => Math.random());
    g.setAttribute("position", new BufferAttribute(p, 3)); g.setAttribute("seed", new BufferAttribute(s, 4));
    const m = new ShaderMaterial({ vertexShader: SNOW_V, fragmentShader: SNOW_F, uniforms: { ...this.u, uBox: { value: new Vector3(...box) }, uPx: { value: 1 }, uFocus: { value: focus }, uSize: { value: size }, uGain: { value: gain } }, transparent: true, depthWrite: false, blending: CustomBlending, blendSrc: OneFactor, blendDst: OneFactor, blendSrcAlpha: ZeroFactor, blendDstAlpha: OneFactor });
    const o = new Points(g, m); o.frustumCulled = false; this.snow.push(o); this.count.push(n); this.scene.add(o);
  }

  /** The water needs no files, so it starts at once. */
  async start() {
    this.school.mesh.visible = false; const s = new Scene(); s.add(this.quads.waves, this.quads.shaft, this.quads.final, this.sheet);
    await Promise.all([this.r.compileAsync(s, this.flat), this.r.compileAsync(this.scene, this.cam)]); if (this.stopped) return;
    this.draw(); if (!this.still) this.wake();
  }
  /** Then the animals: the whale first, the fish and the orcas after her. Each swims in from outside the picture. */
  async load() {
    const get = async (f: string) => { const b = await (await fetch(this.files + f)).blob(), t = new Texture(await createImageBitmap(b, { colorSpaceConversion: "none", premultiplyAlpha: "none" })); t.flipY = false; t.generateMipmaps = true; t.minFilter = LinearMipmapLinearFilter; t.anisotropy = 8; t.colorSpace = f.includes("color") ? SRGBColorSpace : NoColorSpace; t.needsUpdate = true; return t; };
    const [gltf, color, normal, orm] = await Promise.all([new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync(this.files + "whale.glb"), get("whale-color.webp"), get("whale-normal.webp"), get("whale-orm.webp")]);
    if (this.stopped) return;
    let mesh: Mesh | undefined; gltf.scene.updateMatrixWorld(true); gltf.scene.traverse((o) => { if ((o as Mesh).isMesh) mesh = o as Mesh; });
    const g = prepare(mesh!), look = maps(color, normal, orm, this.skin.texture);
    for (const t of [color, normal, orm]) { this.r.initTexture(t); await new Promise((ok) => setTimeout(ok, 30)); if (this.stopped) return; }
    this.mother = new Whale(g, look, this.u, 13.5, 5.4); this.calf = new Whale(g, look, this.u, 5.6, 3.4); const herd = new Scene(); herd.add(this.mother.mesh, this.calf.mesh);
    await this.r.compileAsync(herd, this.cam); if (this.stopped) return; this.mother.mesh.visible = this.calf.mesh.visible = false; this.scene.add(this.mother.mesh, this.calf.mesh);
    if (this.want.scene === "home") this.words(); this.begin(this.director.next(this.clock, 0.4, "medium"), 0);
    if (this.still) { const p = this.pass!; p.start = this.clock - p.enter - (p.leave - p.enter) * 0.5; this.place(0); this.draw(); this.wake(); return; }
    await this.orca(get); if (this.stopped) return;
    this.school.mesh.visible = true; await this.r.compileAsync(this.scene, this.cam);
  }
  /** The pod comes later, so its files never delay the first picture. */
  private async orca(get: (f: string) => Promise<Texture>) {
    const [b, color, normal] = await Promise.all([fetch(this.files + "orca.bin").then((r) => r.arrayBuffer()), get("orca-color.webp"), get("orca-normal.webp")]); if (this.stopped) return;
    const g = unpack(b), s = new Scene(); for (const t of [color, normal]) { this.r.initTexture(t); await new Promise((ok) => setTimeout(ok, 60)); if (this.stopped) return; }
    const pod = POD.map((o) => new Whale(g, { uColor: { value: color }, uNormal: { value: normal }, uFin: { value: o.fin }, uPaddle: { value: o.paddle } }, this.u, o.size, o.beat, ORCA));
    pod.forEach((o) => { o.mesh.visible = true; s.add(o.mesh); }); await this.r.compileAsync(s, this.cam); if (this.stopped) return;
    pod.forEach((o) => { o.mesh.visible = false; this.scene.add(o.mesh); }); this.orcas = pod; this.director.ready = true;
  }

  /** For tests and stills: show one kind of pass now, part of the way through. */
  show(kind: Kind, part = 0.45, shape?: number) { this.begin(this.director.next(this.clock, 0, kind, shape), 0); const p = this.pass!; p.start = this.clock - p.enter - (p.leave - p.enter) * part; this.place(0); this.draw(); }

  private begin(p: Pass, gap: number) { this.pass = p; if (p.kind === "pod") this.count5 = 3 + Math.floor(Math.random() * 3); else this.mother?.mesh.scale.setScalar(p.size / 14); this.stats.kind = p.kind; this.stats.passes.push({ at: this.clock, kind: p.kind, gap }); if (this.stats.passes.length > 60) this.stats.passes.shift(); }

  private tan = new Vector3(); private pos = new Vector3(); private ahead = new Vector3(); private side = new Vector3();
  private place(dt: number): void {
    const p = this.pass, m = this.mother, c = this.calf; if (!p || !m || !c) return;
    const t = this.clock - p.start;
    if (t > p.leave + 0.6) { const gap = 10.5 + Math.random() * 7; this.begin(this.director.next(this.clock, gap), gap); this.school.plan(this.clock, gap, this.pass!); return this.place(0); }
    if (p.kind === "pod") { m.mesh.visible = c.mesh.visible = false; return this.swimPod(p, t, dt); } this.orcas.forEach((o, i) => { o.mesh.visible = false; this.bodies[i].on = false; });
    const u = Math.max(0, Math.min(1, (t * p.speed) / p.length)), on = t > 0 && u < 1; m.mesh.visible = on; c.mesh.visible = on && p.kind === "pair"; this.bodies[0].on = on; this.bodies[1].on = c.mesh.visible; if (!on) return;
    p.curve.getPointAt(u, this.pos); p.curve.getTangentAt(u, this.tan); p.curve.getTangentAt(Math.min(1, u + 6 / p.length), this.ahead);
    const bend = Math.atan2(this.tan.x * this.ahead.z - this.tan.z * this.ahead.x, this.tan.x * this.ahead.x + this.tan.z * this.ahead.z) * 1.6;
    this.pos.y += 0.35 * Math.sin(t * 0.21); m.pose(this.clock, dt, this.pos, this.tan, bend); this.body(0, p.size, p.speed);
    if (c.mesh.visible) { this.side.set(-this.tan.z, 0, this.tan.x); this.pos.addScaledVector(this.side, 1.9 * Math.sign(this.side.z || 1)).addScaledVector(this.tan, -0.4 + 0.7 * Math.sin(t * 0.13)); this.pos.y += 2.3 + 0.35 * Math.sin(t * 0.37); c.pose(this.clock + 3, dt, this.pos, this.tan, bend); this.body(1, 5.8, p.speed); }
  }
  /** Three to five orcas around the male. Each keeps its place loosely, as real pods do. */
  private swimPod(p: Pass, t: number, dt: number) {
    this.orcas.forEach((o, i) => {
      const k = POD[i], w = i * 2.4, a = k.at, u = (t * p.speed + a.x + 0.7 * Math.sin(t * 0.19 + w)) / p.length, on = i < this.count5 && u > 0 && u < 1; o.mesh.visible = this.bodies[i].on = on; if (!on) return;
      p.curve.getPointAt(u, this.pos); p.curve.getTangentAt(u, this.tan); p.curve.getTangentAt(Math.min(1, u + 4 / p.length), this.ahead);
      const bend = Math.atan2(this.tan.x * this.ahead.z - this.tan.z * this.ahead.x, this.tan.x * this.ahead.x + this.tan.z * this.ahead.z) * 1.6;
      this.side.set(-this.tan.z, 0, this.tan.x).normalize(); this.pos.addScaledVector(this.side, a.y + 0.35 * Math.sin(t * 0.23 + w)); this.pos.y += a.z + 0.30 * Math.sin(t * 0.31 + w * 1.7);
      this.tan.y += 0.035 * Math.cos(t * 0.31 + w * 1.7); this.tan.normalize(); o.pose(this.clock + w, dt, this.pos, this.tan, bend); this.body(i, k.size, p.speed, true);
    });
  }
  private body(i: number, size: number, speed: number, hunter = false) { const b = this.bodies[i]; b.hunter = hunter; b.at.copy(this.pos); b.dir.copy(this.tan); b.size = size; b.speed = speed; }

  /** Measure where the words of the page are, so the fish can stay out of them. */
  private words() {
    let x = 0, y = innerHeight, z = 0, n = 0; const r = document.createRange();
    document.querySelectorAll("[data-clear] > *").forEach((e) => { r.selectNodeContents(e); const b = r.getBoundingClientRect(); if (b.width) { x = Math.max(x, b.right); y = Math.min(y, b.top); z = Math.max(z, b.bottom); n++; } });
    const nav = document.querySelector("nav")?.getBoundingClientRect().bottom ?? 0; if (n) { const box = [((x + 14) / innerWidth) * 2 - 1, 1 - ((y - 10) / innerHeight) * 2, 1 - ((nav + 4) / innerHeight) * 2] as const; this.school.clear(...box); this.director.clear(...box, 1 - ((z + 10) / innerHeight) * 2); } return n > 0;
  }
  private scan = 0; private open = false;

  /** A diver's camera: it hangs, breathes and corrects. */
  private aim(d: number) {
    const t = this.clock; this.cam.position.set(this.base.x + 0.55 * Math.sin(t * 0.071) + 0.18 * Math.sin(t * 0.23) + this.eye.x * 0.8, this.base.y + 0.28 * Math.sin(t * 0.11 + 1) + 0.09 * Math.sin(t * 0.41) - this.eye.y * 0.5, 0.35 * Math.sin(t * 0.053));
    const yaw = 0.030 * Math.sin(t * 0.063 + 0.6) + 0.007 * Math.sin(t * 0.29) - this.eye.x * 0.05, pitch = 0.262 - 0.17 * d + 0.016 * Math.sin(t * 0.083) + 0.005 * Math.sin(t * 0.37) - this.eye.y * 0.03;
    this.cam.rotation.set(pitch, yaw, 0.010 * Math.sin(t * 0.097) + 0.004 * Math.sin(t * 0.31), "YXZ"); this.cam.updateMatrixWorld();
    (this.quads.back.material.uniforms.uRay.value).multiplyMatrices(this.cam.matrixWorld, this.cam.projectionMatrixInverse);
  }

  private one(m: Mesh, to: WebGLRenderTarget | null, clear = false) { this.stage.clear(); this.stage.add(m); this.r.setRenderTarget(to); if (clear) { this.r.setClearColor(new Color(0), 0); this.r.clear(true, false, false); } this.r.render(this.stage, this.flat); }
  private draw() {
    this.u.uFrame.value = this.speed > 0 ? (this.u.uFrame.value + 1) % 64 : 0;
    this.one(this.quads.waves, this.waves); this.one(this.sheet, this.caustic, true);
    this.r.setRenderTarget(this.image); this.r.clear(true, true, false); this.r.render(this.scene, this.cam);
    this.one(this.quads.shaft, this.shaft); this.one(this.quads.final, null);
  }

  private move = (e: PointerEvent) => { this.mouse.set(e.clientX / innerWidth - 0.5, e.clientY / innerHeight - 0.5); };
  private resize = () => {
    const w = this.canvas.clientWidth || innerWidth, h = this.canvas.clientHeight || innerHeight, q = LEVELS[this.stats.level];
    this.r.setPixelRatio(this.stats.ratio); this.r.setSize(w, h, false); const W = this.canvas.width, H = this.canvas.height;
    const smooth = W * H > 1.7e6 || this.stats.level > 2 ? 2 : 4; if (this.image.samples !== smooth) { this.image.samples = smooth; this.image.dispose(); }
    this.image.setSize(W, H); this.shaft.setSize(Math.max(2, Math.round(W * q.scale)), Math.max(2, Math.round(H * q.scale)));
    (this.quads.final.material.uniforms.uTexel.value as Vector2).set(1 / this.shaft.width, 1 / this.shaft.height); this.quads.shaft.material.uniforms.uSteps.value = q.steps;
    this.cam.aspect = w / h; this.cam.fov = w < h ? 66 : 52; this.cam.updateProjectionMatrix();
    this.snow.forEach((s, i) => { s.material.uniforms.uPx.value = H / Math.tan((this.cam.fov * Math.PI) / 360); s.geometry.setDrawRange(0, Math.round(this.count[i] * q.snow)); });
    if (!this.raf) { this.aim(this.u.uDepth.value); this.draw(); }
  };

  set(s: OceanState) { this.want = s; this.wake(); }
  private wake = () => {
    if (this.stopped || document.hidden) { cancelAnimationFrame(this.raf); this.raf = 0; return; }
    if (!this.raf) { this.last = 0; this.raf = requestAnimationFrame(this.tick); }
  };
  /** Resolves once the picture has come to rest. */
  settled() { return this.raf ? new Promise<void>((ok) => { this.onSettle = ok; }) : Promise.resolve(); }

  /** Move by dt seconds and draw. Used by the loop and, with fixed steps, by the recorder. */
  step(dt: number) {
    const page = this.want.scene === "page"; this.clock += dt * this.speed; this.u.uTime.value = this.clock;
    const ease = this.still ? 1 : 1 - Math.exp(-dt * 1.5), dim = page ? 0.5 : 1;
    this.u.uDepth.value += (this.want.depth - this.u.uDepth.value) * ease; this.u.uDim.value += (dim - this.u.uDim.value) * ease;
    if (this.speed > 0) this.eye.lerp(this.mouse, 1 - Math.exp(-dt * 0.9));
    this.aim(this.u.uDepth.value); this.place(dt * this.speed);
    if (--this.scan < 0) { this.scan = 20; this.open = !page && scrollY < 30 && this.words(); }
    this.school.update(this.clock, dt, this.open && !page && scrollY < 30, this.bodies); this.draw();
  }

  private tick = (now: number) => {
    this.raf = requestAnimationFrame(this.tick);
    const page = this.want.scene === "page", gap = now - (this.last || now - 16);
    if (page && this.last && gap < 1000 / 30 - 3) return; // 30 frames a second are enough behind text
    this.last = now;
    const dt = Math.min(gap / 1000, 0.1), goal = this.want.frozen || this.still ? 0 : page ? 0.8 : 1;
    this.speed += (goal - this.speed) * (this.still ? 1 : 1 - Math.exp(-dt * (this.want.frozen ? 10 : 3.2)));
    if (goal === 0 && this.speed < 0.012) this.speed = 0;
    this.step(dt); this.watch(gap);
    const calm = Math.abs(this.want.depth - this.u.uDepth.value) < 0.004 && Math.abs((page ? 0.5 : 1) - this.u.uDim.value) < 0.004;
    if (this.speed === 0 && calm) { cancelAnimationFrame(this.raf); this.raf = 0; this.onSettle?.(); this.onSettle = undefined; }
  };

  /** Late frames cost particles and shaft samples first, then resolution, never below the page size. Good times bring them back. */
  private watch(gap: number) {
    const s = this.stats; s.frames++; if (gap > 250) return; // a tab switch, not a slow frame
    s.ms.push(gap); if (s.ms.length > 9000) s.ms.shift();
    this.seen += gap; this.drawn++; if (this.seen < 1500) return;
    const mean = this.seen / this.drawn, target = this.want.scene === "page" ? 1000 / 30 : 1000 / 60; s.fps = 1000 / mean; this.seen = this.drawn = 0;
    if (this.want.frozen || this.speed < 0.5) return;
    this.slow = mean > target * 1.15 ? Math.max(0, this.slow) + 1 : mean < target * 1.04 ? Math.min(0, this.slow) - 0.1 : this.slow * 0.8;
    if (this.slow >= 2) { this.slow = 0; if (s.level < LEVELS.length - 1) s.level++; else if (s.ratio > 1) s.ratio = Math.max(1, s.ratio - 0.25); else return; this.warm++; this.resize(); }
    else if (this.slow <= -2 * (1 + this.warm)) { this.slow = 0; if (s.ratio < this.maxRatio) s.ratio = Math.min(this.maxRatio, s.ratio + 0.25); else if (s.level > 0) s.level--; else return; this.resize(); }
  }

  dispose() {
    this.stopped = true; cancelAnimationFrame(this.raf); this.raf = 0; removeEventListener("resize", this.resize); document.removeEventListener("visibilitychange", this.wake); removeEventListener("pointermove", this.move);
    this.scene.traverse((o) => { const m = o as Mesh; if (m.geometry) { m.geometry.dispose(); for (const v of Object.values((m.material as ShaderMaterial).uniforms)) if ((v.value as Texture)?.isTexture) (v.value as Texture).dispose(); (m.material as ShaderMaterial).dispose(); } });
    for (const t of [this.caustic, this.skin, this.waves, this.image, this.shaft]) t.dispose(); this.sheet.geometry.dispose(); this.r.dispose(); this.r.forceContextLoss();
  }
}
