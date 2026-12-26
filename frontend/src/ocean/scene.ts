import {
  AdditiveBlending, BackSide, BufferAttribute, BufferGeometry, Color, DirectionalLight, Group, HemisphereLight, Mesh, MeshStandardMaterial,
  PerspectiveCamera, Points, Scene, ShaderMaterial, SphereGeometry, SRGBColorSpace, Vector2, Vector3, WebGLRenderer, type Texture,
} from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/examples/jsm/libs/meshopt_decoder.module.js";
import type { OceanState } from "./state";

/** Water colour for a view direction. Used by the background and by the fog, so that a
    distant whale melts into exactly the water behind it. */
const WATER = /* glsl */ `
  uniform float uTime, uDepth, uDim;
  vec3 water(vec3 d) {
    float up = d.y * .5 + .5;
    vec3 c = mix(vec3(.0012, .0045, .010), vec3(.004, .021, .036), smoothstep(.16, .56, up));
    c = mix(c, vec3(.016, .078, .108), smoothstep(.50, .84, up));
    c += vec3(.035, .125, .15) * pow(max(0., dot(d, normalize(vec3(-.22, .90, -.40)))), 7.);
    return c * .86 * mix(1., .13, uDepth) * uDim;
  }`;

const NOISE = /* glsl */ `
  float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
  float noise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + 1.), f.x), f.y); }`;

const CAUSTICS = /* glsl */ `
  float caustic(vec2 p, float t) {
    float v = 1.;
    for (int i = 0; i < 3; i++) {
      float n = float(i);
      p += vec2(sin(p.y * 1.3 + t * (.55 + n * .13) + n * 2.), cos(p.x * 1.2 - t * (.48 + n * .11) + n)) * .62;
      v = min(v, abs(sin(p.x + n) * .5 + sin(p.y - n * 1.7) * .5));
    }
    return pow(1. - v, 9.);
  }`;

interface Whale {
  url: string; length: number; head: 1 | -1; // which end of the long axis the head is on
  path: (t: number) => Vector3; period: number; phase: number; beat: number;
}
interface Swimmer extends Whale { group: Group; phaseU: { value: number }; bendU: { value: number }; bank: number; yaw: number }

const wide = (t: number, rx: number, rz: number, cz: number, y: number) =>
  new Vector3(Math.sin(t) * rx, y + Math.sin(t * 2 + 0.6) * 1.5, cz + Math.cos(t) * rz);

const WHALES: Whale[] = [
  { url: "/ocean/humpback.glb", length: 13.5, head: 1, period: 150, phase: 0.915, beat: 5.6, path: (t) => wide(t, 30, 16, -34, 0.4) },
  { url: "/ocean/humpback.glb", length: 12, head: 1, period: 235, phase: 0.30, beat: 6.4, path: (t) => wide(-t, 44, 13, -62, 5.5) },
];

export interface Stats { fps: number; ms: number[]; ratio: number; frames: number }

export class OceanScene {
  readonly stats: Stats = { fps: 0, ms: [], ratio: 1, frames: 0 };
  private r: WebGLRenderer; private scene = new Scene(); private cam = new PerspectiveCamera(42, 1, 0.1, 220);
  private u = { uTime: { value: 0 }, uDepth: { value: 0 }, uDim: { value: 1 }, uCaustic: { value: 1 } };
  private sun = new DirectionalLight(0xbfeaf2, 3.2); private sky = new HemisphereLight(0x5fb3c4, 0x03101a, 0.85);
  private whales: Swimmer[] = []; private snow: Points;
  private raf = 0; private last = 0; private clock = 0; private speed = 1; private drawn = 0; private slow = 0; private seen = 0;
  private mouse = new Vector2(); private eye = new Vector2(); private want: OceanState; private maxRatio: number;
  private still: boolean; private stopped = false; private onSettle?: () => void;

  constructor(private canvas: HTMLCanvasElement, initial: OceanState, still: boolean) {
    this.want = initial; this.still = still;
    this.r = new WebGLRenderer({ canvas, antialias: true, alpha: false, powerPreference: "high-performance" });
    this.r.outputColorSpace = SRGBColorSpace;
    this.maxRatio = this.stats.ratio = Math.min(devicePixelRatio || 1, 1.5);
    this.u.uDepth.value = initial.depth; this.u.uDim.value = initial.scene === "home" ? 1 : 0.5;
    this.sun.position.set(-6, 26, -8);
    this.scene.add(this.sun, this.sky, this.water());
    this.snow = this.particles(); this.scene.add(this.snow);
    this.resize();
    addEventListener("resize", this.resize); addEventListener("pointermove", this.move, { passive: true });
    document.addEventListener("visibilitychange", this.wake);
  }

  async load() {
    const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
    const files = new Map<string, Promise<Group>>();
    for (const w of WHALES) {
      if (!files.has(w.url)) files.set(w.url, loader.loadAsync(w.url).then((g) => g.scene));
      const src = await files.get(w.url)!;
      if (this.stopped) return;
      this.whales.push(this.whale(w, src));
    }
    this.place(0); this.r.compile(this.scene, this.cam); this.wake();
  }

  set(s: OceanState) { this.want = s; this.wake(); }

  dispose() {
    this.stopped = true; cancelAnimationFrame(this.raf); this.raf = 0;
    removeEventListener("resize", this.resize); removeEventListener("pointermove", this.move); document.removeEventListener("visibilitychange", this.wake);
    this.scene.traverse((o) => {
      const m = o as Mesh; m.geometry?.dispose();
      const mat = m.material as MeshStandardMaterial | undefined;
      if (mat) { for (const v of Object.values(mat)) if ((v as Texture)?.isTexture) (v as Texture).dispose(); mat.dispose(); }
    });
    this.r.dispose();
  }

  /** One frame on demand, for the still picture and for tests. */
  render(at?: number) { if (at !== undefined) { this.clock = at; this.u.uTime.value = at; this.place(0); } this.r.render(this.scene, this.cam); }

  // -- pieces ---------------------------------------------------------------
  private water() {
    const m = new ShaderMaterial({
      side: BackSide, depthWrite: false, uniforms: this.u,
      vertexShader: "varying vec3 vD; void main() { vD = position; gl_Position = projectionMatrix * mat4(mat3(modelViewMatrix)) * vec4(position, 1.); gl_Position.z = gl_Position.w * .9999; }",
      fragmentShader: `${WATER}${NOISE} varying vec3 vD;
        void main() {
          vec3 d = normalize(vD);
          vec3 c = water(d);
          // Shafts: noise stretched along lines that meet at the sun, far above the frame.
          vec2 s = vec2(-.30, 1.55), q = d.xy / max(.25, -d.z) - s;
          float a = atan(q.x, -q.y) * 9.;
          float ray = noise(vec2(a * 1.7 + uTime * .035, uTime * .05)) * noise(vec2(a * 4.3 - uTime * .05, uTime * .07 + 7.));
          float fall = smoothstep(2.35, .55, length(q)) * smoothstep(-.55, .5, d.y);
          c += vec3(.10, .30, .34) * pow(ray, 1.6) * fall * mix(1., .05, uDepth) * uDim * .62;
          c += (hash(gl_FragCoord.xy + fract(uTime)) - .5) / 420.; // hides banding in the dark
          gl_FragColor = vec4(max(c, 0.), 1.);
          #include <colorspace_fragment>
        }`,
    });
    const o = new Mesh(new SphereGeometry(1, 32, 24), m); o.frustumCulled = false; o.renderOrder = -1;
    return o;
  }

  private particles() {
    const n = 1100, p = new Float32Array(n * 3), k = new Float32Array(n);
    let s = 7; const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647); // the same snow each visit
    for (let i = 0; i < n; i++) { p[i * 3] = (rnd() - 0.5) * 46; p[i * 3 + 1] = (rnd() - 0.5) * 24; p[i * 3 + 2] = -2 - rnd() * 34; k[i] = rnd(); }
    const g = new BufferGeometry(); g.setAttribute("position", new BufferAttribute(p, 3)); g.setAttribute("k", new BufferAttribute(k, 1));
    const m = new ShaderMaterial({
      transparent: true, depthWrite: false, blending: AdditiveBlending, uniforms: { ...this.u, uPx: { value: 1 } },
      vertexShader: `attribute float k; uniform float uTime, uPx; varying float vA;
        void main() {
          vec3 q = position;
          q.y = mod(q.y + 12. - uTime * (.05 + k * .09), 24.) - 12.;
          q.x += sin(uTime * .11 + k * 40.) * .5; q.z += cos(uTime * .09 + k * 70.) * .4;
          vec4 v = modelViewMatrix * vec4(q, 1.); gl_Position = projectionMatrix * v;
          float z = -v.z;
          gl_PointSize = min(uPx * (10. + 26. * k * k) / z, uPx * 5.);
          vA = (.10 + .42 * k * k) * smoothstep(1.2, 4., z) * exp(-z * .055) * (.55 + .45 * smoothstep(-9., 9., q.y));
        }`,
      fragmentShader: `uniform float uDepth, uDim; varying float vA;
        void main() { float r = length(gl_PointCoord - .5) * 2.; float a = vA * smoothstep(1., .1, r);
          gl_FragColor = vec4(vec3(.62, .86, .90) * a * mix(1., .45, uDepth) * mix(.35, 1., uDim), 1.); }`,
    });
    const o = new Points(g, m); o.frustumCulled = false;
    return o;
  }

  /** Bake every part into one body space (head at +x, back up, length 1), then bend it in the vertex shader. */
  private whale(w: Whale, src: Group): Swimmer {
    const group = new Group(), inner = new Group(), phaseU = { value: 0 }, bendU = { value: 0 };
    src.updateMatrixWorld(true);
    const parts: Mesh[] = []; src.traverse((o) => { if ((o as Mesh).isMesh) parts.push(o as Mesh); });
    const lo = new Vector3(Infinity, Infinity, Infinity), hi = lo.clone().negate(), v = new Vector3();
    const baked = parts.map((m) => {
      const g = new BufferGeometry(), a = m.geometry.attributes, P = new Float32Array(a.position.count * 3), N = new Float32Array(a.position.count * 3);
      for (let i = 0; i < a.position.count; i++) {
        v.fromBufferAttribute(a.position, i).applyMatrix4(m.matrixWorld);
        // The files are long along z. Turn that into x.
        P[i * 3] = v.z * w.head; P[i * 3 + 1] = v.y; P[i * 3 + 2] = -v.x * w.head;
        lo.min(v.set(P[i * 3], P[i * 3 + 1], P[i * 3 + 2])); hi.max(v);
        v.fromBufferAttribute(a.normal, i).transformDirection(m.matrixWorld);
        N[i * 3] = v.z * w.head; N[i * 3 + 1] = v.y; N[i * 3 + 2] = -v.x * w.head;
      }
      g.setAttribute("position", new BufferAttribute(P, 3)); g.setAttribute("normal", new BufferAttribute(N, 3));
      if (a.uv) g.setAttribute("uv", a.uv);
      if (m.geometry.index) g.setIndex(m.geometry.index);
      return { g, m: (m.material as MeshStandardMaterial).clone() };
    });
    const L = hi.x - lo.x, mid = new Vector3((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, (lo.z + hi.z) / 2);
    for (const { g, m } of baked) {
      const P = g.attributes.position.array as Float32Array;
      for (let i = 0; i < P.length; i += 3) { P[i] = (P[i] - mid.x) / L; P[i + 1] = (P[i + 1] - mid.y) / L; P[i + 2] = (P[i + 2] - mid.z) / L; }
      m.roughness = 0.62; m.metalness = 0; m.roughnessMap = m.metalnessMap = null; m.color = new Color(1.25, 1.3, 1.35);
      m.onBeforeCompile = (s) => {
        Object.assign(s.uniforms, this.u, { uPhase: phaseU, uBend: bendU });
        s.vertexShader = s.vertexShader.replace("#include <common>", `#include <common>
          uniform float uPhase, uBend; varying vec3 vW; varying vec3 vUpN;
          // s runs from 0 at the snout to 1 at the flukes. The stroke grows toward the tail.
          float lift(float s) { s = max(s, 0.); float a = .006 + .098 * pow(s, 2.6); return a * sin(uPhase - s * 3.3) - .004 * sin(uPhase); }`)
          .replace("#include <beginnormal_vertex>", `#include <beginnormal_vertex>
          float s0 = clamp(.5 - position.x, 0., 1.), e = .01;
          float slope = -(lift(s0 + e) - lift(s0 - e)) / (2. * e), turn = -2. * uBend * (.5 - s0) * -1.;
          objectNormal = normalize(vec3(objectNormal.x - slope * objectNormal.y - turn * objectNormal.z, objectNormal.y + slope * objectNormal.x, objectNormal.z + turn * objectNormal.x));`)
          .replace("#include <begin_vertex>", `vec3 transformed = position;
          float s1 = clamp(.5 - position.x, 0., 1.);
          // Pectoral fins: whatever stands out from the body in its front half, hinged at the shoulder.
          float out1 = max(0., abs(position.z) - .095) * smoothstep(.62, .5, s1);
          transformed.y += out1 * (.17 * sin(uPhase * .5 + .8) + .05 * sin(uPhase - 1.2));
          transformed.x -= out1 * .10 * (.5 + .5 * sin(uPhase * .5 + 2.));
          transformed.y += lift(s1); transformed.z += uBend * (position.x * position.x - .06);`)
          .replace("#include <worldpos_vertex>", `#include <worldpos_vertex>
          vW = (modelMatrix * vec4(transformed, 1.)).xyz; vUpN = normalize(mat3(modelMatrix) * objectNormal);`);
        s.fragmentShader = s.fragmentShader.replace("#include <common>", `#include <common>
          ${WATER}${CAUSTICS} uniform float uCaustic; varying vec3 vW; varying vec3 vUpN;`)
          .replace("#include <emissivemap_fragment>", `#include <emissivemap_fragment>
          float top = smoothstep(.15, .95, normalize(vUpN).y);
          float net = caustic(vW.xz * 1.15 + vW.y * .3, uTime * .8);
          totalEmissiveRadiance += (diffuseColor.rgb * 1.5 + .07) * vec3(.50, .95, 1.) * net * top * uCaustic * mix(1.15, .0, uDepth);`)
          .replace("#include <opaque_fragment>", `
          vec3 eye = normalize(vW - cameraPosition); float dist = length(vW - cameraPosition);
          float rim = pow(1. - max(0., dot(normalize(normal), normalize(vViewPosition))), 3.);
          outgoingLight += vec3(.05, .15, .18) * rim * (.35 + .65 * top);
          outgoingLight *= mix(1., .30, uDepth) * mix(.55, 1., uDim);
          // Water takes red first, then everything.
          outgoingLight *= exp(-dist * vec3(.034, .012, .009));
          outgoingLight = mix(outgoingLight, water(eye), 1. - exp(-pow(dist * .0265, 1.7)));
          #include <opaque_fragment>`);
      };
      const mesh = new Mesh(g, m); mesh.frustumCulled = false; inner.add(mesh);
    }
    inner.scale.setScalar(w.length); group.add(inner); this.scene.add(group);
    return { ...w, group, phaseU, bendU, bank: 0, yaw: 0 };
  }

  // -- motion ---------------------------------------------------------------
  private place(dt: number) {
    for (const w of this.whales) {
      const at = (this.clock / w.period + w.phase) * Math.PI * 2, e = 0.012;
      const p = w.path(at), f = w.path(at + e).sub(w.path(at - e)).normalize(), g = w.path(at + 6 * e).sub(w.path(at + 4 * e)).normalize();
      const yaw = Math.atan2(-f.z, f.x), next = Math.atan2(-g.z, g.x), turn = Math.atan2(Math.sin(next - yaw), Math.cos(next - yaw));
      // A whale leans into a turn and bends along it.
      const lean = Math.max(-0.5, Math.min(0.5, turn * 6)); w.bank += (lean - w.bank) * (dt ? 1 - Math.exp(-dt * 0.6) : 1);
      w.group.position.copy(p); w.group.rotation.set(-w.bank, yaw, Math.asin(f.y) * 0.9, "YZX");
      w.bendU.value = -w.bank * 0.22;
      // Strokes come in slow bouts: a few beats, then a glide.
      const c = this.clock / w.beat; w.phaseU.value = (c + 0.32 * Math.sin(c * 0.9)) * Math.PI * 2;
    }
  }

  private move = (e: PointerEvent) => { this.mouse.set(e.clientX / innerWidth - 0.5, e.clientY / innerHeight - 0.5); };
  private resize = () => {
    const w = this.canvas.clientWidth || innerWidth, h = this.canvas.clientHeight || innerHeight;
    this.r.setPixelRatio(this.stats.ratio); this.r.setSize(w, h, false);
    this.cam.aspect = w / h; this.cam.fov = w < h ? 58 : 42; this.cam.updateProjectionMatrix();
    (this.snow.material as ShaderMaterial).uniforms.uPx.value = this.stats.ratio * h / 900 * 2.2;
    if (!this.raf) this.r.render(this.scene, this.cam);
  };

  /** Start the loop if something has to move. */
  private wake = () => {
    if (this.stopped || document.hidden) { cancelAnimationFrame(this.raf); this.raf = 0; return; }
    if (!this.raf) { this.last = 0; this.raf = requestAnimationFrame(this.tick); }
  };

  /** Resolves once the picture has come to rest. */
  settled() { return this.raf ? new Promise<void>((ok) => { this.onSettle = ok; }) : Promise.resolve(); }

  private tick = (now: number) => {
    this.raf = requestAnimationFrame(this.tick);
    const page = this.want.scene === "page", gap = now - (this.last || now - 16);
    if (page && this.last && gap < 1000 / 30 - 3) return; // 30 frames a second are enough behind text
    this.last = now;
    const dt = Math.min(gap / 1000, 0.1), goal = this.want.frozen || this.still ? 0 : page ? 0.6 : 1;
    this.speed += (goal - this.speed) * (this.still ? 1 : 1 - Math.exp(-dt * (this.want.frozen ? 10 : 3.2))); // a sound takes under two seconds, so stop quickly and wake slowly
    if (goal === 0 && this.speed < 0.012) this.speed = 0;
    this.clock += dt * this.speed; this.u.uTime.value = this.clock;
    const ease = this.still ? 1 : 1 - Math.exp(-dt * 1.5), dim = page ? 0.5 : 1;
    this.u.uDepth.value += (this.want.depth - this.u.uDepth.value) * ease; this.u.uDim.value += (dim - this.u.uDim.value) * ease;
    const d = this.u.uDepth.value; this.sun.intensity = 3.2 * (1 - 0.86 * d); this.sky.intensity = 0.85 * (1 - 0.5 * d);
    if (this.speed > 0) this.eye.lerp(this.mouse, 1 - Math.exp(-dt * 1.4));
    this.cam.position.set(this.eye.x * 1.5, 0.3 - this.eye.y * 0.9 + Math.sin(this.clock * 0.13) * 0.18, 4);
    this.cam.lookAt(this.eye.x * 0.5, 0.6 - d * 0.9, -30);
    this.place(dt); this.r.render(this.scene, this.cam); this.watch(gap);
    const calm = Math.abs(this.want.depth - d) < 0.004 && Math.abs(dim - this.u.uDim.value) < 0.004;
    if (this.speed === 0 && calm) { cancelAnimationFrame(this.raf); this.raf = 0; this.onSettle?.(); this.onSettle = undefined; }
  };

  /** Lower the resolution when frames run late, and raise it again when there is room. */
  private watch(gap: number) {
    const s = this.stats; s.frames++;
    if (gap > 250) return; // a tab switch, not a slow frame
    s.ms.push(gap); if (s.ms.length > 600) s.ms.shift();
    this.seen += gap; this.drawn++;
    if (this.seen < 1500) return;
    const mean = this.seen / this.drawn, target = this.want.scene === "page" ? 1000 / 30 : 1000 / 60; s.fps = 1000 / mean; this.seen = this.drawn = 0;
    this.slow = mean > target * 1.18 ? this.slow + 1 : mean < target * 1.04 ? this.slow - 0.1 : this.slow;
    const step = this.slow >= 2 ? -0.25 : this.slow <= -2 ? 0.25 : 0;
    if (!step) return;
    const next = Math.max(0.6, Math.min(this.maxRatio, s.ratio + step)); this.slow = 0;
    if (step < 0) this.maxRatio = Math.max(0.6, next); // do not climb back into trouble
    if (next !== s.ratio) { s.ratio = next; this.resize(); }
  }
}
