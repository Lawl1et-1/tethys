import { BufferAttribute, BufferGeometry, Mesh, ShaderMaterial, Vector3, type IUniform, type Texture } from "three";
import { COMMON } from "./shaders";

export const LENGTH = 14; // metres, nose at +X

/** The swimming body. The wave starts behind the ribs, grows towards the flukes and stops in a glide. */
const VERTEX = /* glsl */ `
  attribute float flip;
  uniform float uPhase, uPower, uTurn, uFlap, uSpread, uArch;
  varying vec3 vW, vN, vB, vR; varying vec2 vUv; varying float vFlip;
  float reach(float s) { float g = smoothstep(.30, 1.02, s); return g * g * 1.42; }
  float spine(float s) {
    float lift = reach(s) * sin(uPhase - 2.5 * s) * uPower;
    lift -= .13 * uPower * (1. - smoothstep(0., .42, s)) * sin(uPhase - 1.1);      // the head answers, a little
    return lift - uArch * smoothstep(.35, 1., s) * .55;
  }
  mat2 rot(float a) { float c = cos(a), s = sin(a); return mat2(c, s, -s, c); }
  void main() {
    vB = position; vR = normal; vec3 p = position, n = normal; float w = abs(flip), side = position.z < 0. ? -1. : 1.;
    // Flippers: they spread, sweep and bend late towards the tip.
    if (w > 0.) {
      vec3 root = vec3(2.55, -.86, side * 1.20); float k = smoothstep(.0, .36, w);
      p -= root;
      float up = (uSpread + uFlap * .17 + (w * w) * .24 * sin(uPhase * .5 - 1.9) * (.35 + uPower * .5)) * side * k;
      p.yz = rot(-up) * p.yz; n.yz = rot(-up) * n.yz;
      float sweep = (.42 + .12 * uFlap) * k; p.xy = rot(-sweep) * p.xy; n.xy = rot(-sweep) * n.xy;
      p += root;
    }
    float s = clamp((7. - p.x) / 14., 0., 1.04), e = .012;
    float y = spine(s), dy = (spine(s + e) - spine(s - e)) / (2. * e * 14.);
    float fluke = smoothstep(.865, .97, s);
    float a = atan(dy) - fluke * .34 * uPower * cos(uPhase - 2.75);                // flukes pitch behind the peduncle
    vec3 hinge = vec3(7. - .885 * 14., 0., 0.);
    float bodyAng = atan(dy);
    vec2 q = rot(-bodyAng) * vec2(0., p.y); p.x += q.x; p.y = q.y + y; n.xy = rot(-bodyAng) * n.xy;
    if (fluke > 0.) {
      float d = a - bodyAng; vec2 h = vec2(hinge.x, spine(.885)); p.xy = h + rot(-d * fluke) * (p.xy - h); n.xy = rot(-d) * n.xy;
      float tip = p.z * p.z * .055 * fluke; p.y -= tip * uPower * 1.3 * cos(uPhase - 2.4);
    }
    // Bend along a turn.
    float b = uTurn * (p.x - 1.) * .055; p.z += uTurn * (p.x - 1.) * (p.x - 1.) * .0275; p.xz = vec2(p.x, p.z); n.xz = rot(-b) * n.xz;
    vec4 world = modelMatrix * vec4(p, 1.);
    vW = world.xyz; vN = normalize(mat3(modelMatrix) * n); vUv = uv; vFlip = w;
    gl_Position = projectionMatrix * viewMatrix * world;
  }`;

/** Skin under water. Each animal brings its own colours; the light is the same for all. */
export const fragment = (inputs: string, skin: string) => /* glsl */ `
  ${COMMON}
  ${inputs}
  varying vec3 vW, vN; varying vec2 vUv;
  vec3 bumped(vec3 n, vec3 v) {
    vec3 m = texture2D(uNormal, vUv).xyz * 2. - 1.; m.xy *= 1.45;
    vec3 a = dFdx(vW), b = dFdy(vW); vec2 s = dFdx(vUv), t = dFdy(vUv);
    vec3 T = cross(b, n) * s.x + cross(n, a) * t.x, B = cross(b, n) * s.y + cross(n, a) * t.y;
    float k = inversesqrt(max(max(dot(T, T), dot(B, B)), 1e-12));
    return normalize(T * k * m.x + B * k * m.y + n * max(m.z, .2));
  }
  void main() {
    vec3 to = vW - cameraPosition; float dist = length(to); vec3 v = to / dist;
    vec3 n = normalize(vN); if (dot(n, v) > .25) n = -n;
    vec3 g = n; n = mix(bumped(n, v), g, smoothstep(14., 46., dist) * .8);
    ${skin}
    // Light that reaches this depth, coloured by the water above.
    float down = max(-vW.y, 0.); vec3 fall = exp(-BETA * down * vec3(.55, .75, .8)) * mix(vec3(1.), vec3(.03, .06, .10), uDepth);
    float web = beam(vW, .15 + dist * .045);
    float ndl = dot(n, uSun), lit = smoothstep(-.12, 1., ndl) * max(ndl * .8 + .2, 0.);
    float upward = smoothstep(.05, .65, g.y);
    vec3 sun = vec3(3.3, 3.0, 2.6) * fall * lit * mix(1., mix(.38, 1.55, clamp(web * .74 - .22, 0., 1.35)), upward);
    // The water glows from above and, faintly, from below.
    vec3 sky = vec3(.30, .66, .92) * fall * 1.7, bounce = vec3(.030, .125, .270) * mix(1., .16, uDepth);
    vec3 amb = mix(bounce, sky, smoothstep(-.75, 1., n.y)) * ao;
    vec3 col = skin * (sun * mix(ao, 1., .5) + amb * 1.25);
    // Wet sheen and a soft edge of water light.
    float f = pow(1. - max(dot(n, -v), 0.), 4.);
    vec3 h = normalize(uSun - v); float gl = mix(70., 16., orm.r), sp = pow(max(dot(n, h), 0.), gl) * (gl + 8.) * .0065;
    col += fall * vec3(.9, 1., 1.) * sp * smoothstep(0., .3, ndl) * mix(.6, 1.3, clamp(web * .5, 0., 1.));
    col += water(reflect(v, n)) * (f * .42 + .018) * ao;
    // Water between the lens and the skin.
    vec3 T = exp(-BETA * dist * .56 - pow(dist / 40., 4.)); col = col * T + water(v) * (1. - T * vec3(.98, 1., 1.));
    gl_FragColor = vec4(col, min(dist, 46.));
  }`;

const FRAGMENT = fragment(`uniform sampler2D uColor, uNormal, uOrm, uSkin; varying vec3 vB, vR; varying float vFlip;`, /* glsl */ `
    vec3 skin = min(texture2D(uColor, vUv).rgb, texture2D(uColor, vUv, 4.5).rgb * 1.35 + .012), orm = texture2D(uOrm, vUv).rgb; float ao = mix(.45, 1., orm.g);
    // Living skin is never even: cloudy patches, fine speckle and old scratches, fixed to the body.
    vec2 q = abs(vR.y) > .62 ? vB.xz : vB.xy; float near = 1. - smoothstep(10., 34., dist); vec2 mark = texture2D(uSkin, (q + vec2(7.2, 5.2)) / vec2(14.4, 10.4)).rg; float m = mark.r;
    skin *= 1. - .72 * smoothstep(.05, .45, vR.y) * smoothstep(.06, .2, skin.g) * (1. - step(.01, vFlip)); float pale = smoothstep(.10, .34, skin.g); skin = min(skin, vec3(.52)); skin *= mix(mix(.55, 1.75, smoothstep(.28, .72, m)), mix(.72, 1.12, m), pale);
    skin += vec3(.075, .085, .085) * near * mark.g * 2. * (1. - pale) + .004;`);

export interface Kit { length: number; vertex: string; fragment: string }
const HUMPBACK: Kit = { length: LENGTH, vertex: VERTEX, fragment: FRAGMENT };

/** Clouds (red) and old scratches (green) for the whole body. Drawn once, then only looked up. */
export const SKIN_F = /* glsl */ `
  ${COMMON} varying vec2 vUv;
  float mottle(vec2 p) { return noise(p * 1.1) * .36 + noise(p * 3.1 + 7.) * .30 + noise(p * 8.7 + 3.) * .20 + noise(p * 23.) * .14; }
  float scratch(vec2 p, float a) { float c = cos(a), s = sin(a); p = mat2(c, s, -s, c) * p; float l = abs(noise(vec2(p.x * .55, p.y * 6.5)) - .5), e = fwidth(p.y) * 5.; return (1. - smoothstep(.012, .045 + e, l)) * smoothstep(.56, .78, noise(p * vec2(1.1, 1.9) + 31.)) / (1. + e * 9.); }
  void main() { vec2 q = vUv * vec2(14.4, 10.4); gl_FragColor = vec4(mottle(q), .5 * (scratch(q, .25) + .8 * scratch(q + 9., -.5) + .7 * scratch(q + 4., 1.2)), 0., 1.); }`;

export const maps = (color: Texture, normal: Texture, orm: Texture, skin: Texture) => ({ uColor: { value: color }, uNormal: { value: normal }, uOrm: { value: orm }, uSkin: { value: skin } });
export type Swim = Record<"uPhase" | "uPower" | "uTurn" | "uFlap" | "uSpread" | "uArch", IUniform<number>>;

/** The file stores small integers. Turn them into metres once, so the shader can stay simple. */
export function prepare(mesh: Mesh): BufferGeometry {
  mesh.updateWorldMatrix(true, false);
  const g = mesh.geometry, out = new BufferGeometry(), pos = g.attributes.position, nor = g.attributes.normal, uv = g.attributes.uv, fl = g.attributes.uv1;
  const P = new Float32Array(pos.count * 3), N = new Float32Array(pos.count * 3), U = new Float32Array(pos.count * 2), F = new Float32Array(pos.count), v = new Vector3();
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i).applyMatrix4(mesh.matrixWorld).toArray(P, i * 3);
    v.fromBufferAttribute(nor, i).normalize().toArray(N, i * 3);
    U[i * 2] = uv.getX(i); U[i * 2 + 1] = uv.getY(i); F[i] = Math.abs(fl.getX(i));
  }
  out.setAttribute("position", new BufferAttribute(P, 3)); out.setAttribute("normal", new BufferAttribute(N, 3));
  out.setAttribute("uv", new BufferAttribute(U, 2)); out.setAttribute("flip", new BufferAttribute(F, 1)); out.setIndex(g.index);
  return out;
}

export class Whale {
  readonly mesh: Mesh<BufferGeometry, ShaderMaterial>; readonly u: Swim;
  private beats = Math.random() * 10; private power = 0.8; private turn = 0;
  constructor(g: BufferGeometry, own: Record<string, IUniform>, shared: Record<string, IUniform>, readonly size: number, private beat: number, kit = HUMPBACK) {
    this.u = { uPhase: { value: 0 }, uPower: { value: 0.8 }, uTurn: { value: 0 }, uFlap: { value: 0 }, uSpread: { value: 0.5 }, uArch: { value: 0 } };
    this.mesh = new Mesh(g, new ShaderMaterial({ uniforms: { ...shared, ...this.u, ...own }, vertexShader: kit.vertex, fragmentShader: kit.fragment }));
    this.u.uPhase.value = this.beats * 5; this.mesh.frustumCulled = false; this.mesh.visible = false; this.mesh.scale.setScalar(size / kit.length);
  }
  /** p: where, f: heading (unit), bend: how hard it turns. dt = 0 places it at once. */
  pose(t: number, dt: number, p: Vector3, f: Vector3, bend: number) {
    // Two or three strokes, then a glide.
    const cycle = this.beat * 4.6, c = ((t + this.beats * 3) % cycle) / cycle, go = smooth(0, 0.10, c) * (1 - smooth(0.60, 0.80, c));
    const want = 0.10 + 0.90 * go; this.power += (want - this.power) * (dt ? 1 - Math.exp(-dt * 0.8) : 1);
    this.u.uPhase.value += (dt * 2 * Math.PI) / this.beat * (0.45 + 0.55 * this.power); this.u.uPower.value = this.power;
    this.turn += (bend - this.turn) * (dt ? 1 - Math.exp(-dt * 0.5) : 1); this.u.uTurn.value = Math.max(-1, Math.min(1, this.turn));
    this.u.uFlap.value = Math.sin(t * 0.42 + this.beats) + 0.4 * Math.sin(t * 0.23 + 2 * this.beats);
    this.u.uSpread.value = 0.62 + 0.20 * (1 - this.power) + 0.10 * Math.sin(t * 0.19 + this.beats); this.u.uArch.value = 0.25 * (1 - this.power);
    const yaw = Math.atan2(-f.z, f.x), pitch = Math.asin(f.y), roll = -this.turn * 0.34 + 0.07 * Math.sin(t * 0.27 + this.beats) + 0.03 * Math.sin(this.u.uPhase.value * 0.5);
    this.mesh.position.copy(p); this.mesh.rotation.set(roll, yaw, pitch, "YZX"); this.mesh.updateMatrixWorld();
  }
}
const smooth = (a: number, b: number, x: number) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
