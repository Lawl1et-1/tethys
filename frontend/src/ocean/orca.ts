import { BufferAttribute, BufferGeometry, Vector3 } from "three";
import { fragment, type Kit } from "./whale";

/** One orca, seven metres long, nose at +x. The model is an adult male; uFin and uPaddle reshape it into females and young. */
const VERTEX = /* glsl */ `
  attribute float flip;
  uniform float uPhase, uPower, uTurn, uFlap, uSpread, uArch, uFin, uPaddle;
  varying vec3 vW, vN; varying vec2 vUv;
  float reach(float s) { float g = smoothstep(.34, 1.02, s); return g * g * .50; }
  float spine(float s) { return reach(s) * sin(uPhase - 2.7 * s) * uPower - .055 * uPower * (1. - smoothstep(0., .42, s)) * sin(uPhase - 1.1) - uArch * smoothstep(.4, 1., s) * .22; }
  mat2 rot(float a) { float c = cos(a), s = sin(a); return mat2(c, s, -s, c); }
  void main() {
    vec3 p = position, n = normal; float side = position.z < 0. ? -1. : 1., s0 = (3.5 - p.x) / 7.;
    // Back fin: tall and straight on a grown male, lower and curved backwards on the others.
    float h = max(p.y - .60, 0.) * smoothstep(.30, .33, s0) * (1. - smoothstep(.56, .62, s0)); p.y -= h * (1. - uFin); p.x -= h * h * .46 * max(1. - uFin, 0.);
    if (flip > 0.) {
      vec3 root = vec3(1.80, -.57, side * .53); float k = smoothstep(0., .30, flip); p -= root; p *= mix(1., uPaddle, k);
      float up = (.38 + uSpread * .35 + uFlap * .12 + flip * flip * .16 * sin(uPhase * .5 - 1.9)) * side * k;
      p.yz = rot(-up) * p.yz; n.yz = rot(-up) * n.yz; float sweep = (.16 + .08 * uFlap) * k; p.xy = rot(-sweep) * p.xy; n.xy = rot(-sweep) * n.xy; p += root;
    }
    float s = clamp((3.5 - p.x) / 7., 0., 1.04), e = .012, y = spine(s), a = atan((spine(s - e) - spine(s + e)) / (2. * e * 7.)) , fluke = smoothstep(.83, .93, s);
    vec2 q = rot(a) * vec2(0., p.y); p.x += q.x; p.y = q.y + y; n.xy = rot(a) * n.xy;
    if (fluke > 0.) { float d = .27 * uPower * cos(uPhase - 2.95) * fluke; vec2 c = vec2(3.5 - .85 * 7., spine(.85)); p.xy = c + rot(d) * (p.xy - c); n.xy = rot(d) * n.xy; p.y -= p.z * p.z * .10 * fluke * uPower * cos(uPhase - 2.6); }
    float b = uTurn * p.x * .11; p.z += uTurn * p.x * p.x * .055; n.xz = rot(-b) * n.xz;
    vec4 world = modelMatrix * vec4(p, 1.); vW = world.xyz; vN = normalize(mat3(modelMatrix) * n); vUv = uv; gl_Position = projectionMatrix * viewMatrix * world;
  }`;

const FRAGMENT = fragment("uniform sampler2D uColor, uNormal;", "vec3 skin = texture2D(uColor, vUv).rgb; skin = mix(vec3(.006, .007, .009) + skin * .55, skin * vec3(1.75, 1.16, .98), smoothstep(.06, .45, skin.g)); vec3 orm = vec3(1., .30, 0.); float ao = 1.;");
export const ORCA: Kit = { length: 7, vertex: VERTEX, fragment: FRAGMENT };

/** Who may swim in the pod: length, back fin, flippers, seconds per beat, and the place beside the male (ahead, aside, above) in metres. */
export const POD = [
  { size: 7.7, fin: 1.06, paddle: 1.06, beat: 2.5, at: new Vector3(0, 0, 0) },
  { size: 6.3, fin: 0.56, paddle: 0.84, beat: 2.15, at: new Vector3(6.4, -1.9, 0.5) },
  { size: 6.0, fin: 0.52, paddle: 0.82, beat: 2.1, at: new Vector3(-5.4, 1.6, 0.9) },
  { size: 3.5, fin: 0.46, paddle: 0.80, beat: 1.5, at: new Vector3(-4.7, 3.2, 2.0) },
  { size: 5.2, fin: 0.52, paddle: 0.82, beat: 1.9, at: new Vector3(-10.6, -1.0, -0.2) },
];

/** scripts/build_orca.py writes this file: two counts, then positions, texture places, triangles, directions and flipper weights. */
export function unpack(b: ArrayBuffer): BufferGeometry {
  const [n, m] = new Uint32Array(b, 0, 2), g = new BufferGeometry(), P = new Int16Array(b, 8, n * 3), U = new Uint16Array(b, 8 + n * 6, n * 2), I = new Uint16Array(b, 8 + n * 10, m), at = 8 + n * 10 + m * 2;
  g.setAttribute("position", new BufferAttribute(Float32Array.from(P, (x) => (x / 32767) * 4), 3)); g.setAttribute("uv", new BufferAttribute(U, 2, true)); g.setIndex(new BufferAttribute(I, 1));
  const N = new Int8Array(b, at, n * 3), pad = new Int8Array(n * 4); for (let i = 0; i < n; i++) { pad[i * 4] = N[i * 3]; pad[i * 4 + 1] = N[i * 3 + 1]; pad[i * 4 + 2] = N[i * 3 + 2]; }
  g.setAttribute("normal", new BufferAttribute(pad, 4, true)); g.setAttribute("flip", new BufferAttribute(Float32Array.from(new Uint8Array(b, at + n * 3, n), (x) => x / 255), 1)); return g;
}
