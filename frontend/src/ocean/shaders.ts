/** Everything the water, the whale and the drifting particles share. The surface is y = 0; units are metres. */
export const TILE = 22; // the waves repeat every 22 m, hidden by mixing two scales

/** Sum of 26 waves whose lengths fit the tile. Returns height and slope. */
const waves = (() => {
  let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const out: string[] = [];
  for (let i = 0; i < 26; i++) {
    const n = 1.3 + 17 * Math.pow(i / 25, 1.55), a = 0.55 + (rnd() - 0.5) * 2.5;
    let kx = Math.round(n * Math.cos(a)), ky = Math.round(n * Math.sin(a)); if (!kx && !ky) kx = 1;
    const k = (Math.hypot(kx, ky) * 2 * Math.PI) / TILE, w = Math.sqrt(9.8 * k) * 0.52, h = 0.062 / Math.pow(k, 1.22);
    out.push(`s=p.x*${((kx * 2 * Math.PI) / TILE).toFixed(5)}+p.y*${((ky * 2 * Math.PI) / TILE).toFixed(5)}-t*${w.toFixed(4)}+${(rnd() * 6.283).toFixed(3)};c=cos(s)*${h.toFixed(5)};r.x+=sin(s)*${h.toFixed(5)};r.y+=c*${((kx * 2 * Math.PI) / TILE).toFixed(5)};r.z+=c*${((ky * 2 * Math.PI) / TILE).toFixed(5)};`);
  }
  return out.join("\n");
})();
export const WAVES = /* glsl */ `vec3 waves(vec2 p, float t) { vec3 r = vec3(0.); float s, c;\n${waves}\nreturn r; }`;

export const COMMON = /* glsl */ `
  uniform float uTime, uDepth, uDim; uniform vec3 uSun; uniform sampler2D uCaustic;
  const vec3 BETA = vec3(.150, .050, .022);           // light lost per metre: red first, blue last
  float hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * .1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
  float noise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + 1.), f.x), f.y); }
  /** Colour of endless water in direction d: what a far object fades into. */
  vec3 water(vec3 d) {
    float e = d.y;
    vec3 c = mix(vec3(.0011, .0046, .0230), vec3(.0024, .0165, .0830), smoothstep(-.75, .02, e));
    c = mix(c, vec3(.0050, .0590, .2300), smoothstep(-.10, .46, e));
    c = mix(c, vec3(.026, .170, .430), smoothstep(.30, .85, e));
    float g = max(dot(d, uSun), 0.);
    c += vec3(.042, .175, .310) * (pow(g, 6.) * .28 + pow(g, 24.) * .70);
    return c * mix(vec3(.86, .86, .96), vec3(.05, .10, .17), uDepth);
  }
  /** Sunlight left after focusing by the waves, at point p. 1 is the average. */
  float beam(vec3 p, float soft) {
    float down = max(-p.y, 0.); vec2 q = p.xz + uSun.xz / uSun.y * down;
    float l = clamp(log2(1. + down * .32) + soft, 0., 7.);
    float a = textureLod(uCaustic, q / ${TILE.toFixed(1)}, l).r, b = textureLod(uCaustic, q.yx / ${(TILE * 1.93).toFixed(2)} + .37, l * .8).r;
    return a * .68 + b * .32;
  }`;
