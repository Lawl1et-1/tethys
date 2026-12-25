const n = (v: number, d: number) => v.toLocaleString("en-GB", { maximumFractionDigits: d });

export function hz(v: number): string {
  return v >= 1000 ? `${n(v / 1000, v >= 10000 ? 0 : 1)} kHz` : `${n(v, v < 100 ? 0 : 0)} Hz`;
}
export function value(v: number | null | undefined, unit: string): string {
  if (v == null || !Number.isFinite(v)) return "no data";
  if (unit === "Hz") return v < 30 ? `${n(v, 1)} Hz` : hz(v);
  if (unit === "0-1") return v.toFixed(2);
  if (unit === "octaves") return `${v.toFixed(1)} oct`;
  return `${v.toFixed(2)} ${unit}`;
}
export const age = (a: number) => `${a.toFixed(1)} million years ago`;
export const short = (species: string) => species.replace(/^(\w)\w+/, "$1.");
