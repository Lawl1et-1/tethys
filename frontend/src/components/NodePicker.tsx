import type { TreeNode } from "../api";
import { Tree } from "./Tree";

export const title = (n: TreeNode) => n.name ?? `Ancestor of ${n.total} species`;
export const reconstructable = (nodes: TreeNode[]) => nodes.filter((n) => n.reconstruct).sort((a, b) => Number(!a.name) - Number(!b.name) || b.age - a.age);

export function NodePicker({ nodes, value, onChange, filter = () => true }: { nodes: TreeNode[]; value: string; onChange: (id: string) => void; filter?: (n: TreeNode) => boolean }) {
  const ok = reconstructable(nodes).filter(filter);
  const pick = (id: string) => { if (ok.some((n) => n.id === id)) onChange(id); };
  return (
    <div className="picker">
      <label className="field"><span>Ancestor</span><select value={value} onChange={(e) => onChange(e.target.value)}>{ok.map((n) => <option key={n.id} value={n.id}>{title(n)}, {n.age.toFixed(1)} Ma</option>)}</select></label>
      <div className="scroll-x mini"><Tree nodes={nodes} selected={value} onSelect={pick} onlySampled labels={false} spacing={22} height={210} /></div>
    </div>
  );
}
