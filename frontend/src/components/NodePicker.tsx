import { useEffect, useRef, useState } from "react";
import type { TreeNode } from "../api";
import { Tree } from "./Tree";

export const title = (n: TreeNode) => n.name ?? `Ancestor of ${n.total} species`;
export const reconstructable = (nodes: TreeNode[]) => nodes.filter((n) => n.reconstruct).sort((a, b) => Number(!a.name) - Number(!b.name) || b.age - a.age);

/** `asked` is the point named in the address. When it has no estimate, the picker says why. */
export function NodePicker({ nodes, value, asked, onChange, filter = () => true }: { nodes: TreeNode[]; value: string; asked?: string | null; onChange: (id: string) => void; filter?: (n: TreeNode) => boolean }) {
  const [tried, setTried] = useState<string | null>(null);
  const ok = reconstructable(nodes).filter(filter);
  const choose = (id: string) => { setTried(null); onChange(id); };
  const pick = (id: string) => { if (ok.some((n) => n.id === id)) choose(id); else setTried(id); };
  const box = useRef<HTMLDivElement>(null);
  // On a narrow screen the tree is wider than its frame: bring the chosen point into view.
  useEffect(() => {
    const b = box.current, p = b?.querySelector(`[data-node="${value}"]`); if (!b || !p) return;
    const a = p.getBoundingClientRect(), f = b.getBoundingClientRect(); b.scrollLeft += a.left + a.width / 2 - f.left - f.width / 2;
  }, [value]);
  const unknown = asked && !tried && !nodes.some((n) => n.id === asked);
  const refused = nodes.find((n) => n.id === (tried ?? asked) && !ok.some((k) => k.id === n.id));
  return (
    <div className="picker">
      <label className="field"><span>Ancestor</span><select value={value} onChange={(e) => choose(e.target.value)}>{ok.map((n) => <option key={n.id} value={n.id}>{title(n)}, {n.age.toFixed(1)} Ma</option>)}</select></label>
      <div className="scroll-x mini" ref={box}><Tree nodes={nodes} selected={value} onSelect={pick} onlySampled labels={false} spacing={22} height={210} /></div>
      {unknown && <p className="warn" role="status">There is no ancestor called “{asked}” in this tree. Another one is shown.</p>}
      {refused && <p className="warn" role="status">{refused.species ? refused.common_name ?? refused.species : title(refused)}: {refused.blocked ?? "no estimate for this kind of sound."}</p>}
    </div>
  );
}
