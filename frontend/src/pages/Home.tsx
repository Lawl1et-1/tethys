import { useEffect, useRef } from "react";
import { Link, useNavigate } from "react-router-dom";
import type { Status, TreeNode } from "../api";
import { Tree } from "../components/Tree";
import { useGet } from "../hooks";

/** Marine snow: slow particles that thin out and dim with depth. */
function Snow() {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current, c = cv?.getContext("2d");
    if (!cv || !c) return;
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const p = Array.from({ length: 130 }, () => ({ x: Math.random(), y: Math.random(), z: 0.25 + Math.random() ** 2, s: Math.random() * 6.28 }));
    let id = 0, visible = true;
    const size = () => { cv.width = cv.offsetWidth; cv.height = cv.offsetHeight; };
    const draw = (now: number) => {
      c.clearRect(0, 0, cv.width, cv.height);
      for (const q of p) {
        const y = (q.y + now * 0.0000065 * q.z) % 1, x = q.x + Math.sin(now * 0.00012 + q.s) * 0.006;
        c.globalAlpha = 0.5 * q.z * (1 - 0.75 * y);
        c.fillStyle = "#bfe6e4";
        c.beginPath(); c.arc(x * cv.width, y * cv.height, 0.5 + q.z * 1.1, 0, 7); c.fill();
      }
      if (!still && visible) id = requestAnimationFrame(draw);
    };
    const io = new IntersectionObserver(([e]) => { cancelAnimationFrame(id); visible = e.isIntersecting; if (visible) id = requestAnimationFrame(draw); });
    size(); addEventListener("resize", size); io.observe(cv);
    return () => { cancelAnimationFrame(id); io.disconnect(); removeEventListener("resize", size); };
  }, []);
  return <canvas ref={ref} className="snow" aria-hidden="true" />;
}

export default function Home() {
  const go = useNavigate();
  const { data: tree, error } = useGet<{ nodes: TreeNode[] }>("/api/tree");
  const { data: status } = useGet<Status>("/api/status");
  return (
    <div className="home">
      <Snow />
      <div className="home-text">
        <h1>Ancestral Voice</h1>
        <p className="lead">Exploring the lost acoustic history of cetacean evolution.</p>
        <p>Living whales sit at the surface. Each step down is further back in time. The voices below are estimates, never recordings.</p>
        <div className="actions"><Link className="button" to="/explorer">Explore the tree</Link><Link className="text" to="/validation">See how well it works</Link></div>
      </div>
      <div className="home-tree">
        {tree && <Tree nodes={tree.nodes} onlySampled spacing={25} height={420} onSelect={(id) => {
          const n = tree.nodes.find((x) => x.id === id)!;
          go(n.species ? `/lab?species=${encodeURIComponent(n.species)}` : `/explorer?node=${id}`);
        }} />}
        {error && <p className="state">{error}</p>}
      </div>
      {status && <p className="home-foot">{status.recordings.toLocaleString("en-GB")} real recordings of {status.species} living species, from the {status.source.name}.</p>}
    </div>
  );
}
