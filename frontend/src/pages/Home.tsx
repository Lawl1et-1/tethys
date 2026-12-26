import { Link, useNavigate } from "react-router-dom";
import type { Status, TreeNode } from "../api";
import { Tree } from "../components/Tree";
import { Fetching } from "../components/ui";
import { useGet } from "../hooks";

export default function Home() {
  const go = useNavigate();
  const { data: tree, error, retry } = useGet<{ nodes: TreeNode[] }>("/api/tree");
  const { data: status } = useGet<Status>("/api/status");
  return (
    <div className="home">
      <section className="hero" data-clear>
        <h1>Tethys</h1>
        <p className="lead">Exploring the lost acoustic history of cetacean evolution.</p>
        <p className="home-name">Named after the Tethys, the ancient sea where the first whales left the land about 50 million years ago. In Greek myth, Tethys is a goddess of the sea.</p>
        <div className="actions"><Link className="button" to="/explorer">Explore the tree</Link><Link className="button quiet" to="/validation">See how well it works</Link></div>
        <p className="home-foot">{status && <>{status.recordings.toLocaleString("en-GB")} real recordings of {status.species} living species, from the {status.source.name}.</>}</p>
      </section>
      <section className="home-tree">
        <p>Living whales sit at the surface. Each step down is further back in time. The voices below are estimates, never recordings.</p>
        <div className="scroll-x">
          {tree && <Tree nodes={tree.nodes} onlySampled spacing={39} height={440} onSelect={(id) => {
            const n = tree.nodes.find((x) => x.id === id)!;
            go(n.species && n.sampled ? `/lab?species=${encodeURIComponent(n.species)}` : `/explorer?node=${id}`);
          }} />}
        </div>
        {error && <Fetching error={error} retry={retry} what="the tree" />}
      </section>
    </div>
  );
}
