import { Link } from "react-router-dom";
import type { Status } from "../api";
import { useGet } from "../hooks";

export default function Method() {
  const { data: s } = useGet<Status>("/api/status");
  return (
    <article className="page read">
      <header className="page-head"><h1>How it works, and what it cannot do</h1></header>
      <p className="lead">Relatives tend to sound alike. If that holds, the voices of living whales carry traces of the ancestors they share.</p>
      <h2>Four kinds of thing in this app</h2>
      <dl className="kinds">
        <div><dt className="key recorded">Recordings</dt><dd>Real sound from living animals. Always turquoise.</dd></div>
        <div><dt className="key recorded">Measurements</dt><dd>Frequencies, durations and neural embeddings computed from those recordings. Also turquoise.</dd></div>
        <div><dt className="key hypothetical">Reconstructions</dt><dd>Statistical estimates for ancestors, with intervals. Always sand.</dd></div>
        <div><dt className="key hypothetical">Generated sound</dt><dd>Audio invented by a model to fit a reconstruction. Always sand, always labelled hypothetical.</dd></div>
      </dl>
      <h2>From tape to numbers</h2>
      <p>The sounds come from the {s?.source.name ?? "Watkins database"}{s && `: ${s.recordings.toLocaleString("en-GB")} recordings of ${s.species} species`}. Old tapes are full of engine hum and hiss, so every sound is measured relative to its own background, by the same rule for every species.</p>
      <p>The equipment varied enormously. Frequencies a recorder could not capture are marked as missing, never as silence. Each tape counts once in a species average, so a long session cannot dominate.</p>
      <p>Ancestors are estimated from single calls. A detector follows each whistle through time and gives its lowest, highest, first and last frequency. For pulsed calls it gives the pulse rate and the loudest frequency. Whistles and pulsed calls are never mixed. Published averages from other studies fill in species with few recordings, and modern recordings are added to the old tapes.</p>
      <h2>From living species to ancestors</h2>
      <p>The tree gives the dates at which lineages split. Under Brownian motion, a trait drifts at random over time, so two species differ more the longer they have been apart. Working backwards gives the most probable value at each split and its uncertainty.</p>
      <p>Pagel's lambda adds a dial for how much the tree matters at all, set by the data. This is the method in use. Five more elaborate models were tried on the same data: with the noise between tapes, 150 dated trees instead of one, body length, and a Bayesian model that combines everything. None was clearly better on hidden species, so the simplest was kept. The app also offers the plain group mean, to show what the tree adds.</p>
      <h2>From numbers to sound</h2>
      <p>A small generative network learned how pitch and loudness move through single calls of living toothed whales. For an ancestor it receives the estimated traits and draws 32 calls. Each is turned into sound, measured again like a real recording, and the closest three are kept.</p>
      <h2>What this can establish</h2>
      <ul><li>Whether relatives' voices predict a hidden living species better than chance, and better than simple rules.</li><li>Which acoustic features carry a trace of ancestry and which do not.</li><li>A plausible range for an ancestor, given the model.</li></ul>
      <h2>What it cannot</h2>
      <ul>
        <li>It cannot recover the exact voice of an extinct whale. No evidence for that exists.</li>
        <li>It cannot see traits that every descendant lost, or bursts of change the models do not allow for.</li>
        <li>It cannot cross the deepest split. Baleen whales and toothed whales make sound with different organs, so no voice is given for their common ancestor.</li>
        <li>It gives no baleen ancestors. With seven usable species, the recorder predicted a hidden baleen whale better than the family tree did.</li>
        <li>Dolphins learn their calls. Learned sounds can change much faster than genes.</li>
        <li>A few dozen species is a small sample, so many differences between methods are uncertain.</li>
      </ul>
      <p>The <Link to="/validation">Validation lab</Link> shows how well predictions hold up on living species.</p>
      {s && <p className="source">Tree: {s.tree.source}. {s.tree.note} Sounds: Woods Hole Oceanographic Institution, read through the {s.source.repo} edition on Hugging Face.</p>}
    </article>
  );
}
