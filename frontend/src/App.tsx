import { useEffect, useSyncExternalStore } from "react";
import { Link, NavLink, Route, Routes, useLocation } from "react-router-dom";
import { STATIC } from "./api";
import { lang, pageTitle, type Lang } from "./i18n";
import Ocean, { OceanSwitch } from "./ocean/Ocean";
import Ancestors from "./pages/Ancestors";
import Archive from "./pages/Archive";
import Explorer from "./pages/Explorer";
import Home from "./pages/Home";
import Lab from "./pages/Lab";
import Listen from "./pages/Listen";
import Method from "./pages/Method";
import Validation from "./pages/Validation";

const PAGES: [string, string][] = [["/explorer", "Tree"], ["/lab", "Acoustic lab"], ["/ancestors", "Ancestral lab"], ["/listen", "Listening"], ["/validation", "Validation"], ["/method", "Method"], ...(STATIC ? [["/archive", "Archive"] as [string, string]] : [])];

function LangSwitch({ now }: { now: Lang }) {
  return <div className="lang" role="group" aria-label="Language">{(["en", "fr"] as const).map((l) => <button key={l} lang={l} aria-pressed={now === l} aria-label={l === "en" ? "English" : "Français"} onClick={() => lang.set(l)}>{l.toUpperCase()}</button>)}</div>;
}

export default function App() {
  const { pathname } = useLocation(), now = useSyncExternalStore(lang.subscribe, lang.get);
  useEffect(() => { scrollTo(0, 0); }, [pathname]);
  useEffect(() => {
    const p = PAGES.find(([k]) => k === pathname);
    document.title = pageTitle(p?.[1]);
  }, [pathname, now]);
  return (
    <>
      <Ocean />
      <a className="skip" href="#main">Skip to content</a>
      <nav aria-label="Main"><Link to="/" className="brand">Ancestral Voice</Link><div className="pages">{PAGES.map(([to, l]) => <NavLink key={to} to={to}>{l}</NavLink>)}</div><div className="switches"><OceanSwitch /><LangSwitch now={now} /></div></nav>
      <main id="main">
        <Routes>
          <Route path="/" element={<Home />} /><Route path="/explorer" element={<Explorer />} /><Route path="/lab" element={<Lab />} />
          <Route path="/ancestors" element={<Ancestors />} /><Route path="/listen" element={<Listen />} /><Route path="/validation" element={<Validation />} />
          <Route path="/method" element={<Method />} />
          {STATIC && <Route path="/archive" element={<Archive />} />}
          <Route path="*" element={<div className="page"><h1>Nothing at this depth</h1><p>This page does not exist. <Link to="/">Back to the surface</Link></p></div>} />
        </Routes>
      </main>
    </>
  );
}
