import { useCallback, useEffect, useState } from "react";
import { api } from "./api/client";
import type { MatchSegment, SourceVideo } from "./api/types";
import { language, setLanguage } from "./i18n";
import { CoachView } from "./components/CoachView";
import { Library } from "./components/Library";
import { MatchView } from "./components/MatchView";
import { SourceView } from "./components/SourceView";

type Selection =
  | { kind: "source"; id: string }
  | { kind: "match"; id: string }
  | { kind: "plan" }
  | null;

function readHash(): Selection {
  if (window.location.hash === "#/plan") return { kind: "plan" };
  const m = window.location.hash.match(/^#\/(source|match)\/([\w-]+)/);
  return m ? { kind: m[1] as "source" | "match", id: m[2] } : null;
}

export default function App() {
  const [sources, setSources] = useState<SourceVideo[]>([]);
  const [matches, setMatches] = useState<MatchSegment[]>([]);

  const [selection, setSelection] = useState<Selection>(readHash);
  const [jobs, setJobs] = useState<Record<string, string>>({});
  const [loaded, setLoaded] = useState(false);
  const [backendDown, setBackendDown] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const [s, m] = await Promise.all([api.listSources(), api.listMatches()]);
      setSources(s);
      setMatches(m);
      setLoaded(true);
      setBackendDown(false);
    } catch {
      setBackendDown(true);
    }
  }, []);

  useEffect(() => {
    void refresh();

    const onHash = () => setSelection(readHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, [refresh]);

  // Poll while anything is in progress.
  const busy =
    sources.some((s) => s.proxy_status === "pending" || s.proxy_status === "downloading") ||
    matches.some((m) => m.status === "extracting");
  useEffect(() => {
    if (!busy) return;
    const id = window.setInterval(refresh, 2000);
    return () => window.clearInterval(id);
  }, [busy, refresh]);

  const select = (sel: Selection) => {
    window.location.hash = !sel ? "" : sel.kind === "plan" ? "#/plan" : `#/${sel.kind}/${sel.id}`;
    setSelection(sel);
  };

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [selection]);

  const source = selection?.kind === "source" ? sources.find((s) => s.id === selection.id) : undefined;
  const match = selection?.kind === "match" ? matches.find((m) => m.id === selection.id) : undefined;

  return (
    <div className="layout">
      <header className="brand">
        <a href="#">TT<span>data</span></a>
        {selection && <button className="link" onClick={() => select(null)}>Mis partidos</button>}
        <button className="link language" onClick={() => setLanguage(language === "es" ? "en" : "es")}>
          {language === "es" ? "English" : "Español"}</button>
      </header>
      {backendDown && <p role="alert">No se puede conectar. Vuelve a intentarlo en unos segundos.</p>}
      {!selection && <Library sources={sources} matches={matches} loaded={loaded}
        onOpen={(kind, id) => select({ kind, id })}
        onOpenPlan={() => select({ kind: "plan" })}
        onDemoLoaded={(id) => {
          void refresh();
          select({ kind: "match", id });
        }}
        onCreated={(id, jobId) => {
          setJobs((j) => ({ ...j, [id]: jobId }));
          void refresh();
          select({ kind: "source", id });
        }}/>}
      <main className="content">
        {selection?.kind === "plan" && (
          <CoachView onOpenMatch={(id) => select({ kind: "match", id })} />
        )}
        {source && (
          <SourceView
            key={source.id}
            source={source}
            importJobId={jobs[source.id] ?? null}
            onChanged={refresh}
            onOpenMatch={(id) => {
              void refresh();
              select({ kind: "match", id });
            }}
            onDeleted={() => {
              select(null);
              void refresh();
            }}
          />
        )}
        {match && (
          <MatchView
            key={match.id}
            match={match}
            jobId={null}
            hasSource={sources.some((s) => s.id === match.source_id)}
            onChanged={refresh}
            onOpenSource={(id) => select({ kind: "source", id })}
            onDeleted={() => {
              select(null);
              void refresh();
            }}
          />
        )}
      </main>
    </div>
  );
}
