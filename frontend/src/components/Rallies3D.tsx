import { useEffect, useMemo, useState, type RefObject } from "react";
import { ApiError, api, type Scenes, type Spin } from "../api/client";
import { fmtTime } from "../util/time";
import { Scene3D } from "./Scene3D";

interface Props { id: string; video: RefObject<HTMLMediaElement>; gaps?: boolean }
const modes = { match: "Partido", rallies: "Solo jugadas", repeat: "Repetir esta" };
type Mode = keyof typeof modes;

/** The match in 3D, as its parts become ready. */
export function Rallies3D({ id, video, gaps = true }: Props) {
  const [scenes, setScenes] = useState<Scenes>();
  const [chosen, setChosen] = useState<number>();
  const [mode, setMode] = useState<Mode>(gaps ? "match" : "rallies");
  const [covered, setCovered] = useState(true);
  const [error, setError] = useState("");
  const [clipVert, setClipVert] = useState(false);
  const [clipCam, setClipCam] = useState<"cinematic" | "wide" | "follow">("cinematic");
  const [clipSpeed, setClipSpeed] = useState(true);
  const [clipSlow, setClipSlow] = useState(false);
  const [clipPlayers, setClipPlayers] = useState(false);
  const [clipBusy, setClipBusy] = useState(false);
  const [clipError, setClipError] = useState("");
  const working = scenes?.state === "working", finished = scenes?.state === "done";

  useEffect(() => {
    let current = true;
    const look = () => api.scenes(id).then(
      found => { if (current) { setScenes(found); setError(""); } },
      e => { if (current) setError(String(e)); });
    look();
    const timer = finished ? undefined : window.setInterval(look, 10000);
    return () => { current = false; window.clearInterval(timer); };
  }, [id, finished]);

  const rallies = useMemo(() => scenes?.rallies.filter(r => (scenes.ball_ready ?? scenes.ready).includes(r.rally)) ?? [], [scenes]);
  const points = useMemo(() => rallies.filter(r => r.point), [rallies]);
  /** Everything that can be shown, in the order in which it happened. */
  const parts = useMemo(() => [...rallies, ...scenes?.gaps.filter(g => scenes.ready.includes(g.rally)) ?? []]
    .sort((a, b) => a.start! - b.start!), [rallies, scenes]);
  const active = points.length ? points : rallies;
  const list = mode === "match" ? parts : active;
  const part = chosen ?? list[0]?.rally;
  const after = list[list.findIndex(p => p.rally === part) + 1]?.rally;

  // In the whole match, the video leads: the scene is the one of that instant.
  useEffect(() => {
    const v = video.current;
    if (mode !== "match" || !v || !parts.length) return;
    const follow = () => {
      const now = parts.filter(p => p.start! <= v.currentTime + .02).pop();
      const inside = !!now && v.currentTime < now.end! + .2;
      setCovered(inside);
      if (now && inside) setChosen(now.rally);
    };
    // Nobody has chosen a moment yet: go to the first point.
    const first = points[0]?.start;
    if (v.currentTime < .1 && first) v.currentTime = Math.max(0, first - 2);
    follow();
    const timer = window.setInterval(follow, 60);
    return () => window.clearInterval(timer);
  }, [mode, parts, points, video]);

  const go = (rally: number) => {
    setChosen(rally);
    const start = parts.find(p => p.rally === rally)?.start;
    if (mode === "match" && video.current && start != null) video.current.currentTime = start + .03;
  };
  const change = (next: Mode) => {
    setMode(next);
    if (next !== "match" && !points.some(p => p.rally === part))
      setChosen((points.find(p => p.start! > (video.current?.currentTime ?? 0)) ?? points[0])?.rally);
    // Clips stop the video when they are over; this one goes on.
    if (next === "match") window.setTimeout(() => void video.current?.play().catch(() => undefined));
  };

  const time = parts.find(p => p.rally === part)?.start ?? 0;
  const shown = rallies.find(r => r.rally === part);
  const picks = mode === "match" ? rallies : active;
  const previous = picks.filter(r => r.start! < time - .1).pop(), following = picks.find(r => r.start! > time + .1);
  const spins = scenes?.spins.filter(s => rallies.some(r => r.rally === s.rally && r.point)) ?? [];
  const tally = (mine: boolean, spin: Spin | null) => spins.filter(s => s.mine === mine && s.spin === spin).length;
  const missing = scenes?.rallies.filter(r => r.quality === "none").length ?? 0;

  return <section className="card scene3d">
    {error && !scenes && <p className="error" role="alert">{error}</p>}
    {working && <p className="muted" role="status">
      {scenes.pending ? `Se está preparando: ${scenes.pending === 1 ? "queda 1 trozo" : `quedan ${scenes.pending} trozos`}. Puedes cerrar la página: sigue solo.`
        : scenes.ready.length ? "Ya se puede ver entero. Se están ajustando las palas con el vídeo."
        : "Se está preparando. Tarda un rato, y puedes cerrar la página: sigue solo."}</p>}
    {scenes?.state === "failed" && <p className="error" role="alert">El 3D se ha parado. Al volver a abrir el partido lo intenta otra vez.</p>}
    {part !== undefined && <>
      <div className="views">
        {(Object.keys(modes) as Mode[]).map(m =>
          <button key={m} aria-pressed={mode === m} onClick={() => change(m)}>{modes[m]}</button>)}
      </div>
      <div className="pick">
        <button aria-label="Jugada anterior" disabled={!previous} onClick={() => go(previous!.rally)}>‹</button>
        <select aria-label="Jugada" value={shown ? part : ""} onChange={e => go(Number(e.target.value))}>
          {!shown && <option value="">Entre jugadas</option>}
          {picks.map(r => <option key={r.rally} value={r.rally}>Jugada {r.rally + 1} · {fmtTime(r.time)}</option>)}
        </select>
        <button aria-label="Jugada siguiente" disabled={!following} onClick={() => go(following!.rally)}>›</button>
      </div>
      {mode === "match" && !covered && <p className="doubt">{working ? "Este momento aún no está listo en 3D." : "Este momento no está en 3D."}</p>}
      {shown?.quality === "doubtful" && <p className="doubt">En esta jugada la bola se ve mal: tómala como orientativa.</p>}
      {shown && scenes && (!scenes.ready.includes(part) || scenes.bodies_ready === false) &&
        <p className="muted small">{scenes.bodies_installed === false || scenes.state === "missing"
          ? "Solo bola. Falta instalar el modelo de jugadores."
          : working ? "Solo bola mientras se preparan los jugadores." : "Solo bola. Jugadores no disponibles."}</p>}
      <Scene3D key={id} id={id} bodiesReady={scenes?.bodies_ready} ready={scenes?.ready.includes(part)} rally={part} video={video} next={mode === "repeat" ? undefined : after} flow={mode === "match"} spins={scenes?.spins}
        onEnd={mode === "rallies" && after !== undefined ? () => setChosen(after) : undefined}/>
      {shown && (
        <details className="export-3d-rally">
          <summary>Exportar esta jugada en 3D (MP4)</summary>
          <div className="export-3d-body">
            <p className="muted small">
              Genera un vídeo 100 % 3D limpio de esta jugada entera (solo bola con velocidad en km/h y audio real).
            </p>
            <div className="choices two" role="group" aria-label="Formato del vídeo">
              <button type="button" aria-pressed={!clipVert} disabled={clipBusy} onClick={() => setClipVert(false)}>
                Horizontal 16:9
              </button>
              <button type="button" aria-pressed={clipVert} disabled={clipBusy} onClick={() => setClipVert(true)}>
                Vertical 9:16 (Reels)
              </button>
            </div>
            <div className="choices three" role="group" aria-label="Cámara 3D">
              <button type="button" aria-pressed={clipCam === "cinematic"} disabled={clipBusy} onClick={() => setClipCam("cinematic")}>
                Cinematográfica
              </button>
              <button type="button" aria-pressed={clipCam === "wide"} disabled={clipBusy} onClick={() => setClipCam("wide")}>
                3/4 limpio
              </button>
              <button type="button" aria-pressed={clipCam === "follow"} disabled={clipBusy} onClick={() => setClipCam("follow")}>
                Seguir bola
              </button>
            </div>
            <label className="export-check">
              <input type="checkbox" checked={clipSpeed} disabled={clipBusy} onChange={e => setClipSpeed(e.target.checked)} />{" "}
              Mostrar velocidad (km/h) sobre la bola
            </label>
            <label className="export-check">
              <input type="checkbox" checked={clipSlow} disabled={clipBusy} onChange={e => setClipSlow(e.target.checked)} />{" "}
              Cámara lenta (0,55×)
            </label>
            {scenes?.bodies_ready && scenes.ready.includes(part) && (
              <label className="export-check">
                <input type="checkbox" checked={clipPlayers} disabled={clipBusy} onChange={e => setClipPlayers(e.target.checked)} />{" "}
                Incluir jugadores 3D
              </label>
            )}
            <button
              type="button"
              className="primary"
              disabled={clipBusy}
              onClick={async () => {
                setClipBusy(true);
                setClipError("");
                try {
                  await api.download3DRallyClip(id, part, {
                    vertical: clipVert,
                    camera_mode: clipCam,
                    show_speed: clipSpeed,
                    slow_mo: clipSlow,
                    include_players: clipPlayers && Boolean(scenes?.bodies_ready && scenes.ready.includes(part)),
                  });
                } catch (e) {
                  setClipError(e instanceof ApiError ? e.message : "No se pudo generar el vídeo.");
                } finally {
                  setClipBusy(false);
                }
              }}
            >
              {clipBusy ? "Preparando vídeo 3D…" : "Descargar vídeo 3D"}
            </button>
            {clipError && <p className="error small">{clipError}</p>}
          </div>
        </details>
      )}
    </>}
    {spins.some(s => s.spin) && <>
      <h4>Efecto de los golpes</h4>
      <table><thead><tr><th/><th>Tú</th><th>Rival</th></tr></thead><tbody>
        {([["top", "Liftados"], ["back", "Cortados"], [null, "No se sabe"]] as const).map(([spin, name]) =>
          <tr key={name}><th>{name}</th><td>{tally(true, spin)}</td><td>{tally(false, spin)}</td></tr>)}
      </tbody></table>
      <p className="muted small">Sale de cómo cae la bola. Sin contar los saques, y solo en los puntos que hay en 3D.</p>
    </>}
    {scenes?.state === "none" && <p className="muted">El 3D empieza solo en cuanto acabe el análisis del partido.</p>}
    {!shown && scenes?.state === "missing" && <p className="muted">Falta instalar el modelo de los cuerpos en el ordenador.</p>}
    {finished && !rallies.length && <p className="muted">Este partido no tiene jugadas en 3D.</p>}
    {missing > 0 && finished && <p className="muted small">
      {missing === 1 ? "En 1 jugada no se distinguía bien la bola" : `En ${missing} jugadas no se distinguía bien la bola`}: ahí solo se mueven los jugadores.</p>}
  </section>;
}
