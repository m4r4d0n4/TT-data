import { InlineVideo } from "./InlineVideo";
import { useEffect, useRef, useState, type RefObject } from "react";
import { fmtTime } from "../util/time";
import { api, type Bounce, type Pose, strokeNames, type Rally, type ScoreEvent, type Stroke } from "../api/client";
import { useJob } from "../hooks/useJob";
import { t as translate } from "../i18n";
import { Icon } from "./Icon";
import { JobBar } from "./JobBar";
import type { MatchSegment } from "../api/types";

type Point = [number, number];
type Path = { estimated?: boolean; time: number; track: Point[] };
type WindowData = {
  signature?: string;
  poses: { time: number; people: Pose["joints"][] }[];
  scores: ScoreEvent[];
  bounces: (Path & Bounce)[];
  trail: Path[];
  strokes: Stroke[];
  warnings: string[];
};
const layers = ["Marcador", "Trayectoria", "Botes", "Postura"] as const;
const bones = [[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]];

export function LivePlayer({match,video,onTime}: {
  match: MatchSegment; video: RefObject<HTMLMediaElement>; onTime: (t:number) => void;
}) {
  const playerRef = useRef<HTMLElement>(null);
  const crop = useRef<HTMLCanvasElement>(null);
  const [playing, setPlaying] = useState(false);
  const [muted, setMuted] = useState(false);
  const [playError, setPlayError] = useState(false);
  const [duration, setDuration] = useState(match.duration_sec);
  async function togglePlay() {
    const v = video.current;
    if (!v) return;
    if (!v.paused) { v.pause(); return; }
    setPlayError(false);
    try { await v.play(); }
    catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError")) setPlayError(true);
    }
  }
  const [wide, setWide] = useState(false);
  const [visible, setVisible] = useState([true,true,true,true]);
  const [time, setTime] = useState(0);
  const [cache, setCache] = useState(new Map<number,WindowData>());
  const [failed, setFailed] = useState(false);
  const [retry, setRetry] = useState(0);
  const frame = useRef(0);
  const block = Math.max(0, Math.floor(Math.min(time,match.duration_sec-.001)/5));
  const signature = JSON.stringify(match.calibration);
  // The whole match is analysed once on the computer; playback only reads the result.
  const [rallies, setRallies] = useState<Rally[] | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [onlyPlay, setOnlyPlay] = useState(false);
  const [check, setCheck] = useState(0);
  const [analysisError, setAnalysisError] = useState(false);
  const job = useJob(jobId, done => {
    if (done.status === "completed") setCheck(n=>n+1);
    else setAnalysisError(true);
  });
  const calibrated = !!match.calibration;
  useEffect(() => {
    if (!calibrated) return;
    let current = true;
    setRallies(null);
    setJobId(null);
    setAnalysisError(false);
    api.analyse(match.id).then(result => {
      if (!current) return;
      if (result.job) setJobId(result.job.job_id);
      else setRallies(result.rallies);
    }).catch(() => { if (current) setAnalysisError(true); });
    return () => { current = false; };
  },[match.id,calibrated,signature,check]);
  const ready = rallies !== null;
  const enabled = calibrated && ready && visible.some(Boolean);
  function jump(t: number) {
    if (video.current) video.current.currentTime = t;
    setTime(t);
    onTime(t);
  }
  const following = rallies?.find(r => r.start > time + .3);
  const earlier = rallies?.filter(r => r.start < time - 2).pop();
  const inPlay = !rallies || rallies.some(r => time >= r.start-.3 && time <= r.end);
  const target = following?.start;
  useEffect(() => {
    const v = video.current;
    if (onlyPlay && playing && !inPlay && target !== undefined && v && !v.seeking && !v.parentElement?.dataset.clip) v.currentTime = target;
  },[onlyPlay,playing,inPlay,target,video]);
  const corners = match.calibration?.scoreboard_corners;
  const board = corners?.length === 4;
  const data = cache.get(block)?.signature === signature ? cache.get(block) : undefined;
  const shortcutState = useRef({ wide, earlier, following, duration, togglePlay, jump });
  shortcutState.current = { wide, earlier, following, duration, togglePlay, jump };
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const state = shortcutState.current;
      if (e.key === "Escape" && state.wide) { setWide(false); return; }
      const target = e.target as HTMLElement | null;
      const insidePlayer = !!target && !!playerRef.current?.contains(target);
      if (!state.wide && !insidePlayer) return;
      const tag = target?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target?.isContentEditable) return;
      if ((e.key === " " && tag !== "BUTTON" && tag !== "A") || e.key === "k" || e.key === "K") {
        e.preventDefault();
        void state.togglePlay();
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        if (e.shiftKey && state.earlier) state.jump(state.earlier.start);
        else state.jump(Math.max(0, (video.current?.currentTime ?? 0) - 2));
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        if (e.shiftKey && state.following) state.jump(state.following.start);
        else state.jump(Math.min(state.duration, (video.current?.currentTime ?? 0) + 2));
      } else if (e.key === "[" && state.earlier) {
        state.jump(state.earlier.start);
      } else if (e.key === "]" && state.following) {
        state.jump(state.following.start);
      } else if (e.key === "m" || e.key === "M") {
        if (video.current) video.current.muted = !video.current.muted;
      } else if (e.key === "f" || e.key === "F") {
        setWide(w => !w);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [video]);
  useEffect(() => { setCache(new Map()); }, [signature]);
  useEffect(() => {
    const v = video.current!;
    function sync() {
      setTime(v.currentTime);
      if (!v.paused && !v.ended) frame.current=requestAnimationFrame(sync);
    }
    function restart() { cancelAnimationFrame(frame.current); sync(); }
    v.addEventListener("play",restart);
    v.addEventListener("seeked",restart);
    v.addEventListener("pause",restart);
    return () => {
      cancelAnimationFrame(frame.current);
      v.removeEventListener("play",restart);
      v.removeEventListener("seeked",restart);
      v.removeEventListener("pause",restart);
    };
  },[video]);

  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    setFailed(false);
    async function prepare() {
      for (let i=block;i<=block+2 && i*5<match.duration_sec;i++) {
        if (cache.has(i) && cache.get(i)?.signature === signature) continue;
        const response = await fetch(`/api/matches/${match.id}/playback?block=${i}`,{signal:controller.signal});
        if (!response.ok) throw Error();
        const value: WindowData = await response.json();
        if (controller.signal.aborted) return;
        const index=i;
        setCache(old => {
          const next=new Map(old);
          for (const k of next.keys()) if (Math.abs(k-block)>4) next.delete(k);
          next.set(index,{...value,signature});
          return next;
        });
      }
    }
    prepare().catch(() => { if (!controller.signal.aborted) setFailed(true); });
    return () => controller.abort();
  },[block,enabled,match.id,match.duration_sec,signature,retry]);

  const pose = data?.poses.filter(p => p.time<=time && time-p.time<.21).pop();
  const reading = data?.scores.filter(s => s.time<=time).pop();
  const stroke = data?.strokes.filter(s => s.time<=time && time-s.time<.7 && s.label?.kind !== "none").pop();
  const strokeKind = stroke?.label ? stroke.label.kind : stroke?.kind;
  const score = reading?.kind === "review" ? undefined : reading;
  const lines = data?.trail.filter(p => p.time<=time && time-p.time<.24) ?? [];
  const bounces = data?.bounces.filter(p => p.time<=time && time-p.time<.65) ?? [];
  useEffect(() => {
    const v = video.current?.parentElement?.querySelector("canvas.video-screen") as HTMLCanvasElement | null;
    const canvas = crop.current;
    if (!v || !canvas || !corners?.length) return;
    const xs = corners.map(p=>p.x*v.width), ys = corners.map(p=>p.y*v.height);
    const w = Math.max(...xs)-Math.min(...xs), h = Math.max(...ys)-Math.min(...ys);
    canvas.getContext("2d")?.drawImage(v,Math.min(...xs)-w*.25,Math.min(...ys)-h*.18,
      w*1.5,h*1.36,0,0,160,100);
  },[time,score,corners,video,visible]);
  const previous = cache.get(block-1);
  const recent = [
    ...(previous?.signature === signature ? previous.bounces.filter(b => b.time < block*5) : []),
    ...(data?.bounces.filter(b => b.time >= block*5 || !previous) ?? []),
  ].filter(b => b.time <= time && time-b.time < 5).sort((a,b)=>a.time-b.time);
  const panel = ready && calibrated && (visible[0] || visible[2]);
  return <section ref={playerRef} tabIndex={-1} className={wide ? "card live wide" : "card live"}>
    <div className={panel ? "court-view split" : "court-view"}>
    <div className="media">
      <InlineVideo ref={video} src={api.matchVideoUrl(match.id)} preload="auto"
        onPlay={()=>setPlaying(true)} onPause={()=>setPlaying(false)} onEnded={()=>setPlaying(false)}
        onLoadedMetadata={e=>{ if (Number.isFinite(e.currentTarget.duration)) setDuration(e.currentTarget.duration); }}
        onVolumeChange={e=>setMuted(e.currentTarget.muted)}
         onLoadedData={()=>setTime(video.current?.currentTime ?? 0)}
        onTimeUpdate={e=>onTime(e.currentTarget.currentTime)} onSeeked={e=>onTime(e.currentTarget.currentTime)}/>
      {enabled && <svg className="overlay" viewBox="0 0 1000 1000" preserveAspectRatio="none" width="100%" height="100%">
        {visible[3] && pose?.people.map((j,i)=><g key={i} stroke="#54ffdb" strokeWidth="2">
          {bones.map(([a,b])=>{
            const u=j[a],v=j[b];
            return u && v && <line key={a+"-"+b} x1={u[0]*1000} y1={u[1]*1000}
              x2={v[0]*1000} y2={v[1]*1000} vectorEffect="non-scaling-stroke"/>;
          })}
        </g>)}
        {visible[1] && lines.map(p=><polyline key={p.time+":"+!!p.estimated} fill="none" stroke={p.estimated ? "#ff96ff" : "#ffe450"} strokeDasharray={p.estimated ? "5 4" : undefined}
          opacity={1-(time-p.time)/.25} strokeWidth="3" vectorEffect="non-scaling-stroke"
          points={p.track.map(([x,y])=>[x*1000,y*1000].join(",")).join(" ")}/>)}
        {visible[2] && bounces.map(p=><ellipse key={p.time} cx={1000*p.track[1][0]} cy={1000*p.track[1][1]}
          rx="19" ry="33" stroke={p.estimated ? "#ff96ff" : "#ff784c"} strokeDasharray={p.estimated ? "4 3" : undefined} strokeWidth="3" vectorEffect="non-scaling-stroke" fill="#ff784c55"/>)}
      </svg>}
      {enabled && visible[3] && stroke && strokeKind && strokeKind !== "none" && <span className="stroke-tag">
        {(stroke.label?.mine ?? stroke.mine) ? "Tú" : "Rival"} · {strokeNames[strokeKind]}{!stroke.sure && !stroke.label && "?"}
      </span>}
      <button type="button" className="video-tap" aria-label={playing ? "Pausar vídeo" : "Reproducir vídeo"}
        onClick={togglePlay}>{!playing && <span><Icon name="play"/></span>}</button>
    </div>
    {panel && <aside className="court-side" aria-label="Partido en directo">
      {visible[0] && <div className="court-score">
        <span>Marcador</span>
        {!board ? <span>Sin marcar</span> : <>
          {score && <strong>{score.left} – {score.right}</strong>}
          <canvas ref={crop} width="160" height="100" aria-label="Marcador original"/>
        </>}
      </div>}
      {visible[2] && <svg className="court-map" viewBox="-12 -24 176.5 322" aria-label="Botes de los últimos cinco segundos">
        <rect width="152.5" height="274" rx="2" fill="#12558b" stroke="#e0f2ff" strokeWidth="2"/>
        <path d="M76.25 0V274" stroke="#a9d8f8"/>
        <path d="M-8 137H160" stroke="#071a2c" strokeWidth="8"/>
        <path d="M-8 137H160" stroke="white" strokeWidth="2"/>
        <g textAnchor="middle" fill="#beccdb" fontSize="16">
          <text x="76" y="-7">Fondo</text><text x="76" y="293">Cámara</text>
        </g>
        {recent.map((b,i) => <g key={b.time} transform={`translate(${b.x} ${b.y})`}
          opacity={i === recent.length-1 ? 1 : .45}>
          {i === recent.length-1 && <circle r="12" stroke="white" strokeWidth="2" fill="none"/>}
          <circle r="7" fill={b.estimated ? "#ff96ff" : "#ff9d45"} stroke="#101c29" strokeWidth="1.5"/>
        </g>)}
      </svg>}
    </aside>}
    </div>
    <div className="transport">
      <button type="button" aria-label={playing ? "Pausa" : "Play"} onClick={togglePlay}><Icon name={playing ? "pause" : "play"}/></button>
      <input type="range" min={0} max={duration} step={0.01} value={Math.min(time,duration)}
        aria-label="Posición del vídeo" aria-valuetext={fmtTime(time)}
        onChange={e=>{
          jump(e.currentTarget.valueAsNumber);
        }}/>
      <span>{fmtTime(time)} / {fmtTime(duration)}</span>
      <button type="button" aria-label={muted ? "Activar sonido" : "Silenciar"}
        onClick={()=>{ if(video.current) video.current.muted=!video.current.muted; }}><Icon name={muted ? "muted" : "sound"}/></button>
      <button type="button" aria-label={wide ? "Cerrar la vista ampliada" : "Ampliar"} aria-pressed={wide}
        onClick={()=>setWide(!wide)}><Icon name={wide ? "close" : "expand"}/></button>
    </div>
    {playError && <div role="alert">No se pudo reproducir el vídeo. Toca Play para reintentar.</div>}
    {calibrated && !ready && <div className="analysis" role="status">
      {analysisError ? <button onClick={()=>setCheck(n=>n+1)}>No se pudo analizar. Reintentar</button> : <>
        <strong>Preparando tu partido</strong>
        <JobBar job={job}/>
        <p className="muted small">Se hace una sola vez. Puedes cerrar esta página y volver más tarde.</p>
      </>}
    </div>}
    {!!rallies?.length && <div className="rallies">
      <button type="button" disabled={!earlier} onClick={()=>earlier && jump(earlier.start)}>‹ Anterior</button>
      <button type="button" aria-pressed={onlyPlay} onClick={()=>setOnlyPlay(!onlyPlay)}>Solo jugadas</button>
      <button type="button" disabled={!following} onClick={()=>following && jump(following.start)}>Siguiente ›</button>
    </div>}
    {calibrated && ready && <details className="extras">
      <summary>Qué se ve en el vídeo</summary>
      <div className="layers">{layers.map((label,i)=><button key={label} aria-pressed={visible[i]}
        onClick={()=>setVisible(old=>old.map((v,k)=>k===i?!v:v))}>{label}</button>)}</div>
      {enabled && <p className="muted small" role="status">{failed ?
        <button onClick={()=>setRetry(r=>r+1)}>Reintentar</button> :
        !data ? "Cargando…" :
        data.warnings.length ? `${translate("No disponible ·")} ${data.warnings.map(translate).join(", ")}` :
        visible[0] && !board ? "Para ver el tanteo, marca el marcador en Ajustes." :
        [visible[1] && "Amarillo · trayectoria estimada",visible[2] && "Naranja · posible bote",(visible[1] || visible[2]) && "Rosa discontinuo · reconstrucción de un tramo oculto"].filter((s): s is string => Boolean(s)).map(translate).join(" / ")}</p>}
    </details>}
  </section>;
}
