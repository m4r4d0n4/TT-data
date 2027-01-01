import { useEffect, useState } from "react";
import { api } from "../api/client";
import type {
  Handedness,
  MatchSegment,
  PlayerReference,
  PlayerSegmentCandidate,
  Review,
  SourceVideo,
} from "../api/types";
import { useJob } from "../hooks/useJob";
import { fmtTime, parseTime } from "../util/time";
import { JobBar } from "./JobBar";

interface Props {
  source: SourceVideo;
  handedness: Handedness;
  fast3d: boolean;
  onFast3dChange: (value: boolean) => void;
  playerReference: PlayerReference | null;
  currentTime: number;
  onReview: (start: number, end: number) => void;
  onSeek: (t: number) => void;
  onChanged: () => void;
  onOpenMatch: (matchId: string) => void;
}

function TimeInput({ value, onChange }: { value: number; onChange: (v: number) => void }) {
  const [text, setText] = useState(fmtTime(value));
  useEffect(() => setText(fmtTime(value)), [value]);
  const invalid = Number.isNaN(parseTime(text));
  return (
    <input
      className={`time ${invalid ? "invalid" : ""}`}
      value={text}
      onChange={(e) => setText(e.target.value)}
      onBlur={() => {
        const v = parseTime(text);
        if (!Number.isNaN(v)) onChange(v);
        else setText(fmtTime(value));
      }}
    />
  );
}

export function SegmentList(props: Props) {
  const { source, currentTime } = props;
  const [segments, setSegments] = useState<PlayerSegmentCandidate[]>(source.detected_segments);
  const [dirty, setDirty] = useState(false);
  const [names, setNames] = useState<Record<string, string>>({});
  const [maxHeight, setMaxHeight] = useState(1080);
  const [precise, setPrecise] = useState(false);
  const [matches, setMatches] = useState<MatchSegment[]>([]);
  const [extractJobId, setExtractJobId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showRejected, setShowRejected] = useState(false);

  const loadMatches = () =>
    api
      .listMatches()
      .then((all) => setMatches(all.filter((m) => m.source_id === source.id)))
      .catch(() => undefined);

  useEffect(() => {
    if (!dirty) setSegments(source.detected_segments);
  }, [source.detected_segments]);
  useEffect(() => {
    void loadMatches();
  }, [source.id]);

  const extractJob = useJob(extractJobId, () => {
    void loadMatches();
    props.onChanged();
  });

  const patch = (id: string, change: Partial<PlayerSegmentCandidate>) => {
    setSegments((all) => all.map((s) => (s.id === id ? { ...s, ...change } : s)));
    setDirty(true);
  };

  const save = async (next = segments) => {
    setError(null);
    try {
      await api.updateSegments(source.id, next);
      setDirty(false);
      props.onChanged();
    } catch (e) {
      setError(String(e));
    }
  };

  const addManual = () => {
    const start = Math.floor(currentTime);
    const end = Math.min(source.duration_sec || start + 600, start + 600);
    const seg: PlayerSegmentCandidate = {
      id: Math.random().toString(16).slice(2, 10),
      start_sec: start,
      end_sec: Math.max(end, start + 1),
      avg_score: 0,
      max_score: 0,
      sample_count: 0,
      thumbnail_time_sec: start,
      review: "accepted",
      match_id: null,
    };
    const next = [...segments, seg].sort((a, b) => a.start_sec - b.start_sec);
    setSegments(next);
    void save(next);
  };

  const extract = async (seg: PlayerSegmentCandidate, index: number) => {
    setError(null);
    try {
      if (dirty) await save();
      const res = await api.extractMatch({
        source_id: source.id,
        name: names[seg.id] || `${source.title.slice(0, 80)} · tramo ${index + 1}`,
        start_sec: seg.start_sec,
        end_sec: seg.end_sec,
        segment_id: seg.id,
        max_height: maxHeight,
        precise_cuts: precise,
        handedness: props.handedness,
        scenes_gaps: !props.fast3d,
        player_reference: props.playerReference,
      });
      setExtractJobId(res.job.job_id);
      void loadMatches();
      props.onChanged();
    } catch (e) {
      setError(String(e));
    }
  };

  const visible = segments.filter((s) => showRejected || s.review !== "rejected");
  const accepted = segments.filter((s) => s.review === "accepted" && !s.match_id);
  const totalAccepted = accepted.reduce((acc, s) => acc + s.end_sec - s.start_sec, 0);

  return (
    <section className="card">
      <h3>Elige tus partidos</h3>
      <div className="row">
        <button onClick={addManual}>Añadir desde {fmtTime(currentTime)}</button>
        <label>
          <input
            type="checkbox"
            checked={props.fast3d}
            onChange={(e) => props.onFast3dChange(e.target.checked)}
          />{" "}
          3D rápido: solo jugadas (sin ratos entre puntos)
        </label>
      </div>
      <details><summary>Opciones</summary><div className="row">
        <label>
          Calidad{" "}
          <select value={maxHeight} onChange={(e) => setMaxHeight(Number(e.target.value))}>
            <option value={1080}>1080p</option>
            <option value={720}>720p</option>
            <option value={2160}>máxima (hasta 4K)</option>
          </select>
        </label>
        <label title="Recodifica los puntos de corte; más lento pero exacto al fotograma">
          <input type="checkbox" checked={precise} onChange={(e) => setPrecise(e.target.checked)} />{" "}
          cortes exactos
        </label>
        <label>
          <input
            type="checkbox"
            checked={showRejected}
            onChange={(e) => setShowRejected(e.target.checked)}
          />{" "}
          mostrar descartados
        </label>
      </div></details>
      <div className="row">
        {dirty && (
          <button className="primary" onClick={() => save()}>
            Guardar cambios
          </button>
        )}
        {accepted.length > 1 && (
          <button
            onClick={async () => {
              for (const seg of accepted) await extract(seg, segments.indexOf(seg));
            }}
          >
            Extraer los {accepted.length} aceptados ({fmtTime(totalAccepted)})
          </button>
        )}
      </div>
      <JobBar job={extractJob} />
      {!segments.length && (
        <p className="muted">
          Aún no hay ninguno. Búscalos en el paso 1, o ponte en el inicio de tu partido y pulsa «Añadir».
        </p>
      )}
      <ul className="segments">
        {visible.map((seg) => {
          const index = segments.indexOf(seg);
          const match = matches.find((m) => m.id === seg.match_id);
          return (
            <li key={seg.id} className={`segment review-${seg.review}`}>
              <img
                src={api.sourceFrameUrl(source.id, seg.thumbnail_time_sec, 240)}
                alt=""
                onClick={() => props.onSeek(seg.thumbnail_time_sec)}
                title="Ir al mejor frame del tramo"
              />
              <div className="segment-body">
                <div className="row">
                  <strong>#{index + 1}</strong>
                  <TimeInput value={seg.start_sec} onChange={(v) => patch(seg.id, { start_sec: v })} />
                  <button className="link" onClick={() => patch(seg.id, { start_sec: Math.floor(currentTime) })}>
                    ← actual
                  </button>
                  –
                  <TimeInput value={seg.end_sec} onChange={(v) => patch(seg.id, { end_sec: v })} />
                  <button className="link" onClick={() => patch(seg.id, { end_sec: Math.ceil(currentTime) })}>
                    ← actual
                  </button>
                  <span className="muted small">
                    {fmtTime(seg.end_sec - seg.start_sec)}
                    {seg.sample_count > 0 &&
                      ` · parecido medio ${Math.round(seg.avg_score * 100)}% · máx ${Math.round(seg.max_score * 100)}%`}
                  </span>
                </div>
                <div className="row">
                  <button onClick={() => props.onReview(seg.start_sec, Math.min(seg.start_sec + 20, seg.end_sec))}>
                    Ver inicio
                  </button>
                  <button onClick={() => props.onReview(Math.max(seg.start_sec, seg.end_sec - 20), seg.end_sec)}>
                    Ver final
                  </button>
                  {(["accepted", "rejected", "pending"] as Review[]).map((r) => (
                    <button
                      key={r}
                      className={seg.review === r ? "toggle on" : "toggle"}
                      onClick={() => patch(seg.id, { review: r })}
                    >
                      {r === "accepted" ? "Soy yo" : r === "rejected" ? "No soy yo" : "No lo sé"}
                    </button>
                  ))}
                  {match ? (
                    <button className="link" onClick={() => props.onOpenMatch(match.id)}>
                      {match.status === "ready" ? "Partido: abrir" : `Partido: ${match.status}`}
                    </button>
                  ) : (
                    <>
                      <input
                        placeholder="Nombre del partido"
                        value={names[seg.id] ?? ""}
                        onChange={(e) => setNames({ ...names, [seg.id]: e.target.value })}
                      />
                      <button
                        className="primary"
                        disabled={seg.review === "rejected"}
                        onClick={() => extract(seg, index)}
                      >
                        Guardar partido
                      </button>
                    </>
                  )}
                </div>
              </div>
            </li>
          );
        })}
      </ul>
      {error && <p className="error">{error}</p>}
    </section>
  );
}
