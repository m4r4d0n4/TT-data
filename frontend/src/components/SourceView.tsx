import { t as translate } from "../i18n";
import { InlineVideo } from "./InlineVideo";
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import type {
  BBox,
  DetectedPerson,
  Handedness,
  JobStatus,
  PlayerReference,
  ScanResult,
  SearchParams,
  SourceVideo,
  TableSide,
} from "../api/types";
import { useJob } from "../hooks/useJob";
import { fmtTime } from "../util/time";
import { splitTitle } from "../util/title";
import { BoxOverlay, type OverlayBox } from "./BoxOverlay";
import { Icon } from "./Icon";
import { JobBar } from "./JobBar";
import { ScoreTimeline } from "./ScoreTimeline";
import { SegmentList } from "./SegmentList";

interface Props {
  source: SourceVideo;
  importJobId: string | null;
  onChanged: () => void;
  onOpenMatch: (matchId: string) => void;
  onDeleted: () => void;
}

const DEFAULT_PARAMS: SearchParams = {
  sample_interval_sec: 5,
  min_segment_sec: 60,
  merge_gap_sec: 60,
  similarity_threshold: 0.5,
};

export function SourceView({ source, importJobId, onChanged, onOpenMatch, onDeleted }: Props) {
  const [review, setReview] = useState(source.detected_segments.length > 0);
  function step(next: boolean) {
    setMarking(false);
    setReview(next);
    window.scrollTo(0, 0);
  }
  const [playing, setPlaying] = useState(false);
  const [muted, setMuted] = useState(false);
  const videoRef = useRef<HTMLMediaElement>(null);
  const [currentTime, setCurrentTime] = useState(0);
  const [excluding, setExcluding] = useState(false);
  const [marking, setMarking] = useState(false);
  const [people, setPeople] = useState<DetectedPerson[]>([]);
  const [side, setSide] = useState<TableSide>("near");
  const [refs, setRefs] = useState<PlayerReference[]>(source.player_references);
  const [handedness, setHandedness] = useState<Handedness>(source.player_handedness);
  const [params, setParams] = useState<SearchParams>({
    ...DEFAULT_PARAMS,
    ...(source.scan_params as Partial<SearchParams> | null),
  });
  const [scan, setScan] = useState<ScanResult | null>(null);
  const [findJobId, setFindJobId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [reviewEnd, setReviewEnd] = useState<number | null>(null);

  const importJob = useJob(source.proxy_ready ? null : importJobId, () => onChanged());
  const loadScan = useCallback(() => {
    api.scan(source.id).then(setScan).catch(() => setScan(null));
  }, [source.id]);
  const findJob = useJob(findJobId, (job: JobStatus) => {
    if (job.status === "completed") {
      step(true);
      loadScan();
      onChanged();
    }
  });

  useEffect(() => {
    setRefs(source.player_references);
    setHandedness(source.player_handedness);
  }, [source.id]);
  useEffect(() => {
    if (source.proxy_ready) loadScan();
  }, [source.id, source.proxy_ready, loadScan]);

  const seek = (t: number, play = false) => {
    const v = videoRef.current;
    if (!v) return;
    v.currentTime = Math.max(0, Math.min(t, source.duration_sec || t));
    if (play) void v.play();
  };

  const startMarking = async (exclude: boolean) => {
    setExcluding(exclude);
    const v = videoRef.current;
    if (!v) return;
    v.pause();
    setMarking(true);
    setError(null);
    try {
      setPeople(await api.people(source.id, v.currentTime));
    } catch (e) {
      setPeople([]);
      setError(String(e));
    }
  };

  const addReference = (bbox: BBox) => {
    const t = videoRef.current?.currentTime ?? 0;
    setRefs((r) => [...r, { excluded: excluding, reference_time_sec: Math.round(t * 100) / 100, bbox, side }]);
    setMarking(false);
    setPeople([]);
  };

  const [opening, setOpening] = useState(false);
  const [fast3d, setFast3d] = useState(true);
  async function wholeMatch() {
    setOpening(true);
    setError(null);
    try {
      const result = await api.extractMatch({
        source_id: source.id, name: source.title.slice(0, 120), start_sec: 0,
        end_sec: source.duration_sec, max_height: 1080, precise_cuts: false,
        handedness, scenes_gaps: !fast3d, player_reference: refs.find(r => !r.excluded) ?? null,
      });
      onOpenMatch(result.match.id);
    } catch (e) {
      setError(String(e));
    } finally { setOpening(false); }
  }

  const runSearch = async () => {
    setError(null);
    try {
      const job = await api.findPlayer(source.id, refs, handedness, params);
      setFindJobId(job.job_id);
    } catch (e) {
      setError(String(e));
    }
  };

  const recompute = async () => {
    setError(null);
    try {
      await api.recompute(source.id, {
        similarity_threshold: params.similarity_threshold,
        merge_gap_sec: params.merge_gap_sec,
        min_segment_sec: params.min_segment_sec,
      });
      onChanged();
    } catch (e) {
      setError(String(e));
    }
  };

  // Stop playback at the end of the interval being reviewed.
  const onTimeUpdate = () => {
    const v = videoRef.current!;
    setCurrentTime(v.currentTime);
    if (reviewEnd !== null && v.currentTime >= reviewEnd) {
      v.pause();
      setReviewEnd(null);
    }
  };

  const overlayBoxes: OverlayBox[] = marking
    ? people.map((p) => ({ bbox: p.bbox, kind: "person", label: `${Math.round(p.confidence * 100)}%` }))
    : refs
        .filter((r) => Math.abs(r.reference_time_sec - currentTime) < 0.25)
        .map((r) => ({ bbox: r.bbox, kind: "selected", label: r.excluded ? "No soy yo" : "Soy yo" }));
  const nearSample = !marking && scan?.samples.length
    ? scan.samples.reduce((a, b) => (Math.abs(b.t - currentTime) < Math.abs(a.t - currentTime) ? b : a))
    : null;
  if (nearSample?.bbox && Math.abs(nearSample.t - currentTime) < scan!.sample_interval_sec / 2) {
    overlayBoxes.push({
      bbox: nearSample.bbox,
      kind: "found",
      label: `mejor candidato ${Math.round(nearSample.score * 100)}%`,
    });
  }

  return (
    <div className="source-view">
      <header className="view-header">
        <div>
          <h1>{splitTitle(source.title).name}</h1>
          <div className="muted small">{fmtTime(source.duration_sec)}
          </div>
        </div>
        <button
          className="danger"
          onClick={async () => {
            if (!confirm(translate("¿Borrar este vídeo? Los partidos que has sacado de él se conservan.")))
              return;
            await api.deleteSource(source.id);
            onDeleted();
          }}
        >
          Borrar
        </button>
      </header>

      {!source.proxy_ready && (
        <section className="card">
          <h3>Preparando el vídeo…</h3>
          {source.proxy_status === "failed" ? (
            <p className="error">{source.error}</p>
          ) : (
            <JobBar job={importJob} />
          )}
        </section>
      )}

      {source.proxy_ready && (
        <>
          <section className="card choice">
            <p>¿El vídeo es un solo partido?</p>
            <div className="row">
              <button className={review ? "" : "primary"} disabled={opening} onClick={wholeMatch}>
                {opening ? "Preparando…" : "Sí, usar todo el vídeo"}
              </button>
              <label>
                <input type="checkbox" checked={fast3d} onChange={(e) => setFast3d(e.target.checked)} />{" "}
                3D rápido: solo jugadas (sin ratos entre puntos)
              </label>
            </div>
            <p className="muted small">Si hay más partidos, dinos quién eres y buscamos los tuyos.</p>
          </section>
          <div className="tabs">
            <button aria-pressed={!review} onClick={() => step(false)}>1. Quién eres</button>
            <button aria-pressed={review} onClick={() => step(true)}>2. Tus partidos</button>
          </div>
          <section className="card">
            <div className="media">
              <InlineVideo
                ref={videoRef}
                src={api.proxyUrl(source.id)}
                onPlay={() => setPlaying(true)}
                onPause={() => setPlaying(false)}
                onVolumeChange={(e) => setMuted(e.currentTarget.muted)}
                preload="auto"
                onTimeUpdate={onTimeUpdate}
                onSeeked={onTimeUpdate}
              />
              <BoxOverlay boxes={overlayBoxes} onPick={marking ? addReference : undefined} />
            </div>
            {!marking && <div className="transport">
              <button aria-label={playing ? "Pausa" : "Play"} onClick={() => {
                const v = videoRef.current!;
                if (v.paused) void v.play().catch(() => setError("No se pudo reproducir el vídeo"));
                else v.pause();
              }}><Icon name={playing ? "pause" : "play"}/></button>
              <input aria-label="Posición del vídeo" type="range" min={0} max={source.duration_sec}
                step={0.01} value={currentTime} onChange={e => seek(e.target.valueAsNumber)}/>
              <span>{fmtTime(currentTime)} / {fmtTime(source.duration_sec)}</span>
              <button aria-label={muted ? "Activar sonido" : "Silenciar"} onClick={() => {
                const v = videoRef.current!;
                v.muted = !v.muted;
                setMuted(v.muted);
              }}><Icon name={muted ? "muted" : "sound"}/></button>
            </div>}
            {review && <>
            <ScoreTimeline
              duration={source.duration_sec}
              samples={scan?.samples ?? []}
              segments={source.detected_segments}
              threshold={params.similarity_threshold}
              currentTime={currentTime}
              onSeek={(t) => seek(t)}
            />
            <div className="muted small">
              {fmtTime(currentTime)} · Línea: parecido del mejor candidato en cada muestra · Bandas
              azules: tramos candidatos, verdes: aceptados.
            </div>
            </>}
          </section>

          <div hidden={review}><section className="card">
            <h3>¿Dónde apareces?</h3>
            <p className="muted small">
              Pausa el vídeo donde se te vea bien. Pulsa «Marcarme» y toca tu figura o dibuja un recuadro. Repite al cambiar de lado.
            </p>
            <div className="row">
              <label>
                Lado de la mesa:{" "}
                <select value={side} onChange={(e) => setSide(e.target.value as TableSide)}>
                  <option value="near">cercano a cámara</option>
                  <option value="far">lejano</option>
                </select>
              </label>
              {!marking ? (
                <>
                  <button disabled={refs.length >= 8} onClick={() => startMarking(false)}>Marcarme</button>
                  <button disabled={refs.length >= 8} onClick={() => startMarking(true)}>No soy yo</button>
                  <span className="muted small">¿Misma camiseta? Busca a tu compañero, pulsa «No soy yo» y tócalo. Márcate también de cuerpo entero. {refs.length}/8 ejemplos.</span>
                </>
              ) : (
                <>
                  <span className="hint">
                    {excluding ? "Marca al compañero que quieres excluir" : people.length
                      ? "Toca tu figura o arrastra una caja"
                      : "Arrastra una caja alrededor del jugador"}
                  </span>
                  <button onClick={() => setMarking(false)}>Cancelar</button>
                </>
              )}
              <label>
                Mano dominante:{" "}
                <select value={handedness} onChange={(e) => setHandedness(e.target.value as Handedness)}>
                  <option value="right">diestro</option>
                  <option value="left">zurdo</option>
                </select>
              </label>
            </div>
            {refs.length > 0 && (
              <div className="refs">
                {refs.map((r, i) => (
                  <figure key={i} className="ref">
                    <div className="media" onClick={() => seek(r.reference_time_sec)}>
                      <img src={api.sourceFrameUrl(source.id, r.reference_time_sec, 320)} alt="" />
                      <BoxOverlay boxes={[{ bbox: r.bbox, kind: "selected" }]} />
                    </div>
                    <figcaption>
                      {r.excluded ? "No soy yo" : "Soy yo"} · {fmtTime(r.reference_time_sec)} · {r.side === "far" ? "lejano" : "cercano"}
                      <button
                        className="link"
                        onClick={() => setRefs((all) => all.filter((_, j) => j !== i))}
                      >
                        quitar
                      </button>
                    </figcaption>
                  </figure>
                ))}
              </div>
            )}
          </section>

          <section className="card">
            <details><summary>Ajustes de búsqueda</summary>
            <div className="row">
              <label>
                Muestra cada{" "}
                <input
                  type="number"
                  min={0.5}
                  max={30}
                  step={0.5}
                  value={params.sample_interval_sec}
                  onChange={(e) => setParams({ ...params, sample_interval_sec: Number(e.target.value) })}
                />{" "}
                s
              </label>
              <label>
                Umbral{" "}
                <input
                  type="range"
                  min={0.1}
                  max={0.9}
                  step={0.01}
                  value={params.similarity_threshold}
                  onChange={(e) =>
                    setParams({ ...params, similarity_threshold: Number(e.target.value) })
                  }
                />{" "}
                {params.similarity_threshold.toFixed(2)}
              </label>
              <label>
                Unir huecos &lt;{" "}
                <input
                  type="number"
                  min={1}
                  value={params.merge_gap_sec}
                  onChange={(e) => setParams({ ...params, merge_gap_sec: Number(e.target.value) })}
                />{" "}
                s
              </label>
              <label>
                Tramo mínimo{" "}
                <input
                  type="number"
                  min={2}
                  value={params.min_segment_sec}
                  onChange={(e) => setParams({ ...params, min_segment_sec: Number(e.target.value) })}
                />{" "}
                s
              </label>
            </div>
              <button disabled={!scan} onClick={recompute} title="Usa el último escaneo">
                Recalcular tramos con estos parámetros
              </button>
            </details>
            <div className="row">
              <button
                className="primary"
                disabled={!refs.some(r => !r.excluded) || findJob?.status === "running"}
                onClick={runSearch}
              >
                Buscar mis partidos
              </button>
            </div>
            <JobBar job={findJob} />
          </section>

          </div>
          <div hidden={!review}><SegmentList
            source={source}
            handedness={handedness}
            fast3d={fast3d}
            onFast3dChange={setFast3d}
            playerReference={refs.find(r => !r.excluded) ?? null}
            currentTime={currentTime}
            onReview={(start, end) => {
              setReviewEnd(end);
              seek(start, true);
            }}
            onSeek={(t) => seek(t)}
            onChanged={onChanged}
            onOpenMatch={onOpenMatch}
          /></div>
        </>
      )}
      {error && <p className="error">{error}</p>}
    </div>
  );
}
