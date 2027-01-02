import type {
  CalibrationConfig,
  CalibrationResult,
  DetectedPerson,
  Handedness,
  Health,
  JobStatus,
  MatchSegment,
  PlayerReference,
  PlayerSegmentCandidate,
  ScanResult,
  SearchParams,
  SourceVideo,
  TableSide,
} from "./types";

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const data = await res.json();
      detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, detail);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

async function postImage(path: string, body: unknown): Promise<string> {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {
      /* ignore */
    }
    throw new ApiError(res.status, String(detail));
  }
  return URL.createObjectURL(await res.blob());
}

async function downloadBlob(path: string, body: unknown, fallbackName: string): Promise<void> {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const data = await res.json();
      detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    } catch {
      /* ignore */
    }
    throw new ApiError(res.status, String(detail));
  }
  const cd = res.headers.get("Content-Disposition") || "";
  const match = cd.match(/filename="([^"]+)"/i);
  const filename = match ? match[1] : fallbackName;
  const url = URL.createObjectURL(await res.blob());
  try {
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
  } finally {
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
}

export interface ScoreEvent {
  time: number;
  left: number;
  right: number;
  kind: "initial" | "point" | "reset" | "review";
  finished: boolean;
}

export interface Pose {
  joints: ([number, number] | null)[];
  elbow: number | null;
  leftKnee: number | null;
  rightKnee: number | null;
}

export interface Rally { start: number; serve: number; end: number; hits: number }

export type StrokeKind = "forehand" | "backhand" | "serve";
export const strokeNames: Record<StrokeKind, string> = {
  forehand: "Derecha", backhand: "Revés", serve: "Saque",
};
export interface StrokeLabel { time: number; kind: StrokeKind | "none"; mine: boolean }
export interface Stroke {
  time: number; rally: number; mine: boolean; kind: StrokeKind | null; sure: boolean;
  side: "near" | "far"; seen: boolean; head: [number, number] | null;
  /** False in the warm-up and other rallies that are not points. */
  counted: boolean;
  label: (StrokeLabel & { by?: string }) | null;
}

export type Winner = "me" | "rival" | "none";
export interface ReportRally {
  start: number; serve: number; end: number; set: number | null; winner: Winner | null;
  /** ``doubt``: it does not look like a point, but nobody has said so. */
  source: "board" | "user" | "doubt" | null; serving: boolean | null; strokes: number;
  phase: "start" | "early" | "long" | null;
  /** Last stroke of the user in the rally. */
  last: StrokeKind | null;
  /** Who seems to win from what the ball does, when nobody has said it. */
  guess: "me" | "rival" | null;
}
/** Places in centimetres for whoever hits: from their left, and from the net. */
export interface Shot {
  rally: number; time: number; mine: boolean; kind: StrokeKind | null;
  land: [number, number] | null; guess: boolean; came: [number, number] | null;
  /** Where a lost ball goes, as seen by whoever hits; at 0 from the net if it does not pass it. */
  miss: [number, number] | null;
  ends: "in" | "net" | "out" | null; last: boolean; speed: number | null;
  spin?: Spin | null;
}
export interface FacedBall {
  rally: number; time: number; kind?: Shot["kind"]; land: [number, number];
  speed: number | null; spin: Spin | null; how: "back" | "net" | "out" | "none";
}
export interface MatchEvolutionStats {
  points_won: number;
  points_total: number;
  serve_won: number;
  serve_total: number;
  return_won: number;
  return_total: number;
  fh_miss: number;
  fh_total: number;
  bh_miss: number;
  bh_total: number;
  back_lift_n?: number;
  back_classified_n?: number;
  back_miss_n?: number;
  back_faced_n?: number;
  avg_hits: number | null;
  games: [number, number][];
}
export interface BallTrends {
  matches: { id: string; name: string; balls: FacedBall[]; stats?: MatchEvolutionStats }[];
}
export interface OpeningBucket {
  n: number;
  won: number;
  won_rallies: number[];
  lost_rallies: number[];
  errors?: number;
  error_rallies?: number[];
}
export interface OpeningEventCount {
  n: number;
  rallies: number[];
}
export interface MatchOpening {
  has_shots: boolean;
  serve: OpeningBucket & {
    direct_won: OpeningEventCount;
    faults: OpeningEventCount;
    by_depth: Record<"short" | "long", OpeningBucket>;
    by_col: Record<"left" | "center" | "right", OpeningBucket>;
    by_spin: Record<"back" | "top", OpeningBucket>;
    spin_coverage: number;
  };
  receive: OpeningBucket & {
    direct_errors: OpeningEventCount;
    vs_depth: Record<"short" | "long", OpeningBucket>;
    vs_spin: Record<"back" | "top", OpeningBucket>;
    return_depth: Record<"short" | "long", OpeningBucket>;
    spin_coverage: number;
  };
  third: OpeningBucket & {
    by_kind: Record<"forehand" | "backhand", OpeningBucket>;
    by_spin: Record<"top" | "back", OpeningBucket>;
    by_came: Record<"short" | "long", OpeningBucket>;
    spin_coverage: number;
  };
}
export interface FocusItem {
  id: string;
  area: "serve" | "receive" | "third" | "rally";
  n: number;
  losses: number;
  won: number;
  excess: number;
  confidence: "high" | "hint";
  rallies: number[];
  meta?: { col?: "left" | "center" | "right"; row?: "short" | "mid" | "long" };
}
export type FocusStatus = "ok" | "balanced" | "no_score" | "few_points";

export interface SpinResponseBucket {
  n: number;
  rallies: number[];
  rallies_won: number;
  rallies_scored: number;
  by_kind?: { forehand: number; backhand: number };
}
export interface SpinResponseMiss {
  n: number;
  rallies: number[];
  rallies_won: number;
  rallies_scored: number;
  net: number;
  out: number;
  no_touch: number;
}
export interface SpinResponseGroup {
  n: number;
  top: SpinResponseBucket;
  back: SpinResponseBucket;
  miss: SpinResponseMiss;
  other: SpinResponseBucket;
  pure_back_won: number;
  pure_back_scored: number;
}
export interface SpinResponseNote {
  id: string;
  [key: string]: string | number;
}
export interface SpinResponse {
  vs_back: SpinResponseGroup;
  vs_top: SpinResponseGroup;
  notes: SpinResponseNote[];
}

export interface MatchReport {
  /** Null until the ball has been followed; then ``following`` tells how far it has got. */
  shots: Shot[] | null;
  following: number | null;
  rallies: ReportRally[];
  /** Rows from the net to the end line; columns from the left to the right of whoever hits. */
  zones: Record<"mine" | "rival" | "mine_won" | "rival_lost", number[][]>;
  games: [number, number][];
  left: "near" | "far";
  confirmed: boolean;
  opening?: MatchOpening;
  spin_response?: SpinResponse | null;
  focus?: FocusItem[];
  strength?: FocusItem | null;
  focus_status?: FocusStatus;
}

export interface Bounce { estimated?: boolean; time: number; x: number; y: number }

export type Point3 = [number, number, number];
/** Shape of a player. Binary fields are base64. */
export interface Body {
  vertices: string; origin: Point3; size: number; faces: string; bones: string; weights: string; cloth: string;
  parents: number[]; offsets: Point3[]; hand: number; head: number;
  racket: { at: Point3; grip: Point3; normal: Point3 };
}
/** How a player moves in a rally: ``turns`` holds a quaternion per bone and frame. */
export interface Movement {
  root: Point3[];
  turns: number[][];
}
/** A rally in centimetres: x across the table, y from the far end to the near one, z upwards. */
export interface Scene {
  fps: number; start: number; end: number; me: "near" | "far";
  quality: "good" | "doubtful" | "gap";
  /** Null before and after its flight. */
  ball: (Point3 | null)[];
  /** Null if that player is out of the image between two rallies. */
  players: Record<"near" | "far", Movement | null>;
  /** What is known of the ball from each event to the next one. */
  flights: ("seen" | "guess" | "wrong")[];
  events: { kind: "toss" | "hit" | "bounce" | "net" | "end"; side: "near" | "far" | "net"; time: number; at: Point3 }[];
  camera: { position: Point3; forward: Point3; fov: number };
}

export type Spin = "top" | "back";
export const spinNames: Record<Spin, string> = { top: "liftada", back: "cortada" };

/** What there is in 3D: ``ready`` can be opened, ``pending`` are on their way. */
export interface Scenes {
  rallies: {
    rally: number; time: number; quality: "good" | "doubtful" | "none"; reason: string | null;
    start: number | null; end: number | null;
    /** False for the warm-up and whatever the user says is not a point. */
    point: boolean;
  }[];
  /** The time between rallies, in pieces numbered like the rallies. */
  gaps: { rally: number; start: number; end: number }[];
  /** Spin of each stroke but the serves; null when it cannot be told. */
  spins: { rally: number; time: number; mine: boolean; spin: Spin | null }[];
  ready: number[];
  ball_ready?: number[];
  bodies_ready?: boolean;
  bodies_installed?: boolean;
  pending: number;
  state: "none" | "missing" | "working" | "failed" | "done";
}

export interface ExportMatchStatus {
  job: JobStatus | null;
  ready: boolean;
  filename: string | null;
  size_bytes: number | null;
}

export interface HighlightRallyItem {
  rally: number;
  start: number;
  serve: number;
  end: number;
  duration_sec: number;
  strokes: number;
  max_speed: number | null;
  topspins: number;
  set: number | null;
  winner: Winner | null;
  score: number;
}

export interface HighlightsPreview {
  items: HighlightRallyItem[];
  duration_sec: number;
}

export interface YouTubeCookiesStatus {
  configured: boolean;
  source: "env" | "file" | null;
}

export interface CoachDiagram {
  mode: "serve" | "receive" | "attack" | "rally";
  from_pt: [number, number];
  bounce_1: [number, number];
  bounce_2: [number, number];
  target_zone: [number, number, number, number];
  spin: "back" | "top" | "neutral";
  note: string;
}

export interface CoachProgress {
  status: "collecting" | "improved" | "trending" | "steady";
  before_ok: number;
  before_n: number;
  before_rate: number | null;
  before_ci: [number, number] | null;
  after_ok: number;
  after_n: number;
  after_rate: number | null;
  after_ci: [number, number] | null;
  after_matches: number;
  min_matches: number;
  min_opps: number;
  prob_improved: number | null;
}

export interface CoachSession {
  id: string;
  date: string;
  hits: number;
  total: number;
}

export interface CoachExample {
  match_id: string;
  match_name: string;
  rally: number;
  serve: number;
  start: number;
  end: number;
}

export interface CoachDrill {
  id: string;
  pattern_id: string;
  meta: Record<string, string>;
  pinned: boolean;
  created_at: string | null;
  title: string;
  focus_short: string;
  prescription: string;
  target_label: string;
  target_hits: number;
  target_total: number;
  how_to: string[];
  diagram: CoachDiagram;
  sessions: CoachSession[];
  progress: CoachProgress;
  examples: CoachExample[];
}

export interface CoachPlan {
  week: string;
  match_count: number;
  headline: string;
  total_sessions: number;
  completed_count: number;
  drills: CoachDrill[];
}

export const api = {
  scenes: (id: string) => request<Scenes>("GET", `/api/matches/${id}/scenes`),
  bodies: (id: string) => request<Record<"me" | "rival", Body>>("GET", `/api/matches/${id}/scenes/bodies`),
  scene: (id: string, rally: number) => request<Scene>("GET", `/api/matches/${id}/scenes/${rally}`),
  analyse: (id: string) =>
    request<{ job: JobStatus | null; rallies: Rally[] }>("POST", `/api/matches/${id}/analysis`),
  pose: (id: string, t: number) => request<Pose[]>("GET", `/api/matches/${id}/pose?t=${t}`),
  bounces: (id: string, start: number) =>
    request<Bounce[]>("GET", `/api/matches/${id}/bounces?start=${start}`),
  strokes: (id: string) => request<Stroke[]>("GET", `/api/matches/${id}/strokes`),
  labelStroke: (id: string, label: StrokeLabel) =>
    request<void>("PUT", `/api/matches/${id}/strokes/label`, label),
  unlabelStroke: (id: string, time: number) =>
    request<void>("DELETE", `/api/matches/${id}/strokes/label?t=${encodeURIComponent(time)}`),
  report: (id: string) => request<MatchReport>("GET", `/api/matches/${id}/report`),
  ballTrends: () => request<BallTrends>("GET", "/api/trends/balls"),
  setWinner: (id: string, time: number, winner: Winner | null) =>
    request<MatchReport>("PUT", `/api/matches/${id}/report/winner`, { time, winner }),
  setBoardSide: (id: string, left: "near" | "far") =>
    request<MatchReport>("PUT", `/api/matches/${id}/report/side`, { left }),
  scoreboard: (id: string) => request<ScoreEvent[]>("POST", `/api/matches/${id}/scoreboard`),
  health: () => request<Health>("GET", "/api/health"),
  createDemo: () => request<MatchSegment>("POST", "/api/demo"),
  youtubeCookies: () => request<YouTubeCookiesStatus>("GET", "/api/settings/youtube-cookies"),
  saveYoutubeCookies: (content: string) =>
    request<YouTubeCookiesStatus>("PUT", "/api/settings/youtube-cookies", { content }),
  deleteYoutubeCookies: () => request<YouTubeCookiesStatus>("DELETE", "/api/settings/youtube-cookies"),
  job: (id: string) => request<JobStatus>("GET", `/api/jobs/${id}`),

  listSources: () => request<SourceVideo[]>("GET", "/api/sources"),
  getSource: (id: string) => request<SourceVideo>("GET", `/api/sources/${id}`),
  createSource: (url: string, proxyHeight: number) =>
    request<{ source: SourceVideo; job: JobStatus }>("POST", "/api/sources", {
      url,
      proxy_height: proxyHeight,
    }),
  deleteSource: (id: string) => request<void>("DELETE", `/api/sources/${id}`),
  proxyUrl: (id: string) => `/api/sources/${id}/proxy`,
  sourceFrameUrl: (id: string, t: number, w?: number) =>
    `/api/sources/${id}/frame?t=${t.toFixed(2)}${w ? `&w=${w}` : ""}`,
  people: (id: string, t: number) =>
    request<DetectedPerson[]>("GET", `/api/sources/${id}/people?t=${t.toFixed(2)}`),
  findPlayer: (
    id: string,
    references: PlayerReference[],
    handedness: Handedness,
    params: SearchParams,
  ) =>
    request<JobStatus>("POST", `/api/sources/${id}/find-player`, {
      references,
      handedness,
      ...params,
    }),
  scan: (id: string) => request<ScanResult>("GET", `/api/sources/${id}/scan`),
  recompute: (id: string, params: Omit<SearchParams, "sample_interval_sec">) =>
    request<SourceVideo>("POST", `/api/sources/${id}/segments/recompute`, params),
  updateSegments: (id: string, segments: PlayerSegmentCandidate[]) =>
    request<SourceVideo>("PUT", `/api/sources/${id}/segments`, { segments }),

  listMatches: () => request<MatchSegment[]>("GET", "/api/matches"),
  getMatch: (id: string) => request<MatchSegment>("GET", `/api/matches/${id}`),
  extractMatch: (body: {
    source_id: string;
    name: string;
    start_sec: number;
    end_sec: number;
    segment_id?: string;
    max_height: number;
    precise_cuts: boolean;
    handedness: Handedness;
    scenes_gaps?: boolean;
    player_reference?: PlayerReference | null;
  }) => request<{ match: MatchSegment; job: JobStatus }>("POST", "/api/matches", body),
  updateMatch: (id: string, body: { name?: string; scenes_gaps?: boolean }) =>
    request<MatchSegment>("PATCH", `/api/matches/${id}`, body),
  renameMatch: (id: string, name: string) => request<MatchSegment>("PATCH", `/api/matches/${id}`, { name }),
  deleteMatch: (id: string) => request<void>("DELETE", `/api/matches/${id}`),
  matchVideoUrl: (id: string) => `/api/matches/${id}/video`,
  downloadReel: (id: string, title: string, clips: { start_sec: number; end_sec: number }[]) =>
    downloadBlob(`/api/matches/${id}/reel`, { title, clips }, "jugadas.mp4"),
  fetchReportPdf: async (
    id: string,
    body: { player_name: string; rival_name: string; anonymize: boolean; lang: "es" | "en" },
  ): Promise<{ blob: Blob; filename: string }> => {
    const res = await fetch(`/api/matches/${id}/report/pdf`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      let detail = res.statusText;
      try {
        const data = await res.json();
        detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
      } catch {
        // non-json error body
      }
      throw new ApiError(res.status, detail);
    }
    const blob = await res.blob();
    const disp = res.headers.get("content-disposition") ?? "";
    const match = disp.match(/filename="?([^";]+)"?/i);
    return { blob, filename: match?.[1] || "informe-partido.pdf" };
  },
  startExportMatch: (
    id: string,
    body: {
      player_name: string;
      rival_name: string;
      show_score: boolean;
      show_trail: boolean;
      show_3d: boolean;
      style_3d?: "ball" | "players";
      camera_3d?: "orbit" | "follow";
    },
  ) => request<JobStatus>("POST", `/api/matches/${id}/export`, body),
  exportMatchStatus: (id: string) =>
    request<ExportMatchStatus>("GET", `/api/matches/${id}/export/status`),
  exportMatchUrl: (id: string) => `/api/matches/${id}/export`,
  highlightsPreview: (id: string, topN: number, onlyWon: boolean) =>
    request<HighlightsPreview>(
      "GET",
      `/api/matches/${id}/highlights/preview?top_n=${topN}&only_won=${onlyWon}`,
    ),
  startExportHighlights: (
    id: string,
    body: {
      player_name: string;
      rival_name: string;
      show_score: boolean;
      show_trail: boolean;
      show_3d: boolean;
      style_3d?: "ball" | "players";
      camera_3d?: "orbit" | "follow";
      top_n: number;
      only_won: boolean;
      vertical: boolean;
    },
  ) => request<JobStatus>("POST", `/api/matches/${id}/highlights/export`, body),
  exportHighlightsStatus: (id: string) =>
    request<ExportMatchStatus>("GET", `/api/matches/${id}/highlights/status`),
  exportHighlightsUrl: (id: string) => `/api/matches/${id}/highlights/download`,
  download3DRallyClip: async (
    id: string,
    rally: number,
    body: {
      vertical: boolean;
      camera_mode: "cinematic" | "wide" | "follow";
      show_speed: boolean;
      slow_mo: boolean;
      include_players: boolean;
    },
  ) => {
    const res = await fetch(`/api/matches/${id}/scenes/${rally}/export`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      let detail = `Error ${res.status}`;
      try {
        const data = await res.json();
        detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
      } catch {
        // non-json error body
      }
      throw new ApiError(res.status, detail);
    }
    const blob = await res.blob();
    const disp = res.headers.get("content-disposition") ?? "";
    const match = disp.match(/filename="?([^";]+)"?/i);
    const filename = match?.[1] || `jugada-${rally + 1}-3d.mp4`;
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 30000);
  },
  matchFrameUrl: (id: string, t: number, w?: number) =>
    `/api/matches/${id}/frame?t=${t.toFixed(2)}${w ? `&w=${w}` : ""}`,
  findTable: (id: string) =>
    request<{
      found: { corners: [number, number][]; posts: [number, number][] } | null;
      player_side?: TableSide | null;
    }>("GET", `/api/matches/${id}/table`),
  saveCalibration: (id: string, cfg: CalibrationConfig) =>
    request<CalibrationResult>("PUT", `/api/matches/${id}/calibration`, cfg),
  calibrationPreview: (id: string, cfg: CalibrationConfig, kind: "table" | "overlay" | "scoreboard") =>
    postImage(`/api/matches/${id}/calibration/preview?kind=${kind}`, cfg),

  coachPlan: (lang: "es" | "en" = "es") => request<CoachPlan>("GET", `/api/coach/plan?lang=${lang}`),
  refreshCoachPlan: (lang: "es" | "en" = "es") =>
    request<CoachPlan>("POST", `/api/coach/plan/refresh?lang=${lang}`),
  pinCoachDrill: (
    pattern_id: string,
    meta?: Record<string, string>,
    lang: "es" | "en" = "es",
  ) => request<CoachPlan>("POST", `/api/coach/drills/pin?lang=${lang}`, { pattern_id, meta }),
  dismissCoachDrill: (drillId: string, lang: "es" | "en" = "es") =>
    request<CoachPlan>("DELETE", `/api/coach/drills/${encodeURIComponent(drillId)}?lang=${lang}`),
  logCoachSession: (
    drillId: string,
    hits: number,
    total: number,
    lang: "es" | "en" = "es",
  ) =>
    request<CoachPlan>(
      "POST",
      `/api/coach/drills/${encodeURIComponent(drillId)}/session?lang=${lang}`,
      { hits, total },
    ),
};
