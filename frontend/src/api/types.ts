// Mirrors backend/src/tt_data/models.py
export type Handedness = "right" | "left";
export type TableSide = "near" | "far";

export interface Point2D {
  x: number;
  y: number;
}

export interface BBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface PlayerReference {
  excluded?: boolean;
  reference_time_sec: number;
  bbox: BBox;
  side: TableSide | null;
}

export type Review = "pending" | "accepted" | "rejected";

export interface PlayerSegmentCandidate {
  id: string;
  start_sec: number;
  end_sec: number;
  avg_score: number;
  max_score: number;
  sample_count: number;
  thumbnail_time_sec: number;
  review: Review;
  match_id: string | null;
}

export interface SourceVideo {
  id: string;
  kind: "youtube" | "local";
  url: string;
  video_id: string | null;
  title: string;
  duration_sec: number;
  thumbnail_url: string | null;
  max_height: number | null;
  fps: number | null;
  proxy_status: "pending" | "downloading" | "ready" | "failed";
  proxy_ready: boolean;
  proxy_width: number | null;
  proxy_height: number | null;
  error: string | null;
  player_references: PlayerReference[];
  player_handedness: Handedness;
  detected_segments: PlayerSegmentCandidate[];
  scan_params: Record<string, unknown> | null;
  created_at: string;
}

export interface CalibrationConfig {
  frame_time_sec: number;
  table_corners: Point2D[];
  net_posts: Point2D[] | null;
  scoreboard_corners: Point2D[] | null;
  scoreboard_left_side: TableSide;
  player_initial_side: TableSide;
  player_handedness: Handedness;
  player_reference_bbox: BBox | null;
}

export interface CalibrationResult {
  reprojection_error_px: number;
  net_height_px: number | null;
  table_corners_ordered: Point2D[];
}

export interface MatchSegment {
  id: string;
  source_id: string;
  segment_id: string | null;
  name: string;
  start_sec: number;
  end_sec: number;
  duration_sec: number;
  status: "extracting" | "ready" | "failed";
  max_height: number;
  width: number | null;
  height: number | null;
  fps: number | null;
  handedness: Handedness;
  scenes_gaps?: boolean;
  player_reference: PlayerReference | null;
  calibration: CalibrationConfig | null;
  created_at: string;
  error: string | null;
}

export interface JobStatus {
  job_id: string;
  kind: string;
  status: "queued" | "running" | "completed" | "failed";
  progress: number;
  message: string;
  result: Record<string, unknown> | null;
  error: string | null;
}

export interface DetectedPerson {
  bbox: BBox;
  confidence: number;
}

export interface ScanSample {
  t: number;
  score: number;
  bbox: BBox | null;
}

export interface ScanResult {
  source_id: string;
  sample_interval_sec: number;
  detector: "yolo" | "sliding-window";
  samples: ScanSample[];
}

export interface SearchParams {
  sample_interval_sec: number;
  min_segment_sec: number;
  merge_gap_sec: number;
  similarity_threshold: number;
}

export interface Health {
  status: string;
  gpu_available: boolean;
  gpu_name: string | null;
  person_detector: boolean;
}
