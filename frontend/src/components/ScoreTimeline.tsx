import { useEffect, useRef } from "react";
import type { PlayerSegmentCandidate, ScanSample } from "../api/types";
import { fmtTime } from "../util/time";

interface Props {
  duration: number;
  samples: ScanSample[];
  segments: PlayerSegmentCandidate[];
  threshold: number;
  currentTime: number;
  onSeek: (t: number) => void;
}

const HEIGHT = 90;

/** Score per sample (line), threshold (dashed), candidate intervals (bands), playhead. */
export function ScoreTimeline({ duration, samples, segments, threshold, currentTime, onSeek }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || duration <= 0) return;
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth;
    canvas.width = width * dpr;
    canvas.height = HEIGHT * dpr;
    const ctx = canvas.getContext("2d")!;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, HEIGHT);
    const x = (t: number) => (t / duration) * width;
    const y = (s: number) => HEIGHT - 4 - s * (HEIGHT - 12);

    for (const seg of segments) {
      ctx.fillStyle =
        seg.review === "rejected"
          ? "rgba(200,80,80,0.18)"
          : seg.review === "accepted" || seg.match_id
            ? "rgba(60,180,110,0.30)"
            : "rgba(80,140,230,0.22)";
      ctx.fillRect(x(seg.start_sec), 0, Math.max(2, x(seg.end_sec) - x(seg.start_sec)), HEIGHT);
    }
    ctx.strokeStyle = "rgba(230,160,40,0.9)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(0, y(threshold));
    ctx.lineTo(width, y(threshold));
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle = "#cfd8e3";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    samples.forEach((s, i) => {
      if (i === 0) ctx.moveTo(x(s.t), y(s.score));
      else ctx.lineTo(x(s.t), y(s.score));
    });
    ctx.stroke();

    ctx.strokeStyle = "#ff5a5a";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x(currentTime), 0);
    ctx.lineTo(x(currentTime), HEIGHT);
    ctx.stroke();

    ctx.fillStyle = "#8a97a8";
    ctx.font = "11px system-ui";
    const step = duration > 7200 ? 1800 : duration > 1800 ? 600 : duration > 600 ? 120 : 30;
    for (let t = 0; t <= duration; t += step) ctx.fillText(fmtTime(t), x(t) + 2, 11);
  }, [duration, samples, segments, threshold, currentTime]);

  return (
    <canvas
      ref={canvasRef}
      className="timeline"
      style={{ height: HEIGHT }}
      onClick={(e) => {
        const r = e.currentTarget.getBoundingClientRect();
        onSeek(((e.clientX - r.left) / r.width) * duration);
      }}
      title="Clic para saltar a ese momento"
    />
  );
}
