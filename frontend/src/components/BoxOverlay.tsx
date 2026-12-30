import { useRef, useState } from "react";
import type { BBox } from "../api/types";

export interface OverlayBox {
  bbox: BBox;
  label?: string;
  kind: "person" | "selected" | "found";
}

interface Props {
  boxes: OverlayBox[];
  /** When set, the overlay captures the mouse: click a person box or drag a new one. */
  onPick?: (bbox: BBox) => void;
}

const MIN_SIZE = 0.01;

function clamp01(v: number) {
  return Math.min(1, Math.max(0, v));
}

/** Absolutely positioned layer over a media element of the same size (normalised coords). */
export function BoxOverlay({ boxes, onPick }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const [drag, setDrag] = useState<{ x0: number; y0: number; x1: number; y1: number } | null>(
    null,
  );

  const toNorm = (e: React.PointerEvent) => {
    const r = ref.current!.getBoundingClientRect();
    return { x: clamp01((e.clientX - r.left) / r.width), y: clamp01((e.clientY - r.top) / r.height) };
  };

  const active = Boolean(onPick);
  const dragBox = drag && {
    x1: Math.min(drag.x0, drag.x1),
    y1: Math.min(drag.y0, drag.y1),
    x2: Math.max(drag.x0, drag.x1),
    y2: Math.max(drag.y0, drag.y1),
  };

  return (
    <div
      ref={ref}
      className={`overlay ${active ? "overlay-active" : ""}`}
      onPointerDown={(e) => {
        if (!active) return;
        const p = toNorm(e);
        (e.target as Element).setPointerCapture?.(e.pointerId);
        setDrag({ x0: p.x, y0: p.y, x1: p.x, y1: p.y });
      }}
      onPointerMove={(e) => {
        if (!drag) return;
        const p = toNorm(e);
        setDrag({ ...drag, x1: p.x, y1: p.y });
      }}
      onPointerCancel={() => setDrag(null)}
      onPointerUp={(e) => {
        if (!drag || !onPick) return;
        const p = toNorm(e);
        setDrag(null);
        const w = Math.abs(p.x - drag.x0);
        const h = Math.abs(p.y - drag.y0);
        if (w > MIN_SIZE && h > MIN_SIZE) {
          onPick({
            x1: Math.min(p.x, drag.x0),
            y1: Math.min(p.y, drag.y0),
            x2: Math.max(p.x, drag.x0),
            y2: Math.max(p.y, drag.y0),
          });
          return;
        }
        // A click: choose the smallest detected person containing the point.
        const hits = boxes
          .filter((b) => b.kind === "person")
          .filter((b) => p.x >= b.bbox.x1 && p.x <= b.bbox.x2 && p.y >= b.bbox.y1 && p.y <= b.bbox.y2)
          .sort(
            (a, b) =>
              (a.bbox.x2 - a.bbox.x1) * (a.bbox.y2 - a.bbox.y1) -
              (b.bbox.x2 - b.bbox.x1) * (b.bbox.y2 - b.bbox.y1),
          );
        if (hits[0]) onPick(hits[0].bbox);
      }}
    >
      {boxes.map((b, i) => (
        <div
          key={i}
          className={`box box-${b.kind}`}
          style={{
            left: `${b.bbox.x1 * 100}%`,
            top: `${b.bbox.y1 * 100}%`,
            width: `${(b.bbox.x2 - b.bbox.x1) * 100}%`,
            height: `${(b.bbox.y2 - b.bbox.y1) * 100}%`,
          }}
        >
          {b.label && <span>{b.label}</span>}
        </div>
      ))}
      {dragBox && (
        <div
          className="box box-selected"
          style={{
            left: `${dragBox.x1 * 100}%`,
            top: `${dragBox.y1 * 100}%`,
            width: `${(dragBox.x2 - dragBox.x1) * 100}%`,
            height: `${(dragBox.y2 - dragBox.y1) * 100}%`,
          }}
        />
      )}
    </div>
  );
}
