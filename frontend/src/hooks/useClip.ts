import { useEffect, useRef, useState, type RefObject } from "react";
import type { SheetClock } from "../components/InlineVideo";

interface Clip {
  from: number;
  to: number;
  /** Instant to freeze for a moment, so that it is clear what the clip is about. */
  hold?: number;
  rate?: number;
  /** Pause at the end and do not go on; playing again repeats the clip. */
  stay?: boolean;
  /** Called at the end. Without it, and without ``stay``, the clip repeats. */
  onEnd?: () => void;
}
type Phase = "loading" | "play" | "hold" | "done";
const HOLD_MS = 1100;
// Longer clips are not kept whole in the memory of the phone.
const KEEP = 4;

/** Plays part of the match, never letting the clock run ahead of the pictures. */
export function useClip(video: RefObject<HTMLMediaElement>, clip: Clip | undefined): Phase {
  const [phase, setPhase] = useState<Phase>("loading");
  const end = useRef(clip?.onEnd);
  end.current = clip?.onEnd;
  const {from, to, hold, rate = 1, stay = false} = clip ?? {};
  useEffect(() => {
    const v = video.current as SheetClock | null;
    if (from === undefined || to === undefined || !v) return;
    const screen = v.parentElement!;
    let now: Phase = "loading", held = false, until = 0;
    const go = (next: Phase) => { now = next; screen.dataset.clip = next; setPhase(next); };
    const play = () => void v.play().catch(() => undefined);
    const ready = (...times: number[]) => times.map(t => v.frameReady?.(t) ?? true).every(Boolean);
    const whole = to - from < KEEP;
    const opening = whole ? Array.from({length: Math.floor(to)-Math.floor(from)+1}, (_,i) => Math.floor(from)+i) : [from, from+1];
    const wait = () => { go("loading"); v.pause(); };
    const rewind = () => { held = false; v.currentTime = from; wait(); };

    v.keep = whole ? [from, to] : undefined;
    v.playbackRate = rate;
    // Phones only allow this right after a touch, so it cannot wait for the pictures.
    play();
    rewind();
    const timer = window.setInterval(() => {
      if (v.seeking) return;
      const t = v.currentTime;
      if (now === "done") {
        if (!stay || v.paused) return;
        if (t >= to || t < from - .5) rewind();
        else go("play");
      } else if (now === "loading") {
        if (ready(t) && (t > from + .1 || ready(...opening))) { go("play"); play(); }
      } else if (now === "hold") {
        if (performance.now() >= until || !v.paused) { go("play"); play(); }
      } else if (t >= to || v.ended) {
        if (stay || end.current) { v.pause(); go("done"); end.current?.(); }
        else rewind();
      } else if (v.paused) {
        return; // paused by the user
      } else if (hold !== undefined && !held && t >= hold) {
        held = true;
        until = performance.now() + HOLD_MS;
        go("hold");
        v.pause();
        v.currentTime = hold;
      } else if (t < from - .5) rewind();
      else if (!ready(t)) wait();
    }, 40);
    return () => {
      window.clearInterval(timer);
      v.pause();
      v.playbackRate = 1;
      v.keep = undefined;
      delete screen.dataset.clip;
    };
  }, [from, to, hold, rate, stay, video]);
  return phase;
}
