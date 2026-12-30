import { forwardRef, useEffect, useImperativeHandle, useRef, type MediaHTMLAttributes } from "react";

type AppleVideo = HTMLVideoElement & {
  webkitDisplayingFullscreen?: boolean;
  webkitExitFullscreen?: () => void;
  webkitSetPresentationMode?: (mode: "inline") => void;
};

// On a phone the pictures come apart from the clock: a clip has to wait for them.
export type SheetClock = HTMLMediaElement & {
  /** Seconds to keep loaded while a short clip repeats. */
  keep?: [number, number];
  /** Second at which the next clip starts, to have its first pictures loaded by then. */
  soon?: number;
  /** Whether the picture of that instant can be shown. Asks for it if it cannot. */
  frameReady?: (time: number) => boolean;
};

// Keep the decoder in the document but let the canvas and overlays share a fixed surface.
export const InlineVideo = forwardRef<HTMLMediaElement, MediaHTMLAttributes<HTMLMediaElement>>(
  function InlineVideo({src, ...props}, ref) {
    const phone = navigator.maxTouchPoints > 0 || matchMedia("(pointer: coarse)").matches ||
      /iPhone|iPad|Android/i.test(navigator.userAgent) || new URLSearchParams(location.search).has("inline");
    const decoder = useRef<HTMLMediaElement | null>(null);
    const screen = useRef<HTMLCanvasElement>(null);
    useImperativeHandle(ref, () => decoder.current!, []);
    useEffect(() => {
      if (phone) return playSheets(decoder.current!,screen.current!,src!);
      const v = decoder.current as AppleVideo;
      const canvas = screen.current!;
      const ctx = canvas.getContext("2d", {alpha:false});
      let id = 0;
      let last = -1;
      function draw() {
        cancelAnimationFrame(id);
        if (ctx && v.readyState >= 2 && v.videoWidth && v.currentTime !== last) {
          const width = Math.min(v.videoWidth, 1600);
          const height = Math.round(width * v.videoHeight / v.videoWidth);
          if (canvas.width !== width || canvas.height !== height) {
            canvas.width = width;
            canvas.height = height;
          }
          ctx.drawImage(v, 0, 0, width, height);
          last = v.currentTime;
        }
        if (!v.paused && !v.ended) id = requestAnimationFrame(draw);
      }
      function inline() {
        if (v.webkitDisplayingFullscreen) {
          if (v.webkitExitFullscreen) v.webkitExitFullscreen();
          else v.webkitSetPresentationMode?.("inline");
        }
      }
      const events = ["loadeddata","playing","pause","seeked","ended"];
      events.forEach(name => v.addEventListener(name, draw));
      v.addEventListener("webkitbeginfullscreen", inline);
      v.addEventListener("webkitpresentationmodechanged", inline);
      v.setAttribute("webkit-playsinline", "");
      v.playsInline = true;
      if (src) v.src = src;
      return () => {
        events.forEach(name => v.removeEventListener(name, draw));
        v.removeEventListener("webkitbeginfullscreen", inline);
        v.removeEventListener("webkitpresentationmodechanged", inline);
        cancelAnimationFrame(id);
      };
    }, [src,phone]);
    return <>
      {phone ? <audio {...props} ref={node=>{decoder.current=node;}} aria-hidden="true"/> :
      <video {...props} ref={node=>{decoder.current=node;}} className="decoder" playsInline controls={false}
        disablePictureInPicture aria-hidden="true" tabIndex={-1}/>}
      <canvas className="video-screen" ref={screen} width={960} height={540}/>
    </>;
  }
);

// A phone never receives a video stream. The audio track provides the media clock.
function playSheets(clock: SheetClock, canvas: HTMLCanvasElement, src: string) {
  const sheets = new Map<number, HTMLImageElement>();
  const ctx = canvas.getContext("2d")!;
  let raf = 0, last = -1, disposed = false;
  function load(n: number) {
    if (sheets.has(n) || n >= clock.duration) return;
    const image = new Image();
    sheets.set(n, image);
    image.onload = () => { if (!disposed) paint(); };
    image.onerror = () => window.setTimeout(() => {
      if (sheets.get(n) === image) sheets.delete(n);
    }, 1000);
    image.src = src + "/inline?second=" + n;
  }
  function paint() {
    cancelAnimationFrame(raf);
    const frame = Math.floor(clock.currentTime * 16);
    const n = Math.floor(frame / 16);
    for (const [k,img] of sheets) {
      const kept = clock.keep && k >= Math.floor(clock.keep[0]) && k <= Math.floor(clock.keep[1]);
      const next = clock.soon !== undefined && (k === clock.soon || k === clock.soon + 1);
      if (!kept && !next && (k < n-1 || k > n+2)) {
        img.onload = img.onerror = null;
        img.removeAttribute("src");
        sheets.delete(k);
      }
    }
    load(n);
    if (!clock.paused) { load(n+1); load(n+2); }
    const image = sheets.get(n);
    if (frame !== last && image?.naturalWidth) {
      const w = image.naturalWidth/4, h = image.naturalHeight/4;
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width=w; canvas.height=h;
      }
      ctx.drawImage(image,frame%4*w,Math.floor(frame%16/4)*h,w,h,0,0,w,h);
      last=frame;
    }
    if (!clock.paused && !clock.ended) raf=requestAnimationFrame(paint);
  }
  clock.frameReady = time => {
    const n = Math.floor(time);
    if (n >= clock.duration) return true;
    load(n);
    return !!sheets.get(n)?.naturalWidth;
  };
  const events=["play","pause","seeked","loadedmetadata","ended"];
  events.forEach(event=>clock.addEventListener(event,paint));
  clock.src=src+"/inline";
  paint();
  return () => {
    disposed=true;
    delete clock.frameReady;
    cancelAnimationFrame(raf);
    events.forEach(event=>clock.removeEventListener(event,paint));
    sheets.forEach(img=>{img.onload=img.onerror=null;img.removeAttribute("src");});
  };
}
