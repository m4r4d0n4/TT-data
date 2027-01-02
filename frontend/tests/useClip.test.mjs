import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import ts from "typescript";

// Run the real hook with a minimal React, a fake video and a manual timer.
const source = readFileSync(new URL("../src/hooks/useClip.ts", import.meta.url), "utf8");
const { outputText } = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS } });

function run(clip) {
  let tick;
  const react = {
    useState: v => [v, () => {}],
    useRef: current => ({ current }),
    useEffect: fn => { fn(); },
  };
  const window = { setInterval: fn => { tick = fn; return 1; }, clearInterval: () => {} };
  const module = { exports: {} };
  new Function("require", "exports", "module", "window", outputText)(
    () => react, module.exports, module, window);
  const video = {
    currentTime: 0, paused: true, ended: false, seeking: false, playbackRate: 1,
    parentElement: { dataset: {} },
    play() { this.paused = false; return Promise.resolve(); },
    pause() { this.paused = true; },
  };
  module.exports.useClip({ current: video }, clip);
  const at = time => { video.currentTime = time; tick(); };
  return { video, at, tick: () => tick(), phase: () => video.parentElement.dataset.clip };
}

function watched(clip) {
  const player = run(clip);
  player.tick();
  player.at(12);
  player.at(20);
  return player;
}

test("stay pauses at the end and does not move on", () => {
  const { video, tick, phase } = watched({ from: 10, to: 20, stay: true });
  assert.equal(phase(), "done");
  tick();
  assert.equal(video.currentTime, 20);
  assert.equal(video.paused, true);
});

test("playing again after the pause repeats the same rally", () => {
  const { video, tick, phase } = watched({ from: 10, to: 20, stay: true });
  video.play();
  tick();
  assert.equal(video.currentTime, 10);
  tick();
  assert.equal(video.paused, false);
  assert.equal(phase(), "play");
});

test("after seeking back inside the rally, playing goes on and pauses again", () => {
  const { video, at, phase } = watched({ from: 10, to: 20, stay: true });
  video.play();
  at(17);
  assert.equal(video.currentTime, 17);
  at(20.02);
  assert.equal(phase(), "done");
  assert.equal(video.paused, true);
});

test("seeking to a later rally and playing returns to the rally in question", () => {
  const { video, at } = watched({ from: 10, to: 20, stay: true });
  video.play();
  at(35);
  assert.equal(video.currentTime, 10);
});

test("without stay the clip still repeats, or calls onEnd once", () => {
  assert.equal(watched({ from: 10, to: 20 }).video.currentTime, 10);
  let ended = 0;
  const { video, tick } = watched({ from: 10, to: 20, onEnd: () => ended++ });
  video.play();
  tick();
  assert.equal(ended, 1);
  assert.equal(video.currentTime, 20);
});
