import { useEffect, useMemo, useRef, useState, type RefObject } from "react";
import * as THREE from "three";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { api, spinNames, type Body, type Movement, type Point3, type Scene, type Scenes } from "../api/client";
import type { SheetClock } from "./InlineVideo";
import { useClip } from "../hooks/useClip";

const WIDTH = 152.5, LENGTH = 274, NET = 15.25, FLOOR = -76;
const views = ["3/4 limpio", "Seguir bola", "Vídeo", "Arriba", "Lado", "Tus ojos", "Rival"] as const;
type View = (typeof views)[number];
const colours = { me: 0x16a085, rival: 0xe06d38 };
/** The scene is in centimetres with z upwards; three.js wants y upwards. */
const vec = ([x, y, z]: Point3) => new THREE.Vector3(x, z, y);

/** Where the ball is, or nothing when it is not in play. */
function at(track: Scene["ball"], position: number) {
  const i = Math.max(0, Math.min(track.length - 1, Math.floor(position)));
  const from = track[i], to = track[Math.min(track.length - 1, i + 1)];
  return from && to && vec(from).lerp(vec(to), Math.min(1, Math.max(0, position - i)));
}

const bytes = (text: string) => Uint8Array.from(atob(text), c => c.charCodeAt(0)).buffer;

/** A body skinned to its skeleton, as fitted to the video, with the racket in its hand. */
function player(body: Body, shirt: number) {
  const packed = new Uint16Array(bytes(body.vertices)), cloth = new Uint8Array(bytes(body.cloth));
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(
    Float32Array.from(packed, (v, i) => v / 65535 * body.size + body.origin[i % 3]), 3));
  geometry.setAttribute("skinIndex", new THREE.BufferAttribute(new Uint8Array(bytes(body.bones)), 4));
  geometry.setAttribute("skinWeight", new THREE.BufferAttribute(new Uint8Array(bytes(body.weights)), 4, true));
  const tints = [0x394456, shirt, 0x1e242e, 0xd8e2ec, 0x272f3c, 0xf1f5f9].map(c => new THREE.Color(c));
  const colours = new Float32Array(cloth.length * 3);
  cloth.forEach((kind, i) => tints[kind].toArray(colours, i * 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(colours, 3));
  geometry.setIndex(new THREE.BufferAttribute(new Uint16Array(bytes(body.faces)), 1));
  geometry.computeVertexNormals();
  const skin = new THREE.SkinnedMesh(geometry, new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: .56,
    metalness: .12,
  }));
  skin.castShadow = true;
  skin.frustumCulled = false; // its bounds are those of the resting pose

  const bones = body.offsets.map(offset => {
    const bone = new THREE.Bone();
    bone.position.fromArray(offset);
    return bone;
  });
  bones.forEach((bone, i) => (body.parents[i] < 0 ? skin : bones[body.parents[i]]).add(bone));
  skin.updateMatrixWorld(true);
  skin.bind(new THREE.Skeleton(bones));

  const hand = bones[body.hand];
  const centre = new THREE.Vector3(...body.racket.at), grip = new THREE.Vector3(...body.racket.grip);
  const part = (shape: THREE.BufferGeometry, tint: number) => {
    const mesh = new THREE.Mesh(shape, new THREE.MeshStandardMaterial({ color: tint, roughness: .7 }));
    mesh.castShadow = true;
    hand.add(mesh);
    return mesh;
  };
  const up = new THREE.Vector3(0, 1, 0), normal = new THREE.Vector3(...body.racket.normal);
  [[.45, 0xc92f38], [-.45, 0x15181c]].forEach(([side, tint]) => {
    const blade = part(new THREE.CylinderGeometry(7.6, 7.6, .9, 32), tint);
    blade.position.copy(centre).addScaledVector(normal, side);
    blade.quaternion.setFromUnitVectors(up, normal);
  });
  const way = centre.clone().sub(grip), handle = part(new THREE.CylinderGeometry(1.3, 1.5, way.length() + 3, 12), 0xb98a55);
  handle.position.copy(grip).addScaledVector(way, .4);
  handle.quaternion.setFromUnitVectors(up, way.normalize());

  const next = new THREE.Quaternion(), place = new THREE.Vector3(), aim = new THREE.Vector3(), eyes = new THREE.Vector3();
  const before = bones.map(() => new THREE.Quaternion()), spot = new THREE.Vector3();
  const main = bones[body.parents.findIndex(p => p < 0)];
  return {
    group: skin,
    /** Remember the posture, to leave it little by little. */
    hold() {
      bones.forEach((bone, b) => before[b].copy(bone.quaternion));
      spot.copy(main.position);
    },
    /** ``share``: from the posture held (0) to that of the rally (1). Returns where the eyes are. */
    move({ root, turns }: Movement, position: number, share: number) {
      const i = Math.max(0, Math.min(root.length - 1, Math.floor(position))), k = Math.min(root.length - 1, i + 1);
      const part = Math.min(1, Math.max(0, position - i));
      bones.forEach((bone, b) => {
        bone.quaternion.fromArray(turns[i], b * 4).slerp(next.fromArray(turns[k], b * 4), part);
        if (share < 1) bone.quaternion.copy(next.copy(before[b]).slerp(bone.quaternion, share));
      });
      place.fromArray(root[i]).lerp(aim.fromArray(root[k]), part);
      main.position.copy(share < 1 ? aim.copy(spot).lerp(place, share) : place);
      skin.updateMatrixWorld(true);
      return bones[body.head].getWorldPosition(eyes).setY(eyes.y + 8).clone();
    },
  };
}

function texture(paint: (ctx: CanvasRenderingContext2D) => void, size = 256) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  paint(canvas.getContext("2d")!);
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  return map;
}

function radial(inner: string, outer: string) {
  return texture(ctx => {
    const gradient = ctx.createRadialGradient(128, 128, 0, 128, 128, 128);
    gradient.addColorStop(0, inner);
    gradient.addColorStop(1, outer);
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, 256, 256);
  });
}

function hall() {
  const world = new THREE.Scene();
  const x = WIDTH / 2, y = LENGTH / 2;
  world.background = radial("#463d37", "#100f12");
  world.add(new THREE.HemisphereLight(0xe4efff, 0xb69b87, 1.15));
  const top = new THREE.SpotLight(0xffffff, 420000, 0, .8, .75);
  top.position.set(x, 390, y);
  top.target.position.set(x, 0, y);
  const sun = new THREE.DirectionalLight(0xffdfbf, 1.6);
  sun.position.set(390, 240, 20);
  sun.target.position.set(x, 0, y);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  Object.assign(sun.shadow.camera, {left: -350, right: 350, top: 350, bottom: -350, far: 1100});
  world.add(top, top.target, sun, sun.target);

  function solid(shape: THREE.BufferGeometry, place: Point3, color: number) {
    const mesh = new THREE.Mesh(shape, new THREE.MeshStandardMaterial({ color, roughness: .78 }));
    mesh.position.copy(vec(place));
    mesh.receiveShadow = true;
    world.add(mesh);
    return mesh;
  }
  const box = ([w, l, h]: Point3, place: Point3, color = 0x171b22) =>
    solid(new THREE.BoxGeometry(w, h, l), place, color);
  solid(new RoundedBoxGeometry(WIDTH - 2, 7, LENGTH - 2, 2, 1), [x, y, -5.5], 0x1a202c);
  box([WIDTH, LENGTH, 2.5], [x, y, -1.25], 0x205399);
  for (const side of [1, WIDTH - 1]) box([2, LENGTH, .1], [side, y, .05], 0xffffff);
  for (const end of [1, LENGTH - 1]) box([WIDTH - 4, 2, .1], [x, end, .05], 0xffffff);
  box([.4, LENGTH - 4, .1], [x, y, .05], 0xffffff);
  for (const px of [15, WIDTH - 15]) for (const py of [35, LENGTH - 35]) {
    const leg = box([5, 5, 60], [px, py, -39]);
    leg.material.metalness = .6;
    const sign = py < y ? 1 : -1;
    box([3, 3, 74], [px, py + sign * 27, -34]).rotation.x = sign * Math.PI / 4;
    const wheel = solid(new THREE.CylinderGeometry(5, 5, 4, 24), [px, py, FLOOR + 5], 0x090a0d);
    wheel.rotation.z = Math.PI / 2;
    solid(new THREE.CylinderGeometry(2, 2, 4.5, 16), [px, py, FLOOR + 5], 0x707680).rotation.z = Math.PI / 2;
  }
  const mesh = texture(ctx => {
    ctx.fillStyle = "#10151d";
    ctx.fillRect(0, 0, 16, 3);
    ctx.fillRect(0, 0, 3, 16);
  }, 16);
  mesh.wrapS = mesh.wrapT = THREE.RepeatWrapping;
  mesh.repeat.set(144, 12);
  const net = new THREE.Mesh(new THREE.PlaneGeometry(WIDTH + 30.5, NET),
    new THREE.MeshBasicMaterial({ map: mesh, transparent: true, opacity: .8, depthWrite: false, side: THREE.DoubleSide }));
  net.position.set(x, NET / 2, y);
  world.add(net);
  box([WIDTH + 30.5, .9, 1.5], [x, y, NET - .75], 0xffffff);
  for (const px of [-15.25, WIDTH + 15.25]) {
    box([2, 2, NET + 5], [px, y, NET / 2 - 2.5], 0x48515a);
    box([18, 3, 2], [px < 0 ? -8 : WIDTH + 8, y, -4], 0x48515a);
  }
  return world;
}

/** Split at events and missing frames. Tube rings use frame time, not arc length. */
function trails(scene: Scene, world: THREE.Scene) {
  const arcs = [];
  let leg = -1;
  for (let start = 0; start + 1 < scene.ball.length;) {
    while (scene.events[leg + 1]?.time <= scene.start + (start + .5) / scene.fps) leg++;
    const limit = Math.round(((scene.events[leg + 1]?.time ?? scene.end) - scene.start) * scene.fps);
    const points = [];
    for (let i = start; i <= limit && scene.ball[i]; i++) points.push(vec(scene.ball[i]!));
    if (points.length < 2) { start++; continue; }
    const count = points.length - 1;
    const curve = new THREE.CatmullRomCurve3(points);
    curve.getPointAt = curve.getPoint.bind(curve);
    curve.getTangentAt = curve.getTangent.bind(curve);
    const geometry = new THREE.TubeGeometry(curve, count * 4, .95, 6);
    const colors = [];
    const estimated = (scene.flights[leg] ?? "seen") !== "seen";
    for (let i = 0; i <= count * 4; i++) {
      const k = Math.min(count - 1, Math.floor(i / 4));
      const speed = points[k].distanceTo(points[k + 1]) * scene.fps * .036;
      const color = estimated ? new THREE.Color(0xff594e)
        : new THREE.Color(0xffd34d).lerp(new THREE.Color(0xff7a1a), Math.min(1, speed / 90));
      for (let j = 0; j <= 6; j++) colors.push(color.r, color.g, color.b);
    }
    geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
    const tube = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
      vertexColors: true, transparent: true, depthWrite: false, toneMapped: false,
    }));
    world.add(tube);
    arcs.push({ tube, start, count });
    start += count;
  }
  return arcs;
}

/** Hits with what the flight of the ball tells about them. */
function describe(scene: Scene) {
  const hits = scene.events.map((e, i) => ({ ...e, i })).filter(e => e.kind === "hit");
  return hits.map(({ i, time, side, at: from }) => {
    const next = scene.events[i + 1];
    const frames = scene.ball.slice(Math.round((time - scene.start) * scene.fps));
    const cross = frames.findIndex((b, k) => {
      const last = frames[k-1];
      return b && last && (b[1] - LENGTH / 2) * (last[1] - LENGTH / 2) <= 0;
    });
    const seen = scene.flights[i] === "seen";
    const landing = scene.events.slice(i + 1).find(e => e.kind !== "bounce" || (e.at[1] < LENGTH / 2) === (side === "near"));
    const over = seen && landing?.kind === "bounce" && cross > 0 ? frames[cross]![2] - NET : null;
    const speed = next && seen ? Math.hypot(...from.map((v, k) => v - next.at[k])) / (next.time - time) * .036 : 0;
    return { time, seen, mine: side === scene.me, over, speed };
  });
}

type Shots = ReturnType<typeof describe>;
/** Milliseconds the players take to go from the end of a rally to the start of another. */
const WALK = 1000;
/** The same when the match is shown whole, where they hardly have to move. */
const STEP = 300;

/** The hall and both players. It lasts as long as the match is open; the rallies pass through it. */
function stage(box: HTMLElement, players: () => boolean, clock: () => { time: number; rate: number } | undefined,
  view: () => View, tell: (hit: number) => void) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  box.append(renderer.domElement);
  const world = hall();
  const camera = new THREE.PerspectiveCamera(40, 16 / 9, 5, 3000);
  const orbit = new OrbitControls(camera, renderer.domElement);
  orbit.maxPolarAngle = 1.65;
  orbit.minDistance = 120;
  orbit.maxDistance = 1000;
  const size = new ResizeObserver(() => renderer.setSize(box.clientWidth, box.clientWidth * 9 / 16));
  size.observe(box);

  const people: { mine: boolean; body: ReturnType<typeof player> }[] = [];
  const ball = new THREE.Mesh(new THREE.SphereGeometry(2.5, 24, 18),
    new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: 0x999999 }));
  const shadow = new THREE.Mesh(new THREE.PlaneGeometry(2, 2),
    new THREE.MeshBasicMaterial({ map: radial("#000000", "transparent"), transparent: true, depthWrite: false }));
  renderer.localClippingEnabled = true;
  shadow.material.clippingPlanes = [
    new THREE.Plane(new THREE.Vector3(1, 0, 0), 0),
    new THREE.Plane(new THREE.Vector3(-1, 0, 0), WIDTH),
    new THREE.Plane(new THREE.Vector3(0, 0, 1), 0),
    new THREE.Plane(new THREE.Vector3(0, 0, -1), LENGTH),
  ];
  shadow.rotation.x = -Math.PI / 2;
  world.add(ball, shadow);
  const circle = new THREE.CircleGeometry(3, 32);
  const cyan = new THREE.MeshBasicMaterial({ color: 0x3fe0ff, toneMapped: false });
  const wave = new THREE.Mesh(new THREE.RingGeometry(.95, 1, 64),
    new THREE.MeshBasicMaterial({ color: 0xd5faff, transparent: true, toneMapped: false, depthWrite: false }));
  wave.rotation.x = -Math.PI / 2;
  world.add(wave);
  let arcs: ReturnType<typeof trails> = [];
  let marks: { ring: THREE.Mesh; time: number }[] = [];
  function clean() {
    marks.forEach(m => world.remove(m.ring));
    for (const { tube } of arcs) {
      world.remove(tube);
      tube.geometry.dispose();
      tube.material.dispose();
    }
  }

  const middle = new THREE.Vector3(WIDTH / 2, 5, LENGTH / 2);
  let scene: Scene | undefined, coming: Scene | undefined, shots: Shots = [];
  let since = 0, still = 0, walk = 0, steps = WALK, now = 0, last = 0;
  let shown: View | undefined, moved = true, frame = 0, told = -2;

  function enter(next: Scene) {
    people.forEach(p => p.body.hold());
    // A change of ends is not walked through the table: it happens in the dark.
    walk = scene?.me === next.me ? steps : 0;
    scene = next;
    coming = undefined;
    now = scene.start;
    since = performance.now();
    if (shown === "Vídeo") moved = true;
    shots = describe(scene);
    told = -2;
    box.classList.remove("dark");
    clean();
    arcs = trails(scene, world);
    marks = scene.events.filter(e => e.kind === "bounce").map(e => {
      const ring = new THREE.Mesh(circle, cyan);
      ring.rotation.x = -Math.PI / 2;
      ring.position.set(e.at[0], .3, e.at[1]);
      world.add(ring);
      return { ring, time: e.time };
    });
  }

  const draw = () => {
    frame = requestAnimationFrame(draw);
    const instant = performance.now(), passed = Math.min(.1, (instant - last) / 1000);
    last = instant;
    if (coming && instant - still > 350) enter(coming);
    if (!scene) return;
    // The clock of the video goes in small jumps on some phones: follow it without copying them.
    const media = coming ? undefined : clock();
    if (media) {
      const ahead = now + passed * media.rate;
      now = media.rate && Math.abs(media.time - ahead) < .2 ? ahead + (media.time - ahead) * .1 : media.time;
    }
    const time = Math.min(scene.end, Math.max(scene.start, now));
    const position = (time - scene.start) * scene.fps;
    const part = walk ? Math.min(1, (instant - since) / walk) : 1, share = part * part * (3 - 2 * part);
    renderer.shadowMap.enabled = players();
    const eyes = new Map<boolean, THREE.Vector3>();
    for (const p of people) {
      const movement = players() && scene.players[(scene.me === "near") === p.mine ? "near" : "far"];
      p.body.group.visible = !!movement;
      if (movement) eyes.set(p.mine, p.body.move(movement, position, share));
    }
    const place = (!players() || part === 1) && at(scene.ball, position);
    ball.visible = !!place;
    if (place) ball.position.copy(place);
    shadow.visible = !!place && place.x >= 0 && place.x <= WIDTH && place.z >= 0 && place.z <= LENGTH;
    if (place && shadow.visible) {
      const height = Math.max(0, place.y);
      const radius = 3 + height * .07;
      shadow.position.set(place.x, .2, place.z);
      shadow.scale.setScalar(radius);
      shadow.material.opacity = .78 / (1 + height / 30);
    }
    const hit = shots.filter(s => s.time <= time).length - 1;
    const stroke = shots[hit];
    const first = stroke ? Math.round((stroke.time - scene.start) * scene.fps) : 0;
    const prevHit = hit >= 1 ? Math.round((shots[hit - 1].time - scene.start) * scene.fps) : 0;
    const ghostFrom = hit >= 2 ? Math.round((shots[hit - 2].time - scene.start) * scene.fps) : 0;
    for (const { tube, start, count } of arcs) {
      const keep = position > start && start >= ghostFrom;
      tube.visible = keep;
      if (!keep) continue;
      tube.geometry.setDrawRange(0, Math.floor(Math.min(count, Math.max(0, position - start)) * 4) * 36);
      tube.material.opacity = start < first ? (start >= prevHit ? .20 : .10) : .95;
    }
    wave.visible = false;
    const pastMarks = marks.filter(m => time >= m.time);
    const keepMarks = new Set(pastMarks.slice(-4));
    for (const m of marks) {
      const age = time - m.time;
      m.ring.visible = keepMarks.has(m);
      if (age >= 0 && age < .45) {
        wave.visible = true;
        wave.position.copy(m.ring.position).y = .4;
        wave.scale.setScalar(4 + 18 * age / .45);
        wave.material.opacity = 1 - age / .45;
      }
    }
    const seen = view();
    const inside = seen === "Tus ojos" || seen === "Rival";
    orbit.enabled = seen !== "Vídeo" && seen !== "Seguir bola" && !inside;
    // From inside, only the racket is left: the bones carry it, not the skin.
    for (const p of people) p.body.group.material.visible = !inside || p.mine !== (seen === "Tus ojos");
    if (seen !== shown || moved) {
      shown = seen;
      moved = false;
      camera.fov = seen === "Vídeo" ? scene.camera.fov : inside ? 68 : seen === "Seguir bola" ? 36 : 40;
      camera.updateProjectionMatrix();
      orbit.target.copy(middle);
      if (seen === "3/4 limpio") {
        orbit.target.y = -20;
        camera.position.set(WIDTH / 2 + 315, 195, LENGTH / 2 + 330);
      }
      if (seen === "Seguir bola") camera.position.set(WIDTH / 2 + 310, 155, LENGTH / 2 + 185);
      if (seen === "Lado") camera.position.set(WIDTH / 2 + 500, 150, LENGTH / 2 + 110);
      if (seen === "Arriba") camera.position.set(WIDTH / 2 + 1, 660, LENGTH / 2);
      orbit.update();
    }
    if (seen === "Vídeo") {
      camera.position.copy(vec(scene.camera.position));
      camera.lookAt(camera.position.clone().add(vec(scene.camera.forward)));
    } else if (seen === "Seguir bola") {
      orbit.target.lerp(place || middle, 1 - Math.exp(-passed * 6));
      camera.position.copy(orbit.target).add(new THREE.Vector3(310, 155, 185));
      camera.lookAt(orbit.target);
    } else if (inside) {
      const mine = seen === "Tus ojos";
      const head = eyes.get(mine);
      if (head) camera.position.copy(head);
      const far = (scene.me === "near") === mine ? 40 : LENGTH - 40;
      camera.lookAt(WIDTH / 2, 0, far);
    }
    if (hit !== told) { told = hit; tell(hit); }
    renderer.render(world, camera);
  };
  draw();
  return {
    install(bodies: Record<"me" | "rival", Body>) {
      for (const side of ["me", "rival"] as const) {
        const body = player(bodies[side], colours[side]);
        people.push({ mine: side === "me", body });
        world.add(body.group);
      }
    },
    /** Go on to another rally. Returns how long it takes to be in place. */
    show(next: Scene, flow: boolean) {
      steps = flow ? STEP : WALK;
      if (!scene || !players()) { enter(next); return 0; }
      if (scene.me === next.me) { enter(next); return steps; }
      coming = next;
      still = performance.now();
      box.classList.add("dark");
      return WALK;
    },
    reset() { moved = true; },
    close() {
      cancelAnimationFrame(frame);
      size.disconnect();
      orbit.dispose();
      clean();
      circle.dispose();
      cyan.dispose();
      if (world.background instanceof THREE.Texture) world.background.dispose();
      people.forEach(p => p.body.group.skeleton.dispose());
      world.traverse(o => {
        if (o instanceof THREE.DirectionalLight) o.shadow.dispose();
        if (o instanceof THREE.Mesh) o.material.map?.dispose();
        if (o instanceof THREE.Mesh) { o.geometry.dispose(); (o.material as THREE.Material).dispose(); }
      });
      renderer.dispose();
      renderer.domElement.remove();
    },
  };
}

interface Props {
  id: string; rally: number; video: RefObject<HTMLMediaElement>;
  /** Rally that comes next, to have it ready in time. */
  next?: number;
  /** The video leads and the scene follows it, instead of playing only this rally. */
  flow?: boolean;
  /** Called when the rally ends. Without it the rally repeats. */
  onEnd?: () => void;
  bodiesReady?: boolean; ready?: boolean;
  spins?: Scenes["spins"];
}

export function Scene3D({ id, rally, video, next, flow = false, onEnd, spins, bodiesReady, ready }: Props) {
  const holder = useRef<HTMLDivElement>(null);
  const [scene, setScene] = useState<Scene>();
  /** The rally whose players are already in place, so that it can start. */
  const [placed, setPlaced] = useState<Scene>();
  const [installed, setInstalled] = useState(false);
  const [players, setPlayers] = useState(false);
  const available = installed && !!(scene?.players.near || scene?.players.far);
  const canShowPlayers = installed && (Boolean(ready) || !!(scene?.players.near || scene?.players.far));
  const visible = useRef(false);
  visible.current = players && available;
  const [error, setError] = useState("");
  const [view, setView] = useState<View>("3/4 limpio");
  const [slow, setSlow] = useState(false);
  const [hit, setHit] = useState(-1);
  const chosen = useRef(view);
  chosen.current = !visible.current && (view === "Tus ojos" || view === "Rival") ? "3/4 limpio" : view;
  const playing = useRef<Scene>();
  playing.current = placed === scene ? scene : undefined;
  const hallway = useRef<ReturnType<typeof stage>>();
  const loaded = useRef(new Map<number, Promise<Scene>>());
  useClip(video, !flow && scene && placed === scene ? { from: scene.start, to: scene.end - .05, rate: slow ? .35 : 1, onEnd } : undefined);
  const shots = useMemo(() => scene ? describe(scene) : [], [scene]);

  const wantPlayers = Boolean(ready && players);
  useEffect(() => {
    let current = true;
    const kept = loaded.current;
    const load = (n: number) => {
      const found = kept.get(n) ?? api.scene(id, n);
      kept.set(n, found);
      found.catch(() => kept.delete(n));
      return found;
    };
    setError("");
    const cached = kept.has(rally);
    load(rally).then(async found => {
      if (current && cached && wantPlayers && found.quality !== "gap" && !found.players.near && !found.players.far) {
        kept.delete(rally);
        found = await load(rally).catch(() => found);
      }
      if (!current) return;
      setScene(found);
      const v = video.current as SheetClock | null;
      if (v) v.soon = undefined;
      if (next === undefined) return;
      const { start } = await load(next);
      if (!current || !v || flow) return;
      v.soon = Math.floor(start);
      v.frameReady?.(v.soon);
      v.frameReady?.(v.soon + 1);
    }).catch(e => { if (current) setError(String(e)); });
    for (const n of kept.keys()) if (n !== rally && n !== next) kept.delete(n);
    return () => { current = false; };
  }, [id, rally, next, flow, video, wantPlayers]);
  useEffect(() => {
    if (!holder.current) return;
    try {
      hallway.current = stage(holder.current, () => visible.current, () => {
        const v = video.current, on = playing.current;
        if (!v || !on || v.currentTime < on.start - .3 || v.currentTime > on.end + .3) return;
        return { time: v.currentTime, rate: v.paused || v.seeking ? 0 : v.playbackRate };
      }, () => chosen.current, setHit);
    } catch { setError("Este navegador no puede mostrar 3D."); }
    return () => { hallway.current?.close(); hallway.current = undefined; };
  }, [video]);

  useEffect(() => {
    if (bodiesReady === false || installed) return;
    let current = true;
    api.bodies(id).then(bodies => {
      if (!current || !hallway.current) return;
      hallway.current.install(bodies);
      setInstalled(true);
    }).catch(() => undefined);
    return () => { current = false; };
  }, [id, bodiesReady, installed]);

  const leads = useRef(flow);
  leads.current = flow;
  useEffect(() => {
    if (!scene || !hallway.current) return;
    const wait = hallway.current.show(scene, leads.current);
    if (!wait || leads.current) { setPlaced(scene); return; }
    // Meanwhile, the video gets ready too.
    if (video.current) video.current.currentTime = scene.start;
    // It takes a moment to start, which overlaps with the last steps.
    const timer = window.setTimeout(() => setPlaced(scene), wait - 350);
    return () => window.clearTimeout(timer);
  }, [scene, video]);

  useEffect(() => {
    if (flow && video.current) video.current.playbackRate = slow ? .35 : 1;
  }, [flow, slow, video]);

  const shot = shots[hit];
  const spin = shot && spins?.find(s => s.rally === rally && Math.abs(s.time - shot.time) < .02)?.spin;
  return <>
    {error && <p className="error" role="alert">{error}</p>}
    <div className="scene" ref={holder}/>
    <p className="shot" aria-live="off">{shot ? <>
      <strong className={shot.mine ? "me" : "rival"}>{shot.mine ? "Tú" : "Rival"}</strong> · golpe {hit + 1} {shot.seen ? <> · unos {Math.round(shot.speed)} km/h</> : <> · la bola casi no se ve</>}
      {spin && <> · <strong>{spinNames[spin]}</strong></>}
      {shot.over !== null && <> · pasa {Math.max(0, Math.round(shot.over))} cm sobre la red</>}
    </> : scene?.quality === "gap" ? "Entre jugadas" : "Lanzamiento del saque"}</p>
    <div className="views scene-style">
      <button aria-pressed={!visible.current} onClick={() => {
        setPlayers(false);
        if (view === "Tus ojos" || view === "Rival") setView("3/4 limpio");
      }}>Solo bola</button>
      <button disabled={!canShowPlayers} aria-pressed={visible.current} onClick={() => setPlayers(true)}>Con jugadores</button>
    </div>
    <div className="views">{views.filter(name => visible.current || (name !== "Tus ojos" && name !== "Rival")).map(name => <button key={name} aria-pressed={chosen.current === name}
      onClick={() => { hallway.current?.reset(); setView(name); }}>{name}</button>)}</div>
    <button aria-pressed={slow} onClick={() => setSlow(!slow)}>Cámara lenta</button>
    <details><summary>Cómo se lee</summary><p className="muted small">En «Arriba» y «Lado» gira la escena con un dedo y acércala con dos.
      La bola y la mesa están calculadas con el vídeo. El sitio de la pala sale del vídeo cuando se ve, y su inclinación,
      de cómo cambia la bola al golpearla. Lo que la cámara no ve, como un brazo tapado, es una estimación.
      La estela roja marca los tramos en que la bola no se distingue bien.</p></details>
  </>;
}
