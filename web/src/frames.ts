import type { Estimate, Moved, Pass, Team, Track } from "./api";

export const clampFrame = (frame: number, frames: number) => Math.min(Math.max(frame, 0), frames - 1);

/** The frame shown at a video time. Frame k is on screen from k / fps. */
export const frameAt = (seconds: number, fps: number, frames: number) =>
  // The small addition absorbs rounding: 0.04 s * 25 must not become 0.9999.
  clampFrame(Math.floor(seconds * fps + 0.01), frames);

/** A time in the middle of a frame, so a seek cannot land on its neighbour. */
export const seekTime = (frame: number, fps: number) => (frame + 0.5) / fps;

export const formatTime = (frame: number, fps: number) => `${(frame / fps).toFixed(1)} s`;

export const shirt = (id: string) => `#${id.slice(1)}`;

export const fullName = (id: string) => `${id[0] === "H" ? "Home" : "Away"} ${shirt(id)}`;

export const passAt = (passes: Pass[], frame: number) =>
  passes.find((pass) => pass.start_frame <= frame && frame < pass.end_frame);

export function positionAt(track: Track | undefined, frame: number) {
  const x = track?.x[frame];
  const y = track?.y[frame];
  return x == null || y == null ? null : { x, y };
}

const REACH = 5; // metres: further from the ball than this, a player does not have it

/** Who has the ball: the one who plays the next pass, or received the last. Nobody while it is on its way. */
export function holderAt(passes: Pass[], tracks: Track[], frame: number): string | undefined {
  const flying = passAt(passes, frame);
  if (flying && flying.start_frame !== frame) return undefined;
  const next = passes.find((pass) => pass.start_frame >= frame);
  const id = next?.from_id ?? passes.at(-1)?.to_id;
  const player = positionAt(
    tracks.find((track) => track.id === id),
    frame,
  );
  const ball = positionAt(
    tracks.find((track) => track.role === "ball"),
    frame,
  );
  if (!id || !player || !ball) return undefined;
  return Math.hypot(player.x - ball.x, player.y - ball.y) <= REACH ? id : undefined;
}

/** The team on the ball: the one whose pass is on its way, or who plays the next. */
export function attackingAt(passes: Pass[], frame: number): Team | undefined {
  const pass = passAt(passes, frame) ?? passes.find(({ start_frame }) => start_frame >= frame);
  const last = passes.at(-1);
  if (pass || !last) return pass?.team;
  return last.completed === (last.team === "Home") ? "Home" : "Away"; // a lost last pass changes the team
}

/** Where each moved player ended up, after any number of moves. */
export const latest = (moves: Moved[]) => [...new Map(moves.map((move) => [move.id, move])).values()];

/** Index of the next pass this player really played. */
export function nextPassBy(passes: Pass[], id: string, frame: number): number | undefined {
  const index = passes.findIndex((pass) => pass.start_frame >= frame);
  return passes[index]?.from_id === id ? index : undefined;
}

export function formatRange(low: number, high: number) {
  const [from, to] = [Math.round(low * 100), Math.round(high * 100)];
  return from === to ? `about ${from}%` : `${from}–${to}%`;
}

/** Goals per 100 passes, with a sign. */
export function formatWorth(value: number) {
  const text = Math.abs(value * 100).toFixed(1);
  if (text === "0.0") return text;
  return (value < 0 ? "−" : "+") + text;
}

const SAFER = 10; // points of safety, the same as SAFER in what_if.py

/** The labels of each suggested pass. They come with the safest first. */
export function labelSuggested(passes: Estimate[]) {
  const highest = Math.max(...passes.map((pass) => pass.value));
  return passes.map((pass, i) => [i === 0 && "Safest", pass.value === highest && "Highest value"].filter((label) => label !== false));
}

/** The suggestion an arrow leads to. Before one is chosen, they start at either end. */
export function turn(chosen: number | undefined, by: 1 | -1, count: number) {
  if (chosen === undefined) return by === 1 ? 0 : count - 1;
  return (chosen + by + count) % count;
}

/** One sentence on a safer pass, saying what it would have given up. */
export function compareSafer(real: Estimate, safer?: Estimate) {
  if (!safer?.receiver_id) {
    return `No teammate offered a clearly safer pass, which means at least ${SAFER} safety points more than the real one.`;
  }
  const [before, after] = [real.value, safer.value].map(formatWorth);
  const worth =
    before === after ? "worth the same" : `worth ${safer.value > real.value ? "more" : "less"} (${after} against ${before})`;
  return `A pass to ${shirt(safer.receiver_id)} was safer (${safer.safety} against ${real.safety}) and ${worth}.`;
}
