import type { Pass, Track } from "./api";

export const clampFrame = (frame: number, frames: number) => Math.min(Math.max(frame, 0), frames - 1);

/** The frame shown at a video time. Frame k is on screen from k / fps. */
export const frameAt = (seconds: number, fps: number, frames: number) =>
  // The small addition absorbs rounding: 0.04 s * 25 must not become 0.9999.
  clampFrame(Math.floor(seconds * fps + 0.01), frames);

/** A time in the middle of a frame, so a seek cannot land on its neighbour. */
export const seekTime = (frame: number, fps: number) => (frame + 0.5) / fps;

export const formatTime = (frame: number, fps: number) => `${(frame / fps).toFixed(1)} s`;

export const shirt = (id: string) => `#${id.slice(1)}`;

export const passAt = (passes: Pass[], frame: number) =>
  passes.find((pass) => pass.start_frame <= frame && frame < pass.end_frame);

export function positionAt(track: Track | undefined, frame: number) {
  const x = track?.x[frame];
  const y = track?.y[frame];
  return x == null || y == null ? null : { x, y };
}
