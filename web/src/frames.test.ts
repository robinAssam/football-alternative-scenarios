import { expect, test } from "vitest";
import type { Pass, Track } from "./api";
import { frameAt, passAt, positionAt, seekTime } from "./frames";

test("every frame's own time and seek time give that frame", () => {
  for (const fps of [25, 29.97, 50]) {
    for (let frame = 0; frame < 625; frame++) {
      expect(frameAt(frame / fps, fps, 625)).toBe(frame);
      expect(frameAt(seekTime(frame, fps), fps, 625)).toBe(frame);
    }
  }
});

test("times outside the clip give its first or last frame", () => {
  expect(frameAt(-1, 25, 625)).toBe(0);
  expect(frameAt(25, 25, 625)).toBe(624);
});

test("when one pass ends as the next begins, only the next is shown", () => {
  const pass = (start_frame: number, end_frame: number) => ({ start_frame, end_frame }) as Pass;
  const passes = [pass(10, 20), pass(20, 30)];
  expect(passAt(passes, 9)).toBeUndefined();
  expect(passAt(passes, 19)).toBe(passes[0]);
  expect(passAt(passes, 20)).toBe(passes[1]);
  expect(passAt(passes, 30)).toBeUndefined();
});

test("a missing position is null, and zero is a position", () => {
  const track = { x: [0, null], y: [0, null] } as Track;
  expect(positionAt(track, 0)).toEqual({ x: 0, y: 0 });
  expect(positionAt(track, 1)).toBeNull();
  expect(positionAt(undefined, 0)).toBeNull();
});
