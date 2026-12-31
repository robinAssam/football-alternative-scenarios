import { expect, test } from "vitest";
import type { Estimate, Pass, Track } from "./api";
import { attackingAt, compareSafer, formatRange, formatWorth, frameAt, holderAt, labelSuggested, latest, nextPassBy, passAt, positionAt, seekTime, turn } from "./frames";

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

test("the attacking team keeps a pass on its way, and a lost last pass changes it", () => {
  const pass = (start_frame: number, team: string, completed: boolean) =>
    ({ start_frame, end_frame: start_frame + 10, team, completed }) as Pass;
  const passes = [pass(10, "Home", false), pass(30, "Away", false)];
  expect([0, 15, 20, 35, 50].map((frame) => attackingAt(passes, frame))).toEqual(["Home", "Home", "Away", "Away", "Home"]);
  expect(attackingAt([pass(10, "Away", true)], 50)).toBe("Away");
  expect(attackingAt([], 0)).toBeUndefined();
});

test("a player moved twice counts once, and undoing goes back one step", () => {
  const moves = [
    { id: "H7", x: 1, y: 1 },
    { id: "A6", x: 2, y: 2 },
    { id: "H7", x: 3, y: 3 },
  ];
  expect(latest(moves)).toEqual([moves[2], moves[1]]);
  expect(latest(moves.slice(0, -1))).toEqual([moves[0], moves[1]]);
});

test("a missing position is null, and zero is a position", () => {
  const track = { x: [0, null], y: [0, null] } as Track;
  expect(positionAt(track, 0)).toEqual({ x: 0, y: 0 });
  expect(positionAt(track, 1)).toBeNull();
  expect(positionAt(undefined, 0)).toBeNull();
});

const still = (id: string, x: number, role = "player") =>
  ({ id, role, x: Array(60).fill(x), y: Array(60).fill(0) }) as unknown as Track;
const passes = [
  { start_frame: 10, end_frame: 20, from_id: "A1", to_id: "A2" },
  { start_frame: 30, end_frame: 40, from_id: "A2", to_id: "A3" },
] as Pass[];

test("the ball belongs to the next passer, then the last receiver, and to nobody in flight", () => {
  const near = [still("ball", 0, "ball"), still("A1", 1), still("A2", 1), still("A3", 1)];
  const holders = [5, 10, 11, 19, 20, 30, 35, 40, 59].map((frame) => holderAt(passes, near, frame));
  expect(holders).toEqual(["A1", "A1", undefined, undefined, "A2", "A2", undefined, "A3", "A3"]);
});

test("a player far from the ball does not have it", () => {
  expect(holderAt(passes, [still("ball", 0, "ball"), still("A1", 9)], 5)).toBeUndefined();
});

test("the real pass is the holder's next one", () => {
  expect(nextPassBy(passes, "A1", 5)).toBe(0);
  expect(nextPassBy(passes, "A2", 20)).toBe(1);
  expect(nextPassBy(passes, "A3", 45)).toBeUndefined();
});

test("numbers are written for people", () => {
  expect(formatRange(0.551, 0.704)).toBe("55–70%");
  expect(formatRange(0.981, 0.984)).toBe("about 98%");
  expect([0.0094, -0.0112, -0.0001].map(formatWorth)).toEqual(["+0.9", "−1.1", "0.0"]);
});

test("the safer pass is compared in words", () => {
  const pass = (receiver_id: string, safety: number, value: number) => ({ receiver_id, safety, value }) as Estimate;
  const real = pass("A18", 42, 0.009);
  expect(compareSafer(real, pass("A6", 80, 0.0064))).toBe(
    "A pass to #6 was safer (80 against 42) and worth less (+0.6 against +0.9).",
  );
  expect(compareSafer(real, pass("A6", 80, 0.012))).toContain("worth more (+1.2 against +0.9)");
  expect(compareSafer(real, pass("A6", 80, 0.00901))).toContain("worth the same");
  expect(compareSafer(real)).toBe(
    "No teammate offered a clearly safer pass, which means at least 10 safety points more than the real one.",
  );
});

test("the safest and the most valuable suggestions are labelled", () => {
  const values = (...all: number[]) => all.map((value) => ({ value }) as Estimate);
  expect(labelSuggested(values(0.008, 0.004, 0.012))).toEqual([["Safest"], [], ["Highest value"]]);
  expect(labelSuggested(values(0.008, 0.004))).toEqual([["Safest", "Highest value"], []]);
  expect(labelSuggested([])).toEqual([]);
});

test("the arrows go round the suggestions", () => {
  expect([turn(undefined, 1, 4), turn(0, 1, 4), turn(3, 1, 4)]).toEqual([0, 1, 0]);
  expect([turn(undefined, -1, 4), turn(3, -1, 4), turn(0, -1, 4)]).toEqual([3, 2, 3]);
});
