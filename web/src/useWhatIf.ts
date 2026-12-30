import { useEffect, useState } from "react";
import { type Aim, askWhatIf, type Clip, type Estimate, getEstimate, getSafer, type Moved, type Track } from "./api";
import { holderAt, latest, nextPassBy } from "./frames";

interface Question {
  clip: string;
  frame: number;
  aim?: Aim;
  moves: Moved[]; // every move, in order, so that they can be undone one by one
}

const NONE: Moved[] = [];

/** The what-if for the paused frame: the players moved in it, and a pass. It belongs to that frame and clip only. */
export function useWhatIf(clip: Clip, tracks: Track[], frame: number, playing: boolean) {
  const holder = playing ? undefined : holderAt(clip.passes, tracks, frame);
  const realIndex = holder ? nextPassBy(clip.passes, holder, frame) : undefined;
  const [stored, setStored] = useState<Question>({ clip: clip.id, frame, moves: NONE });
  const [answer, setAnswer] = useState<Loaded>();
  const [real, setReal] = useState<Loaded>();
  const [safer, setSafer] = useState<Loaded>();
  const question = stored.clip === clip.id && stored.frame === frame && !playing ? stored : undefined;
  const moves = question?.moves ?? NONE;
  const asked = holder && question?.aim ? question : undefined;

  useEffect(() => {
    if (!asked?.aim || !holder) return;
    return load(askWhatIf(clip.id, asked.frame, holder, asked.aim, latest(asked.moves)), asked, setAnswer);
  }, [clip.id, asked, holder]);

  useEffect(() => {
    if (realIndex === undefined) return;
    const stopReal = load(getEstimate(clip.id, realIndex), `${clip.id} ${realIndex}`, setReal);
    const stopSafer = load(getSafer(clip.id, realIndex), `${clip.id} ${realIndex}`, setSafer);
    return () => {
      stopReal();
      stopSafer();
    };
  }, [clip.id, realIndex]);

  const change = (next: Partial<Question>) =>
    setStored({ aim: question?.aim, moves, ...next, clip: clip.id, frame });
  return {
    holder,
    realPass: realIndex === undefined ? undefined : clip.passes[realIndex],
    /** Players can be moved in any paused frame, also when nobody has the ball. */
    canMove: !playing,
    moved: latest(moves),
    // Answers to an earlier question are never shown for this one.
    answer: asked && answer?.for === asked ? answer : undefined,
    real: real?.for === `${clip.id} ${realIndex}` ? real : undefined,
    /** A safer pass than the real one. Loaded without an estimate if there was none. */
    safer: safer?.for === `${clip.id} ${realIndex}` ? safer : undefined,
    asked: Boolean(asked),
    aim: (aim: Aim) => change({ aim }),
    move: (player: Moved) => change({ moves: [...moves, player] }),
    undo: () => change({ moves: moves.slice(0, -1) }),
    clear: () => setStored({ clip: clip.id, frame, moves: NONE }),
  };
}

interface Loaded {
  for: unknown;
  estimate?: Estimate;
  error?: string;
}

function load(request: Promise<Estimate | null>, question: unknown, done: (result: Loaded) => void) {
  let current = true;
  request.then(
    (estimate) => current && done({ for: question, estimate: estimate ?? undefined }),
    (reason: Error) => current && done({ for: question, error: reason.message }),
  );
  return () => {
    current = false;
  };
}
