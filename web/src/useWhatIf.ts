import { useEffect, useState } from "react";
import { type Aim, askWhatIf, type Clip, type Estimate, getEstimate, getSafer, type Moved, type Track } from "./api";
import { holderAt, nextPassBy } from "./frames";

interface Question {
  clip: string;
  frame: number;
  aim?: Aim;
  moved?: Moved;
}

/** The what-if for the paused frame. Moving to another frame, or to other positions, clears it. */
export function useWhatIf(clip: Clip, tracks: Track[], frame: number, playing: boolean) {
  const holder = playing ? undefined : holderAt(clip.passes, tracks, frame);
  const realIndex = holder ? nextPassBy(clip.passes, holder, frame) : undefined;
  const [stored, setStored] = useState<Question>({ clip: clip.id, frame });
  const [answer, setAnswer] = useState<Loaded>();
  const [real, setReal] = useState<Loaded>();
  const [safer, setSafer] = useState<Loaded>();
  const question = stored.clip === clip.id && stored.frame === frame && holder ? stored : undefined;
  const asked = question?.aim && question;

  useEffect(() => {
    if (!asked?.aim || !holder) return;
    return load(askWhatIf(clip.id, asked.frame, holder, asked.aim, asked.moved), asked, setAnswer);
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

  const change = (next: Omit<Question, "clip" | "frame">) => setStored({ ...question, ...next, clip: clip.id, frame });
  return {
    holder,
    realPass: realIndex === undefined ? undefined : clip.passes[realIndex],
    moved: question?.moved,
    // Answers to an earlier question are never shown for this one.
    answer: asked && answer?.for === asked ? answer : undefined,
    real: real?.for === `${clip.id} ${realIndex}` ? real : undefined,
    /** A safer pass than the real one. Loaded without an estimate if there was none. */
    safer: safer?.for === `${clip.id} ${realIndex}` ? safer : undefined,
    asked: Boolean(asked),
    aim: (aim: Aim) => change({ aim }),
    move: (moved: Moved) => change({ moved }),
    clear: () => setStored({ clip: clip.id, frame }),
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
