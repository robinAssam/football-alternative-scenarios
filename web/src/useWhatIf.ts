import { useEffect, useState } from "react";
import { type Aim, askWhatIf, type Clip, type Estimate, getEstimate, type Moved, type Track } from "./api";
import { holderAt, nextPassBy } from "./frames";

interface Question {
  frame: number;
  aim?: Aim;
  moved?: Moved;
}

/** The what-if for the paused frame. Moving to another frame clears it. */
export function useWhatIf(clip: Clip, tracks: Track[], frame: number, playing: boolean) {
  const holder = playing ? undefined : holderAt(clip.passes, tracks, frame);
  const realIndex = holder ? nextPassBy(clip.passes, holder, frame) : undefined;
  const [stored, setStored] = useState<Question>({ frame });
  const [answer, setAnswer] = useState<Loaded>();
  const [real, setReal] = useState<Loaded>();
  const question = stored.frame === frame && holder ? stored : undefined;
  const asked = question?.aim && question;

  useEffect(() => {
    if (!asked?.aim || !holder) return;
    return load(askWhatIf(clip.id, asked.frame, holder, asked.aim, asked.moved), asked, setAnswer);
  }, [clip.id, asked, holder]);

  useEffect(() => {
    if (realIndex === undefined) return;
    return load(getEstimate(clip.id, realIndex), realIndex, setReal);
  }, [clip.id, realIndex]);

  const change = (next: Omit<Question, "frame">) => setStored({ ...question, ...next, frame });
  return {
    holder,
    realPass: realIndex === undefined ? undefined : clip.passes[realIndex],
    moved: question?.moved,
    // Answers to an earlier question are never shown for this one.
    answer: asked && answer?.for === asked ? answer : undefined,
    real: real?.for === realIndex ? real : undefined,
    asked: Boolean(asked),
    aim: (aim: Aim) => change({ aim }),
    move: (moved: Moved) => change({ moved }),
    clear: () => setStored({ frame }),
  };
}

interface Loaded {
  for: unknown;
  estimate?: Estimate;
  error?: string;
}

function load(request: Promise<Estimate>, question: unknown, done: (result: Loaded) => void) {
  let current = true;
  request.then(
    (estimate) => current && done({ for: question, estimate }),
    (reason: Error) => current && done({ for: question, error: reason.message }),
  );
  return () => {
    current = false;
  };
}
