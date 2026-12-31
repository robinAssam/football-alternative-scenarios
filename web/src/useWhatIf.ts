import { useEffect, useState } from "react";
import { type Aim, askWhatIf, type Clip, type Estimate, getEstimate, getSuggested, type Moved, type Track } from "./api";
import { holderAt, latest, nextPassBy } from "./frames";

interface Question {
  clip: string;
  frame: number;
  aim?: Aim;
  moves: Moved[]; // every move, in order, so that they can be undone one by one
}

const NONE: Moved[] = [];

/** The what-if for the paused frame: the players moved in it, and a pass. It belongs to that frame and clip only. */
export function useWhatIf(clip: Clip, tracks: Track[], frame: number, playing: boolean, seek: (frame: number) => void) {
  const holder = playing ? undefined : holderAt(clip.passes, tracks, frame);
  const realIndex = holder ? nextPassBy(clip.passes, holder, frame) : undefined;
  const [stored, setStored] = useState<Question>({ clip: clip.id, frame, moves: NONE });
  const [answer, setAnswer] = useState<Loaded>();
  const [real, setReal] = useState<Loaded>();
  const [suggested, setSuggested] = useState<Loaded<Estimate[]>>();
  const [chosen, setChosen] = useState<{ clip: string; pass: number; index: number }>();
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
    const stopSuggested = load(getSuggested(clip.id, realIndex), `${clip.id} ${realIndex}`, setSuggested);
    return () => {
      stopReal();
      stopSuggested();
    };
  }, [clip.id, realIndex]);

  const change = (next: Partial<Question>) =>
    setStored({ aim: question?.aim, moves, ...next, clip: clip.id, frame });
  const realPass = realIndex === undefined ? undefined : clip.passes[realIndex];
  // Suggestions are scored when the real pass was played, so they are only drawn in that frame.
  const chosenIndex =
    chosen?.clip === clip.id && chosen.pass === realIndex && realPass?.start_frame === frame ? chosen.index : undefined;
  const suggestions = suggested?.for === `${clip.id} ${realIndex}` ? suggested : undefined;
  return {
    holder,
    realPass,
    /** Players can be moved in any paused frame, also when nobody has the ball. */
    canMove: !playing,
    moved: latest(moves),
    // Answers to an earlier question are never shown for this one.
    answer: asked && answer?.for === asked ? answer : undefined,
    real: real?.for === `${clip.id} ${realIndex}` ? real : undefined,
    /** Safer passes than the real one, the safest first. Loaded and empty if there were none. */
    suggested: suggestions,
    /** Which of them is shown on the pitch. */
    chosenIndex,
    preview: chosenIndex === undefined ? undefined : suggestions?.estimate?.[chosenIndex],
    /** Show one on the pitch, at the moment the real pass was played, or none. */
    choose: (index?: number) => {
      if (index === undefined || realIndex === undefined || !realPass) return setChosen(undefined);
      setChosen({ clip: clip.id, pass: realIndex, index });
      if (realPass.start_frame !== frame) seek(realPass.start_frame);
    },
    asked: Boolean(asked),
    aim: (aim: Aim) => change({ aim }),
    move: (player: Moved) => change({ moves: [...moves, player] }),
    undo: () => change({ moves: moves.slice(0, -1) }),
    clear: () => {
      setStored({ clip: clip.id, frame, moves: NONE });
      setChosen(undefined);
    },
  };
}

interface Loaded<T = Estimate> {
  for: unknown;
  estimate?: T;
  error?: string;
}

function load<T>(request: Promise<T>, question: unknown, done: (result: Loaded<T>) => void) {
  let current = true;
  request.then(
    (estimate) => current && done({ for: question, estimate }),
    (reason: Error) => current && done({ for: question, error: reason.message }),
  );
  return () => {
    current = false;
  };
}
