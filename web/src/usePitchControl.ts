import { useEffect, useMemo, useState } from "react";
import { type Clip, type Control, getControl, type Moved } from "./api";
import { attackingAt } from "./frames";

const WAIT = 150; // ms on the same frame before asking, so that dragging the slider does not flood the server
const STRONGEST = 0.7; // how solid the colour is at 100%: the players and the grass stay visible

/** Pitch control for the paused frame, or nothing while it is switched off or the clip plays. */
export function usePitchControl(clip: Clip, frame: number, moved: Moved[], on: boolean) {
  const [loaded, setLoaded] = useState<{ for: string; control?: Control; error?: string }>();
  const team = attackingAt(clip.passes, frame);
  const question = on && team ? JSON.stringify([clip.id, frame, team, moved]) : undefined;

  useEffect(() => {
    if (!question) return;
    let current = true;
    const [id, ...rest] = JSON.parse(question) as [string, number, "Home" | "Away", Moved[]];
    const timer = setTimeout(() => {
      getControl(id, ...rest).then(
        (control) => current && setLoaded({ for: question, control }),
        (reason: Error) => current && setLoaded({ for: question, error: reason.message }),
      );
    }, WAIT);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [question]);

  // An earlier frame's colours are never shown for this one.
  const now = question && loaded?.for === question ? loaded : undefined;
  const image = useMemo(() => now?.control && paint(now.control), [now?.control]);
  return { image, offside: now?.control?.offside ?? [], error: now?.error };
}

/** One pixel per cell, in the colour of the team more likely to win the ball there. Even is clear. */
function paint({ columns, rows, home }: Control): string | undefined {
  const canvas = document.createElement("canvas");
  canvas.width = columns;
  canvas.height = rows;
  const context = canvas.getContext("2d");
  if (!context) return undefined;
  const style = getComputedStyle(document.documentElement);
  const colours = { Home: style.getPropertyValue("--home"), Away: style.getPropertyValue("--away") };
  home.forEach((percent, index) => {
    context.fillStyle = percent > 50 ? colours.Home : colours.Away;
    context.globalAlpha = (Math.abs(percent - 50) / 50) * STRONGEST;
    // The first row is the bottom of the pitch, and the last line of the picture.
    context.fillRect(index % columns, rows - 1 - Math.floor(index / columns), 1, 1);
  });
  return canvas.toDataURL();
}
