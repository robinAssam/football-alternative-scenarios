import { type PointerEvent, useRef, useState } from "react";
import type { Aim, Moved } from "./api";

const DRAG = 1; // metres before a press becomes a drag

interface Options {
  enabled: boolean;
  holder: string | undefined; // no pass can be aimed without one
  length: number;
  width: number;
  onAim: (aim: Aim) => void;
  onMove: (moved: Moved) => void;
}

/** Turns presses on the pitch into questions: a click aims the pass, a drag moves a player. */
export function usePointer({ enabled, holder, length, width, onAim, onMove }: Options) {
  const press = useRef<{ id?: string; x: number; y: number }>(undefined);
  const [dragged, setDragged] = useState<Moved>();

  const at = (event: PointerEvent<SVGSVGElement>) => {
    const matrix = event.currentTarget.getScreenCTM();
    if (!matrix) return { x: 0, y: 0 };
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
    const inside = (value: number, size: number) => Math.min(Math.max(value, -size / 2), size / 2);
    return { x: inside(point.x, length), y: inside(-point.y, width) };
  };
  const cancel = () => {
    press.current = undefined;
    setDragged(undefined);
  };

  const handlers = {
    onPointerDown: (event: PointerEvent<SVGSVGElement>) => {
      if (!enabled || event.button !== 0) return;
      const person = (event.target as Element).closest<SVGGElement>("[data-id]");
      press.current = { id: person?.dataset.id, ...at(event) };
      if (person) event.currentTarget.setPointerCapture(event.pointerId);
    },
    onPointerMove: (event: PointerEvent<SVGSVGElement>) => {
      const start = press.current;
      if (!start?.id || start.id === holder) return;
      const now = at(event);
      if (dragged || Math.hypot(now.x - start.x, now.y - start.y) > DRAG) setDragged({ id: start.id, ...now });
    },
    onPointerUp: () => {
      const start = press.current;
      cancel();
      if (!enabled || !start) return;
      if (dragged) onMove(dragged);
      else if (!holder) return;
      else if (start.id && start.id !== holder && start.id[0] === holder[0]) onAim({ receiver_id: start.id });
      else if (start.id !== holder) onAim({ target: [start.x, start.y] });
    },
    onPointerCancel: cancel,
  };
  return { dragged, handlers };
}
