import type { Clip, Track } from "./api";
import { passAt, positionAt, shirt } from "./frames";
import { usePointer } from "./usePointer";
import type { useWhatIf } from "./useWhatIf";

const MARGIN = 3;

interface Props {
  clip: Clip;
  tracks: Track[];
  frame: number;
  whatIf: ReturnType<typeof useWhatIf>;
}

/** The bird's-eye view. SVG's y axis points down and ours up, hence the minus signs. */
export function Pitch({ clip, tracks, frame, whatIf }: Props) {
  const { pitch_length: length, pitch_width: width } = clip;
  const { holder, answer, aim, move } = whatIf;
  const { dragged, handlers } = usePointer({ holder, length, width, onAim: aim, onMove: move });
  const moved = dragged ?? whatIf.moved;
  const pass = passAt(clip.passes, frame);
  const passer = pass && positionAt(tracks.find((t) => t.id === pass.from_id), pass.start_frame);
  const ball = positionAt(
    tracks.find((t) => t.role === "ball"),
    frame,
  );
  const target = answer?.estimate?.target;
  const box = [-length / 2 - MARGIN, -width / 2 - MARGIN, length + 2 * MARGIN, width + 2 * MARGIN];

  return (
    <svg
      className={`pitch ${holder ? "asking" : ""}`}
      viewBox={box.join(" ")}
      role={holder ? "group" : "img"}
      aria-label="Bird's-eye view of the pitch"
      {...handlers}
    >
      <Markings length={length} width={width} />
      {pass && passer && (
        <line
          className={`pass ${pass.team} ${pass.completed ? "" : "lost"}`}
          x1={passer.x}
          y1={-passer.y}
          x2={pass.end_x}
          y2={-pass.end_y}
        />
      )}
      {ball && target && !dragged && (
        <g className="imagined">
          <line x1={ball.x} y1={-ball.y} x2={target[0]} y2={-target[1]} />
          <circle cx={target[0]} cy={-target[1]} r={2.3} />
        </g>
      )}
      {tracks.map((track) => {
        const real = positionAt(track, frame);
        if (!real || track.role === "ball") return null;
        const at = moved?.id === track.id ? moved : real;
        const guessed = track.source[frame] === "interpolated" ? "guessed" : "";
        const teammate = holder && track.id !== holder && track.id[0] === holder[0];
        return (
          <g key={track.id}>
            {at !== real && <circle className="was" cx={real.x} cy={-real.y} r={1.5} />}
            <g
              data-id={track.team ? track.id : undefined}
              className={`person ${track.team ?? ""} ${track.role} ${guessed} ${track.id === holder ? "holder" : ""}`}
              transform={`translate(${at.x} ${-at.y})`}
              {...(teammate && {
                role: "button",
                tabIndex: 0,
                "aria-label": `Pass to ${shirt(track.id)}`,
                onKeyDown: (event) => event.key === "Enter" && aim({ receiver_id: track.id }),
              })}
            >
              <circle r={1.5} />
              {track.team && <text dy="0.36em">{track.id.slice(1)}</text>}
            </g>
          </g>
        );
      })}
      <Ball track={tracks.find((t) => t.role === "ball")} frame={frame} />
    </svg>
  );
}

function Ball({ track, frame }: { track: Track | undefined; frame: number }) {
  const at = positionAt(track, frame);
  return at && <circle className="ball" cx={at.x} cy={-at.y} r={0.7} />;
}

function Markings({ length, width }: { length: number; width: number }) {
  const goalLine = length / 2;
  // Where the penalty arc meets the area: 5.5 m past the spot on a 9.15 m circle.
  const arc = Math.sqrt(9.15 ** 2 - 5.5 ** 2);
  return (
    <g className="markings">
      <rect className="grass" x={-goalLine} y={-width / 2} width={length} height={width} />
      <line x1={0} y1={-width / 2} x2={0} y2={width / 2} />
      <circle r={9.15} />
      <circle className="spot" r={0.3} />
      {[-1, 1].map((side) => (
        <g key={side} transform={`scale(${side} 1)`}>
          <rect x={goalLine - 16.5} y={-20.16} width={16.5} height={40.32} />
          <rect x={goalLine - 5.5} y={-9.16} width={5.5} height={18.32} />
          <rect x={goalLine} y={-3.66} width={2} height={7.32} />
          <circle className="spot" cx={goalLine - 11} r={0.3} />
          <path d={`M ${goalLine - 16.5} ${-arc} A 9.15 9.15 0 0 0 ${goalLine - 16.5} ${arc}`} />
        </g>
      ))}
    </g>
  );
}
