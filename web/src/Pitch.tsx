import type { Clip, Track } from "./api";
import { passAt, positionAt } from "./frames";

const MARGIN = 3;

/** The bird's-eye view. SVG's y axis points down and ours up, hence the minus signs. */
export function Pitch({ clip, tracks, frame }: { clip: Clip; tracks: Track[]; frame: number }) {
  const { pitch_length: length, pitch_width: width } = clip;
  const pass = passAt(clip.passes, frame);
  const passer = pass && positionAt(tracks.find((t) => t.id === pass.from_id), pass.start_frame);
  const box = [-length / 2 - MARGIN, -width / 2 - MARGIN, length + 2 * MARGIN, width + 2 * MARGIN];

  return (
    <svg className="pitch" viewBox={box.join(" ")} role="img" aria-label="Bird's-eye view of the pitch">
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
      {tracks.map((track) => {
        const at = positionAt(track, frame);
        if (!at || track.role === "ball") return null;
        const guessed = track.source[frame] === "interpolated" ? "guessed" : "";
        return (
          <g
            key={track.id}
            className={`person ${track.team ?? ""} ${track.role} ${guessed}`}
            transform={`translate(${at.x} ${-at.y})`}
          >
            <circle r={1.5} />
            {track.team && <text dy="0.36em">{track.id.slice(1)}</text>}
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
