import type { Clip, Track } from "./api";
import { latest, passAt, positionAt, shirt } from "./frames";
import type { Settings } from "./settings";
import { usePointer } from "./usePointer";
import type { useWhatIf } from "./useWhatIf";

const MARGIN = 3;
const STRIPES = 18; // bands of mown grass, light and dark in turn

interface Props {
  clip: Clip;
  tracks: Track[];
  frame: number;
  whatIf: ReturnType<typeof useWhatIf>;
  settings: Settings;
  /** Pitch control as a picture, if it is shown. */
  control: string | undefined;
  /** Players it leaves out. */
  offside: string[];
}

/** The bird's-eye view. SVG's y axis points down and ours up, hence the minus signs. */
export function Pitch({ clip, tracks, frame, whatIf, settings, control, offside }: Props) {
  const { pitch_length: length, pitch_width: width } = clip;
  const { holder, canMove, answer, aim, move } = whatIf;
  const { dragged, handlers } = usePointer({ enabled: canMove, holder, length, width, onAim: aim, onMove: move });
  const moved = dragged ? latest([...whatIf.moved, dragged]) : whatIf.moved;
  const pass = settings.passLines ? passAt(clip.passes, frame) : undefined;
  const passer = pass && positionAt(tracks.find((t) => t.id === pass.from_id), pass.start_frame);
  const ball = positionAt(
    tracks.find((t) => t.role === "ball"),
    frame,
  );
  const target = answer?.estimate?.target;
  const preview = whatIf.preview?.target;
  const box = [-length / 2 - MARGIN, -width / 2 - MARGIN, length + 2 * MARGIN, width + 2 * MARGIN];

  return (
    <svg
      className={`pitch ${canMove ? "movable" : ""} ${holder ? "asking" : ""}`}
      viewBox={box.join(" ")}
      role={holder ? "group" : "img"}
      aria-label="Bird's-eye view of the pitch"
      {...handlers}
    >
      <Markings length={length} width={width} control={control} />
      {pass &&
        passer &&
        ["edge", pass.team].map((layer) => (
          <line
            key={layer}
            className={`pass ${layer} ${pass.completed ? "" : "lost"}`}
            x1={passer.x}
            y1={-passer.y}
            x2={pass.end_x}
            y2={-pass.end_y}
          />
        ))}
      {ball && preview && !dragged && (
        <g className="suggested">
          <line x1={ball.x} y1={-ball.y} x2={preview[0]} y2={-preview[1]} />
          <circle cx={preview[0]} cy={-preview[1]} r={2.3} />
        </g>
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
        if (track.role === "referee" && !settings.officials) return null;
        const at = moved.find(({ id }) => id === track.id) ?? real;
        const guessed = track.source[frame] === "interpolated" ? "guessed" : "";
        const teammate = holder && track.id !== holder && track.id[0] === holder[0];
        return (
          <g key={track.id}>
            {at !== real && (
              <g className="was">
                <circle cx={real.x} cy={-real.y} r={1.5} />
                <line x1={real.x} y1={-real.y} x2={at.x} y2={-at.y} />
              </g>
            )}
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
              {offside.includes(track.id) && track.id !== dragged?.id && (
                <text className="offside" y={3.1}>
                  offside
                </text>
              )}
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

function Markings({ length, width, control }: { length: number; width: number; control: string | undefined }) {
  const goalLine = length / 2;
  // Where the penalty arc meets the area: 5.5 m past the spot on a 9.15 m circle.
  const arc = Math.sqrt(9.15 ** 2 - 5.5 ** 2);
  const stripe = length / STRIPES;
  return (
    <g className="markings">
      <rect
        className="surround"
        x={-goalLine - MARGIN}
        y={-width / 2 - MARGIN}
        width={length + 2 * MARGIN}
        height={width + 2 * MARGIN}
        rx={1}
      />
      {Array.from({ length: STRIPES }, (_, i) => (
        <rect
          key={i}
          className={i % 2 ? "grass dark" : "grass"}
          x={-goalLine + i * stripe}
          y={-width / 2}
          width={stripe}
          height={width}
        />
      ))}
      {control && (
        <image
          href={control}
          x={-goalLine}
          y={-width / 2}
          width={length}
          height={width}
          preserveAspectRatio="none"
        />
      )}
      <rect x={-goalLine} y={-width / 2} width={length} height={width} />
      <line x1={0} y1={-width / 2} x2={0} y2={width / 2} />
      <circle r={9.15} />
      <circle className="spot" r={0.3} />
      {[-1, 1].map((side) => (
        <g key={side} transform={`scale(${side} 1)`}>
          <rect x={goalLine - 16.5} y={-20.16} width={16.5} height={40.32} />
          <rect x={goalLine - 5.5} y={-9.16} width={5.5} height={18.32} />
          <rect className="goal" x={goalLine} y={-3.66} width={2} height={7.32} />
          <circle className="spot" cx={goalLine - 11} r={0.3} />
          {[-1, 1].map((end) => (
            <path
              key={end}
              d={`M ${goalLine - 1} ${(end * width) / 2} A 1 1 0 0 ${end === 1 ? 1 : 0} ${goalLine} ${end * (width / 2 - 1)}`}
            />
          ))}
          <path d={`M ${goalLine - 16.5} ${-arc} A 9.15 9.15 0 0 0 ${goalLine - 16.5} ${arc}`} />
        </g>
      ))}
    </g>
  );
}
