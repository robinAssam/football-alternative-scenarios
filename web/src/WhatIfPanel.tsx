import type { Estimate } from "./api";
import { compareSafer, formatRange, formatTime, formatWorth, shirt } from "./frames";
import type { useWhatIf } from "./useWhatIf";

const ON_THE_LINE = 1; // metres: a defender this near the ball's path is in the way

interface Props {
  whatIf: ReturnType<typeof useWhatIf>;
  playing: boolean;
  frame: number;
  fps: number;
}

export function WhatIfPanel({ whatIf, playing, frame, fps }: Props) {
  const { holder, realPass, answer, real, safer, asked, moved, undo, clear } = whatIf;
  const yours = answer?.estimate;
  const passes = realPass ? [yours, real?.estimate, safer?.estimate] : [yours, undefined];

  return (
    <section className="what-if" aria-labelledby="what-if-title">
      <h2 id="what-if-title">Alternative options</h2>
      {!holder ? (
        <p>
          {playing
            ? "Pause when a player has the ball."
            : "Nobody has the ball in this frame. You can still drag players to move them. To try a pass, pick one from the list, or step to when a player has the ball."}
        </p>
      ) : (
        <>
          <p>
            <strong>{shirt(holder)}</strong> has the ball. Click a teammate or a spot to pass there. Drag any other player
            to move them first, as many as you like.
          </p>
          {(yours || real?.estimate) && (
            <table>
              <thead>
                <tr>
                  <td />
                  <th scope="col">Your pass</th>
                  <th scope="col">Real pass</th>
                  {realPass && <th scope="col">Safer pass</th>}
                </tr>
              </thead>
              <tbody>
                <Row label="To" passes={passes} show={(e) => (e.receiver_id ? shirt(e.receiver_id) : "–")} />
                <Row
                  label="Arrives"
                  passes={passes}
                  show={(e) => `${Math.round(e.chance * 100)}%`}
                  range={(e) => formatRange(e.chance_low, e.chance_high)}
                />
                <Row
                  label="Safety*"
                  passes={passes}
                  show={(e) => String(e.safety)}
                  range={(e) => (e.safety_low === e.safety_high ? "" : `${e.safety_low}–${e.safety_high}`)}
                />
                <Row label="Worth*" passes={passes} show={(e) => formatWorth(e.value)} />
              </tbody>
            </table>
          )}
          <div aria-live="polite">
            {answer?.error && <p className="warning">{answer.error}</p>}
            {((asked && !answer) || (realPass && !(real && safer))) && <p>Calculating…</p>}
            {yours?.offside && yours.receiver_id && (
              <p className="warning">{shirt(yours.receiver_id)} is offside, so they may not receive this pass.</p>
            )}
            <Blocked name="your pass" estimate={yours} />
            <Blocked name="the real pass" estimate={real?.estimate} />
          </div>
          {real?.estimate && safer && !safer.error && (
            <p>{compareSafer(real.estimate, safer.estimate)}</p>
          )}
          {realPass && realPass.start_frame !== frame && (
            <p>
              You are paused at {formatTime(frame, fps)}, and your pass is scored at this moment. The real and safer passes
              are scored at {formatTime(realPass.start_frame, fps)}, when the real one was played. To compare them at the same
              moment, choose the pass in the list.
            </p>
          )}
          {realPass && (
            <p className="note">
              Real pass: played at {formatTime(realPass.start_frame, fps)}
              {realPass.completed ? " and it arrived." : " and it was lost."} The model is not told that.
            </p>
          )}
          <p className="note">
            *See "How the scores are calculated". These are model estimates, not predictions of what would have happened.
            The small ranges cover errors in the positions only.
          </p>
        </>
      )}
      {moved.length > 0 && (
        <p>
          Moved: {moved.map(({ id }) => `${id[0] === "H" ? "Home" : "Away"} ${shirt(id)}`).join(", ")}.
          {holder && " Your pass uses the new positions. The real and safer passes use the original ones."}
        </p>
      )}
      {(asked || moved.length > 0) && (
        <div className="actions">
          {moved.length > 0 && (
            <button type="button" onClick={undo}>
              Undo last move
            </button>
          )}
          <button type="button" className="clear" onClick={clear}>
            Reset
          </button>
        </div>
      )}
    </section>
  );
}

function Blocked({ name, estimate }: { name: string; estimate?: Estimate }) {
  const { threat_id: id, threat_gap: gap } = estimate ?? {};
  if (!id || gap === undefined || gap === null || gap >= ON_THE_LINE) return null;
  return (
    <p className="warning">
      {shirt(id)} is in the way of {name} ({gap.toFixed(1)} m from the line). It would have to be lifted or bent, and
      the model tends to be too kind to these.
    </p>
  );
}

interface RowProps {
  label: string;
  passes: (Estimate | undefined)[];
  show: (estimate: Estimate) => string;
  range?: (estimate: Estimate) => string;
}

function Row({ label, passes, show, range }: RowProps) {
  return (
    <tr>
      <th scope="row">{label}</th>
      {passes.map((estimate, i) => (
        <td key={i}>
          {estimate ? show(estimate) : "–"}
          {estimate && range && <small>{range(estimate)}</small>}
        </td>
      ))}
    </tr>
  );
}
