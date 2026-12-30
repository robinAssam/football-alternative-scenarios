import type { Estimate } from "./api";
import { formatRange, formatTime, formatWorth, shirt } from "./frames";
import type { useWhatIf } from "./useWhatIf";

const ON_THE_LINE = 1; // metres: a defender this near the ball's path is in the way

interface Props {
  whatIf: ReturnType<typeof useWhatIf>;
  playing: boolean;
  fps: number;
}

export function WhatIfPanel({ whatIf, playing, fps }: Props) {
  const { holder, realPass, answer, real, asked, moved, clear } = whatIf;
  const yours = answer?.estimate;

  return (
    <section className="what-if" aria-labelledby="what-if-title">
      <h2 id="what-if-title">Alternative options</h2>
      {!holder ? (
        <p>
          {playing
            ? "Pause when a player has the ball."
            : "Nobody has the ball in this frame. Pick a pass from the list, or step to when a player has it."}
        </p>
      ) : (
        <>
          <p>
            <strong>{shirt(holder)}</strong> has the ball. Click a teammate or a spot to pass there. Drag a player to move
            them first.
          </p>
          {(yours || real?.estimate) && (
            <table>
              <thead>
                <tr>
                  <td />
                  <th scope="col">Your pass</th>
                  <th scope="col">Real pass</th>
                </tr>
              </thead>
              <tbody>
                <Row label="To" yours={yours} real={real?.estimate} show={(e) => (e.receiver_id ? shirt(e.receiver_id) : "–")} />
                <Row
                  label="Arrives"
                  yours={yours}
                  real={real?.estimate}
                  show={(e) => `${Math.round(e.chance * 100)}%`}
                  range={(e) => formatRange(e.chance_low, e.chance_high)}
                />
                <Row label="Worth*" yours={yours} real={real?.estimate} show={(e) => formatWorth(e.value)} />
              </tbody>
            </table>
          )}
          <div aria-live="polite">
            {answer?.error && <p className="warning">{answer.error}</p>}
            {asked && !answer && <p>Calculating…</p>}
            {yours?.offside && yours.receiver_id && (
              <p className="warning">{shirt(yours.receiver_id)} is offside, so they may not receive this pass.</p>
            )}
            <Blocked name="your pass" estimate={yours} />
            <Blocked name="the real pass" estimate={real?.estimate} />
          </div>
          {realPass && (
            <p className="note">
              Real pass: played at {formatTime(realPass.start_frame, fps)}
              {realPass.completed ? " and it arrived." : " and it was lost."} The model is not told that.
            </p>
          )}
          {(asked || moved) && (
            <button type="button" className="clear" onClick={clear}>
              Clear
            </button>
          )}
          <p className="note">
            *Goals per 100 passes like this, after taking off the risk of losing the ball there. These are model
            estimates, not predictions of what would have happened. The range covers errors in the positions only.
          </p>
        </>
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
  yours?: Estimate;
  real?: Estimate;
  show: (estimate: Estimate) => string;
  range?: (estimate: Estimate) => string;
}

function Row({ label, yours, real, show, range }: RowProps) {
  return (
    <tr>
      <th scope="row">{label}</th>
      {[yours, real].map((estimate, i) => (
        <td key={i}>
          {estimate ? show(estimate) : "–"}
          {estimate && range && <small>{range(estimate)}</small>}
        </td>
      ))}
    </tr>
  );
}
