import { useEffect, useRef, useState } from "react";
import { type Clip, getClip, getTracking, type Track, videoUrl } from "./api";
import { Credits } from "./Credits";
import { Explanation } from "./Explanation";
import { formatTime, fullName, passAt, shirt } from "./frames";
import { Menu } from "./Menu";
import { Pitch } from "./Pitch";
import { useSettings } from "./settings";
import { usePitchControl } from "./usePitchControl";
import { usePlayback } from "./usePlayback";
import { useWhatIf } from "./useWhatIf";
import { WhatIfPanel } from "./WhatIfPanel";

// Each clip has one video and two sets of positions: ours, shown at the start, and `<id>-labels`.
const CLIPS = ["sample", "128057", "132877"];
const POSITIONS = { tracking: "Our tracking", labels: "Dataset's labels" };

interface Loaded {
  clip: Clip;
  tracks: Track[];
}

export function App() {
  const [id, setId] = useState("sample");
  // The key starts each clip afresh, from its first frame.
  return <ClipPage key={id} id={id} onClip={setId} />;
}

function ClipPage({ id, onClip }: { id: string; onClip: (id: string) => void }) {
  const [versions, setVersions] = useState<Loaded[]>();
  const [chosen, setChosen] = useState(0);
  const [error, setError] = useState<string>();

  useEffect(() => {
    let current = true; // another clip may be chosen before this one has loaded
    Promise.all([id, `${id}-labels`].map(async (name) => ({ clip: await getClip(name), tracks: await getTracking(name) })))
      .then((loaded) => current && setVersions(loaded))
      .catch((reason: Error) => current && setError(reason.message));
    return () => {
      current = false;
    };
  }, [id]);

  if (error) return <p className="message">The clip could not be loaded: {error}. Is the API running?</p>;
  const shown = versions?.[chosen];
  if (!versions || !shown) return <p className="message">Loading the clip…</p>;
  return <Player id={id} versions={versions} shown={shown} onChoose={setChosen} onClip={onClip} />;
}

interface Props {
  id: string;
  versions: Loaded[];
  shown: Loaded;
  onChoose: (index: number) => void;
  onClip: (id: string) => void;
}

function Player({ id, versions, shown, onChoose, onClip }: Props) {
  const { clip, tracks } = shown;
  const { settings, change } = useSettings();
  const video = useRef<HTMLVideoElement>(null);
  const [videoFailed, setVideoFailed] = useState(false);
  const hasVideo = clip.has_video && !videoFailed;
  const { frame, playing, seek, step, toggle } = usePlayback(video, hasVideo, clip.fps, clip.frames, settings.speed);
  const whatIf = useWhatIf(clip, tracks, frame, playing, seek);
  const control = usePitchControl(clip, frame, whatIf.moved, settings.pitchControl && !playing);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      if ((event.target as Element).closest?.("dialog")) return; // the menu needs these keys itself
      if (event.key === " " && (event.target as Element).matches?.("[role=switch]")) return; // it turns the switch
      const actions: Record<string, () => void> = {
        " ": toggle,
        ArrowLeft: () => step(-1),
        ArrowRight: () => step(1),
      };
      const action = actions[event.key];
      if (!action) return;
      event.preventDefault(); // or the focused button or slider would react as well
      action();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [toggle, step]);

  const now = passAt(clip.passes, frame);

  return (
    <main>
      <header>
        <Menu settings={settings} onChange={change} />
        <h1>Football Alternative Scenarios</h1>
        <p>
          <span className="key Home" /> Home attacks right <span className="key Away" /> Away attacks left
        </p>
      </header>

      <div className="choices" role="group" aria-label="Clip shown">
        <span>Clip:</span>
        {CLIPS.map((other, index) => (
          <button key={other} type="button" aria-pressed={other === id} onClick={() => onClip(other)}>
            {index + 1}
          </button>
        ))}
      </div>

      {hasVideo ? (
        <video
          ref={video}
          src={videoUrl(id)}
          muted
          playsInline
          preload="auto"
          onClick={toggle}
          onError={() => setVideoFailed(true)}
        />
      ) : (
        <p className="message">
          {clip.has_video ? "Your browser could not play the video." : "This clip's video is not on this computer."}{" "}
          The pitch still plays.
        </p>
      )}

      <div className="controls">
        <button type="button" className="play" onClick={toggle}>
          {playing ? "Pause" : "Play"}
        </button>
        <button type="button" onClick={() => step(-1)} aria-label="Back one frame" title="Back one frame (←)">
          ‹
        </button>
        <button type="button" onClick={() => step(1)} aria-label="Forward one frame" title="Forward one frame (→)">
          ›
        </button>
        <input
          type="range"
          aria-label="Position in the clip"
          aria-valuetext={formatTime(frame, clip.fps)}
          min={0}
          max={clip.frames - 1}
          value={frame}
          onChange={(event) => seek(Number(event.target.value))}
        />
        <output>
          {formatTime(frame, clip.fps)} / {formatTime(clip.frames, clip.fps)}
        </output>
      </div>

      <div className="toolbar">
        <div className="choices" role="group" aria-label="Positions shown">
          <span>Positions:</span>
          {versions.map(({ clip: { id: version, positions } }, index) => (
            <button key={version} type="button" aria-pressed={version === clip.id} onClick={() => onChoose(index)}>
              {POSITIONS[positions]}
            </button>
          ))}
          {clip.positions === "tracking" && (
            <span>Faded players were hidden for a moment, so their position is filled in.</span>
          )}
        </div>
        <label className="switch">
          <input
            type="checkbox"
            role="switch"
            checked={settings.pitchControl}
            onChange={(event) => change({ pitchControl: event.target.checked })}
          />
          Pitch control
        </label>
      </div>

      <div className="below">
        <div className="field">
          <Pitch clip={clip} tracks={tracks} frame={frame} whatIf={whatIf} settings={settings} control={control.image} offside={control.offside} />
          {settings.pitchControl && (
            <p className="control-key">
              <span className="scale" aria-hidden="true" />
              {playing
                ? "Pause to see pitch control."
                : control.error
                  ? `No pitch control here. ${control.error}`
                  : !control.image
                    ? "Calculating pitch control…"
                    : "Pitch control: blue where Home would probably win the ball if it were played there now, orange where Away would. Plain grass is even."}
              {control.offside.length > 0 &&
                ` Offside and left out, because they may not receive the ball: ${control.offside.map(fullName).join(", ")}.`}
            </p>
          )}
          <Explanation />
        </div>
        <div className="side">
          <section className="passes" aria-labelledby="passes-title">
            <h2 id="passes-title">Passes</h2>
            <ol>
              {clip.passes.map((pass) => (
                <li key={pass.start_frame}>
                  <button
                    type="button"
                    aria-current={pass === now}
                    onClick={() => seek(pass.start_frame)}
                  >
                    <time>{formatTime(pass.start_frame, clip.fps)}</time>
                    <span className={`key ${pass.team}`} role="img" aria-label={pass.team} />
                    {shirt(pass.from_id)} → {pass.to_id ? shirt(pass.to_id) : "lost"}
                  </button>
                </li>
              ))}
            </ol>
          </section>
          <WhatIfPanel whatIf={whatIf} playing={playing} frame={frame} fps={clip.fps} />
        </div>
      </div>

      <Credits clip={clip} />
    </main>
  );
}
