import { useEffect, useRef, useState } from "react";
import { type Clip, getClip, getTracking, type Track, videoUrl } from "./api";
import { Explanation } from "./Explanation";
import { formatTime, passAt, shirt } from "./frames";
import { Menu } from "./Menu";
import { Pitch } from "./Pitch";
import { useSettings } from "./settings";
import { usePlayback } from "./usePlayback";
import { useWhatIf } from "./useWhatIf";
import { WhatIfPanel } from "./WhatIfPanel";

// The same clip and video with two sets of positions. Ours is shown at the start.
const VIDEO = "sample";
const CLIP_IDS = [VIDEO, "sample-labels"];
const POSITIONS = { tracking: "Our tracking", labels: "Dataset's labels" };

interface Loaded {
  clip: Clip;
  tracks: Track[];
}

export function App() {
  const [versions, setVersions] = useState<Loaded[]>();
  const [chosen, setChosen] = useState(0);
  const [error, setError] = useState<string>();

  useEffect(() => {
    Promise.all(CLIP_IDS.map(async (id) => ({ clip: await getClip(id), tracks: await getTracking(id) })))
      .then(setVersions)
      .catch((reason: Error) => setError(reason.message));
  }, []);

  if (error) return <p className="message">The clip could not be loaded: {error}. Is the API running?</p>;
  const shown = versions?.[chosen];
  if (!versions || !shown) return <p className="message">Loading the clip…</p>;
  return <Player versions={versions} shown={shown} onChoose={setChosen} />;
}

interface Props {
  versions: Loaded[];
  shown: Loaded;
  onChoose: (index: number) => void;
}

function Player({ versions, shown, onChoose }: Props) {
  const { clip, tracks } = shown;
  const { settings, change } = useSettings();
  const video = useRef<HTMLVideoElement>(null);
  const [videoFailed, setVideoFailed] = useState(false);
  const hasVideo = clip.has_video && !videoFailed;
  const { frame, playing, seek, step, toggle } = usePlayback(video, hasVideo, clip.fps, clip.frames, settings.speed);
  const whatIf = useWhatIf(clip, tracks, frame, playing);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      if ((event.target as Element).closest?.("dialog")) return; // the menu needs these keys itself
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

      {hasVideo ? (
        <video
          ref={video}
          src={videoUrl(VIDEO)}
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

      <div className="positions" role="group" aria-label="Positions shown">
        <span>Positions:</span>
        {versions.map(({ clip: { id, positions } }, index) => (
          <button key={id} type="button" aria-pressed={id === clip.id} onClick={() => onChoose(index)}>
            {POSITIONS[positions]}
          </button>
        ))}
        {clip.positions === "tracking" && (
          <span>Faded players were hidden for a moment, so their position is filled in.</span>
        )}
      </div>

      <div className="below">
        <div className="field">
          <Pitch clip={clip} tracks={tracks} frame={frame} whatIf={whatIf} settings={settings} />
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

      <footer>Data: {clip.credit}. {clip.positions === "labels"
          ? "The ball's path is estimated between passes."
          : "Positions are our own tracking of the video, corrected by hand. The passes are the dataset's."}{" "}
        Threat: StatsBomb open
        data.</footer>
    </main>
  );
}
