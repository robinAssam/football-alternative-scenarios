import { useEffect, useRef, useState } from "react";
import { type Clip, getClip, getTracking, type Track, videoUrl } from "./api";
import { formatTime, passAt, shirt } from "./frames";
import { Pitch } from "./Pitch";
import { usePlayback } from "./usePlayback";
import { useWhatIf } from "./useWhatIf";
import { WhatIfPanel } from "./WhatIfPanel";

const CLIP_ID = "sample";

export function App() {
  const [data, setData] = useState<{ clip: Clip; tracks: Track[] }>();
  const [error, setError] = useState<string>();

  useEffect(() => {
    Promise.all([getClip(CLIP_ID), getTracking(CLIP_ID)])
      .then(([clip, tracks]) => setData({ clip, tracks }))
      .catch((reason: Error) => setError(reason.message));
  }, []);

  if (error) return <p className="message">The clip could not be loaded: {error}. Is the API running?</p>;
  if (!data) return <p className="message">Loading the clip…</p>;
  return <Player {...data} />;
}

function Player({ clip, tracks }: { clip: Clip; tracks: Track[] }) {
  const video = useRef<HTMLVideoElement>(null);
  const [videoFailed, setVideoFailed] = useState(false);
  const hasVideo = clip.has_video && !videoFailed;
  const { frame, playing, seek, step, toggle } = usePlayback(video, hasVideo, clip.fps, clip.frames);
  const whatIf = useWhatIf(clip, tracks, frame, playing);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.ctrlKey || event.metaKey || event.altKey) return;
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
        <h1>Football No Options</h1>
        <p>
          <span className="key Home" /> Home attacks right <span className="key Away" /> Away attacks left
        </p>
      </header>

      {hasVideo ? (
        <video
          ref={video}
          src={videoUrl(clip.id)}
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

      <div className="below">
        <Pitch clip={clip} tracks={tracks} frame={frame} whatIf={whatIf} />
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
          <WhatIfPanel whatIf={whatIf} playing={playing} fps={clip.fps} />
        </div>
      </div>

      <footer>Data: {clip.credit}. The ball's path is estimated between passes. Threat: StatsBomb open
        data.</footer>
    </main>
  );
}
