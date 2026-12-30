import { type RefObject, useCallback, useEffect, useRef, useState } from "react";
import { clampFrame, frameAt, seekTime } from "./frames";

/**
 * One clock for the video and the pitch.
 *
 * With a video, the video is the clock: the browser reports each picture it
 * shows, and the pitch draws that same frame. Without one, a timer is used.
 */
export function usePlayback(
  video: RefObject<HTMLVideoElement | null>,
  hasVideo: boolean,
  fps: number,
  frames: number,
  speed: number,
) {
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const current = useRef(0);

  const show = useCallback((next: number) => {
    current.current = next;
    setFrame(next);
  }, []);

  useEffect(() => {
    const element = video.current;
    if (!hasVideo || !element) return;
    let request = 0;
    const onPicture: VideoFrameRequestCallback = (_, picture) => {
      // While seeking, the frame that was asked for is already on the pitch.
      if (!element.seeking && !element.paused) show(frameAt(picture.mediaTime, fps, frames));
      request = element.requestVideoFrameCallback(onPicture);
    };
    const onPlay = () => setPlaying(true);
    const onPause = () => {
      setPlaying(false);
      // Settle both on one frame: the last picture may not have been reported.
      if (!element.seeking) {
        const last = frameAt(element.currentTime, fps, frames);
        show(last);
        element.currentTime = seekTime(last, fps);
      }
    };
    request = element.requestVideoFrameCallback(onPicture);
    element.addEventListener("play", onPlay);
    element.addEventListener("pause", onPause);
    return () => {
      element.cancelVideoFrameCallback(request);
      element.removeEventListener("play", onPlay);
      element.removeEventListener("pause", onPause);
    };
  }, [video, hasVideo, fps, frames, show]);

  useEffect(() => {
    if (hasVideo || !playing) return;
    const from = current.current;
    let start: number | undefined;
    let request = requestAnimationFrame(function tick(now) {
      start ??= now;
      const next = frameAt(from / fps + ((now - start) / 1000) * speed, fps, frames);
      show(next);
      if (next === frames - 1) setPlaying(false);
      else request = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(request);
  }, [hasVideo, playing, fps, frames, speed, show]);

  useEffect(() => {
    if (video.current) video.current.playbackRate = speed;
  }, [video, hasVideo, speed]);

  const pause = useCallback(() => {
    if (hasVideo) video.current?.pause();
    else setPlaying(false);
  }, [video, hasVideo]);

  /** Pause and show one frame. */
  const seek = useCallback(
    (target: number) => {
      const next = clampFrame(target, frames);
      pause();
      show(next);
      if (hasVideo && video.current) video.current.currentTime = seekTime(next, fps);
    },
    [video, hasVideo, fps, frames, pause, show],
  );

  const toggle = useCallback(() => {
    if (playing) return pause();
    if (current.current === frames - 1) seek(0);
    if (hasVideo) void video.current?.play();
    else setPlaying(true);
  }, [video, hasVideo, frames, playing, pause, seek]);

  const step = useCallback((by: number) => seek(current.current + by), [seek]);

  return { frame, playing, seek, step, toggle };
}
