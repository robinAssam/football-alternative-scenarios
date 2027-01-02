# 3. API and page

A clip's video and the 2D pitch, playing together. Buttons at the top switch between the three clips. The page shows our own tracking, and can switch to the dataset's
labels ([step 7](07_our_tracking.md)).

![The page, paused as #8 plays the pass that is lost](../images/page.jpg)

## How they stay in sync
There is one clock: the video. The browser reports each picture as it appears
(`requestVideoFrameCallback`), and the pitch draws that same frame. Two separate clocks would drift apart.
The code is in [`usePlayback.ts`](../../web/src/usePlayback.ts).

- **Seeking** aims for the middle of a frame, so rounding cannot land on its neighbour.
- **Pausing** settles both on the frame the video stopped at.
- **Without a video**, a timer takes over and the pitch plays alone. The repository has a small copy of the
  sample's video, so this only happens if it cannot be played.

## API
| Endpoint | Returns |
|---|---|
| `GET /clips/{id}` | Frame rate, number of frames, pitch size, credit, passes |
| `GET /clips/{id}/tracking` | One series of positions per person and the ball, null where missing |
| `GET /clips/{id}/video` | The clip's video, readable in parts so the browser can seek |
| `POST /clips/{id}/pitch-control` | Home's chance of winning the ball in each cell of the pitch |

The clips are `sample`, `128057` and `132877` (our tracking). Add `-labels` to an id for the same clip with the dataset's labels. Interactive API documentation is at `/docs` while the server runs.

## Checks
- **Sync:** in headless Edge on the laptop, over 24 seconds of playback, the pitch showed the same frame as the video on
  all 600 pictures. It played at the full 25 pictures a second and dropped none.
- **Controls:** play, pause, single steps, the slider, the pass list, the keyboard, and replaying from the end all left
  both on the same frame.

These browser checks were done by hand. The automatic tests cover the API and the frame arithmetic. Measure speed in a browser window
that is in front: browsers slow down pages that are hidden, which looks like a slow page.
## Settings
The **Menu** button opens a side menu. A change shows on the page straight away, and the browser remembers it. The most used settings come
first. On/off settings are switches, and every icon has a text label. The menu slides in in 0.28 seconds and out in 0.2, or without movement
for people who have asked their device for less. It closes with its button, the Escape key or a click beside it.

- **Theme:** four dark themes and a light one. Navy and blue is the default. The dark colours follow the websites of
  Hudl StatsBomb, SkillCorner and Metrica Sports. Text has a contrast of at least 5 to 1 in all five.
- **Playback speed:** 0.25×, 0.5× or 1×.
- **Show on the pitch:** the lines of real passes, the dark dots for referees and others, and
  [pitch control](05_what_if.md#pitch-control-on-the-pitch).

The colours are in [`style.css`](../../web/src/style.css) and the rest in [`settings.ts`](../../web/src/settings.ts) and
[`Menu.tsx`](../../web/src/Menu.tsx).

