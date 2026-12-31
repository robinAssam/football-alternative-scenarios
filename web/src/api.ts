export type Team = "Home" | "Away";

export interface Pass {
  start_frame: number;
  end_frame: number;
  team: Team;
  from_id: string;
  to_id: string | null;
  end_x: number;
  end_y: number;
  completed: boolean;
}

export interface Clip {
  id: string;
  fps: number;
  frames: number;
  pitch_length: number;
  pitch_width: number;
  credit: string;
  has_video: boolean;
  positions: "tracking" | "labels";
  passes: Pass[];
}

/** One person or the ball, with one value per frame and null where missing. */
export interface Track {
  id: string;
  team: Team | null;
  role: "player" | "goalkeeper" | "referee" | "ball";
  x: (number | null)[];
  y: (number | null)[];
  source: (string | null)[];
}

/** Where an imagined pass goes: to a teammate, or to a spot in metres. */
export type Aim = { receiver_id: string } | { target: [number, number] };

export interface Moved {
  id: string;
  x: number;
  y: number;
}

/** The model's view of one pass. */
export interface Estimate {
  frame: number;
  target: [number, number];
  receiver_id: string | null;
  offside: boolean;
  chance: number;
  chance_low: number;
  chance_high: number;
  /** 1 to 99: the percentage of real passes that were no more likely to arrive. */
  safety: number;
  safety_low: number;
  safety_high: number;
  value: number;
  value_low: number;
  value_high: number;
  threat_id: string | null;
  threat_gap: number | null;
}

/** Home's chance in percent of winning the ball in each cell, row by row from the bottom of the pitch. */
export interface Control {
  columns: number;
  rows: number;
  home: number[];
  offside: string[];
}

async function get<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(path, options);
  if (response.ok) return response.json();
  const detail = await response.json().then(
    (body) => body.detail,
    () => undefined,
  );
  throw new Error(typeof detail === "string" ? detail : `${path} returned ${response.status}`);
}

export const getClip = (id: string) => get<Clip>(`/clips/${id}`);
export const getTracking = (id: string) => get<Track[]>(`/clips/${id}/tracking`);
export const videoUrl = (id: string) => `/clips/${id}/video`;

export const getEstimate = (id: string, pass: number) => get<Estimate>(`/clips/${id}/passes/${pass}/estimate`);
/** The clearly safer passes that could have been played instead. The safest is first. */
export const getSuggested = (id: string, pass: number) => get<Estimate[]>(`/clips/${id}/passes/${pass}/suggested`);

const post = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});
export const askWhatIf = (id: string, frame: number, passer: string, aim: Aim, moved: Moved[]) =>
  get<Estimate>(`/clips/${id}/what-if`, post({ frame, passer_id: passer, ...aim, moved }));
export const getControl = (id: string, frame: number, team: Team, moved: Moved[]) =>
  get<Control>(`/clips/${id}/pitch-control`, post({ frame, team, moved }));
