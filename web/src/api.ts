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

async function get<T>(path: string): Promise<T> {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path} returned ${response.status}`);
  return response.json();
}

export const getClip = (id: string) => get<Clip>(`/clips/${id}`);
export const getTracking = (id: string) => get<Track[]>(`/clips/${id}/tracking`);
export const videoUrl = (id: string) => `/clips/${id}/video`;
