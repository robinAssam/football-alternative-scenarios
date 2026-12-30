import { useEffect, useState } from "react";

// The colours of each theme are in style.css, under the same names.
export const THEMES = {
  navy: "Navy and blue",
  slate: "Slate and blue",
  charcoal: "Charcoal and green",
  black: "Black and lime",
  light: "Light",
};
export const SPEEDS = [0.25, 0.5, 1];

export interface Settings {
  theme: keyof typeof THEMES;
  speed: number;
  passLines: boolean;
  officials: boolean;
  pitchControl: boolean;
}

export const DEFAULTS: Settings = { theme: "navy", speed: 1, passLines: true, officials: true, pitchControl: false };
const KEY = "settings";

/** Saved settings, with the default for anything missing or no longer known. */
export function readSettings(saved: string | null): Settings {
  let found: Partial<Record<keyof Settings, unknown>>;
  try {
    found = JSON.parse(saved ?? "{}") ?? {};
  } catch {
    return DEFAULTS;
  }
  const { theme, speed, passLines, officials, pitchControl } = found;
  return {
    theme: typeof theme === "string" && Object.hasOwn(THEMES, theme) ? (theme as Settings["theme"]) : DEFAULTS.theme,
    speed: SPEEDS.find((known) => known === speed) ?? DEFAULTS.speed,
    passLines: typeof passLines === "boolean" ? passLines : DEFAULTS.passLines,
    officials: typeof officials === "boolean" ? officials : DEFAULTS.officials,
    pitchControl: typeof pitchControl === "boolean" ? pitchControl : DEFAULTS.pitchControl,
  };
}

function load(): Settings {
  try {
    return readSettings(localStorage.getItem(KEY));
  } catch {
    return DEFAULTS; // the browser blocks storage
  }
}

/** The user's settings, remembered in this browser. */
export function useSettings() {
  const [settings, setSettings] = useState(load);

  useEffect(() => {
    document.documentElement.dataset.theme = settings.theme;
    try {
      localStorage.setItem(KEY, JSON.stringify(settings));
    } catch {
      // The browser blocks storage: the settings last until the page is closed.
    }
  }, [settings]);

  const change = (next: Partial<Settings>) => setSettings((now) => ({ ...now, ...next }));
  return { settings, change };
}
