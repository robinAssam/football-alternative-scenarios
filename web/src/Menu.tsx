import { type ReactNode, useRef } from "react";
import { SPEEDS, type Settings, THEMES } from "./settings";

interface Props {
  settings: Settings;
  onChange: (next: Partial<Settings>) => void;
}

/** The three-line button and the side menu it opens. */
export function Menu({ settings, onChange }: Props) {
  const menu = useRef<HTMLDialogElement>(null);
  const close = () => menu.current?.close();

  return (
    <>
      <button
        type="button"
        className="menu-button"
        aria-label="Open the settings menu"
        aria-haspopup="dialog"
        title="Settings"
        onClick={() => menu.current?.showModal()}
      >
        <Icon>
          <path d="M4 6h16M4 12h16M4 18h16" />
        </Icon>
      </button>

      {/* A click that lands on the dialog itself, not its content, is on the area around the menu. */}
      <dialog
        ref={menu}
        className="menu"
        aria-labelledby="menu-title"
        onClick={(event) => event.target === menu.current && close()}
      >
        <div className="menu-content">
          <div className="menu-top">
            <h2 id="menu-title">Settings</h2>
            <button type="button" aria-label="Close the menu" onClick={close}>
              <Icon>
                <path d="M6 6l12 12M18 6L6 18" />
              </Icon>
            </button>
          </div>

          <fieldset>
            <legend>
              <Icon>
                <path d="M12 3a9 9 0 0 0 0 18c1.4 0 2-.9 2-1.9 0-1.3-1-1.6-1-2.7 0-.9.7-1.6 1.7-1.6H17a4 4 0 0 0 4-4C21 6.3 17 3 12 3z" />
                <circle className="dot" cx="7.5" cy="11.5" r="1.2" />
                <circle className="dot" cx="10.5" cy="7.3" r="1.2" />
                <circle className="dot" cx="15.5" cy="7.8" r="1.2" />
              </Icon>
              Theme
            </legend>
            {(Object.keys(THEMES) as Settings["theme"][]).map((theme) => (
              <label key={theme} className="choice">
                <input
                  type="radio"
                  name="theme"
                  checked={settings.theme === theme}
                  onChange={() => onChange({ theme })}
                />
                <span className="swatch" data-theme={theme} />
                {THEMES[theme]}
              </label>
            ))}
          </fieldset>

          <fieldset>
            <legend>
              <Icon>
                <path d="M4 17a8.5 8.5 0 1 1 16 0M12 15l4-5" />
              </Icon>
              Playback speed
            </legend>
            <div className="speeds">
              {SPEEDS.map((speed) => (
                <label key={speed} className="choice">
                  <input
                    type="radio"
                    name="speed"
                    checked={settings.speed === speed}
                    onChange={() => onChange({ speed })}
                  />
                  {speed}×
                </label>
              ))}
            </div>
          </fieldset>

          <fieldset>
            <legend>
              <Icon>
                <path d="M3 5h18v14H3zM12 5v14" />
                <circle cx="12" cy="12" r="2.5" />
              </Icon>
              Show on the pitch
            </legend>
            <label className="choice">
              <input
                type="checkbox"
                checked={settings.passLines}
                onChange={(event) => onChange({ passLines: event.target.checked })}
              />
              Real pass lines
            </label>
            <label className="choice">
              <input
                type="checkbox"
                checked={settings.officials}
                onChange={(event) => onChange({ officials: event.target.checked })}
              />
              Referees and others (dark dots)
            </label>
            <label className="choice">
              <input
                type="checkbox"
                checked={settings.pitchControl}
                onChange={(event) => onChange({ pitchControl: event.target.checked })}
              />
              Pitch control (while paused)
            </label>
          </fieldset>
        </div>
      </dialog>
    </>
  );
}

function Icon({ children }: { children: ReactNode }) {
  return (
    <svg className="icon" viewBox="0 0 24 24" aria-hidden="true">
      {children}
    </svg>
  );
}
