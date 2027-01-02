import { type ReactNode, useId, useRef } from "react";
import { SPEEDS, type Settings, THEMES } from "./settings";

interface Props {
  settings: Settings;
  onChange: (next: Partial<Settings>) => void;
}

/** The menu button and the side menu it opens. */
export function Menu({ settings, onChange }: Props) {
  const menu = useRef<HTMLDialogElement>(null);
  const close = () => menu.current?.close();

  return (
    <>
      <button type="button" className="menu-button" aria-haspopup="dialog" onClick={() => menu.current?.showModal()}>
        <Icon>
          <path d="M4 7h16M4 12h16M4 17h16" />
        </Icon>
        Menu
      </button>

      {/* A click that lands on the dialog itself, not its content, is on the area around the menu. */}
      <dialog
        ref={menu}
        className="menu"
        aria-labelledby="menu-title"
        onClick={(event) => event.target === menu.current && close()}
      >
        <div className="menu-top">
          <h2 id="menu-title">Menu</h2>
          <button type="button" aria-label="Close the menu" onClick={close}>
            <Icon>
              <path d="M6 6l12 12M18 6L6 18" />
            </Icon>
          </button>
        </div>

        <div className="menu-content">
          <fieldset>
            <legend>Show on the pitch</legend>
            <Toggle
              label="Pitch control"
              hint="Shown while paused"
              checked={settings.pitchControl}
              onChange={(pitchControl) => onChange({ pitchControl })}
            >
              <path d="M3 5h18v14H3zM12 5v14" />
              <path className="fill" d="M3 5h9v14H3z" />
            </Toggle>
            <Toggle
              label="Pass lines"
              hint="Passes really played"
              checked={settings.passLines}
              onChange={(passLines) => onChange({ passLines })}
            >
              <circle cx="6" cy="18" r="2.5" />
              <path d="M8.5 15.5L19 5M12.5 5H19v6.5" />
            </Toggle>
            <Toggle
              label="Referees and others"
              hint="Shown as dark dots"
              checked={settings.officials}
              onChange={(officials) => onChange({ officials })}
            >
              <circle cx="12" cy="8" r="3.5" />
              <path d="M5 20c0-3.9 3.1-6.5 7-6.5s7 2.6 7 6.5" />
            </Toggle>
          </fieldset>

          <fieldset>
            <legend>Playback speed</legend>
            <div className="speeds">
              {SPEEDS.map((speed) => (
                <label key={speed}>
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
            <legend>Theme</legend>
            <div className="themes">
              {(Object.keys(THEMES) as Settings["theme"][]).map((theme) => (
                <label key={theme}>
                  <input
                    type="radio"
                    name="theme"
                    checked={settings.theme === theme}
                    onChange={() => onChange({ theme })}
                  />
                  <span className="sample" data-theme={theme} />
                  {THEMES[theme]}
                </label>
              ))}
            </div>
          </fieldset>

          <section aria-labelledby="keys-title">
            <h3 id="keys-title">Keyboard shortcuts</h3>
            <dl className="shortcuts">
              <dt>Play or pause</dt>
              <dd>
                <kbd>Space</kbd>
              </dd>
              <dt>Back or forward one frame</dt>
              <dd>
                <kbd aria-label="Left arrow">←</kbd> <kbd aria-label="Right arrow">→</kbd>
              </dd>
            </dl>
          </section>
        </div>
      </dialog>
    </>
  );
}

interface ToggleProps {
  label: string;
  hint: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
  children: ReactNode; // the icon's shapes
}

/** One row with an icon, a name and a switch. The whole row can be clicked. */
function Toggle({ label, hint, checked, onChange, children }: ToggleProps) {
  const id = useId();
  return (
    <label className="switch">
      <Icon>{children}</Icon>
      <span>
        <span id={`${id}-label`}>{label}</span>
        <small id={`${id}-hint`}>{hint}</small>
      </span>
      <input
        type="checkbox"
        role="switch"
        aria-labelledby={`${id}-label`}
        aria-describedby={`${id}-hint`}
        checked={checked}
        onChange={(event) => onChange(event.target.checked)}
      />
    </label>
  );
}

function Icon({ children }: { children: ReactNode }) {
  return (
    <svg className="icon" viewBox="0 0 24 24" aria-hidden="true">
      {children}
    </svg>
  );
}
