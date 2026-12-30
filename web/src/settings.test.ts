import { expect, test } from "vitest";
import { DEFAULTS, readSettings } from "./settings";

test("saved settings are read back", () => {
  const saved = { theme: "light", speed: 0.5, passLines: false, officials: false, pitchControl: true };
  expect(readSettings(JSON.stringify(saved))).toEqual(saved);
});

test("missing, unknown or broken settings fall back to the defaults", () => {
  for (const saved of [null, "", "null", "not json", "[]", '{"theme":"toString","speed":9,"passLines":"no"}']) {
    expect(readSettings(saved)).toEqual(DEFAULTS);
  }
  expect(readSettings('{"theme":"black"}')).toEqual({ ...DEFAULTS, theme: "black" });
});
