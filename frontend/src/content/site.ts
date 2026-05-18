import type { Tweaks } from "../types";

export const SITE_NAME = "VOICES";

export const DEFAULT_TWEAKS: Tweaks = {
  accent: "#ff0000",
  dark: true,
  phonemeAnim: "type",
};

// localStorage key for persisted tweaks. Bump the suffix if the shape changes.
export const TWEAKS_STORAGE_KEY = "voices.tweaks.v4";
