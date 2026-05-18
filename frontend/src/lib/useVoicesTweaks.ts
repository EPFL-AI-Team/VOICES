import { useCallback, useEffect, useState } from "react";
import type { SetTweak, Tweaks } from "../types";
import { DEFAULT_TWEAKS, TWEAKS_STORAGE_KEY } from "../content/site";

function load(): Tweaks {
  try {
    const raw = localStorage.getItem(TWEAKS_STORAGE_KEY);
    if (!raw) return { ...DEFAULT_TWEAKS };
    const parsed = JSON.parse(raw) as Partial<Tweaks>;
    return { ...DEFAULT_TWEAKS, ...parsed };
  } catch {
    return { ...DEFAULT_TWEAKS };
  }
}

function apply(t: Tweaks): void {
  const root = document.documentElement;
  root.setAttribute("data-theme", t.dark ? "dark" : "light");
  root.style.setProperty("--accent", t.accent);
}

function save(t: Tweaks): void {
  try {
    localStorage.setItem(TWEAKS_STORAGE_KEY, JSON.stringify(t));
  } catch {
    /* blocked — tweaks just won't persist */
  }
}

// Theme + tweak state, persisted to localStorage. Applies CSS vars on every
// change so Demo ↔ Team stays in sync without a global store.
export function useVoicesTweaks(): [Tweaks, SetTweak] {
  const [t, setT] = useState<Tweaks>(load);

  useEffect(() => {
    apply(t);
    save(t);
  }, [t]);

  const setTweak = useCallback<SetTweak>((key, value) => {
    setT((prev) => ({ ...prev, [key]: value }));
  }, []);

  return [t, setTweak];
}
