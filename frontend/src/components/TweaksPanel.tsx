import { useState } from "react";
import type { SetTweak, Tweaks } from "../types";
import { TweakRadio } from "./tweaks/TweakRadio";

// Floating panel for animation + theme. State is persisted via useVoicesTweaks.

const STYLES = `
.twk-fab {
  position: fixed; right: 16px; bottom: 16px; z-index: 2147483646;
  appearance: none; border: 0; cursor: pointer;
  width: 38px; height: 38px; border-radius: 50%;
  background: rgba(20, 20, 20, 0.78); color: #fff;
  font: 16px/1 ui-sans-serif, system-ui, -apple-system, sans-serif;
  backdrop-filter: blur(20px) saturate(160%);
  -webkit-backdrop-filter: blur(20px) saturate(160%);
  box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
  display: inline-flex; align-items: center; justify-content: center;
  transition: transform 0.15s;
}
.twk-fab:hover { transform: scale(1.06); }

.twk-panel {
  position: fixed; right: 16px; bottom: 16px; z-index: 2147483646;
  width: 260px; max-height: calc(100vh - 32px);
  display: flex; flex-direction: column;
  background: rgba(250, 249, 247, 0.86); color: #29261b;
  -webkit-backdrop-filter: blur(24px) saturate(160%);
  backdrop-filter: blur(24px) saturate(160%);
  border: 0.5px solid rgba(255, 255, 255, 0.6); border-radius: 14px;
  box-shadow: 0 1px 0 rgba(255, 255, 255, 0.5) inset,
              0 12px 40px rgba(0, 0, 0, 0.18);
  font: 11.5px/1.4 ui-sans-serif, system-ui, -apple-system, sans-serif;
  overflow: hidden;
}
.twk-hd {
  display: flex; align-items: center; justify-content: space-between;
  padding: 10px 8px 10px 14px; user-select: none;
}
.twk-hd b { font-size: 12px; font-weight: 600; letter-spacing: 0.01em; }
.twk-x {
  appearance: none; border: 0; background: transparent;
  color: rgba(41, 38, 27, 0.55); width: 22px; height: 22px;
  border-radius: 6px; cursor: pointer; font-size: 13px; line-height: 1;
}
.twk-x:hover { background: rgba(0, 0, 0, 0.06); color: #29261b; }
.twk-body {
  padding: 2px 14px 14px; display: flex; flex-direction: column; gap: 12px;
}
.twk-row { display: flex; flex-direction: column; gap: 5px; }
.twk-lbl {
  display: flex; justify-content: space-between; align-items: baseline;
  color: rgba(41, 38, 27, 0.72);
}
.twk-lbl > span:first-child { font-weight: 500; }

.twk-seg {
  position: relative; display: flex; padding: 2px; border-radius: 8px;
  background: rgba(0, 0, 0, 0.06); user-select: none;
}
.twk-seg-thumb {
  position: absolute; top: 2px; bottom: 2px; border-radius: 6px;
  background: rgba(255, 255, 255, 0.9);
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.12);
  transition: left 0.15s cubic-bezier(0.3, 0.7, 0.4, 1), width 0.15s;
}
.twk-seg button {
  appearance: none; position: relative; z-index: 1; flex: 1; border: 0;
  background: transparent; color: inherit; font: inherit; font-weight: 500;
  min-height: 22px; border-radius: 6px; cursor: pointer; padding: 4px 6px;
  line-height: 1.2;
}
`;

interface Props {
  t: Tweaks;
  setTweak: SetTweak;
}

export function TweaksPanel({ t, setTweak }: Props) {
  const [open, setOpen] = useState(false);

  return (
    <>
      <style>{STYLES}</style>
      {open ? (
        <div className="twk-panel">
          <div className="twk-hd">
            <b>Tweaks</b>
            <button
              type="button"
              className="twk-x"
              aria-label="Close tweaks"
              onClick={() => setOpen(false)}
            >
              ✕
            </button>
          </div>
          <div className="twk-body">
            <TweakRadio
              label="Animation"
              value={t.phonemeAnim}
              options={[
                { value: "type", label: "Type-on" },
                { value: "fade", label: "Fade" },
              ]}
              onChange={(v) => setTweak("phonemeAnim", v)}
            />
            <TweakRadio
              label="Theme"
              value={t.dark ? "dark" : "light"}
              options={[
                { value: "dark", label: "Dark" },
                { value: "light", label: "Light" },
              ]}
              onChange={(v) => setTweak("dark", v === "dark")}
            />
          </div>
        </div>
      ) : (
        <button
          type="button"
          className="twk-fab"
          aria-label="Open tweaks"
          title="Tweaks"
          onClick={() => setOpen(true)}
        >
          ⚙
        </button>
      )}
    </>
  );
}
