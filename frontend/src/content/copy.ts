// User-facing copy. Edit here rather than inside components.

export const DEMO_HERO = {
  // Rendered as: Speech<slash>,</slash> <accent>from scratch.</accent>
  lead: "Speech",
  slash: ",",
  accent: "from scratch.",
};

export const DEMO_INPUT_PLACEHOLDER = "Type a sentence…";
export const DEMO_INPUT_HEADER = "input · english";

export const TEAM_TITLE = "Team";
export const TEAM_META = ["4 people", "1 lead · 2 ML · 1 product"];

export const NAV_LINKS: { label: string; to: string; key: "demo" | "team" }[] = [
  { label: "Demo", to: "/", key: "demo" },
  { label: "Team", to: "/team", key: "team" },
];
