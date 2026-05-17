// Pluggable G2P — flip which line is uncommented to switch implementations.
// local runs lib/g2p.ts in-browser, backend hits POST /api/g2p.
// See g2p.backend.ts for the assumed endpoint contract.

export { phonemize } from "./g2p.local";
// export { phonemize } from "./g2p.backend";
