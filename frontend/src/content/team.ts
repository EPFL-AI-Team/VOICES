import type { TeamMember } from "../types";

import mirceaPhoto from "../assets/members/mircea-gavrizi.png";
import joePhoto from "../assets/members/joe-makhoul.png";
import markPhoto from "../assets/members/mark-siminszky.jpg";
import kiralPhoto from "../assets/members/kiral-ozan-kranda.png";

// VOICES team (source: https://epflaiteam.ch/teams).
// Add/remove entries here in display order. Photos go in src/assets/members/ —
// import then reference. `initials` is the fallback when `photo` is omitted.
export const MEMBERS: TeamMember[] = [
  {
    name: "Mircea Gavrizi",
    role: "Project Lead",
    initials: "MG",
    photo: mirceaPhoto,
  },
  {
    name: "Joe Makhoul",
    role: "ML Engineer",
    initials: "JM",
    photo: joePhoto,
  },
  {
    name: "Mark Siminszky",
    role: "ML Engineer",
    initials: "MS",
    photo: markPhoto,
  },
  {
    name: "Kiral Ozan Kranda",
    role: "Product Engineer",
    initials: "KO",
    photo: kiralPhoto,
  },
];
