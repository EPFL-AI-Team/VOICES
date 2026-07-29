import type { CSSProperties } from "react";
import { Link, NavLink } from "react-router-dom";
import { NAV_LINKS } from "../content/copy";
import { SITE_NAME } from "../content/site";
import logoEpfl from "../assets/logo-epfl.png";
import logoAiTeam from "../assets/logo-aiteam.png";

// CSS filter chain that recolors any logo to red. Hardcoded — doesn't
// follow the tweaks-panel accent.
const TINT_FILTER =
  "brightness(0) saturate(100%) invert(13%) sepia(99%) saturate(7400%) " +
  "hue-rotate(5deg) brightness(105%) contrast(118%)";

// Dimensions live in CSS (.nav-logo) so media queries can scale the logos.
const LOGO_STYLE: CSSProperties = {
  objectFit: "contain",
  filter: TINT_FILTER,
  padding: 4,
  boxSizing: "border-box",
};

export function Nav() {
  return (
    <nav className="nav">
      <div className="nav-left">
        <img src={logoEpfl} alt="EPFL" className="nav-logo" style={LOGO_STYLE} />
        <img
          src={logoAiTeam}
          alt="AI Team"
          className="nav-logo"
          style={LOGO_STYLE}
        />
      </div>
      <Link to="/" className="nav-mark" aria-label={`${SITE_NAME} home`}>
        <span className="sq"></span>
        {SITE_NAME}
      </Link>
      <div className="nav-links">
        {NAV_LINKS.map((l) => (
          <NavLink
            key={l.key}
            to={l.to}
            end={l.to === "/"}
            className={({ isActive }) =>
              "nav-link" + (isActive ? " active" : "")
            }
          >
            {l.label}
          </NavLink>
        ))}
      </div>
    </nav>
  );
}
