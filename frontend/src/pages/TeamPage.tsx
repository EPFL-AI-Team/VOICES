import { MEMBERS } from "../content/team";
import { TEAM_META, TEAM_TITLE } from "../content/copy";
import { MemberCard } from "../components/team/MemberCard";
import { TweaksPanel } from "../components/TweaksPanel";
import { useVoicesTweaks } from "../lib/useVoicesTweaks";

export function TeamPage() {
  const [t, setTweak] = useVoicesTweaks();

  return (
    <main className="page">
      <section className="team">
        <div className="team-hd">
          <h1>
            {TEAM_TITLE}
            <span className="accent">.</span>
          </h1>
          <div className="meta">
            {TEAM_META.map((line, i) => (
              <span key={i}>{line}</span>
            ))}
          </div>
        </div>

        <div className="team-grid">
          {MEMBERS.map((m) => (
            <MemberCard key={m.name} m={m} />
          ))}
        </div>
      </section>

      <TweaksPanel t={t} setTweak={setTweak} />
    </main>
  );
}
