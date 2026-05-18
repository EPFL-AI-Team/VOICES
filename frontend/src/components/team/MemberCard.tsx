import type { TeamMember } from "../../types";

export function MemberCard({ m }: { m: TeamMember }) {
  return (
    <article className="member">
      <div
        className={"avatar" + (m.photo ? " has-photo" : "")}
        aria-hidden="true"
      >
        {m.photo ? (
          <img className="avatar-img" src={m.photo} alt="" />
        ) : (
          m.initials
        )}
      </div>
      <div>
        <h2 className="member-name">{m.name}</h2>
        <div className="member-role">{m.role}</div>
      </div>
    </article>
  );
}
