interface Props {
  label: string;
  active: boolean;
  live: boolean;
}

export function StageChip({ label, active, live }: Props) {
  const cls =
    "stage-chip" + (active ? " active" : "") + (live ? " live" : "");
  return (
    <span className={cls}>
      <span className="dot"></span>
      {label}
    </span>
  );
}
