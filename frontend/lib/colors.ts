// Deterministic, colour-blind-friendly-ish palette keyed by model family.
const PALETTE = ["#4e79a7", "#e15759", "#59a14f", "#f28e2b", "#b07aa1", "#76b7b2", "#edc948", "#9c755f"];

export function familyColor(family: string, families: string[]): string {
  const idx = Math.max(0, [...new Set(families)].sort().indexOf(family));
  return PALETTE[idx % PALETTE.length];
}

export const SERIES = PALETTE;

export const CORRECT = "#59a14f";
export const INCORRECT = "#e15759";
export const NEUTRAL = "#9ca3af";

export function correctnessColor(correct: boolean | null | undefined): string {
  if (correct === true) return CORRECT;
  if (correct === false) return INCORRECT;
  return NEUTRAL;
}

export const TRANSITION_STYLE: Record<string, { label: string; className: string }> = {
  correction: { label: "correction", className: "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300" },
  corruption: { label: "corruption", className: "bg-red-500/15 text-red-700 dark:text-red-300" },
  stay_correct: { label: "stays correct", className: "bg-muted text-muted-foreground" },
  stay_incorrect: { label: "stays incorrect", className: "bg-amber-500/15 text-amber-700 dark:text-amber-300" },
  invalid: { label: "invalid", className: "bg-muted text-muted-foreground" },
  unknown: { label: "no ground truth", className: "bg-muted text-muted-foreground" },
};
