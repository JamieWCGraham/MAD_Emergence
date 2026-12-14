import type { RoundRecord } from "./types";

export type RoundIndex = Map<string, Map<number, RoundRecord>>;

export function indexRounds(rounds: RoundRecord[] | undefined): RoundIndex {
  const idx: RoundIndex = new Map();
  for (const r of rounds ?? []) {
    if (!idx.has(r.question_id)) idx.set(r.question_id, new Map());
    idx.get(r.question_id)!.set(r.round, r);
  }
  return idx;
}

export function latestRecord(rounds: RoundRecord[] | undefined): RoundRecord | undefined {
  return rounds && rounds.length ? rounds[rounds.length - 1] : undefined;
}

export function sessionSeconds(manifest: { sessions?: { started_at: string; finished_at: string | null }[] }): number | null {
  const s = manifest.sessions ?? [];
  const done = s.filter((x) => x.finished_at);
  if (!done.length) return null;
  return done.reduce((t, x) => t + (Date.parse(x.finished_at!) - Date.parse(x.started_at)) / 1000, 0);
}
