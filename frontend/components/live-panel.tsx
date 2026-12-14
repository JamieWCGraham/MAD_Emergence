"use client";

import { useMemo, useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Stat } from "@/components/field";
import { AgentInspector } from "@/components/agent-inspector";
import { NetworkGraph } from "@/components/network-graph";
import { SimpleSelect } from "@/components/simple-select";
import { correctnessColor, familyColor } from "@/lib/colors";
import { duration } from "@/lib/format";
import { indexRounds, latestRecord, sessionSeconds } from "@/lib/trajectory";
import type { LiveState } from "@/lib/use-run-events";
import type { RunDetail, RunMetrics, Trajectories } from "@/lib/types";

export function LivePanel({
  run,
  traj,
  metrics,
  live,
}: {
  run: RunDetail;
  traj?: Trajectories;
  metrics?: RunMetrics;
  live: LiveState;
}) {
  const active = !!run.active;
  const [follow, setFollow] = useState(true);
  const [pinned, setPinned] = useState<{ q: string; r: number } | null>(null);
  const [agent, setAgent] = useState<string | null>(null);

  const index = useMemo(() => indexRounds(traj?.rounds), [traj]);
  const latest = latestRecord(traj?.rounds);
  const sel =
    follow || !pinned
      ? latest
        ? { q: latest.question_id, r: latest.round }
        : null
      : pinned;
  const record = sel ? index.get(sel.q)?.get(sel.r) : undefined;
  const question = traj?.questions.find((q) => q.id === sel?.q);
  const maxRound = run.config.dynamics.rounds;
  const agents = run.manifest.population;
  const families = agents.map((a) => a.family);
  const hasTruth = question?.ground_truth != null;
  const turnOf = (id: string) => record?.agents.find((t) => t.agent_id === id);
  const selectedAgent = agent ?? agents[0]?.id ?? null;
  const turn = selectedAgent ? turnOf(selectedAgent) : undefined;
  const initial = selectedAgent && sel ? index.get(sel.q)?.get(0)?.agents.find((t) => t.agent_id === selectedAgent) : undefined;

  const calls = active ? live.completedCalls : (metrics?.total_calls ?? 0);
  const total = active ? live.totalCalls : (run.manifest.estimated_calls as number);
  const tokens = active ? live.inputTokens + live.outputTokens : (metrics?.total_tokens ?? 0);
  const elapsed = active ? live.elapsedS : sessionSeconds(run.manifest as never);
  const frac = total ? Math.min(1, calls / total) : 0;
  const issues = live.issues;

  const select = (q: string, r: number) => {
    setPinned({ q, r });
    setFollow(false);
  };

  return (
    <div className="space-y-4">
      <Card size="sm">
        <CardContent className="space-y-4">
          <div className="h-1.5 overflow-hidden rounded-full bg-muted">
            <div className="h-full bg-primary transition-all" style={{ width: `${frac * 100}%` }} />
          </div>
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4 lg:grid-cols-7">
            <Stat label="Progress" value={`${(frac * 100).toFixed(0)}%`} sub={`${calls.toLocaleString()} / ${total.toLocaleString()} calls`} />
            <Stat
              label="Current question"
              value={<span className="text-sm">{(active ? live.question?.id : sel?.q) ?? "—"}</span>}
              sub={active ? live.question?.text.slice(0, 60) : undefined}
            />
            <Stat label="Current round" value={active ? (live.round ?? "—") : `${maxRound} / ${maxRound}`} sub={`of ${maxRound}`} />
            <Stat label="Active model" value={<span className="text-sm">{active ? (live.activeModel ?? "—") : "—"}</span>} sub={active && live.activeAgent ? `agent ${live.activeAgent}` : undefined} />
            <Stat label="Elapsed" value={duration(elapsed)} />
            <Stat label="Tokens" value={tokens.toLocaleString()} sub={active ? `${live.inputTokens.toLocaleString()} in / ${live.outputTokens.toLocaleString()} out` : undefined} />
            <Stat label="Warnings / errors" value={issues.length || (run.error ? 1 : 0)} />
          </div>
          {(issues.length > 0 || run.error) && (
            <div className="max-h-28 space-y-1 overflow-auto rounded-md bg-muted/50 p-2 font-mono text-[11px]">
              {run.error && <div className="text-destructive">{run.error}</div>}
              {issues.slice(-30).map((i) => (
                <div key={i.seq} className={i.level === "error" ? "text-destructive" : "text-amber-700 dark:text-amber-300"}>
                  [{i.level}] {i.where ? `${i.where}: ` : ""}
                  {i.message}
                </div>
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      <div className="grid gap-4 xl:grid-cols-[minmax(380px,520px)_1fr]">
        <Card size="sm">
          <CardHeader className="flex-row items-center justify-between">
            <CardTitle>Network state</CardTitle>
            <Button variant={follow ? "secondary" : "outline"} size="xs" onClick={() => setFollow(true)} disabled={follow}>
              {follow ? "Following latest" : "Follow latest"}
            </Button>
          </CardHeader>
          <CardContent className="space-y-3">
            {traj && traj.questions.length > 0 && (
              <SimpleSelect
                value={sel?.q ?? traj.questions[0].id}
                onChange={(q) => select(q, Math.min(sel?.r ?? 0, Math.max(...[...(index.get(q)?.keys() ?? [0])])))}
                options={traj.questions.map((q) => ({ value: q.id, label: `${q.id} — ${q.text.slice(0, 48)}` }))}
              />
            )}
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="mr-1 text-xs text-muted-foreground">Round</span>
              {Array.from({ length: maxRound + 1 }, (_, r) => {
                const exists = sel ? index.get(sel.q)?.has(r) : false;
                return (
                  <Button
                    key={r}
                    size="xs"
                    variant={sel?.r === r ? "default" : "outline"}
                    disabled={!exists}
                    onClick={() => sel && select(sel.q, r)}
                  >
                    {r}
                  </Button>
                );
              })}
            </div>
            <NetworkGraph
              agents={agents}
              adjacency={run.manifest.adjacency}
              directed={run.config.topology.directed}
              colorOf={(id) => (hasTruth ? correctnessColor(turnOf(id)?.correct) : familyColor(agents.find((a) => a.id === id)?.family ?? "", families))}
              captionOf={(id) => turnOf(id)?.answer ?? undefined}
              selected={selectedAgent}
              onSelect={setAgent}
              height={320}
            />
            <div className="flex flex-wrap gap-4 text-[11px] text-muted-foreground">
              {hasTruth ? (
                <>
                  <Legend c={correctnessColor(true)} t="correct" />
                  <Legend c={correctnessColor(false)} t="incorrect" />
                  <Legend c={correctnessColor(null)} t="invalid / not yet generated" />
                </>
              ) : (
                <span>No ground truth for this question: nodes coloured by model family; labels show answers.</span>
              )}
            </div>
            {question && (
              <div className="rounded-md bg-muted/50 p-2 text-xs">
                <div className="font-medium">{question.text}</div>
                <div className="mt-1 text-muted-foreground">Ground truth: {question.ground_truth ?? "n/a"}</div>
              </div>
            )}
          </CardContent>
        </Card>

        <Card size="sm">
          <CardHeader>
            <CardTitle>Agent inspector</CardTitle>
          </CardHeader>
          <CardContent>
            {turn ? (
              <AgentInspector turn={turn} initial={initial} truth={question?.ground_truth} />
            ) : (
              <div className="py-12 text-center text-sm text-muted-foreground">
                {active ? "Waiting for the first completed round…" : "No data for this selection."}
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

function Legend({ c, t }: { c: string; t: string }) {
  return (
    <span className="flex items-center gap-1.5">
      <span className="size-2.5 rounded-full" style={{ background: c }} /> {t}
    </span>
  );
}
