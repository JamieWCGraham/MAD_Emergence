"use client";

import { useMemo, useState } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Slider } from "@/components/ui/slider";
import { AgentInspector } from "@/components/agent-inspector";
import { Plot } from "@/components/plot";
import { SimpleSelect } from "@/components/simple-select";
import { familyColor, CORRECT, INCORRECT } from "@/lib/colors";
import { indexRounds } from "@/lib/trajectory";
import { cn } from "@/lib/utils";
import type { AgentTurn, RunDetail, Trajectories } from "@/lib/types";

/**
 * Whole-run view of the trajectories: (1) per round, how many agent-answers are correct and stay
 * so / are corrected / are corrupted / stay incorrect / invalid (counts over all questions);
 * (2) a question x round heatmap of the share of agents that are correct. Both are computed
 * client-side from the raw trajectory records already loaded for the run.
 */
function AggregateTrajectory({ traj }: { traj?: Trajectories }) {
  const view = useMemo(() => {
    if (!traj || traj.rounds.length === 0) return null;
    const rounds = [...new Set(traj.rounds.map((r) => r.round))].sort((a, b) => a - b);
    const classes = ["stay_correct", "correction", "corruption", "stay_incorrect", "invalid"] as const;
    const counts = Object.fromEntries(classes.map((c) => [c, rounds.map(() => 0)])) as Record<(typeof classes)[number], number[]>;
    const share = new Map<string, Map<number, number | null>>();
    let anyTruth = false;
    for (const rec of traj.rounds) {
      const ri = rounds.indexOf(rec.round);
      let valid = 0;
      let correct = 0;
      for (const t of rec.agents) {
        const cls: (typeof classes)[number] =
          t.parse_status !== "ok" ? "invalid"
          : t.transition === "correction" ? "correction"
          : t.transition === "corruption" ? "corruption"
          : t.correct === true ? "stay_correct"
          : "stay_incorrect";
        if (t.correct != null) anyTruth = true;
        counts[cls][ri] += 1;
        if (t.parse_status === "ok" && t.correct != null) {
          valid += 1;
          correct += t.correct ? 1 : 0;
        }
      }
      if (!share.has(rec.question_id)) share.set(rec.question_id, new Map());
      share.get(rec.question_id)!.set(rec.round, valid ? correct / valid : null);
    }
    const qids = traj.questions.map((q) => q.id).filter((id) => share.has(id));
    return { rounds, counts, share, qids, anyTruth };
  }, [traj]);
  if (!view || !view.anyTruth) return null;
  const { rounds, counts, share, qids } = view;
  const style: Record<string, { name: string; color: string }> = {
    stay_correct: { name: "correct (unchanged / initial)", color: CORRECT },
    correction: { name: "corrected", color: "#2f855a" },
    corruption: { name: "corrupted", color: "#c53030" },
    stay_incorrect: { name: "incorrect (unchanged / initial)", color: INCORRECT },
    invalid: { name: "invalid", color: "#9ca3af" },
  };
  return (
    <div className="grid gap-4 xl:grid-cols-2">
      <Card size="sm">
        <CardHeader>
          <CardTitle>All questions: what happens to agent answers</CardTitle>
        </CardHeader>
        <CardContent>
          <Plot
            height={240}
            data={Object.entries(counts).map(([k, y]) => ({
              type: "bar",
              name: style[k].name,
              x: rounds,
              y,
              marker: { color: style[k].color },
              hovertemplate: `${style[k].name}: %{y} agent-answers<extra>round %{x}</extra>`,
            }))}
            layout={{ barmode: "stack", xaxis: { title: { text: "round / sample" }, dtick: 1 }, yaxis: { title: { text: "agent-answers" } }, bargap: 0.3 }}
          />
          <p className="mt-2 text-[11px] text-muted-foreground">
            Counts of agent-answers over all questions. Corrections and corruptions are transitions from the agent&apos;s own previous answer
            (debate and private revision only; initial rounds and independent samples are classed by correctness alone).
          </p>
        </CardContent>
      </Card>
      <Card size="sm">
        <CardHeader>
          <CardTitle>Share of agents correct, by question and round</CardTitle>
        </CardHeader>
        <CardContent>
          <Plot
            height={Math.min(560, Math.max(220, 60 + qids.length * 14))}
            data={[
              {
                type: "heatmap",
                x: rounds,
                y: qids,
                z: qids.map((id) => rounds.map((r) => share.get(id)?.get(r) ?? null)),
                zmin: 0,
                zmax: 1,
                colorscale: [[0, INCORRECT], [0.5, "#f6e05e"], [1, CORRECT]],
                xgap: 2,
                ygap: 1,
                colorbar: { tickformat: ".0%", thickness: 10 },
                hovertemplate: "%{y}<br>round %{x}: %{z:.0%} of valid agents correct<extra></extra>",
              },
            ]}
            layout={{ xaxis: { title: { text: "round / sample" }, dtick: 1, type: "category" }, yaxis: { type: "category", autorange: "reversed", showticklabels: qids.length <= 40, automargin: true }, margin: { l: 90, r: 12, t: 8, b: 40 } }}
          />
          <p className="mt-2 text-[11px] text-muted-foreground">
            Rows that turn uniformly red show agents converging on a wrong answer (erroneous consensus); uniformly green rows, convergence
            on the right one. Blank = no valid response.
          </p>
        </CardContent>
      </Card>
    </div>
  );
}

function cellClass(t: AgentTurn): string {
  switch (t.transition) {
    case "correction":
      return "bg-emerald-500/40 ring-1 ring-emerald-600/50";
    case "corruption":
      return "bg-red-500/40 ring-1 ring-red-600/50";
    case "stay_correct":
      return "bg-emerald-500/12";
    case "stay_incorrect":
      return "bg-amber-500/15";
    default:
      if (t.parse_status !== "ok") return "bg-muted text-muted-foreground line-through";
      if (t.correct === true) return "bg-emerald-500/12";
      if (t.correct === false) return "bg-amber-500/15";
      return "bg-muted/60";
  }
}

export function TrajectoryPanel({ run, traj }: { run: RunDetail; traj?: Trajectories }) {
  const index = useMemo(() => indexRounds(traj?.rounds), [traj]);
  const questions = traj?.questions ?? run.questions;
  const [qid, setQid] = useState<string | null>(null);
  const [round, setRound] = useState<number | null>(null);
  const [agent, setAgent] = useState<string | null>(null);

  const q = questions.find((x) => x.id === (qid ?? questions[0]?.id));
  const byRound = q ? index.get(q.id) : undefined;
  const available = byRound ? [...byRound.keys()].sort((a, b) => a - b) : [];
  const maxRound = available.length ? available[available.length - 1] : 0;
  const r = Math.min(round ?? maxRound, maxRound);
  const agents = run.manifest.population;
  const families = agents.map((a) => a.family);
  const sel = agent ?? agents[0]?.id;
  const turn = byRound?.get(r)?.agents.find((t) => t.agent_id === sel);
  const initial = byRound?.get(0)?.agents.find((t) => t.agent_id === sel);

  // Answer-transition matrix between rounds r-1 and r for this question.
  const matrix = (() => {
    if (!byRound || r < 1) return null;
    const prev = byRound.get(r - 1)?.agents;
    const curr = byRound.get(r)?.agents;
    if (!prev || !curr) return null;
    const counts = new Map<string, number>();
    const rows = new Set<string>();
    const cols = new Set<string>();
    curr.forEach((c, i) => {
      const a = prev[i].answer ?? "∅";
      const b = c.answer ?? "∅";
      rows.add(a);
      cols.add(b);
      counts.set(`${a}→${b}`, (counts.get(`${a}→${b}`) ?? 0) + 1);
    });
    return { rows: [...rows].sort(), cols: [...cols].sort(), counts, max: Math.max(...counts.values()) };
  })();

  if (!questions.length) return <div className="text-sm text-muted-foreground">No questions.</div>;

  return (
    <div className="space-y-4">
      <AggregateTrajectory traj={traj} />

      <Card size="sm">
        <CardContent className="grid gap-4 md:grid-cols-[minmax(260px,1fr)_minmax(260px,1fr)]">
          <div className="space-y-1.5">
            <div className="text-xs font-medium text-muted-foreground">Question</div>
            <SimpleSelect
              value={q?.id ?? ""}
              onChange={(v) => setQid(v)}
              options={questions.map((x) => ({ value: x.id, label: `${x.id} — ${x.text.slice(0, 60)}` }))}
            />
            <p className="text-xs">{q?.text}</p>
            <p className="text-xs text-muted-foreground">Ground truth: {q?.ground_truth ?? "n/a"}</p>
          </div>
          <div className="space-y-3">
            <div className="text-xs font-medium text-muted-foreground">Round {r} of {run.config.dynamics.rounds}</div>
            <Slider
              min={0}
              max={Math.max(1, maxRound)}
              step={1}
              value={[r]}
              disabled={maxRound === 0}
              onValueChange={(v) => setRound(Array.isArray(v) ? v[0] : v)}
            />
            <div className="flex flex-wrap gap-3 text-[11px] text-muted-foreground">
              <Swatch c="bg-emerald-500/40" t="correction" />
              <Swatch c="bg-red-500/40" t="corruption" />
              <Swatch c="bg-emerald-500/12" t="correct (unchanged / round 0)" />
              <Swatch c="bg-amber-500/15" t="incorrect (unchanged / round 0)" />
            </div>
          </div>
        </CardContent>
      </Card>

      <div className="grid gap-4 xl:grid-cols-2">
        <Card size="sm">
          <CardHeader>
            <CardTitle>Answer trajectories</CardTitle>
          </CardHeader>
          <CardContent className="overflow-x-auto">
            <table className="w-full border-separate border-spacing-1 text-xs">
              <thead>
                <tr>
                  <th className="text-left font-normal text-muted-foreground">agent</th>
                  {available.map((rr) => (
                    <th key={rr} className={cn("font-normal text-muted-foreground", rr === r && "font-semibold text-foreground")}>
                      r{rr}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {agents.map((a) => (
                  <tr key={a.id}>
                    <td className="whitespace-nowrap pr-2">
                      <span className="mr-1.5 inline-block size-2 rounded-full" style={{ background: familyColor(a.family, families) }} />
                      {a.id} <span className="text-muted-foreground">{a.model}</span>
                    </td>
                    {available.map((rr) => {
                      const t = byRound?.get(rr)?.agents.find((x) => x.agent_id === a.id);
                      return (
                        <td key={rr}>
                          {t ? (
                            <button
                              onClick={() => {
                                setAgent(a.id);
                                setRound(rr);
                              }}
                              className={cn(
                                "h-8 w-full min-w-12 truncate rounded px-1.5 font-mono tabular-nums transition hover:brightness-110",
                                cellClass(t),
                                a.id === sel && rr === r && "outline-2 outline-offset-1 outline-foreground",
                              )}
                              title={`${a.id} round ${rr}: ${t.answer ?? t.parse_status}`}
                            >
                              {t.answer ?? "∅"}
                            </button>
                          ) : (
                            <div className="h-8 rounded bg-muted/30" />
                          )}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </CardContent>
        </Card>

        <Card size="sm">
          <CardHeader>
            <CardTitle>Answer-transition matrix {r >= 1 ? `(round ${r - 1} → ${r})` : ""}</CardTitle>
          </CardHeader>
          <CardContent>
            {matrix ? (
              <div>
                <Plot
                  height={Math.max(180, 56 + matrix.rows.length * 34)}
                  data={[
                    {
                      type: "heatmap",
                      x: matrix.cols,
                      y: matrix.rows,
                      z: matrix.rows.map((row) => matrix.cols.map((col) => matrix.counts.get(`${row}→${col}`) ?? 0)),
                      text: matrix.rows.map((row) =>
                        matrix.cols.map((col) => String(matrix.counts.get(`${row}→${col}`) || "")),
                      ) as never,
                      texttemplate: "%{text}",
                      colorscale: [
                        [0, "rgba(120,120,120,0.08)"],
                        [1, "#4e79a7"],
                      ],
                      showscale: false,
                      xgap: 3,
                      ygap: 3,
                      hovertemplate: "%{y} → %{x}: %{z} agents<extra></extra>",
                    },
                  ]}
                  layout={{
                    xaxis: { title: { text: `answer at round ${r}` }, type: "category", side: "bottom" },
                    yaxis: { title: { text: `answer at round ${r - 1}` }, type: "category", autorange: "reversed" },
                    margin: { l: 70, r: 12, t: 8, b: 48 },
                  }}
                />
                <p className="mt-2 text-[11px] text-muted-foreground">
                  Counts of agents moving from the row answer (previous round) to the column answer. ∅ = invalid response.
                </p>
              </div>
            ) : (
              <div className="py-8 text-center text-sm text-muted-foreground">Move the slider to round 1 or later.</div>
            )}
          </CardContent>
        </Card>
      </div>

      <Card size="sm">
        <CardHeader>
          <CardTitle>Inspect {sel} · round {r}</CardTitle>
        </CardHeader>
        <CardContent>
          {turn ? (
            <AgentInspector turn={turn} initial={initial} truth={q?.ground_truth} />
          ) : (
            <div className="py-8 text-center text-sm text-muted-foreground">No data yet for this agent and round.</div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}

function Swatch({ c, t }: { c: string; t: string }) {
  return (
    <span className="flex items-center gap-1.5">
      <span className={cn("size-3 rounded", c)} /> {t}
    </span>
  );
}
