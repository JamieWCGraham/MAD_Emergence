"use client";

import { useMemo } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { useQuery } from "@tanstack/react-query";
import { DownloadIcon } from "lucide-react";
import type { Data } from "plotly.js-dist-min";
import { buttonVariants } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Plot as BasePlot } from "@/components/plot";
import type { ComponentProps } from "react";
import { SimpleSelect } from "@/components/simple-select";
import { api } from "@/lib/api";
import { SERIES } from "@/lib/colors";
import { formatInterval, lineWithBand, type Num } from "@/lib/chart-utils";
import { fixed, pct } from "@/lib/format";
import { CONDITION_LABELS, type ComparedRun, type SeriesPoint } from "@/lib/types";

/** Comparison charts carry many long run names: reserve room for a wrapped legend under the axis title. */
function Plot({ layout, ...props }: ComponentProps<typeof BasePlot>) {
  return (
    <BasePlot
      height={380}
      {...props}
      layout={{
        margin: { l: 56, r: 12, t: 8, b: 130 },
        legend: { orientation: "h", y: -0.28, yanchor: "top", font: { size: 11 } },
        ...layout,
      }}
    />
  );
}

const INDEPENDENT = ["independent", "independent_matched"];
const isIndependent = (r: ComparedRun) => INDEPENDENT.includes(r.condition);

/** Headline vote per point: pooled vote for the independent controls, plurality of the round otherwise. */
const headlineY = (r: ComparedRun, p: SeriesPoint): [Num, [Num, Num]] =>
  isIndependent(r) ? [p.pooled_vote_accuracy, p.pooled_vote_accuracy_ci ?? [null, null]] : [p.collective_accuracy, p.collective_accuracy_ci];

function Chart({ title, note, children }: { title: string; note?: string; children: React.ReactNode }) {
  return (
    <Card size="sm">
      <CardHeader>
        <CardTitle>{title}</CardTitle>
      </CardHeader>
      <CardContent>
        {children}
        {note && <p className="mt-2 text-[11px] leading-snug text-muted-foreground">{note}</p>}
      </CardContent>
    </Card>
  );
}

const label = (r: ComparedRun) => r.name;

export function ComparePage() {
  const router = useRouter();
  const params = useSearchParams();
  const ids = useMemo(() => (params.get("ids") ?? "").split(",").filter(Boolean), [params]);
  const reference = params.get("reference") ?? ids[0];

  const cmp = useQuery({
    queryKey: ["compare", ids.join(","), reference],
    queryFn: () => api.compare(ids, reference),
    enabled: ids.length > 0,
  });
  const d = cmp.data;

  if (ids.length === 0) {
    return (
      <div className="py-16 text-center text-sm text-muted-foreground">
        Select runs in <Link href="/history" className="underline">History</Link> and press Compare.
      </div>
    );
  }
  if (cmp.error) return <div className="text-sm text-destructive">{cmp.error.message}</div>;
  if (!d) return <div className="py-16 text-center text-sm text-muted-foreground">Loading comparison…</div>;

  const runs = d.runs;
  const colorOf = (i: number) => SERIES[i % SERIES.length];
  const maxRounds = Math.max(...runs.map((r) => r.series.length));
  const interactive = runs.filter((r) => !isIndependent(r));

  const byRound = (key: keyof SeriesPoint, ciKey?: keyof SeriesPoint, rs: ComparedRun[] = runs, fmt?: string): Data[] =>
    rs.flatMap((r) => {
      const i = runs.indexOf(r);
      const x = r.series.map((p) => p.round);
      const y = r.series.map((p) => p[key] as Num);
      const ci = ciKey ? r.series.map((p) => p[ciKey] as [Num, Num] | null) : null;
      return lineWithBand(label(r), x, y, colorOf(i), {
        group: r.id,
        fmt,
        lo: ci?.map((c) => c?.[0] ?? null),
        hi: ci?.map((c) => c?.[1] ?? null),
        xLabel: isIndependent(r) ? "sample" : "round",
      });
    });

  const headlineVsX = (xKey: "round" | "cumulative_calls" | "cumulative_tokens"): Data[] =>
    runs.flatMap((r, i) => {
      const pts = r.series.map((p) => headlineY(r, p));
      return lineWithBand(label(r), r.series.map((p) => p[xKey]), pts.map((p) => p[0]), colorOf(i), {
        group: r.id,
        lo: pts.map((p) => p[1][0]),
        hi: pts.map((p) => p[1][1]),
        xLabel: xKey === "round" ? "round / sample" : xKey === "cumulative_calls" ? "calls" : "tokens",
      });
    });

  // Paired differences against the reference, with intervals (forest plot).
  const others = runs.filter((r) => r.vs_reference);
  const forest: Data[] = [
    {
      type: "scatter",
      mode: "markers",
      x: others.map((r) => r.vs_reference!.difference.estimate),
      y: others.map(label),
      marker: { size: 9, color: others.map((r) => colorOf(runs.indexOf(r))) },
      error_x: {
        type: "data",
        symmetric: false,
        array: others.map((r) => (r.vs_reference!.difference.hi ?? r.vs_reference!.difference.estimate ?? 0) - (r.vs_reference!.difference.estimate ?? 0)),
        arrayminus: others.map((r) => (r.vs_reference!.difference.estimate ?? 0) - (r.vs_reference!.difference.lo ?? r.vs_reference!.difference.estimate ?? 0)),
      },
      hovertemplate: "%{y}<br>Δ accuracy %{x:.1%}<extra></extra>",
    },
  ];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Compare runs</h1>
          <p className="text-xs text-muted-foreground">
            {runs.length} runs · {d.n_shared_questions} questions shared by all · intervals are question-level bootstrap
          </p>
        </div>
        <div className="flex items-end gap-2">
          <div className="w-72">
            <div className="mb-1 text-[11px] text-muted-foreground">Reference run</div>
            <SimpleSelect
              value={d.reference}
              onChange={(v) => router.replace(`/compare?ids=${ids.join(",")}&reference=${v}`)}
              options={runs.map((r) => ({ value: r.id, label: `${r.name} (${r.condition})` }))}
            />
          </div>
          <a href={api.compareCsvUrl(ids, d.reference)} download className={buttonVariants({ variant: "outline", size: "sm" })}>
            <DownloadIcon /> CSV
          </a>
        </div>
      </div>

      {d.warnings.map((w) => (
        <div key={w} className="rounded-md bg-amber-500/10 p-2 text-xs text-amber-800 dark:text-amber-300">
          {w}
        </div>
      ))}

      <div className="rounded-xl border bg-card">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Run</TableHead>
              <TableHead>Condition</TableHead>
              <TableHead className="text-right">Headline vote</TableHead>
              <TableHead className="text-right">Individual</TableHead>
              <TableHead className="text-right">Calls</TableHead>
              <TableHead className="text-right">Tokens (× ref)</TableHead>
              <TableHead className="text-right">Δ vs reference</TableHead>
              <TableHead className="text-right">McNemar p</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {runs.map((r, i) => (
              <TableRow key={r.id}>
                <TableCell className="font-medium">
                  <span className="mr-2 inline-block size-2 rounded-full" style={{ background: colorOf(i) }} />
                  <Link href={`/runs/${r.id}`} className="hover:underline">
                    {r.name}
                  </Link>
                  {r.id === d.reference && <span className="ml-2 text-[10px] uppercase text-muted-foreground">reference</span>}
                  <div className="font-mono text-[10px] text-muted-foreground">{r.id}</div>
                </TableCell>
                <TableCell className="text-xs">
                  {CONDITION_LABELS[r.condition]}
                  <div className="text-muted-foreground">
                    {r.rounds} {isIndependent(r) ? "extra samples" : "rounds"} · {r.topology}
                  </div>
                </TableCell>
                <TableCell className="text-right tabular-nums">{r.headline ? formatInterval(r.headline.ci) : "—"}</TableCell>
                <TableCell className="text-right tabular-nums">{r.final_individual ? formatInterval(r.final_individual.ci) : "—"}</TableCell>
                <TableCell className="text-right tabular-nums">
                  {r.total_calls.toLocaleString()} <span className="text-muted-foreground">({fixed(r.calls_vs_reference)}×)</span>
                </TableCell>
                <TableCell className="text-right tabular-nums">
                  {r.total_tokens.toLocaleString()} <span className="text-muted-foreground">({fixed(r.tokens_vs_reference)}×)</span>
                </TableCell>
                <TableCell className="text-right tabular-nums">
                  {r.vs_reference ? formatInterval(r.vs_reference.difference, 1, 100, " pp") : "—"}
                </TableCell>
                <TableCell className="text-right tabular-nums">
                  {r.vs_reference ? fixed(r.vs_reference.mcnemar.p_value, 3) : "—"}
                  {r.vs_reference && (
                    <div className="text-[10px] text-muted-foreground">
                      {r.vs_reference.mcnemar.a_only_correct}↑ / {r.vs_reference.mcnemar.b_only_correct}↓ of {r.vs_reference.mcnemar.n_pairs}
                    </div>
                  )}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
      <p className="text-[11px] text-muted-foreground">
        Headline vote = plurality vote of the final round (debate, private revision) or pooled vote over all samples drawn (independent
        controls). Δ = run − reference, paired on shared questions; McNemar is an exact test on questions where exactly one of the two is
        correct (↑ run only, ↓ reference only) and is not corrected for multiple comparisons. Equal calls are not equal compute: compare
        tokens.
      </p>

      <div className="grid gap-4 lg:grid-cols-2">
        <Chart title="Headline accuracy vs round / sample" note="Round 0 is identical across conditions (paired design). Independent controls plot sample index as the round.">
          <Plot data={headlineVsX("round")} layout={{ xaxis: { title: { text: "round (debate) / sample index (controls)" }, dtick: maxRounds > 12 ? undefined : 1 }, yaxis: { range: [0, 1.02], tickformat: ".0%" } }} />
        </Chart>

        <Chart title="Headline accuracy vs cumulative generation calls" note="Debate and the call-matched control spend the same calls at each round index.">
          <Plot data={headlineVsX("cumulative_calls")} layout={{ xaxis: { title: { text: "cumulative calls" } }, yaxis: { range: [0, 1.02], tickformat: ".0%" } }} />
        </Chart>

        <Chart title="Headline accuracy vs cumulative tokens" note="The fairer compute axis: debate prompts carry peer messages, so a debate round costs more tokens than an independent sample.">
          <Plot data={headlineVsX("cumulative_tokens")} layout={{ xaxis: { title: { text: "cumulative tokens" } }, yaxis: { range: [0, 1.02], tickformat: ".0%" } }} />
        </Chart>

        <Chart title="Individual accuracy" note="Pooled over agents and questions (valid responses).">
          <Plot data={byRound("individual_accuracy", "individual_accuracy_ci")} layout={{ xaxis: { title: { text: "round / sample" } }, yaxis: { range: [0, 1.02], tickformat: ".0%" } }} />
        </Chart>

        {others.length > 0 && (
          <Chart title="Paired difference vs reference" note="Final headline vote, run − reference, with question-bootstrap interval. An interval that includes 0 means the data do not separate the conditions.">
            <Plot data={forest} layout={{ xaxis: { tickformat: ".0%", zeroline: true, title: { text: "Δ accuracy" } }, yaxis: { automargin: true }, margin: { l: 160, r: 12, t: 8, b: 40 } }} />
          </Chart>
        )}

        <Chart title="Answer entropy" note="Mean Shannon entropy (bits) of the answer distribution across agents.">
          <Plot data={byRound("mean_answer_entropy", undefined, runs, ".3f")} layout={{ xaxis: { title: { text: "round / sample" } }, yaxis: { rangemode: "tozero", title: { text: "bits" } } }} />
        </Chart>

        <Chart title="Erroneous consensus" note="Questions on which all agents unanimously give the same incorrect answer.">
          <Plot data={byRound("erroneous_consensus", "erroneous_consensus_ci")} layout={{ xaxis: { title: { text: "round / sample" } }, yaxis: { rangemode: "tozero", tickformat: ".0%" } }} />
        </Chart>

        <Chart title="Mean pairwise error correlation" note="Mean phi of agents' correctness over defined pairs. Nonzero in every condition (shared question difficulty); compare against the controls.">
          <Plot data={byRound("mean_error_correlation", undefined, runs, ".2f")} layout={{ xaxis: { title: { text: "round / sample" } }, yaxis: { range: [-0.2, 1] } }} />
        </Chart>

        {interactive.length > 0 && (
          <>
            <Chart title="P(correction)" note="P(correct at t | incorrect at t−1). Defined for debate and private revision only.">
              <Plot data={byRound("p_correction", "p_correction_ci", interactive)} layout={{ xaxis: { title: { text: "round" } }, yaxis: { rangemode: "tozero", tickformat: ".0%" } }} />
            </Chart>
            <Chart title="P(corruption)" note="P(incorrect at t | correct at t−1).">
              <Plot data={byRound("p_corruption", "p_corruption_ci", interactive)} layout={{ xaxis: { title: { text: "round" } }, yaxis: { rangemode: "tozero", tickformat: ".0%" } }} />
            </Chart>
          </>
        )}
      </div>

      {runs.some((r) => r.compute_matched) && (
        <Card size="sm">
          <CardHeader>
            <CardTitle>Compute-matched points (independent controls vs the reference budget)</CardTitle>
          </CardHeader>
          <CardContent className="space-y-2">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Run</TableHead>
                  <TableHead>Matched on</TableHead>
                  <TableHead className="text-right">Samples / agent</TableHead>
                  <TableHead className="text-right">Budget used</TableHead>
                  <TableHead className="text-right">Pooled-vote accuracy</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {runs.filter((r) => r.compute_matched).flatMap((r) =>
                  (["calls", "tokens"] as const).map((k) => {
                    const m = r.compute_matched![k];
                    return (
                      <TableRow key={`${r.id}-${k}`}>
                        <TableCell className="text-xs font-medium">{r.name}</TableCell>
                        <TableCell className="text-xs">{k}</TableCell>
                        <TableCell className="text-right tabular-nums">{m.samples_per_agent ?? "—"}</TableCell>
                        <TableCell className="text-right tabular-nums">
                          {m.budget_ratio != null ? `${(m.budget_ratio * 100).toFixed(0)}%` : "—"}
                          {m.under_budget && <span className="ml-1 text-[10px] text-amber-700 dark:text-amber-300">under budget</span>}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {m.reason ?? (m.ci ? formatInterval(m.ci) : pct(m.accuracy ?? null))}
                        </TableCell>
                      </TableRow>
                    );
                  }),
                )}
              </TableBody>
            </Table>
            <p className="text-[11px] text-muted-foreground">
              The largest number of independent samples whose cumulative calls (resp. tokens) does not exceed the reference&apos;s. “Under
              budget” means the control had no more samples to draw: re-run it with larger <code>dynamics.rounds</code> to match.
            </p>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
