"use client";

import { useState } from "react";
import type { Data, LayoutAxis } from "plotly.js-dist-min";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Stat } from "@/components/field";
import { Plot } from "@/components/plot";
import { SimpleSelect } from "@/components/simple-select";
import { SERIES } from "@/lib/colors";
import { intervalBounds, lineWithBand } from "@/lib/chart-utils";
import { fixed, pct } from "@/lib/format";
import type { RoundMetrics, RunMetrics } from "@/lib/types";

function Chart({
  title,
  note,
  children,
}: {
  title: string;
  note?: string;
  children: React.ReactNode;
}) {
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


const pctAxis: Partial<LayoutAxis> = { range: [0, 1.02], tickformat: ".0%" };

function line(name: string, x: number[], y: (number | null)[], color: string, fmt = ".1%"): Data {
  return lineWithBand(name, x, y, color, { fmt }).at(-1) as Data;
}

function ErrorCorrelationHeatmap({ rounds }: { rounds: RoundMetrics[] }) {
  const withCorr = rounds.filter((r) => r.error_correlation && r.error_correlation.agents.length > 1);
  const [sel, setSel] = useState<string | null>(null);
  if (withCorr.length === 0) return null;
  const chosen = withCorr.find((r) => String(r.round) === sel) ?? withCorr[withCorr.length - 1];
  const ec = chosen.error_correlation!;
  return (
    <Chart
      title="Pairwise error correlation"
      note={`Phi correlation of two agents' correctness across questions where both are valid (round ${chosen.round}). Blank = undefined (an agent was always right or always wrong, or fewer than 2 shared questions). Mean ${fixed(ec.mean)}; within-family ${fixed(ec.mean_within_family)}; cross-family ${fixed(ec.mean_cross_family)}; ${ec.n_pairs_undefined} of ${ec.n_pairs_defined + ec.n_pairs_undefined} pairs undefined.`}
    >
      <div className="mb-2 w-40">
        <SimpleSelect
          value={String(chosen.round)}
          onChange={setSel}
          options={withCorr.map((r) => ({ value: String(r.round), label: `round ${r.round}` }))}
        />
      </div>
      <Plot
        height={300}
        data={[
          {
            type: "heatmap",
            x: ec.agents,
            y: ec.agents,
            z: ec.matrix,
            zmin: -1,
            zmax: 1,
            colorscale: "RdBu",
            reversescale: true,
            customdata: ec.n_shared_questions,
            hovertemplate: "%{y} · %{x}<br>phi %{z:.2f} (n=%{customdata} questions)<extra></extra>",
          } as Data,
        ]}
        layout={{ yaxis: { autorange: "reversed" }, margin: { l: 40, r: 12, t: 8, b: 36 } }}
      />
    </Chart>
  );
}

export function MetricsPanel({ metrics }: { metrics?: RunMetrics }) {
  if (!metrics || metrics.rounds.length === 0) {
    return <div className="py-16 text-center text-sm text-muted-foreground">No completed rounds yet.</div>;
  }
  const rows = metrics.rounds.map((r) => ({
    round: r.round,
    individual: r.individual.accuracy,
    collective: r.collective.accuracy,
    entropy: r.mean_answer_entropy,
    consensus: r.mean_consensus,
    erroneous: r.erroneous_consensus.frequency,
    correction: r.transitions?.p_correction ?? null,
    corruption: r.transitions?.p_corruption ?? null,
    coverage: r.parser_coverage,
    tokens: r.tokens.total,
  }));
  const x = rows.map((r) => r.round);
  const independent = metrics.condition === "independent" || metrics.condition === "independent_matched";
  const xLabel = independent ? "sample" : "round";
  const roundAxisL: Partial<LayoutAxis> = { title: { text: xLabel }, dtick: 1 };
  const pooled = metrics.rounds.map((r) => r.pooled_vote?.accuracy ?? null);
  const cis = metrics.rounds.map((r) => r.ci);
  const col = (k: "individual" | "collective" | "entropy" | "consensus" | "erroneous" | "correction" | "corruption" | "tokens") =>
    rows.map((r) => r[k]);
  const families = [...new Set(metrics.rounds.flatMap((r) => Object.keys(r.by_family)))].sort();
  const last = metrics.rounds[metrics.rounds.length - 1];
  const first = metrics.rounds[0];
  const scored = first.collective.n_scored > 0;
  const headline = metrics.headline;

  return (
    <div className="space-y-4">
      <Card size="sm">
        <CardContent className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6">
          <Stat label="Initial accuracy" value={pct(first.individual.accuracy)} sub={`round 0 · n=${first.individual.n_valid}`} />
          <Stat label="Final accuracy" value={pct(last.individual.accuracy)} sub={`round ${last.round} · n=${last.individual.n_valid}`} />
          {headline ? (
            <Stat
              label={headline.metric === "pooled_vote_accuracy" ? "Pooled-vote accuracy" : "Final collective"}
              value={pct(headline.value)}
              sub={headline.ci.lo != null && headline.ci.hi != null ? `${Math.round(headline.ci.level * 100)}% CI [${(headline.ci.lo * 100).toFixed(1)}, ${(headline.ci.hi * 100).toFixed(1)}]` : `no CI: ${headline.ci.reason ?? "n/a"}`}
            />
          ) : (
            <Stat label="Final collective" value={pct(last.collective.accuracy)} sub={`${last.collective.n_correct}/${last.collective.n_scored} questions`} />
          )}
          <Stat label="Final consensus" value={pct(last.mean_consensus)} sub="modal-answer share (valid agents)" />
          <Stat label="Parser coverage" value={pct(last.parser_coverage)} sub={`${last.individual.n_invalid} invalid in last round`} />
          <Stat label="Tokens / calls" value={metrics.total_tokens.toLocaleString()} sub={`${metrics.total_calls.toLocaleString()} calls`} />
        </CardContent>
      </Card>
      {!scored && (
        <div className="rounded-md bg-amber-500/10 p-3 text-xs text-amber-800 dark:text-amber-300">
          No ground truth was provided, so accuracy, correction/corruption and erroneous-consensus metrics are undefined.
          Entropy and consensus are still computed from answer identities.
        </div>
      )}

      <div className="grid gap-4 lg:grid-cols-2">
        <Chart
          title={`Accuracy vs ${xLabel}`}
          note={`Individual: pooled over ${metrics.n_agents} agents × ${metrics.n_questions} questions, valid responses only. ${
            independent
              ? `Vote of this sample alone: plurality of the ${metrics.n_agents} agents' sample at this index. Pooled vote: plurality over all samples drawn up to here (the headline metric).`
              : "Collective: plurality vote per question (ties: seeded policy)."
          } Shaded bands: ${metrics.analysis ? Math.round(metrics.analysis.confidence_level * 100) : 95}% question-level bootstrap intervals (withheld when too few questions).`}
        >
          <Plot
            data={[
              ...lineWithBand("individual", x, col("individual"), SERIES[0], { ...intervalBounds(cis.map((c) => c?.individual_accuracy)), xLabel }),
              ...(independent
                ? [
                    ...lineWithBand("single-sample vote", x, col("collective"), SERIES[1], { ...intervalBounds(cis.map((c) => c?.collective_accuracy)), dash: "dot" as const, xLabel }),
                    ...lineWithBand("pooled vote", x, pooled, SERIES[2], { ...intervalBounds(metrics.rounds.map((r) => r.pooled_vote?.ci)), xLabel }),
                  ]
                : lineWithBand("collective", x, col("collective"), SERIES[1], { ...intervalBounds(cis.map((c) => c?.collective_accuracy)), xLabel })),
            ]}
            layout={{ xaxis: roundAxisL, yaxis: pctAxis }}
          />
        </Chart>

        {metrics.rounds.some((r) => r.cumulative) && (
          <Chart
            title="Accuracy vs cumulative compute"
            note="Headline vote against generation calls spent so far (the comparison page also plots tokens). Equal calls are not equal tokens: debate prompts grow with peer messages."
          >
            <Plot
              data={lineWithBand(
                independent ? "pooled vote" : "collective",
                metrics.rounds.map((r) => r.cumulative?.calls ?? 0),
                independent ? pooled : col("collective"),
                SERIES[2],
                {
                  ...intervalBounds(independent ? metrics.rounds.map((r) => r.pooled_vote?.ci) : cis.map((c) => c?.collective_accuracy)),
                  xLabel: "calls",
                },
              )}
              layout={{ xaxis: { title: { text: "cumulative generation calls" } }, yaxis: pctAxis }}
            />
          </Chart>
        )}

        <Chart title="Consensus & erroneous consensus" note="Consensus: share of valid agents on the modal answer. Erroneous consensus: fraction of questions where all agents unanimously give the same incorrect answer.">
          <Plot
            data={[
              ...lineWithBand("consensus", x, col("consensus"), SERIES[2], { ...intervalBounds(cis.map((c) => c?.mean_consensus)), xLabel }),
              ...lineWithBand("erroneous consensus", x, col("erroneous"), SERIES[3], { ...intervalBounds(cis.map((c) => c?.erroneous_consensus)), xLabel }),
              ...Object.keys(last.near_consensus ?? {}).map(
                (k) =>
                  line(
                    `near-consensus ≥${Math.round(Number(k) * 100)}% (incorrect)`,
                    x,
                    metrics.rounds.map((r) => r.near_consensus?.[k]?.frequency ?? null),
                    SERIES[6],
                  ),
              ),
            ]}
            layout={{ xaxis: roundAxisL, yaxis: pctAxis }}
          />
        </Chart>

        <Chart title={`Answer entropy vs ${xLabel}`} note="Shannon entropy (bits) of the answer distribution across valid agents, averaged over questions. Zero = unanimity.">
          <Plot
            data={lineWithBand("entropy (bits)", x, col("entropy"), SERIES[4], { fmt: ".3f", ...intervalBounds(cis.map((c) => c?.mean_answer_entropy)), xLabel })}
            layout={{ xaxis: roundAxisL, yaxis: { rangemode: "tozero", title: { text: "bits" } } }}
          />
        </Chart>

        {!independent && (
          <Chart
            title="Correction & corruption probability"
            note={
              last.transitions
                ? `Final round denominators: ${last.transitions.denominator_prev_incorrect} previously-incorrect, ${last.transitions.denominator_prev_correct} previously-correct agent-answers; ${last.transitions.n_invalid_transitions} invalid transitions excluded.`
                : "Defined from round 1 onward."
            }
          >
            <Plot
              data={[
                ...lineWithBand("P(correction)", x.slice(1), col("correction").slice(1), SERIES[2], intervalBounds(cis.slice(1).map((c) => c?.p_correction))),
                ...lineWithBand("P(corruption)", x.slice(1), col("corruption").slice(1), SERIES[1], intervalBounds(cis.slice(1).map((c) => c?.p_corruption))),
              ]}
              layout={{ xaxis: roundAxisL, yaxis: pctAxis }}
            />
          </Chart>
        )}

        <ErrorCorrelationHeatmap rounds={metrics.rounds} />

        {families.length > 1 && (
          <Chart title="Model-family accuracy" note={`Population family entropy: ${fixed(metrics.family_composition_entropy_bits)} bits.`}>
            <Plot
              data={families.map((f, i) =>
                line(f, x, metrics.rounds.map((r) => r.by_family[f]?.accuracy ?? null), SERIES[i % SERIES.length]),
              )}
              layout={{ xaxis: roundAxisL, yaxis: pctAxis }}
            />
          </Chart>
        )}

        <Chart title={`Token consumption per ${xLabel}`} note="Input + output tokens as reported by the provider (calls without usage data count as 0).">
          <Plot
            data={[{ type: "bar", name: "tokens", x, y: col("tokens"), marker: { color: SERIES[5] } }]}
            layout={{ xaxis: roundAxisL, yaxis: { title: { text: "tokens" } }, bargap: 0.4 }}
          />
        </Chart>
      </div>

      <details className="rounded-lg border bg-card p-3 text-xs">
        <summary className="cursor-pointer font-medium">Metric definitions</summary>
        <dl className="mt-2 space-y-2">
          {Object.entries(metrics.definitions).map(([k, v]) => (
            <div key={k}>
              <dt className="font-medium">{k.replaceAll("_", " ")}</dt>
              <dd className="text-muted-foreground">{v}</dd>
            </div>
          ))}
        </dl>
      </details>
    </div>
  );
}
