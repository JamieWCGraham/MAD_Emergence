"use client";

import type { Data, LayoutAxis } from "plotly.js-dist-min";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Stat } from "@/components/field";
import { Plot } from "@/components/plot";
import { SERIES } from "@/lib/colors";
import { fixed, pct } from "@/lib/format";
import type { RunMetrics } from "@/lib/types";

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


const roundAxis: Partial<LayoutAxis> = { title: { text: "round" }, dtick: 1 };
const pctAxis: Partial<LayoutAxis> = { range: [0, 1.02], tickformat: ".0%" };

function line(name: string, x: number[], y: (number | null)[], color: string, fmt = ".1%"): Data {
  return {
    type: "scatter",
    mode: "lines+markers",
    name,
    x,
    y,
    connectgaps: true,
    line: { color, width: 2 },
    marker: { size: 7 },
    hovertemplate: `${name}: %{y:${fmt}}<extra>round %{x}</extra>`,
  };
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
  const col = (k: "individual" | "collective" | "entropy" | "consensus" | "erroneous" | "correction" | "corruption" | "tokens") =>
    rows.map((r) => r[k]);
  const families = [...new Set(metrics.rounds.flatMap((r) => Object.keys(r.by_family)))].sort();
  const last = metrics.rounds[metrics.rounds.length - 1];
  const first = metrics.rounds[0];
  const scored = first.collective.n_scored > 0;

  return (
    <div className="space-y-4">
      <Card size="sm">
        <CardContent className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6">
          <Stat label="Initial accuracy" value={pct(first.individual.accuracy)} sub={`round 0 · n=${first.individual.n_valid}`} />
          <Stat label="Final accuracy" value={pct(last.individual.accuracy)} sub={`round ${last.round} · n=${last.individual.n_valid}`} />
          <Stat label="Final collective" value={pct(last.collective.accuracy)} sub={`${last.collective.n_correct}/${last.collective.n_scored} questions`} />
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
        <Chart title="Accuracy vs round" note={`Individual: pooled over ${metrics.n_agents} agents × ${metrics.n_questions} questions, valid responses only. Collective: plurality vote per question (ties: seeded policy).`}>
          <Plot
            data={[line("individual", x, col("individual"), SERIES[0]), line("collective", x, col("collective"), SERIES[1])]}
            layout={{ xaxis: roundAxis, yaxis: pctAxis }}
          />
        </Chart>

        <Chart title="Consensus & erroneous consensus" note="Consensus: share of valid agents on the modal answer. Erroneous consensus: fraction of questions where all agents unanimously give the same incorrect answer.">
          <Plot
            data={[line("consensus", x, col("consensus"), SERIES[2]), line("erroneous consensus", x, col("erroneous"), SERIES[3])]}
            layout={{ xaxis: roundAxis, yaxis: pctAxis }}
          />
        </Chart>

        <Chart title="Answer entropy vs round" note="Shannon entropy (bits) of the answer distribution across valid agents, averaged over questions. Zero = unanimity.">
          <Plot
            data={[line("entropy (bits)", x, col("entropy"), SERIES[4], ".3f")]}
            layout={{ xaxis: roundAxis, yaxis: { rangemode: "tozero", title: { text: "bits" } } }}
          />
        </Chart>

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
              line("P(correction)", x.slice(1), col("correction").slice(1), SERIES[2]),
              line("P(corruption)", x.slice(1), col("corruption").slice(1), SERIES[1]),
            ]}
            layout={{ xaxis: roundAxis, yaxis: pctAxis }}
          />
        </Chart>

        {families.length > 1 && (
          <Chart title="Model-family accuracy" note={`Population family entropy: ${fixed(metrics.family_composition_entropy_bits)} bits.`}>
            <Plot
              data={families.map((f, i) =>
                line(f, x, metrics.rounds.map((r) => r.by_family[f]?.accuracy ?? null), SERIES[i % SERIES.length]),
              )}
              layout={{ xaxis: roundAxis, yaxis: pctAxis }}
            />
          </Chart>
        )}

        <Chart title="Token consumption per round" note="Input + output tokens as reported by the provider (calls without usage data count as 0).">
          <Plot
            data={[{ type: "bar", name: "tokens", x, y: col("tokens"), marker: { color: SERIES[5] } }]}
            layout={{ xaxis: roundAxis, yaxis: { title: { text: "tokens" } }, bargap: 0.4 }}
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
