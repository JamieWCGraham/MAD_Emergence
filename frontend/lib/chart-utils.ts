import type { Data } from "plotly.js-dist-min";
import type { Interval } from "./types";

export type Num = number | null;

function rgba(hex: string, alpha: number) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${alpha})`;
}

export interface LineOptions {
  fmt?: string;
  dash?: "solid" | "dot" | "dash";
  /** Plotly legendgroup so a line and its band toggle together. */
  group?: string;
  /** Per-point interval; points where either bound is null get no error bar (never fabricated). */
  lo?: Num[] | null;
  hi?: Num[] | null;
  xLabel?: string;
}

/** A line with markers, plus (when bounds are given) a shaded confidence band as a second trace. */
export function lineWithBand(name: string, x: number[], y: Num[], color: string, o: LineOptions = {}): Data[] {
  const group = o.group ?? name;
  const traces: Data[] = [];
  const hasBand = o.lo && o.hi && o.lo.some((v, i) => v != null && o.hi![i] != null);
  if (hasBand) {
    const idx = x.map((_, i) => i).filter((i) => o.lo![i] != null && o.hi![i] != null);
    traces.push({
      type: "scatter",
      mode: "lines",
      x: [...idx.map((i) => x[i]), ...idx.map((i) => x[i]).reverse()],
      y: [...idx.map((i) => o.hi![i] as number), ...idx.map((i) => o.lo![i] as number).reverse()],
      fill: "toself",
      fillcolor: rgba(color, 0.15),
      line: { width: 0, color },
      hoverinfo: "skip",
      showlegend: false,
      legendgroup: group,
    });
  }
  traces.push({
    type: "scatter",
    mode: "lines+markers",
    name,
    x,
    y,
    connectgaps: true,
    legendgroup: group,
    line: { color, width: 2, dash: o.dash ?? "solid" },
    marker: { size: 6 },
    customdata: x.map((_, i) =>
      o.lo && o.hi && o.lo[i] != null && o.hi[i] != null
        ? `  [${((o.lo[i] as number) * (o.fmt === ".3f" ? 1 : 100)).toFixed(o.fmt === ".3f" ? 2 : 1)}, ${((o.hi[i] as number) * (o.fmt === ".3f" ? 1 : 100)).toFixed(o.fmt === ".3f" ? 2 : 1)}${o.fmt === ".3f" ? "" : "%"}]`
        : "",
    ),
    hovertemplate: `${name}: %{y:${o.fmt ?? ".1%"}}%{customdata}<extra>${o.xLabel ?? "round"} %{x}</extra>`,
  });
  return traces;
}

export const intervalBounds = (xs: (Interval | undefined | null)[]) => ({
  lo: xs.map((i) => i?.lo ?? null),
  hi: xs.map((i) => i?.hi ?? null),
});

export function formatInterval(i: Interval | null | undefined, digits = 1, scale = 100, unit = "%") {
  if (!i || i.estimate == null) return "—";
  const f = (v: number) => (v * scale).toFixed(digits);
  if (i.lo == null || i.hi == null) return `${f(i.estimate)}${unit} (no CI: ${i.reason ?? "n/a"})`;
  return `${f(i.estimate)}${unit} [${f(i.lo)}, ${f(i.hi)}]`;
}
