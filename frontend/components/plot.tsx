"use client";

import dynamic from "next/dynamic";
import { useTheme } from "next-themes";
import type { Config, Data, Layout } from "plotly.js-dist-min";
import type { PlotParams } from "react-plotly.js";

// Plotly is large and browser-only: load it lazily on the client.
const PlotlyChart = dynamic<PlotParams>(
  async () => {
    const [{ default: Plotly }, { default: createPlotlyComponent }] = await Promise.all([
      import("plotly.js-dist-min"),
      import("react-plotly.js/factory"),
    ]);
    return createPlotlyComponent(Plotly as never) as never;
  },
  { ssr: false, loading: () => <div className="h-full animate-pulse rounded-md bg-muted/40" /> },
);

export function useChartColors() {
  const dark = useTheme().resolvedTheme === "dark";
  return {
    dark,
    text: dark ? "#d4d4d4" : "#404040",
    muted: dark ? "#8a8a8a" : "#737373",
    grid: dark ? "rgba(255,255,255,0.10)" : "rgba(0,0,0,0.08)",
  };
}

export function Plot({
  data,
  layout,
  height = 240,
}: {
  data: Data[];
  layout?: Partial<Layout>;
  height?: number;
}) {
  const c = useChartColors();
  const axis = {
    gridcolor: c.grid,
    zerolinecolor: c.grid,
    linecolor: c.grid,
    tickfont: { size: 11, color: c.muted },
    title: { font: { size: 11, color: c.muted } },
  };
  const { xaxis, yaxis, ...rest } = layout ?? {};
  const merged: Partial<Layout> = {
    autosize: true,
    height,
    margin: { l: 48, r: 12, t: 8, b: 40 },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: "inherit", size: 12, color: c.text },
    legend: { orientation: "h", y: -0.25, font: { size: 11 } },
    hoverlabel: { font: { size: 12 } },
    xaxis: { ...axis, ...xaxis, title: { ...axis.title, ...xaxis?.title } },
    yaxis: { ...axis, ...yaxis, title: { ...axis.title, ...yaxis?.title } },
    ...rest,
  };
  const config: Partial<Config> = { displaylogo: false, responsive: true, displayModeBar: false };
  return (
    <div style={{ height }}>
      <PlotlyChart data={data} layout={merged} config={config} useResizeHandler style={{ width: "100%", height: "100%" }} />
    </div>
  );
}
