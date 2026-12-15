"use client";

import { useState } from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { CopyIcon, DownloadIcon, PlayIcon, SquareIcon } from "lucide-react";
import { Button, buttonVariants } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { LivePanel } from "@/components/live-panel";
import { MetricsPanel } from "@/components/metrics-panel";
import { StatusBadge } from "@/components/status-badge";
import { TrajectoryPanel } from "@/components/trajectory-panel";
import { api } from "@/lib/api";
import { useRunEvents } from "@/lib/use-run-events";
import { CONDITION_LABELS } from "@/lib/types";

const RESUMABLE = ["cancelled", "failed", "interrupted"];

export default function RunPage() {
  const { id } = useParams<{ id: string }>();
  const qc = useQueryClient();
  const [tab, setTab] = useState<string | null>(null);

  const run = useQuery({
    queryKey: ["run", id],
    queryFn: () => api.get(id),
    refetchInterval: (q) => (q.state.data?.active ? 2000 : false),
  });
  const active = !!run.data?.active;
  const refresh = () => {
    qc.invalidateQueries({ queryKey: ["run", id] });
    qc.invalidateQueries({ queryKey: ["traj", id] });
    qc.invalidateQueries({ queryKey: ["metrics", id] });
  };
  const traj = useQuery({ queryKey: ["traj", id], queryFn: () => api.trajectories(id), enabled: !!run.data });
  const metrics = useQuery({ queryKey: ["metrics", id], queryFn: () => api.metrics(id), enabled: !!run.data });
  const live = useRunEvents(id, active, refresh);

  const cancel = useMutation({ mutationFn: () => api.cancel(id), onSuccess: refresh });
  const resume = useMutation({ mutationFn: () => api.resume(id), onSuccess: refresh });

  if (run.error) return <div className="text-sm text-destructive">{run.error.message}</div>;
  if (!run.data) return <div className="text-sm text-muted-foreground">Loading…</div>;
  const r = run.data;
  const current = tab ?? (active ? "live" : "trajectory");

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex items-center gap-3">
            <h1 className="text-xl font-semibold tracking-tight">{r.name}</h1>
            <StatusBadge status={r.status} />
          </div>
          <p className="text-xs text-muted-foreground">
            <span className="font-mono">{r.id}</span> · {r.population_size} agents (
            {Object.entries(r.model_composition)
              .map(([m, n]) => `${m}×${n}`)
              .join(", ")}
            ) · {CONDITION_LABELS[r.condition ?? "debate"]}
            {(r.condition ?? "debate") === "debate" ? ` · ${r.topology}` : ""} · {r.benchmark} ({r.n_questions} q) · {r.rounds} rounds · seed {r.config.seed}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {active && (
            <Button variant="destructive" size="sm" onClick={() => cancel.mutate()} disabled={cancel.isPending}>
              <SquareIcon /> Cancel
            </Button>
          )}
          {RESUMABLE.includes(r.status) && !active && (
            <Button size="sm" onClick={() => resume.mutate()} disabled={resume.isPending}>
              <PlayIcon /> Resume
            </Button>
          )}
          <Link href={`/?from=${r.id}`} className={buttonVariants({ variant: "outline", size: "sm" })}>
            <CopyIcon /> Duplicate
          </Link>
          <Link href={`/history`} className={buttonVariants({ variant: "outline", size: "sm" })} title="Pick runs to compare in History">
            Compare…
          </Link>
          {(["json", "jsonl", "csv", "parquet", "bundle"] as const).map((f) => (
            <a key={f} href={api.exportUrl(r.id, f)} download className={buttonVariants({ variant: "outline", size: "sm" })}>
              <DownloadIcon /> {f.toUpperCase()}
            </a>
          ))}
        </div>
      </div>
      {(cancel.error || resume.error) && (
        <div className="text-sm text-destructive">{(cancel.error ?? resume.error)?.message}</div>
      )}

      <Tabs value={current} onValueChange={(v) => setTab(v as string)}>
        <TabsList>
          <TabsTrigger value="live">{active ? "Live" : "Overview"}</TabsTrigger>
          <TabsTrigger value="trajectory">Trajectory explorer</TabsTrigger>
          <TabsTrigger value="analysis">Analysis</TabsTrigger>
        </TabsList>
        <TabsContent value="live">
          <LivePanel run={r} traj={traj.data} metrics={metrics.data} live={live} />
        </TabsContent>
        <TabsContent value="trajectory">
          <TrajectoryPanel run={r} traj={traj.data} />
        </TabsContent>
        <TabsContent value="analysis">
          <MetricsPanel metrics={metrics.data} />
        </TabsContent>
      </Tabs>
    </div>
  );
}
