"use client";

import { useMemo, useState } from "react";
import Link from "next/link";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Button, buttonVariants } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { StatusBadge } from "@/components/status-badge";
import { api } from "@/lib/api";
import { pct, when } from "@/lib/format";
import { formatInterval } from "@/lib/chart-utils";
import { CONDITION_LABELS, type Condition } from "@/lib/types";
import { SimpleSelect } from "@/components/simple-select";

const ALL = "all";

export default function HistoryPage() {
  const qc = useQueryClient();
  const [q, setQ] = useState("");
  const [condition, setCondition] = useState<string>(ALL);
  const [benchmark, setBenchmark] = useState<string>(ALL);
  const [status, setStatus] = useState<string>(ALL);
  const [picked, setPicked] = useState<string[]>([]); // order of selection: the first is the reference
  const runs = useQuery({
    queryKey: ["runs"],
    queryFn: api.list,
    refetchInterval: (query) => (query.state.data?.some((r) => r.active) ? 2000 : false),
  });
  const resume = useMutation({
    mutationFn: (id: string) => api.resume(id),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["runs"] }),
  });

  const benchmarkNames = useMemo(() => [...new Set((runs.data ?? []).map((r) => r.benchmark))].sort(), [runs.data]);
  const filtered = useMemo(() => {
    const needle = q.trim().toLowerCase();
    return (runs.data ?? []).filter(
      (r) =>
        (condition === ALL || (r.condition ?? "debate") === condition) &&
        (benchmark === ALL || r.benchmark === benchmark) &&
        (status === ALL || r.status === status) &&
        (!needle ||
          [r.name, r.id, r.topology, r.benchmark, r.status, r.condition ?? "debate", ...Object.keys(r.model_composition)]
            .join(" ")
            .toLowerCase()
            .includes(needle)),
    );
  }, [runs.data, q, condition, benchmark, status]);
  const toggle = (id: string) => setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p, id]));
  const compareHref = `/compare?ids=${picked.join(",")}&reference=${picked[0] ?? ""}`;

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between gap-4">
        <h1 className="text-xl font-semibold tracking-tight">Experiment history</h1>
        <div className="flex flex-wrap items-center gap-2">
          <div className="w-52">
            <SimpleSelect
              value={condition}
              onChange={setCondition}
              options={[{ value: ALL, label: "All conditions" }, ...(Object.keys(CONDITION_LABELS) as Condition[]).map((c) => ({ value: c, label: CONDITION_LABELS[c] }))]}
            />
          </div>
          <div className="w-36">
            <SimpleSelect value={benchmark} onChange={setBenchmark} options={[{ value: ALL, label: "All benchmarks" }, ...benchmarkNames.map((b) => ({ value: b, label: b }))]} />
          </div>
          <div className="w-32">
            <SimpleSelect
              value={status}
              onChange={setStatus}
              options={[ALL, "completed", "running", "failed", "cancelled", "interrupted"].map((v) => ({ value: v, label: v === ALL ? "Any status" : v }))}
            />
          </div>
          <Input className="w-56" placeholder="Search name, model, topology…" value={q} onChange={(e) => setQ(e.target.value)} />
          {picked.length >= 1 ? (
            <Link href={compareHref} className={buttonVariants({ size: "sm" })}>
              Compare ({picked.length})
            </Link>
          ) : (
            <span className="text-[11px] text-muted-foreground">Tick runs to compare (first = reference)</span>
          )}
        </div>
      </div>
      {runs.error && <div className="text-sm text-destructive">{runs.error.message}</div>}
      <div className="rounded-xl border bg-card">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead className="w-8" />
              <TableHead>Name</TableHead>
              <TableHead>Date</TableHead>
              <TableHead className="text-right">Agents</TableHead>
              <TableHead>Models</TableHead>
              <TableHead>Condition</TableHead>
              <TableHead>Topology</TableHead>
              <TableHead>Benchmark</TableHead>
              <TableHead className="text-right">Rounds</TableHead>
              <TableHead className="text-right">Headline vote [95% CI]</TableHead>
              <TableHead className="text-right">Individual</TableHead>
              <TableHead className="text-right">Tokens</TableHead>
              <TableHead>Status</TableHead>
              <TableHead className="text-right">Actions</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {filtered.map((r) => (
              <TableRow key={r.id}>
                <TableCell>
                  <input
                    type="checkbox"
                    aria-label={`Select ${r.name} for comparison`}
                    checked={picked.includes(r.id)}
                    onChange={() => toggle(r.id)}
                  />
                </TableCell>
                <TableCell className="font-medium">
                  <Link href={`/runs/${r.id}`} className="hover:underline">
                    {r.name}
                  </Link>
                  <div className="font-mono text-[10px] text-muted-foreground">{r.id}</div>
                </TableCell>
                <TableCell className="whitespace-nowrap text-xs">{when(r.created_at)}</TableCell>
                <TableCell className="text-right tabular-nums">{r.population_size}</TableCell>
                <TableCell className="text-xs">
                  {Object.entries(r.model_composition).map(([m, n]) => `${m}×${n}`).join(", ")}
                </TableCell>
                <TableCell className="text-xs">{CONDITION_LABELS[r.condition ?? "debate"]}</TableCell>
                <TableCell className="text-xs">{(r.condition ?? "debate") === "debate" ? r.topology : "none"}</TableCell>
                <TableCell className="text-xs">
                  {r.benchmark} ({r.n_questions})
                </TableCell>
                <TableCell className="text-right tabular-nums">{r.rounds}</TableCell>
                <TableCell className="text-right tabular-nums">
                  {r.summary?.headline ? formatInterval(r.summary.headline.ci) : pct(r.final_collective_accuracy)}
                </TableCell>
                <TableCell className="text-right tabular-nums">{pct(r.final_individual_accuracy ?? null)}</TableCell>
                <TableCell className="text-right tabular-nums">{r.total_tokens?.toLocaleString() ?? "—"}</TableCell>
                <TableCell>
                  <StatusBadge status={r.status} />
                </TableCell>
                <TableCell className="space-x-1 whitespace-nowrap text-right">
                  <Link href={`/runs/${r.id}`} className={buttonVariants({ variant: "ghost", size: "xs" })}>
                    Open
                  </Link>
                  <Link href={`/?from=${r.id}`} className={buttonVariants({ variant: "ghost", size: "xs" })}>
                    Duplicate
                  </Link>
                  {["cancelled", "failed", "interrupted"].includes(r.status) && (
                    <Button variant="ghost" size="xs" onClick={() => resume.mutate(r.id)}>
                      Resume
                    </Button>
                  )}
                  <a href={api.exportUrl(r.id, "json")} download className={buttonVariants({ variant: "ghost", size: "xs" })}>
                    JSON
                  </a>
                  <a href={api.exportUrl(r.id, "bundle")} download className={buttonVariants({ variant: "ghost", size: "xs" })} title="Config, manifest, raw trajectories, Parquet, CSV, checksums">
                    Bundle
                  </a>
                </TableCell>
              </TableRow>
            ))}
            {filtered.length === 0 && (
              <TableRow>
                <TableCell colSpan={14} className="py-10 text-center text-sm text-muted-foreground">
                  {runs.isLoading ? "Loading…" : "No experiments yet. Configure one in the builder."}
                </TableCell>
              </TableRow>
            )}
          </TableBody>
        </Table>
      </div>
    </div>
  );
}
