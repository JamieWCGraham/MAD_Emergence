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

export default function HistoryPage() {
  const qc = useQueryClient();
  const [q, setQ] = useState("");
  const runs = useQuery({
    queryKey: ["runs"],
    queryFn: api.list,
    refetchInterval: (query) => (query.state.data?.some((r) => r.active) ? 2000 : false),
  });
  const resume = useMutation({
    mutationFn: (id: string) => api.resume(id),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["runs"] }),
  });

  const filtered = useMemo(() => {
    const needle = q.trim().toLowerCase();
    if (!needle) return runs.data ?? [];
    return (runs.data ?? []).filter((r) =>
      [r.name, r.id, r.topology, r.benchmark, r.status, ...Object.keys(r.model_composition)]
        .join(" ")
        .toLowerCase()
        .includes(needle),
    );
  }, [runs.data, q]);

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between gap-4">
        <h1 className="text-xl font-semibold tracking-tight">Experiment history</h1>
        <Input className="max-w-xs" placeholder="Search name, model, topology, status…" value={q} onChange={(e) => setQ(e.target.value)} />
      </div>
      {runs.error && <div className="text-sm text-destructive">{runs.error.message}</div>}
      <div className="rounded-xl border bg-card">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Name</TableHead>
              <TableHead>Date</TableHead>
              <TableHead className="text-right">Agents</TableHead>
              <TableHead>Models</TableHead>
              <TableHead>Topology</TableHead>
              <TableHead>Benchmark</TableHead>
              <TableHead className="text-right">Rounds</TableHead>
              <TableHead className="text-right">Final collective</TableHead>
              <TableHead className="text-right">Tokens</TableHead>
              <TableHead>Status</TableHead>
              <TableHead className="text-right">Actions</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {filtered.map((r) => (
              <TableRow key={r.id}>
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
                <TableCell className="text-xs">{r.topology}</TableCell>
                <TableCell className="text-xs">
                  {r.benchmark} ({r.n_questions})
                </TableCell>
                <TableCell className="text-right tabular-nums">{r.rounds}</TableCell>
                <TableCell className="text-right tabular-nums">{pct(r.final_collective_accuracy)}</TableCell>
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
                    Export
                  </a>
                </TableCell>
              </TableRow>
            ))}
            {filtered.length === 0 && (
              <TableRow>
                <TableCell colSpan={11} className="py-10 text-center text-sm text-muted-foreground">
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
