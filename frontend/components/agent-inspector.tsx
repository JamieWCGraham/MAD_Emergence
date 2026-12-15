"use client";

import { Badge } from "@/components/ui/badge";
import { TRANSITION_STYLE, correctnessColor } from "@/lib/colors";
import { cn } from "@/lib/utils";
import type { AgentTurn } from "@/lib/types";

function Block({ title, children, open }: { title: string; children: React.ReactNode; open?: boolean }) {
  return (
    <details open={open} className="group rounded-lg border bg-card">
      <summary className="cursor-pointer select-none px-3 py-2 text-xs font-medium text-muted-foreground group-open:text-foreground">
        {title}
      </summary>
      <div className="border-t px-3 py-2">{children}</div>
    </details>
  );
}

function Pre({ children }: { children: React.ReactNode }) {
  return (
    <pre className="max-h-72 overflow-auto whitespace-pre-wrap break-words font-mono text-[11.5px] leading-relaxed">
      {children}
    </pre>
  );
}

export function CorrectnessBadge({ correct, className }: { correct: boolean | null; className?: string }) {
  const label = correct === true ? "correct" : correct === false ? "incorrect" : "unscored";
  return (
    <Badge variant="outline" className={cn("gap-1.5", className)}>
      <span className="size-2 rounded-full" style={{ background: correctnessColor(correct) }} />
      {label}
    </Badge>
  );
}

/** Everything an agent saw and produced in one round, including the exact prompt. */
export function AgentInspector({
  turn,
  initial,
  truth,
}: {
  turn: AgentTurn;
  initial?: AgentTurn;
  truth?: string | null;
}) {
  const t = turn.transition ? TRANSITION_STYLE[turn.transition] : null;
  return (
    <div className="space-y-3 text-sm">
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-semibold">Agent {turn.agent_id}</span>
        <Badge variant="secondary">{turn.model}</Badge>
        <span className="text-xs text-muted-foreground">round {turn.round}</span>
        <CorrectnessBadge correct={turn.correct} />
        {t && <Badge variant="secondary" className={t.className}>{t.label}</Badge>}
        {turn.parse_status !== "ok" && <Badge variant="destructive">{turn.parse_status.replace("_", " ")}</Badge>}
      </div>

      <div className="grid grid-cols-2 gap-x-6 gap-y-1 text-xs sm:grid-cols-4">
        <KV k="Answer" v={turn.answer ?? "—"} />
        <KV k="Previous answer" v={turn.previous_answer ?? "—"} />
        <KV k="Ground truth" v={truth ?? "n/a"} />
        <KV k="Stop reason" v={turn.stop_reason ?? "—"} />
        <KV k="Tokens in / out" v={`${turn.input_tokens ?? "?"} / ${turn.output_tokens ?? "?"}`} />
        <KV k="Latency" v={`${turn.latency_s.toFixed(2)}s`} />
        <KV k="Seed" v={String(turn.request_params.seed ?? "—")} />
        <KV k="Provider" v={turn.provider} />
        <KV k="Endpoint" v={turn.endpoint ?? "default"} />
        <KV k="Attempts" v={String(turn.attempts ?? 1)} />
      </div>
      {(turn.retry_log?.length ?? 0) > 0 && (
        <div className="text-xs text-amber-700 dark:text-amber-300">
          Identical request re-sent after: {turn.retry_log!.map((r) => `#${r.attempt} ${r.kind}`).join(", ")}
        </div>
      )}

      {turn.error && <div className="rounded-md bg-destructive/10 p-2 text-xs text-destructive">{turn.error}</div>}
      {turn.unsupported.length > 0 && (
        <div className="text-xs text-amber-700 dark:text-amber-300">
          Unsupported by provider (recorded, not silently dropped): {turn.unsupported.join(", ")}
        </div>
      )}

      {turn.round > 0 && initial && (
        <Block title={`Initial response (round 0) · answer ${initial.answer ?? "—"}`}>
          <Pre>{initial.reasoning || initial.raw_text || "(empty)"}</Pre>
        </Block>
      )}
      {turn.round > 0 && (
        <Block title={`Peer responses received (${turn.peers_seen.length})`} open>
          {turn.peers_seen.length === 0 ? (
            <div className="text-xs text-muted-foreground">No peers: this agent has no incoming edges.</div>
          ) : (
            <div className="space-y-3">
              {turn.peers_seen.map((p) => (
                <div key={p.agent_id}>
                  <div className="mb-1 text-xs font-medium">
                    {p.agent_id} <span className="text-muted-foreground">· answer {p.answer ?? "—"}</span>
                  </div>
                  <Pre>{p.text || "(no valid response)"}</Pre>
                </div>
              ))}
            </div>
          )}
        </Block>
      )}
      <Block title={turn.round === 0 ? "Response" : "Revised response"} open>
        <Pre>{turn.reasoning || turn.raw_text || "(empty)"}</Pre>
        {turn.answer_raw != null && <div className="mt-2 font-mono text-xs font-semibold">ANSWER: {turn.answer_raw}</div>}
      </Block>
      <Block title="Exact inference prompt">
        <div className="space-y-3">
          {turn.messages.map((m, i) => (
            <div key={i}>
              <div className="mb-1 text-[11px] uppercase tracking-wide text-muted-foreground">{m.role}</div>
              <Pre>{m.content}</Pre>
            </div>
          ))}
          <div className="text-[11px] text-muted-foreground">
            Request parameters: {JSON.stringify(turn.request_params)}
          </div>
        </div>
      </Block>
      <Block title="Raw model output">
        <Pre>{turn.raw_text || "(empty)"}</Pre>
      </Block>
    </div>
  );
}

function KV({ k, v }: { k: string; v: string }) {
  return (
    <div>
      <div className="text-muted-foreground">{k}</div>
      <div className="break-all font-medium">{v}</div>
    </div>
  );
}
