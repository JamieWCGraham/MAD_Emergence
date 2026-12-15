"use client";

import { useEffect, useMemo, useState, useSyncExternalStore } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { keepPreviousData, useMutation, useQuery } from "@tanstack/react-query";
import { AlertTriangleIcon, MessageSquareTextIcon, PlayIcon, PlusIcon, RotateCcwIcon, SaveIcon, Trash2Icon } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { Field, Stat } from "@/components/field";
import { NetworkGraph } from "@/components/network-graph";
import { SimpleSelect } from "@/components/simple-select";
import { api } from "@/lib/api";
import { familyColor } from "@/lib/colors";
import {
  DEFAULT_FORM,
  PROVIDER_DEFAULTS,
  configToForm,
  deleteSavedConfig,
  formToConfig,
  loadSavedConfigs,
  newEndpoint,
  saveConfig,
  savedConfigsSnapshot,
  subscribeSavedConfigs,
  type FormState,
  type PopulationGroup,
} from "@/lib/config-form";
import { CONDITION_LABELS, type Condition, type Provider } from "@/lib/types";

const CONDITION_HINTS: Record<Condition, string> = {
  debate: "Agents see their neighbours' previous-round answers.",
  private_revision: "Each agent revises seeing only its own previous answer (no communication).",
  independent_matched: "Independent samples, voted: same number of calls as a debate with equal rounds.",
  independent: "One sample per agent, voted. The no-interaction baseline.",
};

const DEFAULT_ENDPOINT = "__default__"; // Radix Select items cannot have an empty value

const num = (v: string, fallback = 0) => (Number.isFinite(Number(v)) && v !== "" ? Number(v) : fallback);

export function Builder() {
  const router = useRouter();
  const params = useSearchParams();
  const fromId = params.get("from");
  const [form, setForm] = useState<FormState>(DEFAULT_FORM);
  const [selected, setSelected] = useState<string | null>(null);
  const savedRaw = useSyncExternalStore(subscribeSavedConfigs, savedConfigsSnapshot, () => "{}");
  const saved = useMemo(() => JSON.parse(savedRaw) as Record<string, unknown>, [savedRaw]);
  const [adjText, setAdjText] = useState("");
  // Which population groups have their system-prompt editor expanded (default: open if set).
  const [promptOpen, setPromptOpen] = useState<Record<number, boolean>>({});
  const set = <K extends keyof FormState>(k: K, v: FormState[K]) => setForm((f) => ({ ...f, [k]: v }));

  // Duplicate an existing run: /?from=<run id>
  const source = useQuery({ queryKey: ["run", fromId], queryFn: () => api.get(fromId!), enabled: !!fromId });
  const [loadedFrom, setLoadedFrom] = useState<string | null>(null);
  if (source.data && loadedFrom !== source.data.id) {
    // Adjusting state during render (React-recommended) when the source run arrives.
    setLoadedFrom(source.data.id);
    const f = configToForm(source.data.config);
    setForm({ ...f, name: `${f.name}_copy` });
    setAdjText((f.customAdjacency ?? []).map((r) => r.join(" ")).join("\n"));
  }

  const config = useMemo(() => formToConfig(form), [form]);
  const configKey = JSON.stringify(config);
  const [debounced, setDebounced] = useState(configKey);
  useEffect(() => {
    const t = setTimeout(() => setDebounced(configKey), 250);
    return () => clearTimeout(t);
  }, [configKey]);

  const preview = useQuery({
    queryKey: ["validate", debounced],
    queryFn: () => api.validate(JSON.parse(debounced)),
    placeholderData: keepPreviousData,
  });
  const models = useQuery({
    queryKey: ["models", form.provider, form.baseUrl],
    queryFn: () => api.models(form.provider, form.baseUrl || null),
    staleTime: 10_000,
  });
  const benchmarks = useQuery({ queryKey: ["benchmarks"], queryFn: api.benchmarks });
  const promptDefaults = useQuery({ queryKey: ["prompts"], queryFn: api.prompts, staleTime: Infinity });
  const builtinPrompt = promptDefaults.data?.system_prompt ?? "";

  const run = useMutation({
    mutationFn: () => api.start(config),
    onSuccess: (r) => router.push(`/runs/${r.id}`),
  });

  const pv = preview.data;
  const families = useMemo(() => pv?.agents.map((a) => a.family) ?? [], [pv]);
  const agentById = useMemo(() => new Map((pv?.agents ?? []).map((a) => [a.id, a])), [pv]);
  const colorOf = useMemo(
    () => (id: string) => familyColor(agentById.get(id)?.family ?? "", families),
    [agentById, families],
  );
  const familyList = [...new Set(families)].sort();
  const sel = selected ? agentById.get(selected) : undefined;
  const selIndex = pv && sel ? pv.agents.findIndex((a) => a.id === sel.id) : -1;
  const receivesFrom =
    pv && selIndex >= 0 ? pv.adjacency[selIndex].flatMap((v, j) => (v ? [pv.agents[j].id] : [])) : [];
  const sendsTo =
    pv && selIndex >= 0 ? pv.adjacency.flatMap((row, i) => (row[selIndex] ? [pv.agents[i].id] : [])) : [];

  const suggestions = (models.data?.registry ?? [])
    .filter((m) => !m.providers || m.providers.includes(form.provider))
    .map((m) => m.id)
    .concat(form.provider === "ollama" ? (models.data?.installed ?? []) : []);

  const changeProvider = (p: Provider) => {
    const d = PROVIDER_DEFAULTS[p];
    setForm((f) => ({ ...f, provider: p, baseUrl: d.baseUrl, population: d.models, maxTokens: d.maxTokens }));
  };

  const savedNames = Object.keys(saved);
  const totalAgents = form.population.reduce((s, m) => s + (m.count || 0), 0);

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(380px,460px)_1fr]">
      <div className="space-y-4">
        <Card size="sm">
          <CardHeader>
            <CardTitle>Experiment</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <Field label="Name">
              <Input value={form.name} onChange={(e) => set("name", e.target.value)} />
            </Field>
            <div className="grid grid-cols-2 gap-3">
              <Field label="Experimental condition" hint={CONDITION_HINTS[form.condition]}>
                <SimpleSelect
                  value={form.condition}
                  onChange={(v) => setForm((f) => ({ ...f, condition: v, rounds: v === "independent" ? 0 : f.rounds === 0 ? 2 : f.rounds }))}
                  options={(Object.keys(CONDITION_LABELS) as Condition[]).map((c) => ({ value: c, label: CONDITION_LABELS[c] }))}
                />
              </Field>
              <Field label="Random seed">
                <Input type="number" value={form.seed} onChange={(e) => set("seed", Math.max(0, num(e.target.value)))} />
              </Field>
            </div>
          </CardContent>
        </Card>

        <Card size="sm">
          <CardHeader>
            <CardTitle>Inference & population</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="grid grid-cols-2 gap-3">
              <Field label="Provider">
                <SimpleSelect
                  value={form.provider}
                  onChange={changeProvider}
                  options={[
                    { value: "mock", label: "Mock (deterministic, offline)" },
                    { value: "ollama", label: "Ollama (local)" },
                    { value: "vllm", label: "vLLM (OpenAI-compatible)" },
                  ]}
                />
              </Field>
              <Field label="Max concurrency" hint="In-flight requests per endpoint. vLLM batches concurrent requests; raise it.">
                <Input type="number" min={1} value={form.maxConcurrency} onChange={(e) => set("maxConcurrency", Math.max(1, num(e.target.value, 1)))} />
              </Field>
            </div>
            {form.provider !== "mock" && (
              <Field
                label="Endpoint"
                hint={
                  models.data?.endpoint_available === false
                    ? "Endpoint not reachable. Run `make doctor`."
                    : models.data?.installed
                      ? `Reachable · ${models.data.installed.length} models installed`
                      : undefined
                }
              >
                <Input value={form.baseUrl} onChange={(e) => set("baseUrl", e.target.value)} />
              </Field>
            )}
            {form.provider !== "mock" && (
              <Field
                label="API key variable"
                hint="Name of the environment variable holding the key (never stored). Empty uses PROJECT_C_API_KEY."
              >
                <Input value={form.apiKeyEnv} placeholder="PROJECT_C_API_KEY" onChange={(e) => set("apiKeyEnv", e.target.value)} />
              </Field>
            )}
            <div className="grid grid-cols-3 gap-3">
              <Field label="Output format" hint="JSON schema: constrained decoding on Ollama and vLLM.">
                <SimpleSelect
                  value={form.structuredOutput ? "json" : "text"}
                  onChange={(v) => set("structuredOutput", v === "json")}
                  options={[
                    { value: "text", label: "Free text (ANSWER:)" },
                    { value: "json", label: "JSON schema" },
                  ]}
                />
              </Field>
              <Field label="Max retries" hint="Identical request re-sent on timeouts / 5xx.">
                <Input type="number" min={0} max={10} value={form.maxRetries} onChange={(e) => set("maxRetries", Math.min(10, Math.max(0, num(e.target.value))))} />
              </Field>
              <Field label="Context length" hint="Declared; verified on vLLM.">
                <Input
                  type="number"
                  min={1}
                  placeholder="server default"
                  value={form.contextLength ?? ""}
                  onChange={(e) => set("contextLength", e.target.value === "" ? null : Math.max(1, num(e.target.value, 1)))}
                />
              </Field>
            </div>
            <Field label={`Additional endpoints (${form.endpoints.length})`} hint="Serve other models from other servers; assign them to model groups below.">
              <div className="space-y-2">
                {form.endpoints.map((ep, i) => {
                  const updateEp = (patch: Partial<(typeof form.endpoints)[number]>) =>
                    set("endpoints", form.endpoints.map((x, k) => (k === i ? { ...x, ...patch } : x)));
                  return (
                    <div key={i} className="space-y-1.5 rounded-md border p-2">
                      <div className="flex gap-2">
                        <Input className="w-32" value={ep.name} placeholder="name" onChange={(e) => updateEp({ name: e.target.value.replace(/\s/g, "_") })} />
                        <SimpleSelect
                          className="w-28"
                          value={ep.provider}
                          onChange={(v) => updateEp({ provider: v })}
                          options={[
                            { value: "vllm", label: "vLLM" },
                            { value: "ollama", label: "Ollama" },
                            { value: "mock", label: "Mock" },
                          ]}
                        />
                        <Input value={ep.baseUrl} placeholder="http://host:8000/v1" onChange={(e) => updateEp({ baseUrl: e.target.value })} />
                        <Button
                          variant="ghost"
                          size="icon"
                          aria-label="Remove endpoint"
                          onClick={() => set("endpoints", form.endpoints.filter((_, k) => k !== i))}
                        >
                          <Trash2Icon />
                        </Button>
                      </div>
                      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                        <Input value={ep.apiKeyEnv} placeholder="API key env var" onChange={(e) => updateEp({ apiKeyEnv: e.target.value })} />
                        <Input
                          type="number"
                          min={1}
                          placeholder="concurrency"
                          value={ep.maxConcurrency ?? ""}
                          onChange={(e) => updateEp({ maxConcurrency: e.target.value === "" ? null : Math.max(1, num(e.target.value, 1)) })}
                        />
                        <Input
                          type="number"
                          min={1}
                          placeholder="context"
                          value={ep.contextLength ?? ""}
                          onChange={(e) => updateEp({ contextLength: e.target.value === "" ? null : Math.max(1, num(e.target.value, 1)) })}
                        />
                        <Input value={ep.quantization} placeholder="quantization" onChange={(e) => updateEp({ quantization: e.target.value })} />
                      </div>
                    </div>
                  );
                })}
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => set("endpoints", [...form.endpoints, newEndpoint(form.endpoints.length + 1)])}
                >
                  <PlusIcon /> Add endpoint
                </Button>
              </div>
            </Field>
            <Field label={`Model population (${totalAgents} agents)`}>
              <div className="space-y-2">
                <datalist id="model-suggestions">
                  {[...new Set(suggestions)].map((m) => (
                    <option key={m} value={m} />
                  ))}
                </datalist>
                {form.population.map((m, i) => {
                  const hasPrompt = !!m.systemPrompt?.trim();
                  const open = promptOpen[i] ?? hasPrompt;
                  const update = (patch: Partial<PopulationGroup>) =>
                    set("population", form.population.map((x, k) => (k === i ? { ...x, ...patch } : x)));
                  return (
                    <div key={i} className="space-y-2">
                      <div className="flex gap-2">
                        <Input
                          list="model-suggestions"
                          value={m.id}
                          placeholder="model id"
                          onChange={(e) => update({ id: e.target.value })}
                        />
                        <Input
                          type="number"
                          min={1}
                          className="w-20"
                          value={m.count}
                          onChange={(e) => update({ count: Math.max(1, num(e.target.value, 1)) })}
                        />
                        {form.endpoints.length > 0 && (
                          <SimpleSelect
                            className="w-36"
                            value={m.endpoint || DEFAULT_ENDPOINT}
                            onChange={(v) => update({ endpoint: v === DEFAULT_ENDPOINT ? "" : v })}
                            options={[
                              { value: DEFAULT_ENDPOINT, label: "default endpoint" },
                              ...form.endpoints.filter((e) => e.name.trim()).map((e) => ({ value: e.name.trim(), label: e.name.trim() })),
                            ]}
                          />
                        )}
                        <Button
                          variant={hasPrompt ? "secondary" : "ghost"}
                          size="icon"
                          aria-label="Toggle system prompt override"
                          aria-pressed={open}
                          title={hasPrompt ? "Custom system prompt set" : "Set a system prompt for this group"}
                          onClick={() => setPromptOpen((o) => ({ ...o, [i]: !open }))}
                        >
                          <MessageSquareTextIcon />
                        </Button>
                        <Button
                          variant="ghost"
                          size="icon"
                          aria-label="Remove model"
                          disabled={form.population.length <= 1}
                          onClick={() => {
                            set("population", form.population.filter((_, k) => k !== i));
                            // keep the expanded/collapsed state aligned with the shifted rows
                            setPromptOpen((o) =>
                              Object.fromEntries(
                                Object.entries(o)
                                  .filter(([k]) => Number(k) !== i)
                                  .map(([k, v]) => [Number(k) > i ? Number(k) - 1 : Number(k), v]),
                              ),
                            );
                          }}
                        >
                          <Trash2Icon />
                        </Button>
                      </div>
                      {open && (
                        <div className="space-y-1">
                          <Textarea
                            className="min-h-20 font-mono text-xs"
                            rows={4}
                            value={m.systemPrompt ?? ""}
                            placeholder={
                              form.systemPrompt.trim()
                                ? `Inherits the default system prompt:\n${form.systemPrompt}`
                                : `Inherits the built-in system prompt:\n${builtinPrompt}`
                            }
                            onChange={(e) => {
                              update({ systemPrompt: e.target.value });
                              setPromptOpen((o) => ({ ...o, [i]: true }));
                            }}
                          />
                          <p className="text-[11px] leading-snug text-muted-foreground">
                            Applies to all {m.count} agent{m.count === 1 ? "" : "s"} in this group. Leave empty to inherit.
                          </p>
                        </div>
                      )}
                    </div>
                  );
                })}
                <Button variant="outline" size="sm" onClick={() => set("population", [...form.population, { id: "", count: 1, systemPrompt: "" }])}>
                  <PlusIcon /> Add model family
                </Button>
              </div>
            </Field>
          </CardContent>
        </Card>

        <Card size="sm">
          <CardHeader>
            <CardTitle>Network & dynamics</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="grid grid-cols-2 gap-3">
              <Field label="Topology">
                <SimpleSelect
                  value={form.topology}
                  onChange={(v) => set("topology", v)}
                  options={[
                    { value: "ring", label: "Ring" },
                    { value: "fully_connected", label: "Fully connected" },
                    { value: "custom", label: "Custom adjacency" },
                  ]}
                />
              </Field>
              <Field label="Direction" hint={form.topology === "fully_connected" ? "Always undirected." : undefined}>
                <SimpleSelect
                  value={form.directed ? "directed" : "undirected"}
                  disabled={form.topology === "fully_connected"}
                  onChange={(v) => set("directed", v === "directed")}
                  options={[
                    { value: "undirected", label: "Undirected" },
                    { value: "directed", label: "Directed" },
                  ]}
                />
              </Field>
            </div>
            {form.topology === "custom" && (
              <Field
                label="Adjacency matrix"
                hint="One row per line, 0/1 separated by spaces. A[i][j]=1 means agent i receives from agent j."
              >
                <Textarea
                  className="font-mono text-xs"
                  rows={Math.max(3, totalAgents)}
                  value={adjText}
                  onChange={(e) => {
                    setAdjText(e.target.value);
                    const rows = e.target.value
                      .split("\n")
                      .filter((l) => l.trim())
                      .map((l) => l.trim().split(/[\s,]+/).map(Number));
                    set("customAdjacency", rows.every((r) => r.every((x) => x === 0 || x === 1)) ? rows : null);
                  }}
                />
              </Field>
            )}
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <Field
                label={form.condition === "independent_matched" ? "Extra samples / agent" : "Debate rounds"}
                hint={form.condition === "independent" ? "Fixed at 0 (one sample per agent)." : form.condition === "independent_matched" ? "Samples per agent = this + 1." : undefined}
              >
                <Input
                  type="number"
                  min={0}
                  max={50}
                  disabled={form.condition === "independent"}
                  value={form.condition === "independent" ? 0 : form.rounds}
                  onChange={(e) => set("rounds", Math.min(50, Math.max(0, num(e.target.value))))}
                />
              </Field>
              <Field label="Temperature">
                <Input type="number" step={0.1} min={0} max={2} value={form.temperature} onChange={(e) => set("temperature", num(e.target.value))} />
              </Field>
              <Field label="Top-p">
                <Input type="number" step={0.05} min={0.05} max={1} value={form.topP} onChange={(e) => set("topP", Math.min(1, Math.max(0.05, num(e.target.value, 1))))} />
              </Field>
              <Field label="Max tokens">
                <Input type="number" min={16} step={128} value={form.maxTokens} onChange={(e) => set("maxTokens", Math.max(16, num(e.target.value, 16)))} />
              </Field>
            </div>
            <div className="grid grid-cols-2 gap-3">
              <Field label="Peer order">
                <SimpleSelect
                  value={form.peerOrder}
                  onChange={(v) => set("peerOrder", v)}
                  options={[
                    { value: "randomized", label: "Randomised (seeded)" },
                    { value: "fixed", label: "Fixed (by agent id)" },
                  ]}
                />
              </Field>
              <Field label="Peer reasoning">
                <SimpleSelect
                  value={form.reasoningVisibility}
                  onChange={(v) => set("reasoningVisibility", v)}
                  options={[
                    { value: "full", label: "Full responses" },
                    { value: "answer_only", label: "Answers only" },
                  ]}
                />
              </Field>
            </div>
          </CardContent>
        </Card>

        <Card size="sm">
          <CardHeader>
            <CardTitle>Agent prompts</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <Field
              label="Default system prompt"
              hint={`Used by every agent unless its model group sets its own (message button on each model row). Empty uses the built-in prompt. Keep an instruction to end with "${promptDefaults.data?.answer_marker ?? "ANSWER:"} <answer>" so responses can be parsed.`}
            >
              <Textarea
                className="min-h-24 font-mono text-xs"
                rows={5}
                value={form.systemPrompt}
                placeholder={builtinPrompt}
                onChange={(e) => set("systemPrompt", e.target.value)}
              />
            </Field>
            <div className="flex flex-wrap gap-2">
              <Button variant="outline" size="sm" disabled={!builtinPrompt} onClick={() => set("systemPrompt", builtinPrompt)}>
                Start from built-in
              </Button>
              <Button variant="ghost" size="sm" disabled={!form.systemPrompt} onClick={() => set("systemPrompt", "")}>
                <RotateCcwIcon /> Reset to built-in
              </Button>
            </div>
          </CardContent>
        </Card>

        <Card size="sm">
          <CardHeader>
            <CardTitle>Benchmark</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="grid grid-cols-2 gap-3">
              <Field label="Dataset">
                <SimpleSelect
                  value={form.benchmark}
                  onChange={(v) => setForm((f) => ({ ...f, benchmark: v, questionIds: null }))}
                  options={[
                    { value: "synthetic", label: "Synthetic reasoning set (easy)" },
                    { value: "gsm8k", label: "GSM8K (grade-school maths, numeric)" },
                    { value: "synthetic_hard", label: "Synthetic hard set (counting / number theory)" },
                    { value: "mmlu_pro", label: "MMLU-Pro (multiple choice, A-J)" },
                    { value: "custom", label: "Custom questions" },
                  ]}
                />
              </Field>
              {form.benchmark !== "custom" && !form.questionIds && (
                <Field label="Sample size" hint={`of ${benchmarks.data?.find((b) => b.name === form.benchmark)?.size ?? 12} items`}>
                  <Input type="number" min={1} value={form.sampleSize ?? ""} onChange={(e) => set("sampleSize", Math.max(1, num(e.target.value, 1)))} />
                </Field>
              )}
            </div>
            {form.questionIds && form.benchmark !== "custom" && (
              <div className="flex items-center justify-between gap-2 rounded-md bg-muted/60 p-2 text-xs">
                <span>Questions pinned ({form.questionIds.length}): the exact set of a previous run is reused, so results are paired with it.</span>
                <Button variant="ghost" size="xs" onClick={() => set("questionIds", null)}>
                  Unpin
                </Button>
              </div>
            )}
            {form.benchmark === "custom" && (
              <Field
                label="Questions"
                hint="One question per line (paste a batch). Optional ground truth after ' => ' — used only for scoring, never shown to models."
              >
                <Textarea rows={6} value={form.customText} onChange={(e) => set("customText", e.target.value)} />
              </Field>
            )}
          </CardContent>
        </Card>
      </div>

      <div className="space-y-4">
        <Card size="sm">
          <CardHeader className="flex-row items-center justify-between">
            <CardTitle>Interaction network</CardTitle>
            <div className="flex flex-wrap items-center gap-3 text-xs text-muted-foreground">
              {familyList.map((f) => (
                <span key={f} className="flex items-center gap-1.5">
                  <span className="size-2.5 rounded-full" style={{ background: familyColor(f, families) }} />
                  {f}
                </span>
              ))}
            </div>
          </CardHeader>
          <CardContent className="space-y-3">
            {preview.error ? (
              <div className="flex gap-2 rounded-lg border border-destructive/40 bg-destructive/10 p-3 text-sm text-destructive">
                <AlertTriangleIcon className="mt-0.5 size-4 shrink-0" />
                <span>{preview.error.message}</span>
              </div>
            ) : null}
            {pv ? (
              <NetworkGraph
                agents={pv.agents}
                adjacency={pv.adjacency}
                directed={form.topology === "custom" || form.topology === "ring" ? form.directed : false}
                colorOf={colorOf}
                selected={selected}
                onSelect={setSelected}
                height={360}
              />
            ) : (
              <div className="flex h-[360px] items-center justify-center rounded-lg border text-sm text-muted-foreground">
                {preview.isLoading ? "Resolving network…" : "Fix the configuration to preview the network."}
              </div>
            )}
            <p className="text-[11px] text-muted-foreground">
              Edge j → i means agent i receives agent j&apos;s previous-round response (A[i,j] = 1). Click a node to inspect it.
            </p>
            {sel && (
              <div className="rounded-lg border bg-muted/40 p-3 text-sm">
                <div className="mb-2 flex items-center gap-2 font-medium">
                  <span className="size-2.5 rounded-full" style={{ background: colorOf(sel.id) }} />
                  Agent {sel.id}
                </div>
                <dl className="grid grid-cols-2 gap-x-6 gap-y-1 text-xs sm:grid-cols-3">
                  <Row k="Model" v={sel.model} />
                  <Row k="Family" v={sel.family} />
                  <Row k="Endpoint" v={sel.endpoint ?? "default"} />
                  <Row k="Temperature" v={form.temperature} />
                  <Row k="Top-p" v={form.topP} />
                  <Row k="Max tokens" v={form.maxTokens} />
                  <Row k="Receives from" v={receivesFrom.join(", ") || "— (isolated)"} />
                  <Row k="Sends to" v={sendsTo.join(", ") || "—"} />
                </dl>
                <div className="mt-3 space-y-1">
                  <div className="flex items-center gap-2 text-xs text-muted-foreground">
                    System prompt
                    <span className="rounded border px-1.5 py-px text-[10px] uppercase tracking-wide">
                      {sel.custom_system_prompt ? "custom" : "built-in"}
                    </span>
                  </div>
                  <pre className="max-h-40 overflow-auto whitespace-pre-wrap rounded-md bg-background p-2 font-mono text-[11px] leading-snug">
                    {sel.system_prompt}
                  </pre>
                </div>
              </div>
            )}
          </CardContent>
        </Card>

        <Card size="sm">
          <CardContent className="space-y-4">
            <div className="grid grid-cols-2 gap-4 sm:grid-cols-5">
              <Stat label="Estimated calls" value={pv?.estimated_calls.toLocaleString() ?? "—"} sub={pv ? `${pv.agents.length} agents × ${pv.n_questions} q × ${form.condition === "independent" ? 1 : form.rounds + 1} ${form.condition.startsWith("independent") ? "samples" : "rounds"}` : undefined} />
              <Stat label="Mean degree" value={pv ? pv.diagnostics.mean_degree.toFixed(2) : "—"} />
              <Stat label="Components" value={pv?.diagnostics.connected_components ?? "—"} />
              <Stat label="Spectral radius" value={pv ? pv.diagnostics.spectral_radius.toFixed(2) : "—"} />
              <Stat
                label="Algebraic conn."
                value={pv?.diagnostics.algebraic_connectivity != null ? pv.diagnostics.algebraic_connectivity.toFixed(2) : "n/a"}
                sub={pv ? `family entropy ${pv.family_entropy_bits.toFixed(2)} bits` : undefined}
              />
            </div>
            {pv?.warnings.map((w) => (
              <div key={w} className="flex gap-2 text-xs text-amber-700 dark:text-amber-300">
                <AlertTriangleIcon className="mt-0.5 size-3.5 shrink-0" /> {w}
              </div>
            ))}
            {run.error && <div className="text-sm text-destructive">{run.error.message}</div>}
            <div className="flex flex-wrap items-center gap-2">
              <Button size="lg" className="h-10 px-5 text-sm" disabled={!pv || run.isPending || !!preview.error} onClick={() => run.mutate()}>
                <PlayIcon /> {run.isPending ? "Starting…" : "Run experiment"}
              </Button>
              <Button
                variant="outline"
                onClick={() => saveConfig(config)}
              >
                <SaveIcon /> Save config
              </Button>
              {savedNames.length > 0 && (
                <>
                  <SimpleSelect
                    className="w-48"
                    value={""}
                    onChange={(name) => {
                      const c = loadSavedConfigs()[name];
                      if (c) {
                        const f = configToForm(c);
                        setForm(f);
                        setAdjText((f.customAdjacency ?? []).map((r) => r.join(" ")).join("\n"));
                      }
                    }}
                    options={savedNames.map((n) => ({ value: n, label: n }))}
                  />
                  <span className="text-xs text-muted-foreground">load saved</span>
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => deleteSavedConfig(form.name)}
                    disabled={!savedNames.includes(form.name)}
                  >
                    Delete “{form.name}”
                  </Button>
                </>
              )}
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

function Row({ k, v }: { k: string; v: React.ReactNode }) {
  return (
    <div>
      <dt className="text-muted-foreground">{k}</dt>
      <dd className="font-medium">{v}</dd>
    </div>
  );
}
