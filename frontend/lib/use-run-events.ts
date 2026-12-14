"use client";

import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { RunEvent, RunStatus } from "./types";

export interface LiveState {
  connected: boolean;
  completedCalls: number;
  totalCalls: number;
  inputTokens: number;
  outputTokens: number;
  elapsedS: number;
  question: { id: string; text: string; index: number } | null;
  round: number | null;
  activeModel: string | null;
  activeAgent: string | null;
  issues: { seq: number; level: "warning" | "error"; message: string; where?: string }[];
  finished: RunStatus | null;
}

const INITIAL: LiveState = {
  connected: false,
  completedCalls: 0,
  totalCalls: 0,
  inputTokens: 0,
  outputTokens: 0,
  elapsedS: 0,
  question: null,
  round: null,
  activeModel: null,
  activeAgent: null,
  issues: [],
  finished: null,
};

function reduce(s: LiveState, e: RunEvent): LiveState {
  switch (e.type) {
    case "run_started":
      return { ...s, totalCalls: e.total_calls, completedCalls: e.completed_calls, finished: null };
    case "question_start":
      return { ...s, question: { id: e.question_id, text: e.text, index: e.question_index } };
    case "round_start":
      return { ...s, round: e.round };
    case "call":
      return {
        ...s,
        completedCalls: e.completed_calls,
        totalCalls: e.total_calls,
        inputTokens: e.input_tokens,
        outputTokens: e.output_tokens,
        elapsedS: e.elapsed_s,
        activeModel: e.model,
        activeAgent: e.agent_id,
      };
    case "warning":
      return {
        ...s,
        issues: [
          ...s.issues.slice(-199),
          { seq: e.seq, level: "warning", message: e.message, where: `${e.question_id} · r${e.round} · ${e.agent_id}` },
        ],
      };
    case "error":
      return { ...s, issues: [...s.issues, { seq: e.seq, level: "error", message: e.message }] };
    case "run_finished":
      return { ...s, finished: e.status, elapsedS: e.elapsed_s, completedCalls: e.completed_calls };
    default:
      return s;
  }
}

const TYPES = ["run_started", "question_start", "round_start", "call", "round_complete", "warning", "error", "run_finished"];

/** Subscribes to the run's server-sent events; state updates are batched (~5 Hz). */
export function useRunEvents(runId: string, enabled: boolean, onProgress: () => void) {
  const [state, setState] = useState<LiveState>(INITIAL);
  const cb = useRef(onProgress);
  useEffect(() => {
    cb.current = onProgress;
  });

  useEffect(() => {
    if (!enabled) return;
    let live = INITIAL;
    let dirty = false;
    let progressed = false;
    const es = new EventSource(api.eventsUrl(runId));
    es.onopen = () => {
      live = { ...live, connected: true };
      dirty = true;
    };
    es.onerror = () => {
      live = { ...live, connected: false };
      dirty = true;
    };
    for (const type of TYPES) {
      es.addEventListener(type, (m) => {
        const ev = JSON.parse((m as MessageEvent).data) as RunEvent;
        live = reduce(live, ev);
        dirty = true;
        if (type === "round_complete" || type === "run_finished") progressed = true;
      });
    }
    es.addEventListener("end", () => {
      es.close();
      live = { ...live, connected: false };
      dirty = true;
      progressed = true;
    });
    const timer = setInterval(() => {
      if (dirty) {
        dirty = false;
        setState(live);
      }
      if (progressed) {
        progressed = false;
        cb.current();
      }
    }, 200);
    return () => {
      clearInterval(timer);
      es.close();
    };
  }, [runId, enabled]);

  return state;
}
