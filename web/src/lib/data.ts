import { useCallback, useEffect, useState } from "react";

export interface Curve {
  pred: number[];
  obs: number[];
  lo: number[];
  hi: number[];
}

export interface MoneyRow {
  policy: string;
  wins: number;
  spend: number;
  profit: number;
  roi: number;
}

export interface Summary {
  lineage: { git_sha: string; data_sha: string; config_hash: string };
  reliability: Record<string, Curve>;
  money: MoneyRow[];
  eu: Record<string, Record<string, number>>;
  importance: [string, number][];
  n_test: number;
  positives: number;
  base_rate: number;
  kappa: number;
  cap: number;
}

export interface Example {
  id: number;
  timestamp: number;
  campaign: number;
  cost: number;
  cpo: number;
  p_raw: number;
  p: number;
  bid: number;
  y: number;
  reasons: string[];
  features: Record<string, number>;
}

export interface LatencyStep {
  step: string;
  target_rps: number;
  achieved_rps: number | null;
  requests: number | null;
  p50: number | null;
  p95: number | null;
  p99: number | null;
  p999: number | null;
  max: number | null;
  error_rate: number | null;
}

export interface Latency {
  hardware: string | null;
  steps: LatencyStep[];
}

export interface Stat {
  v: number;
  lo: number | null;
  hi: number | null;
}
export type ModelRow = { model: string } & Record<string, Stat | null | string>;

export type Loadable<T> =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "ready"; data: T };

const BASE = `${import.meta.env.BASE_URL}data/`;
const cache = new Map<string, Promise<unknown>>();

function load<T>(file: string, force = false): Promise<T> {
  if (force) cache.delete(file);
  let p = cache.get(file);
  if (!p) {
    p = fetch(BASE + file).then(async (r) => {
      if (!r.ok) throw new Error(`${file} returned HTTP ${r.status}`);
      return r.json();
    });
    p.catch(() => cache.delete(file));
    cache.set(file, p);
  }
  return p as Promise<T>;
}

/** Fetch one static report file with loading / error / ready states and a retry. */
export function useReport<T>(file: string): [Loadable<T>, () => void] {
  const [state, setState] = useState<Loadable<T>>({ status: "loading" });
  const [nonce, setNonce] = useState(0);
  useEffect(() => {
    let alive = true;
    setState({ status: "loading" });
    load<T>(file, nonce > 0)
      .then((data) => alive && setState({ status: "ready", data }))
      .catch((e: unknown) =>
        alive && setState({ status: "error", message: e instanceof Error ? e.message : String(e) }),
      );
    return () => {
      alive = false;
    };
  }, [file, nonce]);
  const retry = useCallback(() => setNonce((n) => n + 1), []);
  return [state, retry];
}

export const API_URL: string =
  (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "") || "http://localhost:8000";

/** Same rule as the service: bid = clip(cpo * p * s, 0, cap). */
export function bidFor(cpo: number, p: number, s: number, cap: number): number {
  const raw = cpo * p * s;
  if (!Number.isFinite(raw) || raw < 0) return 0;
  return Math.min(Math.max(raw, 0), cap);
}
