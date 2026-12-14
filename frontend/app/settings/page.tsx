"use client";

import React, { useEffect, useState } from "react";
import { AlertCircle, BookOpen, CheckCircle2, Server } from "lucide-react";

import { ErrorBanner, LoadingState } from "@/components/StateFeedback";
import { API_BASE_URL, sentinelApi } from "@/lib/api";
import type { HealthResponse, ModelsSummaryResponse } from "@/types/api";

export default function SettingsAboutPage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [models, setModels] = useState<ModelsSummaryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadInfo = async () => {
    setLoading(true);
    setError(null);
    try {
      const [h, m] = await Promise.all([sentinelApi.getHealth(), sentinelApi.getModels()]);
      setHealth(h);
      setModels(m);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to connect to SENTINEL backend.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadInfo();
  }, []);

  if (loading) return <LoadingState label="Checking system configuration..." />;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-100">
          System Configuration &amp; About
        </h1>
        <p className="mt-1 text-sm text-slate-400">
          Runtime status, dataset provenance, model metadata, and operational limitations.
        </p>
      </div>

      {error && <ErrorBanner message={error} onRetry={loadInfo} />}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="soc-card p-5">
          <div className="flex items-center gap-2">
            <Server className="h-4 w-4 text-cyan-400" />
            <h2 className="text-sm font-semibold text-slate-100">API &amp; Runtime Status</h2>
          </div>
          <dl className="mt-4 space-y-2.5 text-xs">
            <div className="flex justify-between border-b border-slate-800 pb-2">
              <dt className="text-slate-400">Configured API URL</dt>
              <dd className="font-mono text-slate-200">{API_BASE_URL}</dd>
            </div>
            <div className="flex justify-between border-b border-slate-800 pb-2">
              <dt className="text-slate-400">Connection Status</dt>
              <dd className="inline-flex items-center gap-1.5 font-mono text-emerald-400">
                {health ? <CheckCircle2 className="h-3.5 w-3.5" /> : null}
                {health ? `Connected (${health.status})` : "Disconnected"}
              </dd>
            </div>
            <div className="flex justify-between border-b border-slate-800 pb-2">
              <dt className="text-slate-400">Application Version</dt>
              <dd className="font-mono text-slate-200">{health?.api_version || "1.0.0"}</dd>
            </div>
            <div className="flex justify-between border-b border-slate-800 pb-2">
              <dt className="text-slate-400">Database Health</dt>
              <dd className="font-mono text-slate-200">
                {health?.database_healthy ? "Healthy" : "Unavailable"}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-400">Loaded Prediction Modes</dt>
              <dd className="font-mono text-cyan-300">
                {health?.available_modes?.join(", ") || "None"}
              </dd>
            </div>
          </dl>
        </div>

        <div className="soc-card p-5">
          <div className="flex items-center gap-2">
            <BookOpen className="h-4 w-4 text-cyan-400" />
            <h2 className="text-sm font-semibold text-slate-100">Dataset &amp; Model Provenance</h2>
          </div>
          <dl className="mt-4 space-y-2.5 text-xs">
            <div className="flex justify-between border-b border-slate-800 pb-2">
              <dt className="text-slate-400">Primary Benchmark Target</dt>
              <dd className="font-mono text-slate-200">CIC-IDS2017 (UNB CIC)</dd>
            </div>
            <div className="flex justify-between border-b border-slate-800 pb-2">
              <dt className="text-slate-400">Active Artifact Source</dt>
              <dd className="font-mono text-amber-300">
                {models?.is_synthetic_demo
                  ? "Synthetic Demonstration Data"
                  : models?.available_modes?.length
                    ? "Trained CSV Dataset"
                    : "No Model Loaded"}
              </dd>
            </div>
            <div className="flex justify-between border-b border-slate-800 pb-2">
              <dt className="text-slate-400">Default Mode</dt>
              <dd className="font-mono text-slate-200">{models?.default_mode || "binary"}</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-400">API OpenAPI Docs</dt>
              <dd>
                <a
                  href={`${API_BASE_URL}/docs`}
                  target="_blank"
                  rel="noreferrer"
                  className="font-mono text-cyan-400 hover:underline"
                >
                  {API_BASE_URL}/docs
                </a>
              </dd>
            </div>
          </dl>
        </div>
      </div>

      <div className="soc-card p-5">
        <div className="flex items-center gap-2">
          <AlertCircle className="h-4 w-4 text-amber-400" />
          <h2 className="text-sm font-semibold text-slate-100">
            System Scope &amp; Operational Limitations
          </h2>
        </div>
        <ul className="mt-3 list-disc space-y-1.5 pl-5 text-xs text-slate-300">
          <li>
            <strong>Portfolio &amp; Research Scope:</strong> SENTINEL is an unauthenticated defensive
            research and analytics demo. Do not expose it directly to sensitive production traffic
            without adding authentication, TLS termination, and network access controls.
          </li>
          <li>
            <strong>No Live Packet Capture:</strong> Flow analysis operates on manually submitted
            flow vectors or uploaded CIC-IDS2017-compatible CSV files—not live PCAP sniffing.
          </li>
          <li>
            <strong>Synthetic Demo vs Research Results:</strong> When real CIC-IDS2017 CSVs are not
            placed in <code className="text-cyan-300">data/raw/</code>, the demonstration model uses
            synthetic flows strictly for functional validation.
          </li>
          <li>
            <strong>Explainability Caveat:</strong> SHAP values summarize model feature reliance, not
            causal network security root causes.
          </li>
        </ul>
      </div>
    </div>
  );
}
