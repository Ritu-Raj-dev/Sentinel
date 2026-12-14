"use client";

import React, { useCallback, useEffect, useState } from "react";
import { BrainCircuit, Info, Search } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { EmptyState, ErrorBanner, LoadingState } from "@/components/StateFeedback";
import { sentinelApi } from "@/lib/api";
import type {
  ExplanationPayload,
  GlobalExplanationResponse,
  PredictionHistoryItem,
  PredictionMode,
} from "@/types/api";

export default function ExplainabilityPage() {
  const [mode, setMode] = useState<PredictionMode>("binary");
  const [globalExp, setGlobalExp] = useState<GlobalExplanationResponse | null>(null);
  const [recentItems, setRecentItems] = useState<PredictionHistoryItem[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [localExp, setLocalExp] = useState<ExplanationPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadingLocal, setLoadingLocal] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadExplainability = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [gExp, preds] = await Promise.all([
        sentinelApi.getGlobalExplanations(mode),
        sentinelApi.getPredictions({ page: 1, page_size: 10 }),
      ]);
      setGlobalExp(gExp);
      setRecentItems(preds.items);
      if (preds.items.length > 0 && !selectedId) {
        setSelectedId(preds.items[0].id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load explainability data.");
    } finally {
      setLoading(false);
    }
  }, [mode, selectedId]);

  useEffect(() => {
    loadExplainability();
  }, [loadExplainability]);

  const handleInspectRecord = async (predictionId: string) => {
    if (!predictionId) return;
    setLoadingLocal(true);
    setError(null);
    try {
      const exp = await sentinelApi.explainPrediction(predictionId);
      setLocalExp(exp);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to explain selected prediction.");
    } finally {
      setLoadingLocal(false);
    }
  };

  if (loading) return <LoadingState label="Loading SHAP explainability artifacts..." />;
  if (error) return <ErrorBanner message={error} onRetry={loadExplainability} />;

  const chartFeatures = (globalExp?.top_features || []).slice(0, 12);

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-100">
            Explainable AI (SHAP)
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Inspect global model feature reliance and per-flow SHAP attributions.
          </p>
        </div>
        <select
          aria-label="Explainability mode"
          value={mode}
          onChange={(e) => setMode(e.target.value as PredictionMode)}
          className="soc-input w-44 py-1.5 text-xs"
        >
          <option value="binary">Binary Mode</option>
          <option value="multiclass">Multiclass Mode</option>
        </select>
      </div>

      {/* Interpretation Guide */}
      <div className="rounded-lg border border-cyan-500/30 bg-cyan-950/20 p-4 text-xs text-slate-300">
        <div className="flex items-start gap-2.5">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-cyan-400" />
          <div className="space-y-1">
            <p className="font-semibold text-cyan-200">How to Interpret These Explanations</p>
            <p>
              <strong>Global Mean |SHAP|:</strong> Shows which network flow features exert the
              largest average impact on classifier outputs across the evaluation sample.
            </p>
            <p>
              <strong>Individual Contributions:</strong> Positive values push confidence toward the
              predicted class; negative values push away from it.{" "}
              <span className="text-slate-400">{globalExp?.disclaimer}</span>
            </p>
          </div>
        </div>
      </div>

      {!globalExp ? (
        <EmptyState
          title="Global Explanations Unavailable"
          description="Train a model to generate global SHAP attributions."
        />
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="soc-card p-5">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-100">
                Global Feature Importance ({globalExp.is_shap ? "SHAP" : "Fallback"})
              </h2>
              <span className="font-mono text-[11px] text-cyan-300">
                {globalExp.explainer_type} · n={globalExp.sample_size}
              </span>
            </div>
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartFeatures} layout="vertical">
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis type="number" stroke="#94a3b8" fontSize={10} />
                  <YAxis
                    dataKey="feature"
                    type="category"
                    width={150}
                    stroke="#94a3b8"
                    fontSize={10}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0d1322",
                      borderColor: "#334155",
                      fontSize: "12px",
                    }}
                  />
                  <Bar dataKey="mean_abs_shap" fill="#22d3ee" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="soc-card p-5">
            <h2 className="mb-3 text-sm font-semibold text-slate-100">SHAP Summary Visualization</h2>
            {globalExp.summary_figure_url ? (
              // eslint-disable-next-line @next/next/no-img-element
              <img
                src={sentinelApi.getFigureUrl(
                  globalExp.summary_figure_url.split("/").pop() || ""
                )}
                alt="Global SHAP Summary Chart"
                className="w-full rounded border border-slate-800"
              />
            ) : (
              <EmptyState
                title="Summary Figure Not Generated"
                description="SHAP summary PNG was not produced for this model run (fallback importance active)."
              />
            )}
          </div>
        </div>
      )}

      {/* Individual Prediction Explanation Inspector */}
      <div className="soc-card p-5">
        <h2 className="text-sm font-semibold text-slate-100">
          Individual Prediction Explanation Inspector
        </h2>
        <p className="mt-1 text-xs text-slate-400">
          Select a recently analyzed flow record or paste a prediction ID to compute local SHAP
          contributions on demand.
        </p>

        <div className="mt-4 flex flex-wrap items-center gap-3">
          <select
            aria-label="Recent predictions"
            value={selectedId}
            onChange={(e) => setSelectedId(e.target.value)}
            className="soc-input max-w-md text-xs"
          >
            <option value="">-- Select a recent prediction --</option>
            {recentItems.map((item) => (
              <option key={item.id} value={item.id}>
                {item.predicted_label} ({(item.confidence * 100).toFixed(1)}%) · {item.id.slice(0, 8)}
              </option>
            ))}
          </select>

          <div className="relative flex-1 min-w-[200px]">
            <Search className="absolute left-2.5 top-2.5 h-3.5 w-3.5 text-slate-500" />
            <input
              type="text"
              value={selectedId}
              onChange={(e) => setSelectedId(e.target.value)}
              placeholder="Or enter prediction UUID..."
              className="soc-input pl-8 font-mono text-xs"
            />
          </div>

          <button
            type="button"
            disabled={!selectedId || loadingLocal}
            onClick={() => handleInspectRecord(selectedId)}
            className="soc-btn-primary text-xs"
          >
            <BrainCircuit className="h-4 w-4" />
            {loadingLocal ? "Explaining..." : "Explain Record"}
          </button>
        </div>

        {localExp && (
          <div className="mt-5 space-y-3 border-t border-slate-800 pt-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-xs font-medium text-slate-200">{localExp.summary}</p>
              <span className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 font-mono text-[10px] text-cyan-300">
                {localExp.is_shap ? `SHAP (${localExp.explainer_type})` : "Model Fallback"}
              </span>
            </div>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              {localExp.contributions.map((c) => (
                <div
                  key={c.feature}
                  className="flex items-center justify-between rounded border border-slate-800 bg-[#070b14] px-3 py-2 text-xs"
                >
                  <div>
                    <p className="font-mono text-slate-200">{c.feature}</p>
                    <p className="text-[10px] text-slate-500">Observed value: {c.feature_value}</p>
                  </div>
                  <span
                    className={`font-mono font-semibold ${
                      c.contribution >= 0 ? "text-red-400" : "text-emerald-400"
                    }`}
                  >
                    {c.contribution >= 0 ? "+" : ""}
                    {c.contribution.toFixed(4)}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
