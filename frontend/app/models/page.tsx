"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { EmptyState, ErrorBanner, LoadingState } from "@/components/StateFeedback";
import { sentinelApi } from "@/lib/api";
import type { ModelsSummaryResponse, PredictionMode } from "@/types/api";

export default function ModelPerformancePage() {
  const [data, setData] = useState<ModelsSummaryResponse | null>(null);
  const [mode, setMode] = useState<PredictionMode>("binary");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadModels = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await sentinelApi.getModels();
      setData(res);
      if (res.available_modes.length && !res.available_modes.includes(mode)) {
        setMode(res.available_modes[0] as PredictionMode);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load model metrics.");
    } finally {
      setLoading(false);
    }
  }, [mode]);

  useEffect(() => {
    loadModels();
  }, [loadModels]);

  if (loading) return <LoadingState label="Loading model evaluation metrics..." />;
  if (error) return <ErrorBanner message={error} onRetry={loadModels} />;
  if (!data || !data.models[mode]) {
    return (
      <EmptyState
        title="No Model Evaluation Metadata Available"
        description="Train the ML pipeline to generate model comparison metrics, confusion matrices, and ROC/PR curves."
      />
    );
  }

  const meta = data.models[mode];
  const evalData = meta.test_evaluation;

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-100">Model Performance</h1>
          <p className="mt-1 text-sm text-slate-400">
            Validation comparison, held-out test metrics, confusion matrix, and training metadata.
          </p>
        </div>
        <select
          aria-label="Select model mode"
          value={mode}
          onChange={(e) => setMode(e.target.value as PredictionMode)}
          className="soc-input w-44 py-1.5 text-xs"
        >
          {data.available_modes.map((m) => (
            <option key={m} value={m}>
              {m === "binary" ? "Binary Mode" : "Multiclass Mode"}
            </option>
          ))}
        </select>
      </div>

      {/* Selected Model Metric Cards */}
      <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6">
        {[
          { label: "SELECTED MODEL", value: meta.selected_model },
          { label: "MACRO F1", value: `${(evalData.macro_f1 * 100).toFixed(2)}%` },
          { label: "RECALL", value: `${(evalData.recall * 100).toFixed(2)}%` },
          { label: "PRECISION", value: `${(evalData.precision * 100).toFixed(2)}%` },
          {
            label: "ROC-AUC / PR-AUC",
            value: `${evalData.roc_auc ?? "N/A"} / ${evalData.pr_auc ?? "N/A"}`,
          },
          { label: "ACCURACY", value: `${(evalData.accuracy * 100).toFixed(2)}%` },
        ].map((card) => (
          <div key={card.label} className="soc-card p-4">
            <p className="text-[10px] font-semibold text-slate-400">{card.label}</p>
            <p className="mt-1.5 font-mono text-lg font-bold text-cyan-300">{card.value}</p>
          </div>
        ))}
      </div>

      {/* Model Comparison Table + Chart */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="soc-card p-5">
          <h2 className="text-sm font-semibold text-slate-100">
            Candidate Model Comparison (Validation Split)
          </h2>
          <p className="mt-1 text-xs text-slate-400">Selection criterion: {meta.selection_criterion}</p>
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="pb-2 pr-3">Model</th>
                  <th className="pb-2 pr-3">Macro F1</th>
                  <th className="pb-2 pr-3">Recall</th>
                  <th className="pb-2 pr-3">Precision</th>
                  <th className="pb-2 pr-3">FPR</th>
                  <th className="pb-2">Score</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {meta.validation_comparison.map((row) => (
                  <tr
                    key={row.model_name}
                    className={row.model_name === meta.selected_model ? "bg-cyan-500/5" : ""}
                  >
                    <td className="py-2 pr-3 font-mono font-semibold text-slate-200">
                      {row.model_name}
                      {row.model_name === meta.selected_model && (
                        <span className="ml-2 rounded bg-cyan-500/20 px-1.5 py-0.5 text-[10px] text-cyan-300">
                          Selected
                        </span>
                      )}
                    </td>
                    <td className="py-2 pr-3 font-mono text-slate-300">
                      {(row.macro_f1 * 100).toFixed(2)}%
                    </td>
                    <td className="py-2 pr-3 font-mono text-slate-300">
                      {(row.recall * 100).toFixed(2)}%
                    </td>
                    <td className="py-2 pr-3 font-mono text-slate-300">
                      {(row.precision * 100).toFixed(2)}%
                    </td>
                    <td className="py-2 pr-3 font-mono text-amber-300">
                      {(row.false_positive_rate * 100).toFixed(2)}%
                    </td>
                    <td className="py-2 font-mono font-bold text-cyan-300">
                      {row.selection_score.toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="soc-card p-5">
          <h2 className="mb-3 text-sm font-semibold text-slate-100">
            Validation Macro-F1 &amp; Recall Comparison
          </h2>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={meta.validation_comparison}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="model_name" stroke="#94a3b8" fontSize={11} />
                <YAxis domain={[0, 1]} stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0d1322",
                    borderColor: "#334155",
                    fontSize: "12px",
                  }}
                />
                <Bar dataKey="macro_f1" name="Macro F1" fill="#22d3ee" radius={[4, 4, 0, 0]} />
                <Bar dataKey="recall" name="Recall" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Confusion Matrix + Metadata */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="soc-card p-5">
          <h2 className="mb-3 text-sm font-semibold text-slate-100">
            Held-Out Test Confusion Matrix
          </h2>
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-center font-mono text-xs">
              <thead>
                <tr>
                  <th className="border border-slate-800 bg-[#070b14] p-2 text-left text-slate-400">
                    True \ Pred
                  </th>
                  {evalData.class_names.map((cls) => (
                    <th
                      key={cls}
                      className="border border-slate-800 bg-[#070b14] p-2 text-slate-300"
                    >
                      {cls}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {evalData.confusion_matrix.map((row, rIdx) => (
                  <tr key={evalData.class_names[rIdx]}>
                    <td className="border border-slate-800 bg-[#070b14] p-2 text-left font-semibold text-slate-300">
                      {evalData.class_names[rIdx]}
                    </td>
                    {row.map((val, cIdx) => (
                      <td
                        key={`${rIdx}-${cIdx}`}
                        className={`border border-slate-800 p-2 ${
                          rIdx === cIdx
                            ? "bg-emerald-500/15 font-bold text-emerald-300"
                            : val > 0
                              ? "bg-red-500/15 text-red-300"
                              : "text-slate-500"
                        }`}
                      >
                        {val}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="soc-card p-5">
          <h2 className="mb-3 text-sm font-semibold text-slate-100">
            Dataset &amp; Training Metadata
          </h2>
          <dl className="space-y-2.5 text-xs">
            <div className="flex justify-between border-b border-slate-800 pb-2">
              <dt className="text-slate-400">Model Version</dt>
              <dd className="font-mono text-slate-200">{meta.model_version}</dd>
            </div>
            <div className="flex justify-between border-b border-slate-800 pb-2">
              <dt className="text-slate-400">Trained At (UTC)</dt>
              <dd className="font-mono text-slate-300">{meta.trained_at}</dd>
            </div>
            <div className="flex justify-between border-b border-slate-800 pb-2">
              <dt className="text-slate-400">Dataset Sources</dt>
              <dd className="font-mono text-slate-300">{meta.dataset_sources.join(", ")}</dd>
            </div>
            <div className="flex justify-between border-b border-slate-800 pb-2">
              <dt className="text-slate-400">Cleaned Rows / Features</dt>
              <dd className="font-mono text-slate-300">
                {meta.dataset_rows_cleaned} rows / {meta.feature_count} features
              </dd>
            </div>
            <div className="flex justify-between border-b border-slate-800 pb-2">
              <dt className="text-slate-400">Split Sizes (Train / Val / Test)</dt>
              <dd className="font-mono text-slate-300">
                {meta.split_sizes.train} / {meta.split_sizes.validation} / {meta.split_sizes.test}
              </dd>
            </div>
            <div>
              <dt className="text-slate-400">Split Strategy</dt>
              <dd className="mt-1 text-slate-300">{meta.split_strategy}</dd>
            </div>
          </dl>
        </div>
      </div>

      {/* ROC / PR Curves when available */}
      {(evalData.roc_curve_points?.length || meta.figures?.roc_curve) && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          {evalData.roc_curve_points && evalData.roc_curve_points.length > 0 ? (
            <div className="soc-card p-5">
              <h2 className="mb-3 text-sm font-semibold text-slate-100">
                ROC Curve (AUC: {evalData.roc_auc ?? "N/A"})
              </h2>
              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={evalData.roc_curve_points}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="fpr" stroke="#94a3b8" fontSize={10} />
                    <YAxis domain={[0, 1]} stroke="#94a3b8" fontSize={10} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0d1322",
                        borderColor: "#334155",
                        fontSize: "12px",
                      }}
                    />
                    <Line
                      type="monotone"
                      dataKey="tpr"
                      stroke="#22d3ee"
                      strokeWidth={2}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          ) : (
            meta.figures?.roc_curve && (
              <div className="soc-card p-5">
                <h2 className="mb-3 text-sm font-semibold text-slate-100">ROC Curve Artifact</h2>
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={sentinelApi.getFigureUrl(meta.figures.roc_curve)}
                  alt="Model ROC Curve"
                  className="w-full rounded border border-slate-800"
                />
              </div>
            )
          )}

          {evalData.pr_curve_points && evalData.pr_curve_points.length > 0 ? (
            <div className="soc-card p-5">
              <h2 className="mb-3 text-sm font-semibold text-slate-100">
                Precision-Recall Curve
              </h2>
              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={evalData.pr_curve_points}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="recall" stroke="#94a3b8" fontSize={10} />
                    <YAxis domain={[0, 1]} stroke="#94a3b8" fontSize={10} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0d1322",
                        borderColor: "#334155",
                        fontSize: "12px",
                      }}
                    />
                    <Line
                      type="monotone"
                      dataKey="precision"
                      stroke="#10b981"
                      strokeWidth={2}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          ) : (
            meta.figures?.pr_curve && (
              <div className="soc-card p-5">
                <h2 className="mb-3 text-sm font-semibold text-slate-100">
                  Precision-Recall Curve Artifact
                </h2>
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={sentinelApi.getFigureUrl(meta.figures.pr_curve)}
                  alt="Model Precision Recall Curve"
                  className="w-full rounded border border-slate-800"
                />
              </div>
            )
          )}
        </div>
      )}
    </div>
  );
}
