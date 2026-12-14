"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Filter, Search } from "lucide-react";

import {
  EmptyState,
  ErrorBanner,
  LoadingState,
  RiskBadge,
} from "@/components/StateFeedback";
import { sentinelApi } from "@/lib/api";
import type {
  AnalyticsDistributionResponse,
  ModelsSummaryResponse,
  PaginatedPredictionsResponse,
} from "@/types/api";

export default function ThreatIntelligencePage() {
  const [distribution, setDistribution] = useState<AnalyticsDistributionResponse | null>(null);
  const [history, setHistory] = useState<PaginatedPredictionsResponse | null>(null);
  const [modelsInfo, setModelsInfo] = useState<ModelsSummaryResponse | null>(null);
  const [categoryFilter, setCategoryFilter] = useState("");
  const [searchTerm, setSearchTerm] = useState("");
  const [startDate, setStartDate] = useState("");
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadThreatData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const isoStart = startDate ? new Date(startDate).toISOString() : undefined;
      const [dist, hist, mods] = await Promise.all([
        sentinelApi.getAnalyticsDistribution({
          category: categoryFilter || undefined,
          start_date: isoStart,
        }),
        sentinelApi.getPredictions({
          page,
          page_size: 15,
          label: categoryFilter || undefined,
          search: searchTerm || undefined,
          start_date: isoStart,
        }),
        sentinelApi.getModels(),
      ]);
      setDistribution(dist);
      setHistory(hist);
      setModelsInfo(mods);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load threat intelligence.");
    } finally {
      setLoading(false);
    }
  }, [categoryFilter, searchTerm, startDate, page]);

  useEffect(() => {
    loadThreatData();
  }, [loadThreatData]);

  if (loading && !history) return <LoadingState label="Querying threat intelligence..." />;
  if (error) return <ErrorBanner message={error} onRetry={loadThreatData} />;

  const evalMetrics =
    modelsInfo?.models?.binary?.test_evaluation ||
    modelsInfo?.models?.multiclass?.test_evaluation;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-100">Threat Intelligence</h1>
        <p className="mt-1 text-sm text-slate-400">
          Attack category frequency, false-positive/false-negative operational rates, and
          searchable prediction telemetry.
        </p>
      </div>

      {/* Filters */}
      <div className="soc-card flex flex-wrap items-end gap-4 p-4">
        <div className="min-w-[200px] flex-1">
          <label htmlFor="threat-search" className="text-xs font-medium text-slate-400">
            Search ID / Label / Model
          </label>
          <div className="relative mt-1">
            <Search className="absolute left-2.5 top-2.5 h-3.5 w-3.5 text-slate-500" />
            <input
              id="threat-search"
              type="text"
              value={searchTerm}
              onChange={(e) => {
                setPage(1);
                setSearchTerm(e.target.value);
              }}
              placeholder="e.g. ATTACK, DDoS, random_forest..."
              className="soc-input pl-8 text-xs"
            />
          </div>
        </div>

        <div className="w-44">
          <label htmlFor="category-filter" className="text-xs font-medium text-slate-400">
            Category Filter
          </label>
          <div className="relative mt-1">
            <Filter className="absolute left-2.5 top-2.5 h-3.5 w-3.5 text-slate-500" />
            <select
              id="category-filter"
              value={categoryFilter}
              onChange={(e) => {
                setPage(1);
                setCategoryFilter(e.target.value);
              }}
              className="soc-input pl-8 text-xs"
            >
              <option value="">All Categories</option>
              {(distribution?.categories || []).map((c) => (
                <option key={c.category} value={c.category}>
                  {c.category}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="w-44">
          <label htmlFor="start-date" className="text-xs font-medium text-slate-400">
            From Date
          </label>
          <input
            id="start-date"
            type="date"
            value={startDate}
            onChange={(e) => {
              setPage(1);
              setStartDate(e.target.value);
            }}
            className="soc-input mt-1 text-xs"
          />
        </div>
      </div>

      {/* Category Breakdown + Error Rates */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="soc-card p-5 lg:col-span-2">
          <h2 className="mb-3 text-sm font-semibold text-slate-100">
            Category Frequency Breakdown
          </h2>
          {!distribution || distribution.categories.length === 0 ? (
            <EmptyState
              title="No categorized flows found"
              description="Adjust filters or analyze traffic flows to inspect category distribution."
            />
          ) : (
            <div className="space-y-3">
              {distribution.categories.map((cat) => (
                <div key={cat.category} className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="font-mono font-semibold text-slate-200">{cat.category}</span>
                    <span className="font-mono text-slate-400">
                      {cat.count} ({cat.percentage.toFixed(1)}%) · avg conf{" "}
                      {(cat.avg_confidence * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className={`h-full ${
                        cat.category === "BENIGN" ? "bg-emerald-500" : "bg-red-500"
                      }`}
                      style={{ width: `${Math.min(100, cat.percentage)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="soc-card p-5">
          <h2 className="text-sm font-semibold text-slate-100">
            Model Error Rates (Held-Out Test)
          </h2>
          {!evalMetrics ? (
            <p className="mt-4 text-xs text-slate-400">
              False positive and false negative metrics will appear once a trained model is loaded.
            </p>
          ) : (
            <dl className="mt-4 space-y-3 text-xs">
              <div className="flex justify-between border-b border-slate-800 pb-2">
                <dt className="text-slate-400">False Positive Rate (FPR)</dt>
                <dd className="font-mono font-semibold text-amber-300">
                  {(evalMetrics.false_positive_rate * 100).toFixed(2)}%
                </dd>
              </div>
              <div className="flex justify-between border-b border-slate-800 pb-2">
                <dt className="text-slate-400">False Negative Rate (FNR)</dt>
                <dd className="font-mono font-semibold text-red-300">
                  {(evalMetrics.false_negative_rate * 100).toFixed(2)}%
                </dd>
              </div>
              <div className="flex justify-between border-b border-slate-800 pb-2">
                <dt className="text-slate-400">Recall (Detection Coverage)</dt>
                <dd className="font-mono font-semibold text-emerald-300">
                  {(evalMetrics.recall * 100).toFixed(2)}%
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-400">Macro F1</dt>
                <dd className="font-mono font-semibold text-cyan-300">
                  {(evalMetrics.macro_f1 * 100).toFixed(2)}%
                </dd>
              </div>
            </dl>
          )}
        </div>
      </div>

      {/* History Table */}
      <div className="soc-card p-5">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-100">
            Threat & Flow Audit Log ({history?.total ?? 0} total)
          </h2>
          <div className="flex items-center gap-2 text-xs">
            <button
              type="button"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="soc-btn-secondary px-2.5 py-1 text-xs"
            >
              Prev
            </button>
            <span className="font-mono text-slate-400">
              Page {history?.page || 1} / {history?.total_pages || 1}
            </span>
            <button
              type="button"
              disabled={!history || page >= history.total_pages}
              onClick={() => setPage((p) => p + 1)}
              className="soc-btn-secondary px-2.5 py-1 text-xs"
            >
              Next
            </button>
          </div>
        </div>

        {!history || history.items.length === 0 ? (
          <EmptyState
            title="No matching records"
            description="No predictions match your current search or filter criteria."
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="pb-2 pr-3">ID</th>
                  <th className="pb-2 pr-3">Timestamp</th>
                  <th className="pb-2 pr-3">Label</th>
                  <th className="pb-2 pr-3">Risk</th>
                  <th className="pb-2 pr-3">Confidence</th>
                  <th className="pb-2 pr-3">Mode</th>
                  <th className="pb-2">Source</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {history.items.map((row) => (
                  <tr key={row.id} className="hover:bg-slate-900/50">
                    <td className="py-2 pr-3 font-mono text-[11px] text-slate-400">
                      {row.id.slice(0, 8)}...
                    </td>
                    <td className="py-2 pr-3 font-mono text-[11px] text-slate-400">
                      {new Date(row.created_at).toLocaleString()}
                    </td>
                    <td className="py-2 pr-3 font-mono font-semibold text-slate-200">
                      {row.predicted_label}
                    </td>
                    <td className="py-2 pr-3">
                      <RiskBadge risk={row.risk_level} />
                    </td>
                    <td className="py-2 pr-3 font-mono text-slate-300">
                      {(row.confidence * 100).toFixed(1)}%
                    </td>
                    <td className="py-2 pr-3 font-mono text-slate-400">{row.prediction_mode}</td>
                    <td className="py-2 font-mono text-slate-400">{row.source}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
