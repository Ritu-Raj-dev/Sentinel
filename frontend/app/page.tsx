"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  Activity,
  AlertOctagon,
  ArrowUpRight,
  Database,
  ShieldCheck,
  ShieldX,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import {
  EmptyState,
  ErrorBanner,
  LoadingState,
  RiskBadge,
} from "@/components/StateFeedback";
import { sentinelApi } from "@/lib/api";
import type {
  AnalyticsOverviewResponse,
  AnalyticsTrendsResponse,
  HealthResponse,
} from "@/types/api";

const BAR_COLORS = ["#22d3ee", "#ef4444", "#f59e0b", "#10b981", "#8b5cf6", "#ec4899"];

export default function OverviewDashboardPage() {
  const [overview, setOverview] = useState<AnalyticsOverviewResponse | null>(null);
  const [trends, setTrends] = useState<AnalyticsTrendsResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [ov, tr, hl] = await Promise.all([
        sentinelApi.getAnalyticsOverview(),
        sentinelApi.getAnalyticsTrends(),
        sentinelApi.getHealth(),
      ]);
      setOverview(ov);
      setTrends(tr);
      setHealth(hl);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load dashboard telemetry.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  if (loading) return <LoadingState label="Fetching SOC overview telemetry..." />;
  if (error) return <ErrorBanner message={error} onRetry={loadData} />;
  if (!overview) return null;

  const distributionData = Object.entries(overview.threat_distribution).map(([name, count]) => ({
    name,
    count,
  }));

  const sourceLabel =
    overview.data_source_mode === "synthetic_demo"
      ? "Synthetic Demo Model"
      : overview.data_source_mode === "trained_cic_ids2017"
        ? "Trained CIC-IDS2017 Model"
        : "Model Unavailable";

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-100">
            Threat Operations Overview
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Telemetry aggregated strictly from persisted flow analyses in the SENTINEL database.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 font-mono text-xs text-slate-300">
            <Database className="h-3.5 w-3.5 text-cyan-400" />
            {sourceLabel}
          </span>
          <Link href="/analyze" className="soc-btn-primary text-xs">
            Analyze Flow
            <ArrowUpRight className="h-3.5 w-3.5" />
          </Link>
        </div>
      </div>

      {/* KPI Grid */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="soc-card p-5">
          <div className="flex items-center justify-between text-xs font-medium text-slate-400">
            <span>TOTAL ANALYZED FLOWS</span>
            <Activity className="h-4 w-4 text-cyan-400" />
          </div>
          <p className="mt-2 font-mono text-3xl font-bold text-slate-100">
            {overview.total_analyzed.toLocaleString()}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Avg confidence: {(overview.avg_confidence * 100).toFixed(1)}%
          </p>
        </div>

        <div className="soc-card p-5">
          <div className="flex items-center justify-between text-xs font-medium text-slate-400">
            <span>MALICIOUS FLOWS</span>
            <ShieldX className="h-4 w-4 text-red-400" />
          </div>
          <p className="mt-2 font-mono text-3xl font-bold text-red-400">
            {overview.malicious_count.toLocaleString()}
          </p>
          <p className="mt-1 text-xs text-slate-500">Flagged intrusion events</p>
        </div>

        <div className="soc-card p-5">
          <div className="flex items-center justify-between text-xs font-medium text-slate-400">
            <span>BENIGN FLOWS</span>
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
          </div>
          <p className="mt-2 font-mono text-3xl font-bold text-emerald-400">
            {overview.benign_count.toLocaleString()}
          </p>
          <p className="mt-1 text-xs text-slate-500">Verified normal traffic</p>
        </div>

        <div className="soc-card p-5">
          <div className="flex items-center justify-between text-xs font-medium text-slate-400">
            <span>DETECTION RATE</span>
            <AlertOctagon className="h-4 w-4 text-amber-400" />
          </div>
          <p className="mt-2 font-mono text-3xl font-bold text-slate-100">
            {overview.detection_rate.toFixed(1)}%
          </p>
          <p className="mt-1 font-mono text-[11px] text-slate-400">
            Model: {overview.active_model_version || "Not Loaded"}
          </p>
        </div>
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="soc-card p-5">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-100">Threat Category Distribution</h2>
            <span className="font-mono text-xs text-slate-400">
              {distributionData.length} classes
            </span>
          </div>
          {distributionData.length === 0 ? (
            <EmptyState
              title="No analyzed flows yet"
              description="Run a single flow prediction or upload a CSV in Batch Analysis to populate threat distribution metrics."
            />
          ) : (
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={distributionData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
                  <YAxis stroke="#94a3b8" fontSize={11} allowDecimals={false} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0d1322",
                      borderColor: "#334155",
                      fontSize: "12px",
                    }}
                  />
                  <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                    {distributionData.map((entry, idx) => (
                      <Cell
                        key={entry.name}
                        fill={
                          entry.name === "BENIGN"
                            ? "#10b981"
                            : BAR_COLORS[(idx + 1) % BAR_COLORS.length]
                        }
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="soc-card p-5">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-100">Flow Activity Timeline</h2>
            <span className="font-mono text-xs text-slate-400">
              {trends?.granularity || "unavailable"}
            </span>
          </div>
          {!trends?.available || trends.points.length === 0 ? (
            <EmptyState
              title="Time-Series Data Unavailable"
              description={
                trends?.reason ||
                "Submit flow records or timestamped CSVs to observe malicious vs benign activity over time."
              }
            />
          ) : (
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={trends.points}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="bucket" stroke="#94a3b8" fontSize={10} />
                  <YAxis stroke="#94a3b8" fontSize={11} allowDecimals={false} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0d1322",
                      borderColor: "#334155",
                      fontSize: "12px",
                    }}
                  />
                  <Area
                    type="monotone"
                    dataKey="benign"
                    stackId="1"
                    stroke="#10b981"
                    fill="#10b981"
                    fillOpacity={0.25}
                  />
                  <Area
                    type="monotone"
                    dataKey="malicious"
                    stackId="1"
                    stroke="#ef4444"
                    fill="#ef4444"
                    fillOpacity={0.35}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {/* Model Health & Recent Detections */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="soc-card p-5">
          <h2 className="text-sm font-semibold text-slate-100">Engine & Model Health</h2>
          <dl className="mt-4 space-y-3 text-xs">
            <div className="flex justify-between border-b border-slate-800 pb-2">
              <dt className="text-slate-400">API Status</dt>
              <dd className="font-mono text-emerald-400">{health?.status || "unknown"}</dd>
            </div>
            <div className="flex justify-between border-b border-slate-800 pb-2">
              <dt className="text-slate-400">Database</dt>
              <dd className="font-mono text-slate-200">
                {health?.database_healthy ? "Healthy" : "Disconnected"}
              </dd>
            </div>
            <div className="flex justify-between border-b border-slate-800 pb-2">
              <dt className="text-slate-400">Loaded Modes</dt>
              <dd className="font-mono text-cyan-300">
                {health?.available_modes?.join(", ") || "None"}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-400">Active Artifact</dt>
              <dd className="font-mono text-slate-300">
                {overview.active_model_version || "Unavailable"}
              </dd>
            </div>
          </dl>
        </div>

        <div className="soc-card p-5 lg:col-span-2">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-100">Recent Flow Detections</h2>
            <Link href="/threats" className="text-xs font-medium text-cyan-400 hover:underline">
              View All History
            </Link>
          </div>
          {overview.recent_detections.length === 0 ? (
            <EmptyState
              title="No detections recorded"
              description="Analyze a single network flow or batch CSV to see classified detections here."
              action={
                <Link href="/analyze" className="soc-btn-primary text-xs">
                  Go to Flow Analysis
                </Link>
              }
            />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="pb-2 pr-3 font-medium">Label</th>
                    <th className="pb-2 pr-3 font-medium">Risk</th>
                    <th className="pb-2 pr-3 font-medium">Confidence</th>
                    <th className="pb-2 pr-3 font-medium">Mode</th>
                    <th className="pb-2 font-medium">Source</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {overview.recent_detections.map((item) => (
                    <tr key={item.id} className="hover:bg-slate-900/50">
                      <td className="py-2.5 pr-3 font-mono font-semibold text-slate-200">
                        {item.predicted_label}
                      </td>
                      <td className="py-2.5 pr-3">
                        <RiskBadge risk={item.risk_level} />
                      </td>
                      <td className="py-2.5 pr-3 font-mono text-slate-300">
                        {(item.confidence * 100).toFixed(1)}%
                      </td>
                      <td className="py-2.5 pr-3 font-mono text-slate-400">
                        {item.prediction_mode}
                      </td>
                      <td className="py-2.5 font-mono text-slate-400">{item.source}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
