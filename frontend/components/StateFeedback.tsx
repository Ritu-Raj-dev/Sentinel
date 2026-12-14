"use client";

import React from "react";
import { AlertTriangle, Loader2, RefreshCw, ShieldAlert } from "lucide-react";

export function LoadingState({ label = "Loading telemetry..." }: { label?: string }) {
  return (
    <div className="soc-card flex flex-col items-center justify-center gap-3 p-10 text-slate-400">
      <Loader2 className="h-7 w-7 animate-spin text-cyan-400" />
      <p className="text-sm font-medium">{label}</p>
    </div>
  );
}

export function ErrorBanner({
  title = "Backend Connection Error",
  message,
  onRetry,
}: {
  title?: string;
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div
      role="alert"
      className="rounded-lg border border-red-500/40 bg-red-950/30 p-4 text-red-200"
    >
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-start gap-3">
          <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-red-400" />
          <div>
            <h3 className="text-sm font-semibold text-red-100">{title}</h3>
            <p className="mt-1 text-xs text-red-200/90">{message}</p>
          </div>
        </div>
        {onRetry && (
          <button type="button" onClick={onRetry} className="soc-btn-secondary shrink-0 text-xs">
            <RefreshCw className="h-3.5 w-3.5" />
            Retry
          </button>
        )}
      </div>
    </div>
  );
}

export function DemoModeBanner({ isSyntheticDemo }: { isSyntheticDemo: boolean }) {
  if (!isSyntheticDemo) return null;
  return (
    <div className="flex items-center gap-2.5 rounded-md border border-amber-500/40 bg-amber-950/30 px-3.5 py-2 text-xs text-amber-200">
      <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
      <span>
        <strong>Demonstration Mode Active:</strong> Current model was trained on synthetic
        demonstration flows for API/UI verification. Do not treat demonstration metrics as real
        CIC-IDS2017 research results.
      </span>
    </div>
  );
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="soc-card flex flex-col items-center justify-center gap-2 p-10 text-center">
      <p className="text-sm font-semibold text-slate-200">{title}</p>
      <p className="max-w-md text-xs text-slate-400">{description}</p>
      {action && <div className="mt-2">{action}</div>}
    </div>
  );
}

export function RiskBadge({ risk }: { risk: string }) {
  const upper = (risk || "NONE").toUpperCase();
  const styles: Record<string, string> = {
    CRITICAL: "border-red-500/50 bg-red-500/15 text-red-300",
    HIGH: "border-orange-500/50 bg-orange-500/15 text-orange-300",
    MEDIUM: "border-amber-500/50 bg-amber-500/15 text-amber-300",
    LOW: "border-cyan-500/40 bg-cyan-500/10 text-cyan-300",
    NONE: "border-emerald-500/40 bg-emerald-500/10 text-emerald-300",
  };
  return (
    <span
      className={`inline-flex items-center rounded border px-2 py-0.5 font-mono text-[11px] font-semibold ${
        styles[upper] || "border-slate-700 bg-slate-800 text-slate-300"
      }`}
    >
      {upper}
    </span>
  );
}
