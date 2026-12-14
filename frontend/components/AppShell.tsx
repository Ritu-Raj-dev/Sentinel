"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  BarChart3,
  BrainCircuit,
  FileSpreadsheet,
  LayoutDashboard,
  Menu,
  SearchCode,
  Settings,
  ShieldCheck,
  X,
} from "lucide-react";

import { sentinelApi } from "@/lib/api";
import type { HealthResponse } from "@/types/api";
import { DemoModeBanner } from "@/components/StateFeedback";

const NAV_ITEMS = [
  { href: "/", label: "Overview", icon: LayoutDashboard },
  { href: "/analyze", label: "Flow Analysis", icon: SearchCode },
  { href: "/batch", label: "Batch CSV", icon: FileSpreadsheet },
  { href: "/threats", label: "Threat Intel", icon: Activity },
  { href: "/models", label: "Model Metrics", icon: BarChart3 },
  { href: "/explainability", label: "Explainability", icon: BrainCircuit },
  { href: "/settings", label: "System & About", icon: Settings },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthOffline, setHealthOffline] = useState(false);

  useEffect(() => {
    let mounted = true;
    sentinelApi
      .getHealth()
      .then((res) => {
        if (mounted) {
          setHealth(res);
          setHealthOffline(false);
        }
      })
      .catch(() => {
        if (mounted) setHealthOffline(true);
      });
    return () => {
      mounted = false;
    };
  }, [pathname]);

  const statusColor = healthOffline
    ? "bg-red-500"
    : health?.status === "healthy"
      ? "bg-emerald-400"
      : "bg-amber-400";

  const statusText = healthOffline
    ? "API Offline"
    : health?.status === "healthy"
      ? "Engine Online"
      : health
        ? "Degraded (Model Missing)"
        : "Connecting...";

  return (
    <div className="flex min-h-screen flex-col lg:flex-row">
      {/* Mobile Header */}
      <header className="flex items-center justify-between border-b border-slate-800 bg-[#0a0f1d] px-4 py-3 lg:hidden">
        <Link href="/" className="flex items-center gap-2.5">
          <ShieldCheck className="h-6 w-6 text-cyan-400" />
          <span className="font-mono text-base font-bold tracking-wider text-slate-100">
            SENTINEL
          </span>
        </Link>
        <button
          type="button"
          aria-label="Toggle navigation menu"
          onClick={() => setMobileOpen((prev) => !prev)}
          className="rounded border border-slate-700 p-1.5 text-slate-300"
        >
          {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
        </button>
      </header>

      {/* Sidebar */}
      <aside
        className={`${
          mobileOpen ? "block" : "hidden"
        } w-full shrink-0 border-b border-slate-800 bg-[#0a0f1d] lg:block lg:w-64 lg:border-b-0 lg:border-r`}
      >
        <div className="flex h-full flex-col justify-between p-4">
          <div>
            <Link href="/" className="mb-6 hidden items-center gap-3 px-2 pt-1 lg:flex">
              <div className="flex h-9 w-9 items-center justify-center rounded-md border border-cyan-500/30 bg-cyan-500/10">
                <ShieldCheck className="h-5 w-5 text-cyan-400" />
              </div>
              <div>
                <p className="font-mono text-sm font-bold tracking-widest text-slate-100">
                  SENTINEL
                </p>
                <p className="text-[11px] text-slate-400">Explainable NIDS Console</p>
              </div>
            </Link>

            <nav aria-label="Main Navigation" className="space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = pathname === item.href;
                return (
                  <Link
                    key={item.href}
                    href={item.href}
                    onClick={() => setMobileOpen(false)}
                    className={`flex items-center gap-3 rounded-md px-3 py-2.5 text-sm font-medium transition ${
                      active
                        ? "border border-cyan-500/30 bg-cyan-500/10 text-cyan-300"
                        : "border border-transparent text-slate-400 hover:bg-slate-900 hover:text-slate-100"
                    }`}
                  >
                    <Icon className="h-4 w-4 shrink-0" />
                    <span>{item.label}</span>
                  </Link>
                );
              })}
            </nav>
          </div>

          <div className="mt-6 rounded-md border border-slate-800 bg-[#070b14] p-3 text-xs">
            <div className="flex items-center gap-2">
              <span className={`h-2 w-2 rounded-full ${statusColor}`} />
              <span className="font-medium text-slate-200">{statusText}</span>
            </div>
            <p className="mt-1.5 font-mono text-[11px] text-slate-400">
              Modes:{" "}
              {health?.available_modes?.length ? health.available_modes.join(", ") : "none"}
            </p>
            <p className="mt-0.5 font-mono text-[11px] text-slate-500">
              DB: {health?.database_healthy ? "connected" : healthOffline ? "unreachable" : "error"}
            </p>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 overflow-x-hidden p-4 sm:p-6 lg:p-8">
        <div className="mx-auto max-w-7xl space-y-5">
          {health?.is_synthetic_demo && <DemoModeBanner isSyntheticDemo={true} />}
          {children}
        </div>
      </main>
    </div>
  );
}
