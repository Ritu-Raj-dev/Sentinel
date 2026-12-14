import React from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import OverviewDashboardPage from "@/app/page";
import ManualFlowAnalysisPage from "@/app/analyze/page";
import BatchAnalysisPage from "@/app/batch/page";
import { AppShell } from "@/components/AppShell";
import { sentinelApi } from "@/lib/api";

vi.mock("next/navigation", () => ({
  usePathname: () => "/",
}));

vi.mock("recharts", async () => {
  const actual = await vi.importActual<typeof import("recharts")>("recharts");
  return {
    ...actual,
    ResponsiveContainer: ({ children }: { children: React.ReactNode }) => (
      <div style={{ width: 500, height: 300 }}>{children}</div>
    ),
  };
});

describe("SENTINEL Frontend", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders dashboard telemetry from backend and handles loading state", async () => {
    vi.spyOn(sentinelApi, "getAnalyticsOverview").mockResolvedValue({
      total_analyzed: 42,
      benign_count: 30,
      malicious_count: 12,
      detection_rate: 28.57,
      avg_confidence: 0.94,
      threat_distribution: { BENIGN: 30, ATTACK: 12 },
      risk_distribution: { NONE: 30, HIGH: 12 },
      recent_detections: [],
      model_available: true,
      active_model_version: "binary-random_forest-test",
      data_source_mode: "synthetic_demo",
    });
    vi.spyOn(sentinelApi, "getAnalyticsTrends").mockResolvedValue({
      available: false,
      reason: "No timestamps",
      points: [],
    });
    vi.spyOn(sentinelApi, "getHealth").mockResolvedValue({
      status: "healthy",
      api_version: "1.0.0",
      app_name: "SENTINEL",
      database_healthy: true,
      model_available: true,
      available_modes: ["binary"],
      is_synthetic_demo: true,
      timestamp: "2026-12-14T12:00:00Z",
    });

    render(<OverviewDashboardPage />);
    expect(screen.getByText(/Fetching SOC overview telemetry/i)).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText("Threat Operations Overview")).toBeInTheDocument();
    });
    expect(screen.getByText("42")).toBeInTheDocument();
    expect(screen.getByText("28.6%")).toBeInTheDocument();
  });

  it("displays explicit connection error when backend is unreachable", async () => {
    vi.spyOn(sentinelApi, "getAnalyticsOverview").mockRejectedValue(
      new Error("Unable to reach SENTINEL API")
    );
    vi.spyOn(sentinelApi, "getAnalyticsTrends").mockRejectedValue(new Error("Offline"));
    vi.spyOn(sentinelApi, "getHealth").mockRejectedValue(new Error("Offline"));

    render(<OverviewDashboardPage />);
    await waitFor(() => {
      expect(screen.getByRole("alert")).toBeInTheDocument();
    });
    expect(screen.getByText(/Unable to reach SENTINEL API/i)).toBeInTheDocument();
  });

  it("renders navigation links in AppShell", async () => {
    vi.spyOn(sentinelApi, "getHealth").mockResolvedValue({
      status: "healthy",
      api_version: "1.0.0",
      app_name: "SENTINEL",
      database_healthy: true,
      model_available: true,
      available_modes: ["binary"],
      is_synthetic_demo: false,
      timestamp: "2026-12-14T12:00:00Z",
    });

    render(
      <AppShell>
        <div>Content</div>
      </AppShell>
    );
    expect(screen.getByRole("link", { name: /Overview/i })).toHaveAttribute("href", "/");
    expect(screen.getByRole("link", { name: /Flow Analysis/i })).toHaveAttribute("href", "/analyze");
    expect(screen.getByRole("link", { name: /Batch CSV/i })).toHaveAttribute("href", "/batch");
    expect(screen.getByRole("link", { name: /Explainability/i })).toHaveAttribute(
      "href",
      "/explainability"
    );
  });

  it("validates required numeric inputs on the Flow Analysis form", async () => {
    vi.spyOn(sentinelApi, "getModels").mockResolvedValue({
      default_mode: "binary",
      available_modes: ["binary"],
      is_synthetic_demo: true,
      models: {
        binary: {
          model_version: "test-v1",
          selected_model: "random_forest",
          mode: "binary",
          trained_at: "2026-12-14T12:00:00Z",
          random_state: 42,
          is_synthetic_demo: true,
          dataset_fingerprint: "abc",
          dataset_sources: ["demo.csv"],
          dataset_rows_cleaned: 100,
          deduplicated_rows_removed: 0,
          split_strategy: "stratified",
          split_sizes: { train: 60, validation: 20, test: 20 },
          class_names: ["BENIGN", "ATTACK"],
          feature_count: 1,
          feature_schema: [
            {
              name: "destination_port",
              label: "Destination Port",
              description: "Target port",
              unit: "port",
              dtype: "float64",
              default_value: 443,
              train_min: 1,
              train_max: 65535,
            },
          ],
          selection_criterion: "macro_f1",
          validation_comparison: [],
          test_evaluation: {
            accuracy: 1,
            precision: 1,
            recall: 1,
            f1_score: 1,
            macro_f1: 1,
            weighted_f1: 1,
            false_positive_rate: 0,
            false_negative_rate: 0,
            selection_score: 1,
            confusion_matrix: [
              [10, 0],
              [0, 10],
            ],
            class_names: ["BENIGN", "ATTACK"],
            per_class: {},
          },
          figures: {},
        },
      },
    });

    render(<ManualFlowAnalysisPage />);
    await waitFor(() => {
      expect(screen.getByLabelText("Destination Port")).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText("Destination Port"), { target: { value: "" } });
    fireEvent.click(screen.getByRole("button", { name: /Predict Flow/i }));

    await waitFor(() => {
      expect(screen.getByText(/Input Validation Error/i)).toBeInTheDocument();
    });
  });

  it("rejects non-CSV files in Batch Analysis upload validation", () => {
    render(<BatchAnalysisPage />);
    const fileInput = screen.getByLabelText(/Upload CSV file/i) as HTMLInputElement;
    const invalidFile = new File(["hello"], "malware.exe", { type: "application/octet-stream" });

    fireEvent.change(fileInput, { target: { files: [invalidFile] } });
    expect(screen.getByText(/Invalid file type/i)).toBeInTheDocument();
  });
});
