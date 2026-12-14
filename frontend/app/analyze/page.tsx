"use client";

import React, { useEffect, useState } from "react";
import { BrainCircuit, CheckCircle2, Play, RotateCcw, ShieldAlert } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { ErrorBanner, LoadingState, RiskBadge } from "@/components/StateFeedback";
import { sentinelApi } from "@/lib/api";
import type {
  ExplanationPayload,
  FeatureSchemaItem,
  ModelsSummaryResponse,
  PredictionMode,
  SinglePredictionResponse,
} from "@/types/api";

const PRESET_PROFILES: Record<string, { label: string; overrides: Record<string, number> }> = {
  benign_https: {
    label: "Typical HTTPS Flow",
    overrides: {
      destination_port: 443,
      flow_duration: 14500,
      total_fwd_packets: 10,
      total_backward_packets: 9,
      total_length_of_fwd_packets: 1200,
      total_length_of_bwd_packets: 3600,
      syn_flag_count: 1,
      rst_flag_count: 0,
      psh_flag_count: 3,
      ack_flag_count: 8,
    },
  },
  dos_hulk: {
    label: "High-Rate DoS Pattern",
    overrides: {
      destination_port: 80,
      flow_duration: 98000,
      total_fwd_packets: 42,
      total_backward_packets: 2,
      total_length_of_fwd_packets: 22000,
      total_length_of_bwd_packets: 180,
      fwd_packet_length_max: 1460,
      fwd_packet_length_mean: 523.8,
      bwd_packet_length_max: 90,
      bwd_packet_length_mean: 90,
      syn_flag_count: 2,
      rst_flag_count: 1,
      psh_flag_count: 10,
      ack_flag_count: 18,
    },
  },
  port_scan: {
    label: "Port Scan Probe",
    overrides: {
      destination_port: 22445,
      flow_duration: 420,
      total_fwd_packets: 1,
      total_backward_packets: 1,
      total_length_of_fwd_packets: 48,
      total_length_of_bwd_packets: 40,
      fwd_packet_length_max: 48,
      fwd_packet_length_mean: 48,
      bwd_packet_length_max: 40,
      bwd_packet_length_mean: 40,
      syn_flag_count: 1,
      rst_flag_count: 1,
      psh_flag_count: 0,
      ack_flag_count: 0,
      init_win_bytes_forward: 1024,
    },
  },
};

export default function ManualFlowAnalysisPage() {
  const [modelsInfo, setModelsInfo] = useState<ModelsSummaryResponse | null>(null);
  const [mode, setMode] = useState<PredictionMode>("binary");
  const [formValues, setFormValues] = useState<Record<string, string>>({});
  const [validationError, setValidationError] = useState<string | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);
  const [loadingSchema, setLoadingSchema] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [explaining, setExplaining] = useState(false);
  const [result, setResult] = useState<SinglePredictionResponse | null>(null);
  const [explanation, setExplanation] = useState<ExplanationPayload | null>(null);

  const loadSchema = async () => {
    setLoadingSchema(true);
    setApiError(null);
    try {
      const info = await sentinelApi.getModels();
      setModelsInfo(info);
      const initialMode = (info.available_modes.includes("binary")
        ? "binary"
        : info.available_modes[0] || "binary") as PredictionMode;
      setMode(initialMode);
      const schema = info.models[initialMode]?.feature_schema || [];
      const defaults: Record<string, string> = {};
      schema.forEach((f) => {
        defaults[f.name] = String(f.default_value);
      });
      setFormValues(defaults);
    } catch (err) {
      setApiError(err instanceof Error ? err.message : "Unable to load model schema.");
    } finally {
      setLoadingSchema(false);
    }
  };

  useEffect(() => {
    loadSchema();
  }, []);

  const activeSchema: FeatureSchemaItem[] = modelsInfo?.models[mode]?.feature_schema || [];

  const handleApplyPreset = (presetKey: string) => {
    const preset = PRESET_PROFILES[presetKey];
    if (!preset) return;
    const next: Record<string, string> = { ...formValues };
    activeSchema.forEach((f) => {
      if (f.name in preset.overrides) {
        next[f.name] = String(preset.overrides[f.name]);
      }
    });
    setFormValues(next);
    setValidationError(null);
  };

  const handleResetDefaults = () => {
    const defaults: Record<string, string> = {};
    activeSchema.forEach((f) => {
      defaults[f.name] = String(f.default_value);
    });
    setFormValues(defaults);
    setValidationError(null);
  };

  const parseNumericFeatures = (): Record<string, number> | null => {
    if (activeSchema.length === 0) {
      setValidationError("No model feature schema is loaded.");
      return null;
    }
    const parsed: Record<string, number> = {};
    for (const field of activeSchema) {
      const raw = formValues[field.name];
      if (raw === undefined || raw.trim() === "") {
        setValidationError(`Feature "${field.label}" is required.`);
        return null;
      }
      const num = Number(raw);
      if (!Number.isFinite(num)) {
        setValidationError(`Feature "${field.label}" must be a valid finite number.`);
        return null;
      }
      parsed[field.name] = num;
    }
    setValidationError(null);
    return parsed;
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const numericFeatures = parseNumericFeatures();
    if (!numericFeatures) return;

    setSubmitting(true);
    setApiError(null);
    setExplanation(null);
    try {
      const prediction = await sentinelApi.predictSingle({
        features: numericFeatures,
        mode,
        include_explanation: false,
      });
      setResult(prediction);
    } catch (err) {
      setApiError(err instanceof Error ? err.message : "Prediction request failed.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleExplain = async () => {
    if (!result) return;
    setExplaining(true);
    setApiError(null);
    try {
      const exp = await sentinelApi.explainPrediction(result.id);
      setExplanation(exp);
    } catch (err) {
      setApiError(err instanceof Error ? err.message : "Failed to compute explanation.");
    } finally {
      setExplaining(false);
    }
  };

  if (loadingSchema) return <LoadingState label="Loading flow feature schema..." />;

  const probData = result
    ? Object.entries(result.class_probabilities).map(([name, prob]) => ({
        name,
        probability: Number((prob * 100).toFixed(2)),
      }))
    : [];

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-100">
            Manual Flow Analysis
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Inspect an individual network flow record against the trained ML classifier and run
            on-demand SHAP feature attribution.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <label htmlFor="mode-select" className="text-xs font-medium text-slate-400">
            Mode:
          </label>
          <select
            id="mode-select"
            value={mode}
            onChange={(e) => setMode(e.target.value as PredictionMode)}
            className="soc-input w-40 py-1.5 text-xs"
          >
            {(modelsInfo?.available_modes?.length ? modelsInfo.available_modes : ["binary"]).map(
              (m) => (
                <option key={m} value={m}>
                  {m === "binary" ? "Binary (Default)" : "Multiclass"}
                </option>
              )
            )}
          </select>
        </div>
      </div>

      {apiError && <ErrorBanner message={apiError} onRetry={loadSchema} />}
      {validationError && (
        <ErrorBanner title="Input Validation Error" message={validationError} />
      )}

      {!activeSchema.length ? (
        <ErrorBanner
          title="No Trained Model Loaded"
          message="The backend does not have a trained model artifact loaded. Run the training pipeline first."
        />
      ) : (
        <div className="grid grid-cols-1 gap-6 xl:grid-cols-3">
          {/* Feature Form */}
          <form onSubmit={handleSubmit} className="soc-card space-y-4 p-5 xl:col-span-2">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                Flow Feature Vector ({activeSchema.length} features)
              </span>
              <div className="flex flex-wrap gap-2">
                {Object.entries(PRESET_PROFILES).map(([key, preset]) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => handleApplyPreset(key)}
                    className="rounded border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-slate-300 hover:border-cyan-500/50 hover:text-cyan-300"
                  >
                    {preset.label}
                  </button>
                ))}
                <button
                  type="button"
                  onClick={handleResetDefaults}
                  className="inline-flex items-center gap-1 rounded border border-slate-700 px-2.5 py-1 text-[11px] text-slate-400 hover:text-slate-200"
                >
                  <RotateCcw className="h-3 w-3" />
                  Defaults
                </button>
              </div>
            </div>

            <div className="grid max-h-[540px] grid-cols-1 gap-3.5 overflow-y-auto pr-1 sm:grid-cols-2">
              {activeSchema.map((field) => (
                <div key={field.name} className="rounded-md border border-slate-800/80 bg-[#070b14] p-3">
                  <div className="flex items-center justify-between gap-2">
                    <label
                      htmlFor={`feat-${field.name}`}
                      className="text-xs font-semibold text-slate-200"
                    >
                      {field.label}
                    </label>
                    <span className="font-mono text-[10px] text-slate-500">{field.unit}</span>
                  </div>
                  <p className="mt-0.5 line-clamp-2 text-[11px] text-slate-400">
                    {field.description}
                  </p>
                  <input
                    id={`feat-${field.name}`}
                    type="number"
                    step="any"
                    value={formValues[field.name] ?? ""}
                    onChange={(e) =>
                      setFormValues((prev) => ({ ...prev, [field.name]: e.target.value }))
                    }
                    className="soc-input mt-2 font-mono text-xs"
                  />
                </div>
              ))}
            </div>

            <div className="flex justify-end pt-2">
              <button type="submit" disabled={submitting} className="soc-btn-primary">
                <Play className="h-4 w-4" />
                {submitting ? "Analyzing Flow..." : "Predict Flow"}
              </button>
            </div>
          </form>

          {/* Prediction Result & Explanation */}
          <div className="space-y-5">
            <div className="soc-card p-5">
              <h2 className="text-sm font-semibold text-slate-100">Classification Result</h2>
              {!result ? (
                <p className="mt-4 text-xs text-slate-400">
                  Submit a flow feature vector to view predicted class, confidence score, risk
                  rating, and class probabilities.
                </p>
              ) : (
                <div className="mt-4 space-y-4">
                  <div
                    className={`flex items-center justify-between rounded-md border p-3.5 ${
                      result.is_attack
                        ? "border-red-500/40 bg-red-950/30"
                        : "border-emerald-500/40 bg-emerald-950/30"
                    }`}
                  >
                    <div className="flex items-center gap-2.5">
                      {result.is_attack ? (
                        <ShieldAlert className="h-6 w-6 text-red-400" />
                      ) : (
                        <CheckCircle2 className="h-6 w-6 text-emerald-400" />
                      )}
                      <div>
                        <p className="font-mono text-lg font-bold text-slate-100">
                          {result.predicted_label}
                        </p>
                        <p className="text-[11px] text-slate-400">
                          Confidence: {(result.confidence * 100).toFixed(2)}%
                        </p>
                      </div>
                    </div>
                    <RiskBadge risk={result.risk_level} />
                  </div>

                  <div>
                    <p className="mb-2 text-xs font-medium text-slate-300">
                      Class Probability Distribution (%)
                    </p>
                    <div className="h-44 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={probData} layout="vertical">
                          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                          <XAxis type="number" domain={[0, 100]} stroke="#94a3b8" fontSize={10} />
                          <YAxis
                            dataKey="name"
                            type="category"
                            width={88}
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
                          <Bar dataKey="probability" radius={[0, 4, 4, 0]}>
                            {probData.map((entry) => (
                              <Cell
                                key={entry.name}
                                fill={entry.name === "BENIGN" ? "#10b981" : "#ef4444"}
                              />
                            ))}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  <button
                    type="button"
                    onClick={handleExplain}
                    disabled={explaining}
                    className="soc-btn-secondary w-full text-xs"
                  >
                    <BrainCircuit className="h-4 w-4 text-cyan-400" />
                    {explaining ? "Computing SHAP Attributions..." : "Explain Prediction"}
                  </button>
                </div>
              )}
            </div>

            {explanation && (
              <div className="soc-card p-5">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-semibold text-slate-100">
                    {explanation.is_shap ? "SHAP Feature Attribution" : "Feature Importance Fallback"}
                  </h3>
                  <span className="rounded border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 font-mono text-[10px] text-cyan-300">
                    {explanation.explainer_type}
                  </span>
                </div>
                <p className="mt-2 text-xs text-slate-300">{explanation.summary}</p>
                <div className="mt-3 space-y-2">
                  {explanation.contributions.slice(0, 6).map((c) => (
                    <div
                      key={c.feature}
                      className="flex items-center justify-between rounded border border-slate-800 bg-[#070b14] px-2.5 py-1.5 text-xs"
                    >
                      <div>
                        <p className="font-mono text-slate-200">{c.feature}</p>
                        <p className="text-[10px] text-slate-500">val: {c.feature_value}</p>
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
                <p className="mt-3 text-[11px] text-slate-500">{explanation.disclaimer}</p>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
