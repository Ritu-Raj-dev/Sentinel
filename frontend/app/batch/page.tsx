"use client";

import React, { useRef, useState } from "react";
import { Download, FileSpreadsheet, UploadCloud } from "lucide-react";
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

import { ErrorBanner, RiskBadge } from "@/components/StateFeedback";
import { sentinelApi } from "@/lib/api";
import type { BatchPredictionResponse, PredictionMode } from "@/types/api";

const MAX_MB = 25;

export default function BatchAnalysisPage() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [mode, setMode] = useState<PredictionMode>("binary");
  const [dragActive, setDragActive] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [statusNote, setStatusNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<BatchPredictionResponse | null>(null);

  const validateAndSelectFile = (file: File | undefined) => {
    setError(null);
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".csv")) {
      setError("Invalid file type. Please select a .csv file containing network flow features.");
      setSelectedFile(null);
      return;
    }
    if (file.size === 0) {
      setError("The selected CSV file is empty.");
      setSelectedFile(null);
      return;
    }
    if (file.size > MAX_MB * 1024 * 1024) {
      setError(`CSV file exceeds the ${MAX_MB} MB upload limit.`);
      setSelectedFile(null);
      return;
    }
    setSelectedFile(file);
  };

  const pollUntilComplete = async (jobId: string) => {
    for (let attempt = 0; attempt < 30; attempt++) {
      await new Promise((r) => setTimeout(r, 1500));
      const updated = await sentinelApi.getBatchJobStatus(jobId);
      setResult(updated);
      if (updated.status === "completed") {
        setStatusNote("Batch processing completed.");
        return;
      }
      if (updated.status === "failed") {
        setError(updated.error_message || "Batch job failed.");
        return;
      }
    }
  };

  const handleUpload = async () => {
    if (!selectedFile) {
      setError("Please select a CSV file before starting batch analysis.");
      return;
    }
    setUploading(true);
    setError(null);
    setStatusNote("Uploading and validating CSV flows...");
    try {
      const response = await sentinelApi.predictBatch(selectedFile, mode);
      setResult(response);
      if (response.status === "processing" || response.status === "pending") {
        setStatusNote("Large batch queued in background. Polling status...");
        await pollUntilComplete(response.job_id);
      } else {
        setStatusNote("Batch inference completed.");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Batch prediction failed.");
      setStatusNote(null);
    } finally {
      setUploading(false);
    }
  };

  const distData = result
    ? Object.entries(result.attack_distribution).map(([name, count]) => ({ name, count }))
    : [];

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-100">Batch CSV Analysis</h1>
          <p className="mt-1 text-sm text-slate-400">
            Upload CIC-IDS2017 compatible flow CSV files for vectorized classification and
            exportable threat reports.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <label htmlFor="batch-mode" className="text-xs font-medium text-slate-400">
            Mode:
          </label>
          <select
            id="batch-mode"
            value={mode}
            onChange={(e) => setMode(e.target.value as PredictionMode)}
            className="soc-input w-40 py-1.5 text-xs"
          >
            <option value="binary">Binary (Default)</option>
            <option value="multiclass">Multiclass</option>
          </select>
        </div>
      </div>

      {error && <ErrorBanner title="Batch Upload Error" message={error} />}

      {/* Dropzone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragActive(true);
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragActive(false);
          validateAndSelectFile(e.dataTransfer.files?.[0]);
        }}
        className={`soc-card flex flex-col items-center justify-center border-2 border-dashed p-8 text-center transition ${
          dragActive ? "border-cyan-400 bg-cyan-950/20" : "border-slate-700"
        }`}
      >
        <UploadCloud className="h-10 w-10 text-cyan-400" />
        <p className="mt-3 text-sm font-semibold text-slate-200">
          Drag and drop a network flow CSV file here
        </p>
        <p className="mt-1 text-xs text-slate-400">
          Maximum file size: {MAX_MB} MB. Only .csv files are accepted.
        </p>
        <input
          ref={fileInputRef}
          type="file"
          accept=".csv"
          aria-label="Upload CSV file"
          className="hidden"
          onChange={(e) => validateAndSelectFile(e.target.files?.[0])}
        />
        <div className="mt-4 flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="soc-btn-secondary text-xs"
          >
            <FileSpreadsheet className="h-4 w-4 text-cyan-400" />
            Choose CSV File
          </button>
          <button
            type="button"
            onClick={handleUpload}
            disabled={!selectedFile || uploading}
            className="soc-btn-primary text-xs"
          >
            {uploading ? "Processing..." : "Run Batch Analysis"}
          </button>
        </div>
        {selectedFile && (
          <p className="mt-3 font-mono text-xs text-cyan-300">
            Selected: {selectedFile.name} ({(selectedFile.size / 1024).toFixed(1)} KB)
          </p>
        )}
        {statusNote && <p className="mt-2 text-xs text-slate-400">{statusNote}</p>}
      </div>

      {/* Results Summary */}
      {result && result.status === "completed" && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            <div className="soc-card p-5">
              <p className="text-xs text-slate-400">TOTAL PROCESSED</p>
              <p className="mt-1 font-mono text-2xl font-bold text-slate-100">
                {result.total_records.toLocaleString()}
              </p>
            </div>
            <div className="soc-card p-5">
              <p className="text-xs text-slate-400">BENIGN FLOWS</p>
              <p className="mt-1 font-mono text-2xl font-bold text-emerald-400">
                {result.benign_count.toLocaleString()}
              </p>
            </div>
            <div className="soc-card p-5">
              <p className="text-xs text-slate-400">MALICIOUS FLOWS</p>
              <p className="mt-1 font-mono text-2xl font-bold text-red-400">
                {result.malicious_count.toLocaleString()}
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="soc-card p-5">
              <div className="mb-4 flex items-center justify-between">
                <h2 className="text-sm font-semibold text-slate-100">Attack Distribution</h2>
                <a
                  href={sentinelApi.getBatchDownloadUrl(result.download_url)}
                  className="soc-btn-primary text-xs"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download Results CSV
                </a>
              </div>
              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={distData}>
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
                      {distData.map((entry) => (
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

            <div className="soc-card p-5">
              <h2 className="mb-3 text-sm font-semibold text-slate-100">
                Preview Records (First {result.preview_records.length})
              </h2>
              <div className="max-h-56 overflow-y-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="pb-2 pr-2">Row</th>
                      <th className="pb-2 pr-2">Prediction</th>
                      <th className="pb-2 pr-2">Risk</th>
                      <th className="pb-2">Confidence</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {result.preview_records.map((rec) => (
                      <tr key={rec.row_index}>
                        <td className="py-1.5 pr-2 font-mono text-slate-400">#{rec.row_index}</td>
                        <td className="py-1.5 pr-2 font-mono font-semibold text-slate-200">
                          {rec.predicted_label}
                        </td>
                        <td className="py-1.5 pr-2">
                          <RiskBadge risk={rec.risk_level} />
                        </td>
                        <td className="py-1.5 font-mono text-slate-300">
                          {(rec.confidence * 100).toFixed(1)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
