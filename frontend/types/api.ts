export type PredictionMode = "binary" | "multiclass";

export interface HealthResponse {
  status: "healthy" | "degraded";
  api_version: string;
  app_name: string;
  database_healthy: boolean;
  model_available: boolean;
  available_modes: string[];
  is_synthetic_demo: boolean;
  timestamp: string;
}

export interface FeatureSchemaItem {
  name: string;
  label: string;
  description: string;
  unit: string;
  dtype: string;
  default_value: number;
  train_min: number;
  train_max: number;
}

export interface FeatureContribution {
  feature: string;
  feature_value: number;
  contribution: number;
  abs_contribution: number;
  direction: string;
}

export interface ExplanationPayload {
  method: string;
  is_shap: boolean;
  explainer_type: string;
  predicted_label: string;
  contributions: FeatureContribution[];
  summary: string;
  disclaimer: string;
  fallback_reason?: string | null;
}

export interface SinglePredictionResponse {
  id: string;
  created_at: string;
  predicted_label: string;
  is_attack: boolean;
  confidence: number;
  attack_probability: number;
  risk_level: string;
  class_probabilities: Record<string, number>;
  model_version: string;
  model_type: string;
  mode: string;
  is_synthetic_demo: boolean;
  explanation?: ExplanationPayload | null;
}

export interface BatchRecordResult {
  row_index: number;
  predicted_label: string;
  is_attack: boolean;
  confidence: number;
  attack_probability: number;
  risk_level: string;
}

export interface BatchPredictionResponse {
  job_id: string;
  status: string;
  filename: string;
  prediction_mode: string;
  total_records: number;
  benign_count: number;
  malicious_count: number;
  attack_distribution: Record<string, number>;
  ignored_columns: string[];
  model_version?: string | null;
  model_type?: string | null;
  is_synthetic_demo: boolean;
  download_url: string;
  preview_records: BatchRecordResult[];
  error_message?: string | null;
}

export interface PredictionHistoryItem {
  id: string;
  created_at: string;
  flow_timestamp?: string | null;
  predicted_label: string;
  is_attack: boolean;
  confidence: number;
  attack_probability: number;
  risk_level: string;
  model_version: string;
  model_type: string;
  prediction_mode: string;
  is_synthetic_demo: boolean;
  source: string;
  batch_job_id?: string | null;
}

export interface PaginatedPredictionsResponse {
  items: PredictionHistoryItem[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface PredictionDetailResponse extends PredictionHistoryItem {
  class_probabilities: Record<string, number>;
  features: Record<string, number>;
  explanation?: ExplanationPayload | null;
}

export interface AnalyticsOverviewResponse {
  total_analyzed: number;
  benign_count: number;
  malicious_count: number;
  detection_rate: number;
  avg_confidence: number;
  threat_distribution: Record<string, number>;
  risk_distribution: Record<string, number>;
  recent_detections: PredictionHistoryItem[];
  model_available: boolean;
  active_model_version?: string | null;
  data_source_mode: string;
}

export interface TrendPoint {
  bucket: string;
  total: number;
  benign: number;
  malicious: number;
}

export interface AnalyticsTrendsResponse {
  available: boolean;
  reason?: string | null;
  granularity?: string | null;
  points: TrendPoint[];
}

export interface CategoryBreakdownItem {
  category: string;
  count: number;
  percentage: number;
  avg_confidence: number;
}

export interface AnalyticsDistributionResponse {
  total_records: number;
  malicious_records: number;
  categories: CategoryBreakdownItem[];
}

export interface GlobalFeatureItem {
  feature: string;
  mean_abs_shap: number;
  normalized_importance: number;
  mean_signed_shap: number;
}

export interface GlobalExplanationResponse {
  mode: string;
  model_version: string;
  model_type: string;
  is_synthetic_demo: boolean;
  method: string;
  is_shap: boolean;
  explainer_type: string;
  sample_size: number;
  top_features: GlobalFeatureItem[];
  summary_figure_url?: string | null;
  disclaimer: string;
}

export interface ModelEvaluationMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  macro_f1: number;
  weighted_f1: number;
  roc_auc?: number | null;
  pr_auc?: number | null;
  false_positive_rate: number;
  false_negative_rate: number;
  selection_score: number;
  confusion_matrix: number[][];
  class_names: string[];
  per_class: Record<
    string,
    {
      support: number;
      precision: number;
      recall: number;
      f1_score: number;
      false_positive_rate: number;
      false_negative_rate: number;
    }
  >;
  roc_curve_points?: { fpr: number; tpr: number }[];
  pr_curve_points?: { recall: number; precision: number }[];
}

export interface ModelComparisonRow {
  model_name: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  macro_f1: number;
  weighted_f1: number;
  roc_auc?: number | null;
  pr_auc?: number | null;
  false_positive_rate: number;
  false_negative_rate: number;
  selection_score: number;
}

export interface ModeModelMetadata {
  model_version: string;
  selected_model: string;
  mode: string;
  trained_at: string;
  random_state: number;
  is_synthetic_demo: boolean;
  dataset_fingerprint: string;
  dataset_sources: string[];
  dataset_rows_cleaned: number;
  deduplicated_rows_removed: number;
  split_strategy: string;
  split_sizes: { train: number; validation: number; test: number };
  class_names: string[];
  feature_count: number;
  feature_schema: FeatureSchemaItem[];
  selection_criterion: string;
  validation_comparison: ModelComparisonRow[];
  test_evaluation: ModelEvaluationMetrics;
  figures: Record<string, string>;
}

export interface ModelsSummaryResponse {
  default_mode: string;
  available_modes: string[];
  is_synthetic_demo: boolean;
  models: Record<string, ModeModelMetadata>;
  dataset_summary?: Record<string, unknown> | null;
}
