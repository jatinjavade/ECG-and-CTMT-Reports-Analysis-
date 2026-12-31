export interface DetectedLeadInfo {
  source: string;
  conf: number;
  bbox: [number, number, number, number] | null;
}

export interface EcgPageReport {
  page_number: number;
  rotation_deg: number;
  image_dimensions?: { width: number; height: number };
  ai_vs_machine_consensus: string;
  primary_diagnosis?: string;
  ai_prediction?: {
    primary_class?: string;
    label?: string;
    confidence?: number;
    all_probabilities?: Record<string, number>;
    probabilities?: Record<string, number>;
  };
  clinical_notes?: string[];
  discrepancies?: string[];
  visual_evidence_urls?: {
    annotated_leads_image?: string | null;
    waveform_caliper_image?: string | null;
    lead_crops?: Record<string, string>;
  };
  printed_ocr_telemetry: {
    heart_rate_bpm?: number | null;
    pr_ms?: number | null;
    qrs_ms?: number | null;
    qt_ms?: number | null;
    qtc_ms?: number | null;
    axes_deg?: Record<string, number | null> | null;
    rv5_sv1_mv?: number | null;
    paper_speed_mms?: number | null;
    chest_gain_scale?: number | null;
    minnesota_codes?: string[] | null;
  };
  waveform_computed_intervals: {
    hr_bpm?: number | null;
    pr_ms?: number | null;
    qrs_ms?: number | null;
    qt_ms?: number | null;
    qtc_ms?: number | null;
  };
  lead_st_deviations_mm: Record<string, number>;
  lead_observations: string[];
  detected_leads: Record<string, DetectedLeadInfo>;
}

export interface EcgFullReport {
  source_file: string;
  ecg_reports: EcgPageReport[];
}

export interface HistoryItem {
  filename: string;
  source_file: string;
  pages_count: number;
  primary_diagnosis?: string | null;
  consensus?: string | null;
  modified_ts: number;
}
