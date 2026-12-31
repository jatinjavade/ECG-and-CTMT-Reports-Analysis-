"use client";

import React, { useCallback, useEffect, useState } from "react";
import LeadInspector from "@/components/LeadInspector";
import ZoomPanImage from "@/components/ZoomPanImage";
import { EcgFullReport, HistoryItem } from "@/types/ecg";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL ||
  (typeof window !== "undefined"
    ? `http://${window.location.hostname}:8000`
    : "http://localhost:8000");

const STAGES = [
  { id: 1, label: "Ingest & Filter" },
  { id: 2, label: "Auto-Rotate" },
  { id: 3, label: "YOLOv8n Leads" },
  { id: 4, label: "OCR & Signal" },
  { id: 5, label: "Reconcile" },
];

export default function Home() {
  const [report, setReport] = useState<EcgFullReport | null>(null);
  const [pageIdx, setPageIdx] = useState(0);
  const [activeTab, setActiveTab] = useState<"ecg" | "caliper" | "leads" | "probs">("ecg");
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [isDragging, setIsDragging] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [currentStage, setCurrentStage] = useState(0);
  const [progressMsg, setProgressMsg] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const fetchHistory = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/api/history`);
      if (res.ok) {
        const data = await res.json();
        setHistory(data.reports || []);
        return true;
      }
    } catch {
      // Backend might still be starting
    }
    return false;
  }, []);

  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    fetchHistory().then((ok) => {
      if (!ok) {
        timer = setTimeout(() => {
          fetchHistory();
        }, 2000);
      }
    });
    return () => {
      if (timer) clearTimeout(timer);
    };
  }, [fetchHistory]);

  const loadHistoryReport = async (filename: string) => {
    setErrorMsg(null);
    try {
      const res = await fetch(`${API_BASE}/api/history/${encodeURIComponent(filename)}`);
      if (!res.ok) throw new Error("Failed to load report");
      const data: EcgFullReport = await res.json();
      setReport(data);
      setPageIdx(0);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load report");
    }
  };

  const removeHistoryFromWeb = (filename: string, sourceFile: string) => {
    setHistory((prev) => prev.filter((item) => item.filename !== filename));
    if (report?.source_file === sourceFile) {
      setReport(null);
    }
  };

  const handleFileUpload = async (file: File) => {
    setErrorMsg(null);
    setIsAnalyzing(true);
    setCurrentStage(1);
    setProgressMsg(`Uploading ${file.name}...`);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch(`${API_BASE}/api/analyze`, {
        method: "POST",
        body: formData,
      });

      if (!response.ok || !response.body) {
        throw new Error(`Server error: ${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const chunks = buffer.split("\n\n");
        buffer = chunks.pop() || "";

        for (const chunk of chunks) {
          const lines = chunk.split("\n");
          let eventType = "message";
          let dataStr = "";
          for (const line of lines) {
            if (line.startsWith("event:")) eventType = line.slice(6).trim();
            if (line.startsWith("data:")) dataStr = line.slice(5).trim();
          }
          if (!dataStr) continue;
          const payload = JSON.parse(dataStr);

          if (eventType === "progress") {
            setCurrentStage(payload.stage || 1);
            setProgressMsg(payload.message || "");
          } else if (eventType === "complete") {
            setReport(payload.report);
            setPageIdx(0);
            setCurrentStage(5);
            setProgressMsg("Analysis complete");
            fetchHistory();
          } else if (eventType === "error") {
            throw new Error(payload.message || "Analysis failed");
          }
        }
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handleFileUpload(file);
  };

  const exportJson = () => {
    if (!report) return;
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${report.source_file.replace(/\.[^.]+$/, "")}_report.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const activePage = report?.ecg_reports?.[pageIdx] || null;

  return (
    <div className="min-h-screen lg:h-screen lg:overflow-hidden bg-white text-slate-900 flex flex-col">
      {/* Header */}
      <header className="border-t-4 border-t-teal-500 border-b border-slate-800 bg-slate-900 sticky top-0 z-20 px-6 py-3.5 flex items-center justify-between shadow-sm">
        <div className="flex items-center gap-3.5">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-teal-500 to-cyan-600 flex items-center justify-center shadow-sm shadow-teal-500/20">
            <svg
              viewBox="0 0 32 32"
              fill="none"
              className="w-6 h-6 text-white"
              aria-hidden="true"
            >
              <path
                d="M3 16h5l2.5-7 4 14 3.5-10 2.5 3H29"
                stroke="currentColor"
                strokeWidth="2.4"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-lg font-bold tracking-tight text-white">
                CardioScan <span className="text-teal-400">AI</span>
              </h1>
              <span className="px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider rounded-full bg-teal-500/15 text-teal-300 border border-teal-500/30">
                12-Lead ECG & CTMT
              </span>
            </div>
            <p className="text-xs text-slate-400">
              YOLOv8n Lead Detection • ConvNeXt Classifier • PaddleOCR Telemetry
            </p>
          </div>
        </div>

        {report && (
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={exportJson}
              className="px-3 py-1.5 text-xs font-medium rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200"
            >
              Export JSON
            </button>
            <button
              type="button"
              onClick={() => window.print()}
              className="px-3 py-1.5 text-xs font-medium rounded-lg bg-teal-600 hover:bg-teal-500 text-white"
            >
              Print / Save PDF
            </button>
          </div>
        )}
      </header>

      <div className="flex-1 grid grid-cols-1 lg:grid-cols-12 min-h-0">
        {/* Left Sidebar: Upload + History */}
        <aside className="lg:col-span-3 border-r border-slate-200 bg-slate-50 p-4 flex flex-col gap-5 lg:overflow-y-auto">
          {/* Drag & Drop Upload */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            className={`border-2 border-dashed rounded-xl p-5 text-center transition ${
              isDragging
                ? "border-teal-500 bg-teal-100/60"
                : "border-teal-300 bg-teal-50/40 hover:border-teal-400 hover:bg-teal-50/70"
            }`}
          >
            <p className="text-sm font-semibold text-teal-900">
              Drag & drop ECG PDF or Image
            </p>
            <p className="text-xs text-teal-700/80 mt-1 mb-3">
              Supports PDF, PNG, JPG, JPEG
            </p>
            <label className="inline-block cursor-pointer px-4 py-2 rounded-lg bg-teal-600 hover:bg-teal-500 text-xs font-semibold text-white shadow-xs">
              Browse File
              <input
                type="file"
                accept=".pdf,.png,.jpg,.jpeg"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) handleFileUpload(file);
                  e.target.value = "";
                }}
              />
            </label>
          </div>

          {/* Live Stage Progress */}
          {isAnalyzing && (
            <div className="bg-white border border-slate-200 rounded-xl p-4 space-y-3 shadow-sm">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-cyan-700">Analyzing...</span>
                <span className="text-slate-500">Stage {currentStage}/5</span>
              </div>
              <div className="grid grid-cols-5 gap-1">
                {STAGES.map((s) => (
                  <div
                    key={s.id}
                    className={`h-1.5 rounded-full ${
                      s.id <= currentStage ? "bg-cyan-500" : "bg-slate-200"
                    }`}
                    title={s.label}
                  />
                ))}
              </div>
              <p className="text-xs text-slate-600">{progressMsg}</p>
            </div>
          )}

          {errorMsg && (
            <div className="bg-red-50 border border-red-200 text-red-700 text-xs rounded-xl p-3">
              {errorMsg}
            </div>
          )}

          {/* Report History */}
          <div className="flex-1 flex flex-col min-h-0">
            <div className="flex items-center justify-between mb-2">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Report History ({history.length})
              </h2>
              <button
                type="button"
                onClick={fetchHistory}
                className="text-[11px] text-cyan-600 hover:underline"
              >
                Refresh
              </button>
            </div>
            <div className="space-y-2 overflow-y-auto pr-1 max-h-[420px]">
              {history.length === 0 ? (
                <p className="text-xs text-slate-500">No saved reports yet.</p>
              ) : (
                history.map((item) => {
                  const isActive = report?.source_file === item.source_file;
                  return (
                    <div
                      key={item.filename}
                      className={`flex items-center gap-1.5 p-2.5 rounded-lg border transition ${
                        isActive
                          ? "bg-teal-50 border-teal-400 shadow-xs"
                          : "bg-white hover:bg-slate-100 border-slate-200"
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => loadHistoryReport(item.filename)}
                        className="flex-1 text-left min-w-0"
                        title="Show report"
                      >
                        <div className={`text-xs font-semibold truncate ${isActive ? "text-teal-900" : "text-slate-800"}`}>
                          {item.source_file}
                        </div>
                        <div className={`text-[11px] mt-0.5 truncate ${isActive ? "text-teal-700" : "text-slate-500"}`}>
                          {item.primary_diagnosis || item.consensus || "Report"} • {item.pages_count} page(s)
                        </div>
                      </button>
                      <button
                        type="button"
                        onClick={() => removeHistoryFromWeb(item.filename, item.source_file)}
                        className="shrink-0 px-2 py-1 rounded-md text-[11px] font-medium text-rose-600 hover:bg-rose-50 hover:text-rose-700 border border-transparent hover:border-rose-200 transition"
                        title="Remove from web history"
                      >
                        Remove
                      </button>
                    </div>
                  );
                })
              )}
            </div>
          </div>
        </aside>

        {/* Main Workspace */}
        <main className="lg:col-span-9 p-6 lg:overflow-y-auto bg-white">
          {!activePage ? (
            <div className="h-full min-h-[480px] flex flex-col items-center justify-center text-center border border-slate-200 rounded-2xl bg-slate-50 p-8">
              <h2 className="text-xl font-semibold text-slate-800">
                Upload an ECG or select a report from History
              </h2>
              <p className="text-sm text-slate-500 mt-2 max-w-md">
                Inspect 12-lead bounding boxes with zoom & pan, verify 1D rhythm calipers, and click individual leads to view ST deviations.
              </p>
            </div>
          ) : (
            <div className="space-y-6">
              {/* Page Selector if multi-page */}
              {report && report.ecg_reports.length > 1 && (
                <div className="flex items-center gap-2">
                  <span className="text-xs text-slate-400">Page:</span>
                  {report.ecg_reports.map((p, idx) => (
                    <button
                      key={p.page_number}
                      type="button"
                      onClick={() => setPageIdx(idx)}
                      className={`px-3 py-1 rounded-lg text-xs font-medium border ${
                        idx === pageIdx
                          ? "bg-cyan-600 border-cyan-500 text-white"
                          : "bg-slate-900 border-slate-700 text-slate-300"
                      }`}
                    >
                      Page {p.page_number}
                    </button>
                  ))}
                </div>
              )}

              {/* Summary Cards */}
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <div className="bg-indigo-50/70 border border-indigo-200 rounded-xl p-4">
                  <div className="text-xs font-medium text-indigo-600">Consensus Status</div>
                  <div className="text-lg font-bold text-indigo-900 mt-1">
                    {activePage.ai_vs_machine_consensus}
                  </div>
                </div>
                <div className="bg-teal-50/70 border border-teal-200 rounded-xl p-4">
                  <div className="text-xs font-medium text-teal-600">Primary Diagnosis</div>
                  <div className="text-lg font-bold text-teal-900 mt-1">
                    {activePage.primary_diagnosis ||
                      activePage.ai_prediction?.primary_class ||
                      activePage.ai_prediction?.label ||
                      "N/A"}
                    {activePage.ai_prediction?.confidence !== undefined && (
                      <span className="ml-2 text-xs font-medium text-teal-700">
                        ({Math.round(activePage.ai_prediction.confidence * 100)}% conf)
                      </span>
                    )}
                  </div>
                </div>
                <div className="bg-emerald-50/70 border border-emerald-200 rounded-xl p-4">
                  <div className="text-xs font-medium text-emerald-600">Detected Leads</div>
                  <div className="text-lg font-bold text-emerald-900 mt-1">
                    {Object.keys(activePage.detected_leads || {}).length} leads (Rot {activePage.rotation_deg}°)
                  </div>
                </div>
              </div>

              {/* Interactive Tabs */}
              <div className="bg-slate-100 p-1 rounded-xl inline-flex flex-wrap gap-1 border border-slate-200">
                {[
                  { id: "ecg", label: "12-Lead ECG (Zoom/Pan)" },
                  { id: "caliper", label: "1D Rhythm Caliper" },
                  { id: "leads", label: "Lead-by-Lead Inspector" },
                  { id: "probs", label: "AI Class Probabilities" },
                ].map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setActiveTab(tab.id as "ecg" | "caliper" | "leads" | "probs")}
                    className={`px-4 py-2 rounded-lg text-xs font-semibold transition ${
                      activeTab === tab.id
                        ? "bg-teal-600 text-white shadow-xs"
                        : "text-slate-600 hover:text-slate-900 hover:bg-white/60"
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>

              {/* Tab Content */}
              <div>
                {activeTab === "ecg" && (
                  activePage.visual_evidence_urls?.annotated_leads_image ? (
                    <ZoomPanImage
                      key={`${report?.source_file}-${pageIdx}-ecg`}
                      src={`${API_BASE}${activePage.visual_evidence_urls.annotated_leads_image}`}
                      alt="Annotated 12-Lead ECG"
                      caption={`Detected 12-Lead Bounding Boxes (Rotated ${activePage.rotation_deg}°)`}
                    />
                  ) : (
                    <p className="text-sm text-slate-400">
                      Annotated ECG image not available for this legacy report. Re-upload to generate.
                    </p>
                  )
                )}

                {activeTab === "caliper" && (
                  activePage.visual_evidence_urls?.waveform_caliper_image ? (
                    <ZoomPanImage
                      key={`${report?.source_file}-${pageIdx}-caliper`}
                      src={`${API_BASE}${activePage.visual_evidence_urls.waveform_caliper_image}`}
                      alt="1D Rhythm Caliper Proof"
                      caption="1D Rhythm Caliper Proof (Red = R-peaks, Blue = ST J-point)"
                    />
                  ) : (
                    <p className="text-sm text-slate-400">
                      Caliper plot not available for this report.
                    </p>
                  )
                )}

                {activeTab === "leads" && (
                  <LeadInspector
                    key={`${report?.source_file}-${pageIdx}-leads`}
                    report={activePage}
                    apiBase={API_BASE}
                  />
                )}

                {activeTab === "probs" && (
                  activePage.ai_prediction?.all_probabilities ? (
                    <div className="bg-slate-50 border border-slate-200 rounded-xl p-4">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-3">
                        AI Waveform Class Probabilities
                      </h3>
                      <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
                        {Object.entries(activePage.ai_prediction.all_probabilities).map(([cls, prob]) => {
                          const pct = Math.round(prob * 100);
                          const isTop = cls === activePage.ai_prediction?.primary_class;
                          const barColors: Record<string, string> = {
                            NORM: "bg-emerald-500",
                            MI: "bg-rose-500",
                            STTC: "bg-amber-500",
                            CD: "bg-violet-500",
                            HYP: "bg-blue-500",
                            ARR: "bg-orange-500",
                          };
                          const classInfo: Record<string, { name: string; desc: string }> = {
                            NORM: { name: "Normal ECG", desc: "Heart rhythm, rate, and waveforms within normal limits." },
                            MI: { name: "Myocardial Infarction", desc: "Signs of past or current heart attack." },
                            STTC: { name: "ST/T Change", desc: "ST-segment or T-wave abnormalities (e.g., ischemia or strain)." },
                            CD: { name: "Conduction Disturbance", desc: "Delay or block in electrical conduction." },
                            HYP: { name: "Hypertrophy", desc: "Thickening/enlargement of heart muscle walls." },
                            ARR: { name: "Arrhythmia", desc: "Irregular, too fast, or too slow heartbeat rhythm." },
                          };
                          const info = classInfo[cls];
                          return (
                            <div
                              key={cls}
                              title={info ? `${info.name}: ${info.desc}` : cls}
                              className={`p-3 rounded-lg border transition ${
                                isTop
                                  ? "bg-teal-50 border-teal-400 shadow-xs"
                                  : "bg-white border-slate-200 hover:border-slate-300"
                              }`}
                            >
                              <div className="flex items-center justify-between text-xs font-semibold">
                                <span className={isTop ? "text-teal-800" : "text-slate-700"}>{cls}</span>
                                <span className={isTop ? "text-teal-700" : "text-slate-500"}>{pct}%</span>
                              </div>
                              {info && (
                                <div className="text-[11px] font-medium text-slate-600 mt-0.5">{info.name}</div>
                              )}
                              {info && (
                                <div className="text-[10px] text-slate-400 mt-0.5">{info.desc}</div>
                              )}
                              <div className="w-full h-1.5 bg-slate-200 rounded-full mt-2 overflow-hidden">
                                <div
                                  className={`h-full rounded-full ${barColors[cls] || "bg-slate-400"}`}
                                  style={{ width: `${pct}%` }}
                                />
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  ) : (
                    <p className="text-sm text-slate-500">
                      AI class probabilities are not available for this report.
                    </p>
                  )
                )}
              </div>

              {/* Intervals Comparison Table */}
              <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
                <h3 className="text-sm font-semibold text-slate-800 mb-3">
                  Printed OCR Telemetry vs. Waveform Computed Intervals
                </h3>
                <div className="overflow-x-auto">
                  <table className="w-full text-xs text-left">
                    <thead className="text-slate-500 border-b border-slate-200">
                      <tr>
                        <th className="py-2 pr-4">Metric</th>
                        <th className="py-2 pr-4">Printed OCR</th>
                        <th className="py-2 pr-4">Waveform Computed</th>
                        <th className="py-2">Reference Range</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200 text-slate-800">
                      {[
                        ["Heart Rate (bpm)", activePage.printed_ocr_telemetry?.heart_rate_bpm, activePage.waveform_computed_intervals?.hr_bpm, "60 – 100 bpm"],
                        ["PR Interval (ms)", activePage.printed_ocr_telemetry?.pr_ms, activePage.waveform_computed_intervals?.pr_ms, "120 – 200 ms"],
                        ["QRS Duration (ms)", activePage.printed_ocr_telemetry?.qrs_ms, activePage.waveform_computed_intervals?.qrs_ms, "80 – 120 ms"],
                        ["QT Interval (ms)", activePage.printed_ocr_telemetry?.qt_ms, activePage.waveform_computed_intervals?.qt_ms, "350 – 450 ms"],
                        ["QTc Interval (ms)", activePage.printed_ocr_telemetry?.qtc_ms, activePage.waveform_computed_intervals?.qtc_ms, "< 450 ms (M) / < 460 ms (F)"],
                      ].map(([label, ocrVal, waveVal, refRange]) => (
                        <tr key={String(label)}>
                          <td className="py-2 pr-4 font-medium text-slate-700">{label}</td>
                          <td className="py-2 pr-4">{ocrVal ?? "—"}</td>
                          <td className="py-2 pr-4">{waveVal ?? "—"}</td>
                          <td className="py-2 text-slate-500">{refRange}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
