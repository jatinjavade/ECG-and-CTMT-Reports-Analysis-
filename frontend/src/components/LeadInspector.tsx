"use client";

import React, { useState } from "react";
import { EcgPageReport } from "@/types/ecg";

const STANDARD_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6", "Rhythm_Strip"];

const LEAD_BOX_STYLES: Record<string, string> = {
  I: "bg-blue-50/70 border-blue-200 text-blue-900 hover:border-blue-400",
  II: "bg-blue-50/70 border-blue-200 text-blue-900 hover:border-blue-400",
  III: "bg-blue-50/70 border-blue-200 text-blue-900 hover:border-blue-400",
  aVR: "bg-violet-50/70 border-violet-200 text-violet-900 hover:border-violet-400",
  aVL: "bg-violet-50/70 border-violet-200 text-violet-900 hover:border-violet-400",
  aVF: "bg-violet-50/70 border-violet-200 text-violet-900 hover:border-violet-400",
  V1: "bg-teal-50/70 border-teal-200 text-teal-900 hover:border-teal-400",
  V2: "bg-teal-50/70 border-teal-200 text-teal-900 hover:border-teal-400",
  V3: "bg-teal-50/70 border-teal-200 text-teal-900 hover:border-teal-400",
  V4: "bg-emerald-50/70 border-emerald-200 text-emerald-900 hover:border-emerald-400",
  V5: "bg-emerald-50/70 border-emerald-200 text-emerald-900 hover:border-emerald-400",
  V6: "bg-emerald-50/70 border-emerald-200 text-emerald-900 hover:border-emerald-400",
  Rhythm_Strip: "bg-rose-50/70 border-rose-200 text-rose-900 hover:border-rose-400",
};

interface LeadInspectorProps {
  report: EcgPageReport;
  apiBase: string;
}

export default function LeadInspector({ report, apiBase }: LeadInspectorProps) {
  const availableLeads = STANDARD_LEADS.filter((l) => l in report.detected_leads);
  const [selectedLead, setSelectedLead] = useState<string>(availableLeads[0] || "I");

  const leadInfo = report.detected_leads[selectedLead];
  const stDev = report.lead_st_deviations_mm?.[selectedLead];
  const cropUrl = report.visual_evidence_urls?.lead_crops?.[selectedLead];
  const relatedObs = (report.lead_observations || []).filter((obs) =>
    obs.toLowerCase().includes(selectedLead.toLowerCase())
  );

  return (
    <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
      {/* Left: Lead Grid Selector */}
      <div className="lg:col-span-1 bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
        <h3 className="text-sm font-semibold text-slate-800 mb-3">
          Select Lead ({availableLeads.length} detected)
        </h3>
        <div className="grid grid-cols-3 gap-2">
          {STANDARD_LEADS.map((lead) => {
            const detected = report.detected_leads[lead];
            const isSelected = selectedLead === lead;
            const st = report.lead_st_deviations_mm?.[lead];
            const isAbnormalSt = st !== undefined && Math.abs(st) >= 1.0;

            return (
              <button
                key={lead}
                type="button"
                disabled={!detected}
                onClick={() => setSelectedLead(lead)}
                className={`p-2.5 rounded-lg border text-left transition ${
                  lead === "Rhythm_Strip" ? "col-span-3" : ""
                } ${
                  !detected
                    ? "bg-slate-50 border-slate-200 text-slate-400 cursor-not-allowed"
                    : isSelected
                    ? "bg-cyan-100 border-cyan-500 text-cyan-950 ring-2 ring-cyan-400/40 shadow-sm"
                    : LEAD_BOX_STYLES[lead] || "bg-white border-slate-200 text-slate-800 hover:border-slate-400"
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-sm">{lead.replace("_", " ")}</span>
                  {isAbnormalSt && (
                    <span className="w-2 h-2 rounded-full bg-amber-500" title="Elevated/Depressed ST" />
                  )}
                </div>
                <div className="text-[11px] text-slate-500 mt-0.5">
                  {detected ? `${Math.round(detected.conf * 100)}% conf` : "Not found"}
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Right: Selected Lead Details */}
      <div className="lg:col-span-2 bg-white border border-slate-200 rounded-xl p-4 shadow-sm flex flex-col gap-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3">
          <div>
            <h3 className="text-lg font-bold text-slate-900">
              Lead {selectedLead.replace("_", " ")}
            </h3>
            <p className="text-xs text-slate-500">
              Source: {leadInfo?.source || "N/A"} • Confidence:{" "}
              {leadInfo ? `${(leadInfo.conf * 100).toFixed(1)}%` : "N/A"}
            </p>
          </div>
          {stDev !== undefined && (
            <div
              className={`px-3 py-1.5 rounded-lg border text-xs font-semibold ${
                Math.abs(stDev) >= 1.0
                  ? "bg-amber-50 border-amber-300 text-amber-800"
                  : "bg-emerald-50 border-emerald-300 text-emerald-800"
              }`}
            >
              ST Deviation: {stDev > 0 ? `+${stDev}` : stDev} mm
            </div>
          )}
        </div>

        {/* Cropped Lead Image */}
        <div className="bg-slate-50 border border-slate-200 rounded-lg p-3 flex items-center justify-center min-h-[220px]">
          {cropUrl ? (
            /* eslint-disable-next-line @next/next/no-img-element */
            <img
              src={`${apiBase}${cropUrl}`}
              alt={`Lead ${selectedLead} crop`}
              className="max-h-[260px] w-auto object-contain rounded"
            />
          ) : (
            <p className="text-sm text-slate-500">
              Individual lead crop not available for this saved report. Re-run analysis to generate per-lead crops.
            </p>
          )}
        </div>

        {/* Bounding Box & Observations */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
          <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
            <div className="text-slate-500 font-medium mb-1">Bounding Box (px)</div>
            <div className="font-mono text-slate-800">
              {leadInfo?.bbox ? `[${leadInfo.bbox.join(", ")}]` : "N/A"}
            </div>
          </div>
          <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
            <div className="text-slate-500 font-medium mb-1">Lead Observations</div>
            {relatedObs.length > 0 ? (
              <ul className="list-disc list-inside text-amber-700 space-y-0.5">
                {relatedObs.map((o, i) => (
                  <li key={i}>{o}</li>
                ))}
              </ul>
            ) : (
              <span className="text-slate-500">No specific abnormalities flagged for this lead.</span>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
