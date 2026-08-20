"use client";

import { useMemo, useState } from "react";
import { useLayers } from "@/context/LayersContext";
import type { DictSafetyMetadata } from "@/lib/pipeline";

function telHref(phone: string): string {
  const digits = phone.replace(/\D/g, "");
  return `tel:+${digits.startsWith("0") ? `33${digits.slice(1)}` : digits}`;
}

function classeBadge(classe: string | null) {
  if (!classe) {
    return (
      <span className="rounded bg-slate-700/80 px-1.5 py-0.5 text-[10px] text-slate-300">
        —
      </span>
    );
  }
  const upper = classe.toUpperCase();
  const isA = upper.includes("A") && !upper.includes("VOIR");
  const isB = upper.includes("B");
  const isC = upper.includes("C");
  let cls =
    "rounded px-1.5 py-0.5 text-[10px] font-semibold tracking-wide ";
  if (isA && !isB && !isC) {
    cls += "bg-emerald-700/80 text-emerald-50";
  } else if (isB && !isC) {
    cls += "bg-amber-600/85 text-amber-50";
  } else if (isC) {
    cls += "bg-rose-700/85 text-rose-50";
  } else {
    cls += "bg-slate-600 text-slate-100";
  }
  return <span className={cls}>{classe}</span>;
}

export default function SafetySheetPanel() {
  const { safetySheets } = useLayers();
  const [open, setOpen] = useState(false);
  const [copied, setCopied] = useState(false);

  const phones = useMemo(
    () =>
      safetySheets
        .map((s) => s.urgence_tel)
        .filter((p): p is string => Boolean(p && p.trim())),
    [safetySheets],
  );

  const copyPhones = async () => {
    if (phones.length === 0) return;
    const lines = safetySheets
      .filter((s) => s.urgence_tel)
      .map((s) => `${s.concessionnaire} : ${s.urgence_tel}`);
    try {
      await navigator.clipboard.writeText(lines.join("\n"));
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      /* ignore */
    }
  };

  return (
    <>
      <button
        type="button"
        onClick={() => setOpen(true)}
        title="Fiche Sécurité DICT"
        className="pointer-events-auto flex items-center gap-2 rounded-lg border border-slate-600/80 bg-slate-900/90 px-3 py-2 text-xs font-medium text-slate-100 shadow-lg backdrop-blur transition hover:border-amber-500/50 hover:bg-slate-800"
      >
        <ShieldIcon />
        Sécurité & urgences
        {safetySheets.length > 0 && (
          <span className="rounded-full bg-amber-700/80 px-1.5 py-0.5 text-[10px] text-amber-50">
            {safetySheets.length}
          </span>
        )}
      </button>

      {open && (
        <div className="pointer-events-auto fixed inset-0 z-50 flex items-center justify-center bg-black/55 p-4 backdrop-blur-sm">
          <div
            role="dialog"
            aria-labelledby="safety-sheet-title"
            className="flex max-h-[85vh] w-full max-w-3xl flex-col overflow-hidden rounded-xl border border-slate-600 bg-slate-950 shadow-2xl"
          >
            <header className="flex items-start justify-between gap-3 border-b border-slate-700 px-5 py-4">
              <div>
                <h2
                  id="safety-sheet-title"
                  className="text-base font-semibold text-slate-50"
                >
                  Fiche Sécurité DICT
                </h2>
                <p className="mt-0.5 text-xs text-slate-400">
                  Numéros d&apos;urgence, classes de précision et références
                  dossier
                </p>
              </div>
              <button
                type="button"
                onClick={() => setOpen(false)}
                className="rounded p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-slate-100"
                aria-label="Fermer"
              >
                ✕
              </button>
            </header>

            <div className="overflow-auto px-5 py-4">
              {safetySheets.length === 0 ? (
                <p className="rounded-lg bg-slate-900/80 px-4 py-8 text-center text-sm text-slate-500">
                  Aucune fiche sécurité pour le moment. Importez des PDF DICT
                  pour extraire les numéros d&apos;urgence et classes de
                  précision.
                </p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full min-w-[640px] border-collapse text-left text-sm">
                    <thead>
                      <tr className="border-b border-slate-700 text-[11px] uppercase tracking-wider text-slate-400">
                        <th className="px-2 py-2 font-semibold">
                          Concessionnaire & ouvrage
                        </th>
                        <th className="px-2 py-2 font-semibold">Urgence</th>
                        <th className="px-2 py-2 font-semibold">Classe</th>
                        <th className="px-2 py-2 font-semibold">
                          Validité & dossier
                        </th>
                      </tr>
                    </thead>
                    <tbody>
                      {safetySheets.map((row) => (
                        <SafetyRow key={row.operator_id} row={row} />
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>

            <footer className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-700 px-5 py-3">
              <button
                type="button"
                disabled={phones.length === 0}
                onClick={copyPhones}
                className="rounded-md bg-amber-700/90 px-3 py-2 text-xs font-medium text-white transition hover:bg-amber-600 disabled:cursor-not-allowed disabled:opacity-40"
              >
                {copied
                  ? "Numéros copiés"
                  : "Copier tous les numéros d'urgence"}
              </button>
              <button
                type="button"
                onClick={() => setOpen(false)}
                className="rounded-md bg-slate-800 px-3 py-2 text-xs text-slate-200 transition hover:bg-slate-700"
              >
                Fermer
              </button>
            </footer>
          </div>
        </div>
      )}
    </>
  );
}

function SafetyRow({ row }: { row: DictSafetyMetadata }) {
  return (
    <tr className="border-b border-slate-800/80 align-top">
      <td className="px-2 py-3">
        <p className="font-medium text-slate-100">{row.concessionnaire}</p>
        <p className="text-[11px] text-slate-400">{row.type_ouvrage}</p>
        {row.points_vigilance?.length > 0 && (
          <ul className="mt-1 space-y-0.5 text-[10px] text-amber-200/80">
            {row.points_vigilance.slice(0, 3).map((p) => (
              <li key={p}>• {p}</li>
            ))}
          </ul>
        )}
      </td>
      <td className="px-2 py-3">
        {row.urgence_tel ? (
          <a
            href={telHref(row.urgence_tel)}
            className="font-mono text-sky-300 underline-offset-2 hover:underline"
          >
            {row.urgence_tel}
          </a>
        ) : (
          <span className="text-slate-500">Non extrait</span>
        )}
      </td>
      <td className="px-2 py-3">{classeBadge(row.classe_precision)}</td>
      <td className="px-2 py-3 text-[11px] text-slate-300">
        <p>{row.validite || "—"}</p>
        <p className="mt-0.5 font-mono text-slate-400">
          {row.reference || "Réf. non lue"}
        </p>
      </td>
    </tr>
  );
}

function ShieldIcon() {
  return (
    <svg
      className="h-4 w-4 text-amber-400"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
    >
      <path
        d="M12 3l7 3v5c0 5-3.5 8.5-7 10-3.5-1.5-7-5-7-10V6l7-3z"
        strokeLinejoin="round"
      />
      <path d="M12 8v4M12 16h.01" strokeLinecap="round" />
    </svg>
  );
}
