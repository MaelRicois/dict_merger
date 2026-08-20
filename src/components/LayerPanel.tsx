"use client";

import { useLayers } from "@/context/LayersContext";
import Dropzone from "./Dropzone";

export default function LayerPanel() {
  const {
    layers,
    notices,
    selectedLayerId,
    focusLayer,
    setOpacity,
    setVisible,
    removeLayer,
    basemap,
    setBasemap,
    downloads,
    isImporting,
  } = useLayers();

  const totalEntries = layers.length + notices.length;

  return (
    <aside className="pointer-events-auto flex h-full w-[320px] max-w-[90vw] flex-col border-r border-slate-700/80 bg-slate-950/90 text-slate-100 shadow-xl backdrop-blur-md">
      <header className="border-b border-slate-700/80 px-4 py-4">
        <h1 className="text-lg font-semibold tracking-tight">DICT Merger</h1>
        <p className="mt-0.5 text-xs text-slate-400">
          Pipeline PDF → carte géoréférencée
        </p>
      </header>

      <div className="space-y-4 overflow-y-auto px-4 py-4">
        <section>
          <h2 className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Fond de carte
          </h2>
          <div className="grid grid-cols-2 gap-2">
            <BasemapButton
              active={basemap === "satellite"}
              onClick={() => setBasemap("satellite")}
              label="Satellite"
            />
            <BasemapButton
              active={basemap === "osm"}
              onClick={() => setBasemap("osm")}
              label="OSM"
            />
          </div>
        </section>

        <section>
          <h2 className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Import
          </h2>
          <Dropzone compact={layers.length > 0 || notices.length > 0} />
        </section>

        <section>
          <div className="mb-2 flex items-center justify-between">
            <h2 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Concessionnaires
            </h2>
            <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[10px] text-slate-300">
              {totalEntries}
            </span>
          </div>

          {totalEntries === 0 ? (
            <p className="rounded-lg bg-slate-900/80 px-3 py-4 text-center text-xs text-slate-500">
              {isImporting
                ? "Traitement Python en cours…"
                : "Aucun concessionnaire. Déposez les PDF DICT pour lancer la pipeline."}
            </p>
          ) : (
            <ul className="space-y-2">
              {layers.map((layer) => {
                const selected = layer.id === selectedLayerId;
                return (
                  <li
                    key={layer.id}
                    className={`rounded-lg border p-3 transition ${
                      selected
                        ? "border-sky-500/60 bg-sky-950/40"
                        : "border-slate-700/70 bg-slate-900/60 hover:border-slate-600"
                    }`}
                  >
                    <div className="flex items-start gap-2">
                      <label
                        className="mt-0.5 flex cursor-pointer items-center"
                        title={layer.visible ? "Masquer" : "Afficher"}
                      >
                        <input
                          type="checkbox"
                          checked={layer.visible}
                          onChange={(e) =>
                            setVisible(layer.id, e.target.checked)
                          }
                          className="h-3.5 w-3.5 accent-sky-400"
                        />
                      </label>

                      <button
                        type="button"
                        onClick={() => focusLayer(layer.id)}
                        className="min-w-0 flex-1 text-left"
                      >
                        <p className="truncate text-sm font-medium">
                          {layer.name}
                        </p>
                        <p className="text-[10px] text-slate-500">
                          {layer.operator ?? "calque"}
                          {layer.locked ? " · géoréf. auto" : ""}
                        </p>
                      </button>

                      <button
                        type="button"
                        title="Centrer sur le plan"
                        aria-label="Centrer sur le plan"
                        onClick={() => focusLayer(layer.id)}
                        className="rounded p-1 text-slate-500 transition hover:bg-sky-950/60 hover:text-sky-300"
                      >
                        <CrosshairIcon />
                      </button>

                      <button
                        type="button"
                        title="Supprimer"
                        onClick={() => removeLayer(layer.id)}
                        className="rounded p-1 text-slate-500 transition hover:bg-rose-950/50 hover:text-rose-300"
                      >
                        <TrashIcon />
                      </button>
                    </div>

                    <label className="mt-3 block">
                      <div className="mb-1 flex justify-between text-[10px] text-slate-400">
                        <span>Opacité</span>
                        <span>{Math.round(layer.opacity * 100)}%</span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={100}
                        value={Math.round(layer.opacity * 100)}
                        onChange={(e) =>
                          setOpacity(layer.id, Number(e.target.value) / 100)
                        }
                        className="h-1.5 w-full cursor-pointer appearance-none rounded-full bg-slate-700 accent-sky-400"
                      />
                    </label>
                  </li>
                );
              })}

              {notices.map((notice, idx) => (
                <li
                  key={`notice-${notice.operatorId}-${idx}`}
                  className="rounded-lg border border-emerald-800/40 bg-emerald-950/25 px-3 py-2.5"
                >
                  <div className="flex items-start gap-2">
                    <span
                      className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-emerald-800/50 text-emerald-300"
                      aria-hidden
                    >
                      <CheckIcon />
                    </span>
                    <div className="min-w-0 flex-1">
                      <p className="text-sm font-medium text-emerald-100/95">
                        {notice.concessionnaire} — Aucun réseau concerné
                      </p>
                      <p className="mt-0.5 text-[10px] leading-snug text-slate-400">
                        {notice.message}
                      </p>
                    </div>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>

      <footer className="mt-auto space-y-3 border-t border-slate-700/80 px-4 py-3">
        <div>
          <p className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Télécharger la synthèse
          </p>
          <div className="grid grid-cols-3 gap-2">
            <DownloadLink href={downloads?.png} label="PNG" disabled={!downloads?.png} />
            <DownloadLink href={downloads?.kmz ?? downloads?.kml} label="KMZ" disabled={!downloads?.kmz && !downloads?.kml} />
            <DownloadLink href={downloads?.tif} label="TIF" disabled={!downloads?.tif} />
          </div>
        </div>
        <p className="text-[10px] leading-relaxed text-slate-500">
          Les calques pipeline sont calés automatiquement (WGS84). Le clic droit
          de repositionnement ne s&apos;applique qu&apos;aux calques manuels.
        </p>
      </footer>
    </aside>
  );
}

function DownloadLink({
  href,
  label,
  disabled,
}: {
  href: string | null | undefined;
  label: string;
  disabled?: boolean;
}) {
  if (disabled || !href) {
    return (
      <span className="rounded-md bg-slate-900/80 px-2 py-1.5 text-center text-[11px] text-slate-600">
        {label}
      </span>
    );
  }
  return (
    <a
      href={href}
      download
      className="rounded-md bg-sky-700/80 px-2 py-1.5 text-center text-[11px] font-medium text-white transition hover:bg-sky-600"
    >
      {label}
    </a>
  );
}

function BasemapButton({
  active,
  onClick,
  label,
}: {
  active: boolean;
  onClick: () => void;
  label: string;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`rounded-md px-2 py-1.5 text-xs font-medium transition ${
        active
          ? "bg-sky-600 text-white"
          : "bg-slate-800 text-slate-300 hover:bg-slate-700"
      }`}
    >
      {label}
    </button>
  );
}

function CheckIcon() {
  return (
    <svg className="h-3 w-3" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
      <path d="M5 13l4 4L19 7" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function CrosshairIcon() {
  return (
    <svg className="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <circle cx="12" cy="12" r="3" />
      <path d="M12 2v4M12 18v4M2 12h4M18 12h4" strokeLinecap="round" />
    </svg>
  );
}

function TrashIcon() {
  return (
    <svg className="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}
