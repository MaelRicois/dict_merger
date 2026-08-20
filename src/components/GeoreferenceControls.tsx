"use client";

import { useLayers } from "@/context/LayersContext";

export default function GeoreferenceControls() {
  const { layers, selectedLayerId, updateTransform, selectLayer } = useLayers();
  const layer = layers.find((l) => l.id === selectedLayerId) ?? null;

  if (!layer) {
    return (
      <div className="pointer-events-auto w-[300px] max-w-[90vw] rounded-xl border border-slate-700/80 bg-slate-950/90 p-4 text-slate-100 shadow-xl backdrop-blur-md">
        <h2 className="text-sm font-semibold">Géoréférencement</h2>
        <p className="mt-2 text-xs text-slate-400">
          Sélectionnez un calque dans le panneau latéral pour ajuster sa
          position, son échelle et sa rotation.
        </p>
      </div>
    );
  }

  if (layer.locked) {
    const t = layer.transform;
    return (
      <div className="pointer-events-auto w-[300px] max-w-[90vw] rounded-xl border border-slate-700/80 bg-slate-950/90 p-4 text-slate-100 shadow-xl backdrop-blur-md">
        <div className="mb-3 flex items-start justify-between gap-2">
          <div className="min-w-0">
            <h2 className="text-sm font-semibold">Géoréférencement</h2>
            <p className="truncate text-xs text-sky-300/90">{layer.name}</p>
          </div>
          <button
            type="button"
            onClick={() => selectLayer(null)}
            className="rounded px-1.5 py-0.5 text-xs text-slate-400 hover:bg-slate-800 hover:text-slate-200"
          >
            Fermer
          </button>
        </div>
        <p className="rounded-lg bg-emerald-950/40 px-3 py-2 text-xs text-emerald-200/90">
          Calage 100&nbsp;% automatique (pipeline WGS84 / cadastre). Opacité et
          visibilité ajustables dans le panneau.
        </p>
        <dl className="mt-3 space-y-1 text-[11px] text-slate-400">
          <div className="flex justify-between gap-2">
            <dt>Centre</dt>
            <dd className="font-mono text-slate-300">
              {t.centerLng.toFixed(6)}, {t.centerLat.toFixed(6)}
            </dd>
          </div>
          <div className="flex justify-between gap-2">
            <dt>Emprise</dt>
            <dd className="font-mono text-slate-300">
              {Math.round(t.widthMeters)} × {Math.round(t.heightMeters)} m
            </dd>
          </div>
        </dl>
      </div>
    );
  }

  const t = layer.transform;

  return (
    <div className="pointer-events-auto w-[300px] max-w-[90vw] rounded-xl border border-slate-700/80 bg-slate-950/90 p-4 text-slate-100 shadow-xl backdrop-blur-md">
      <div className="mb-3 flex items-start justify-between gap-2">
        <div className="min-w-0">
          <h2 className="text-sm font-semibold">Géoréférencement</h2>
          <p className="truncate text-xs text-sky-300/90">{layer.name}</p>
        </div>
        <button
          type="button"
          onClick={() => selectLayer(null)}
          className="rounded px-1.5 py-0.5 text-xs text-slate-400 hover:bg-slate-800 hover:text-slate-200"
        >
          Fermer
        </button>
      </div>

      <div className="space-y-3">
        <div className="grid grid-cols-2 gap-2">
          <NumberField
            label="Longitude"
            value={t.centerLng}
            step={0.0001}
            onChange={(v) => updateTransform(layer.id, { centerLng: v })}
          />
          <NumberField
            label="Latitude"
            value={t.centerLat}
            step={0.0001}
            onChange={(v) => updateTransform(layer.id, { centerLat: v })}
          />
        </div>

        <SliderField
          label="Échelle (largeur)"
          value={t.widthMeters}
          min={10}
          max={2000}
          step={1}
          unit="m"
          onChange={(v) => updateTransform(layer.id, { widthMeters: v })}
        />

        <div className="rounded-md bg-slate-900/80 px-2.5 py-2 text-[10px] text-slate-400">
          Hauteur :{" "}
          <span className="text-slate-200">{t.heightMeters.toFixed(1)} m</span>{" "}
          (ratio PDF conservé)
        </div>

        <SliderField
          label="Rotation"
          value={t.rotation}
          min={-180}
          max={180}
          step={0.5}
          unit="°"
          onChange={(v) => updateTransform(layer.id, { rotation: v })}
        />

        <div className="flex gap-2 pt-1">
          <button
            type="button"
            onClick={() =>
              updateTransform(layer.id, {
                rotation: 0,
                widthMeters: 200,
              })
            }
            className="flex-1 rounded-md bg-slate-800 px-2 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700"
          >
            Réinitialiser
          </button>
          <button
            type="button"
            onClick={() =>
              updateTransform(layer.id, {
                rotation: Math.round(t.rotation / 90) * 90,
              })
            }
            className="flex-1 rounded-md bg-slate-800 px-2 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700"
          >
            Snap 90°
          </button>
        </div>
      </div>

      <p className="mt-3 border-t border-slate-800 pt-3 text-[10px] leading-relaxed text-slate-500">
        Astuce : clic droit sur la carte pour placer le centre du calque au
        point cliqué.
      </p>
    </div>
  );
}

function NumberField({
  label,
  value,
  step,
  onChange,
}: {
  label: string;
  value: number;
  step: number;
  onChange: (v: number) => void;
}) {
  return (
    <label className="block">
      <span className="mb-1 block text-[10px] font-medium uppercase tracking-wide text-slate-400">
        {label}
      </span>
      <input
        type="number"
        value={Number(value.toFixed(6))}
        step={step}
        onChange={(e) => {
          const n = Number(e.target.value);
          if (!Number.isNaN(n)) onChange(n);
        }}
        className="w-full rounded-md border border-slate-700 bg-slate-900 px-2 py-1.5 text-xs text-slate-100 outline-none focus:border-sky-500"
      />
    </label>
  );
}

function SliderField({
  label,
  value,
  min,
  max,
  step,
  unit,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  unit: string;
  onChange: (v: number) => void;
}) {
  return (
    <label className="block">
      <div className="mb-1 flex justify-between text-[10px] text-slate-400">
        <span className="font-medium uppercase tracking-wide">{label}</span>
        <span className="text-slate-200">
          {value.toFixed(step < 1 ? 1 : 0)} {unit}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="h-1.5 w-full cursor-pointer appearance-none rounded-full bg-slate-700 accent-sky-400"
      />
    </label>
  );
}
