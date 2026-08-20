"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type {
  GeoJSONSource,
  ImageSource,
  Map as MapLibreMap,
  MapMouseEvent,
  StyleSpecification,
} from "maplibre-gl";
import { useLayers } from "@/context/LayersContext";
import {
  coordinatesToFitBounds,
  ensureLngLat,
  sanitizeBounds,
  sanitizeImageCoordinates,
  transformToCoordinates,
} from "@/lib/geo";
import {
  formatDistanceMeters,
  haversineDistanceMeters,
  midpoint,
  pathLengthMeters,
  type LngLatTuple,
} from "@/lib/measure";
import type { BasemapId, DictLayer } from "@/lib/types";

const FRANCE_CENTER: [number, number] = [2.3522, 48.8566];

const MEASURE_SRC = "measure-geo";
const MEASURE_LINE = "measure-line";
const MEASURE_LINE_DASH = "measure-line-dash";
const MEASURE_POINTS = "measure-points";
const MEASURE_LABELS = "measure-labels";

const BASEMAP_STYLES: Record<BasemapId, StyleSpecification> = {
  satellite: {
    version: 8,
    glyphs: "https://demotiles.maplibre.org/font/{fontstack}/{range}.pbf",
    sources: {
      esri: {
        type: "raster",
        tiles: [
          "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        ],
        tileSize: 256,
        attribution: "Tiles © Esri",
        maxzoom: 19,
      },
    },
    layers: [
      {
        id: "esri-satellite",
        type: "raster",
        source: "esri",
        minzoom: 0,
        maxzoom: 22,
      },
    ],
  },
  osm: {
    version: 8,
    glyphs: "https://demotiles.maplibre.org/font/{fontstack}/{range}.pbf",
    sources: {
      osm: {
        type: "raster",
        tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
        tileSize: 256,
        attribution: "© OpenStreetMap contributors",
        maxzoom: 19,
      },
    },
    layers: [
      {
        id: "osm-tiles",
        type: "raster",
        source: "osm",
        minzoom: 0,
        maxzoom: 22,
      },
    ],
  },
};

type MeasurePath = {
  id: string;
  coords: LngLatTuple[];
};

function sourceId(id: string) {
  // id stable ex. layer-enedis → source layer-enedis-source
  return `${id}-source`;
}

function mapLayerId(id: string) {
  // Identifiant MapLibre = id store (layer-enedis, layer-orange, …)
  return id;
}

/** Corrige chaque coin : si |x| > 30 → latitude inversée → swap [y, x] */
function strictFixCorner(coord: [number, number]): [number, number] {
  let [x, y] = coord;
  if (Math.abs(x) > 30) {
    [x, y] = [y, x];
  }
  return ensureLngLat([x, y]);
}

function layerCoordinates(layer: DictLayer) {
  // MapLibre image source : TOUJOURS [lng, lat] × TL, TR, BR, BL
  const raw = layer.coordinates ?? transformToCoordinates(layer.transform);
  const fixed = raw.map((c) => strictFixCorner([c[0], c[1]]));
  return sanitizeImageCoordinates(fixed);
}

function layerCenter(layer: DictLayer): [number, number] {
  const coords = layerCoordinates(layer);
  const lngs = coords.map((c) => c[0]);
  const lats = coords.map((c) => c[1]);
  return ensureLngLat([
    (Math.min(...lngs) + Math.max(...lngs)) / 2,
    (Math.min(...lats) + Math.max(...lats)) / 2,
  ]);
}

function flyToLayer(map: MapLibreMap, layer: DictLayer) {
  const [lng, lat] = layerCenter(layer);
  if (!Number.isFinite(lng) || !Number.isFinite(lat)) return;
  map.flyTo({
    center: [lng, lat],
    zoom: 17,
    duration: 1500,
  });
}

function fitMapToCoordinates(
  map: MapLibreMap,
  coords: ReturnType<typeof layerCoordinates>,
) {
  const [[minLng, minLat], [maxLng, maxLat]] = coordinatesToFitBounds(coords);
  const sw = ensureLngLat([minLng, minLat]);
  const ne = ensureLngLat([maxLng, maxLat]);
  if (
    !Number.isFinite(sw[0]) ||
    !Number.isFinite(sw[1]) ||
    !Number.isFinite(ne[0]) ||
    !Number.isFinite(ne[1]) ||
    Math.abs(ne[0] - sw[0]) < 1e-12 ||
    Math.abs(ne[1] - sw[1]) < 1e-12
  ) {
    return;
  }
  map.fitBounds([sw, ne], { padding: 80, maxZoom: 18, duration: 1500 });
}

/** Place les calques DICT au-dessus du fond, sous les calques de mesure */
function dictLayerBeforeId(map: MapLibreMap): string | undefined {
  if (map.getLayer(MEASURE_LINE_DASH)) return MEASURE_LINE_DASH;
  if (map.getLayer(MEASURE_LINE)) return MEASURE_LINE;
  if (map.getLayer(MEASURE_POINTS)) return MEASURE_POINTS;
  if (map.getLayer(MEASURE_LABELS)) return MEASURE_LABELS;
  return undefined;
}

function upsertDictLayer(
  map: MapLibreMap,
  layer: DictLayer,
  sourceUrls: Map<string, string>,
) {
  const sid = sourceId(layer.id);
  const lid = mapLayerId(layer.id);

  try {
    const coords = layerCoordinates(layer);

    console.log(
      "[DEBUG MapView] Coordinates envoyées à MapLibre :",
      layer.coordinates,
    );
    console.log(
      "Ajout calque :",
      layer.id,
      "Coords:",
      coords,
      "URL:",
      layer.imageUrl,
    );

    // Rejette les quads invalides (NaN / dégénérés) — sinon MapLibre n'affiche rien
    const flat = coords.flat();
    if (
      flat.length !== 8 ||
      flat.some((n) => !Number.isFinite(n)) ||
      Math.abs(coords[0][0] - coords[1][0]) +
        Math.abs(coords[0][1] - coords[2][1]) <
        1e-12
    ) {
      console.warn(`[map] coords invalides pour ${layer.id}`, coords);
      return;
    }

    const prevUrl = sourceUrls.get(sid);
    if (map.getSource(sid) && prevUrl && prevUrl !== layer.imageUrl) {
      removeDictLayer(map, layer.id, sourceUrls);
    }

    const existing = map.getSource(sid) as ImageSource | undefined;
    if (existing) {
      existing.setCoordinates(coords);
    } else {
      map.addSource(sid, {
        type: "image",
        url: layer.imageUrl,
        coordinates: coords,
      });
      sourceUrls.set(sid, layer.imageUrl);
    }

    const opacity = layer.visible ? (layer.opacity ?? 0.9) : 0;
    const beforeId = dictLayerBeforeId(map);

    if (!map.getLayer(lid)) {
      map.addLayer(
        {
          id: lid,
          type: "raster",
          source: sid,
          paint: {
            "raster-opacity": opacity,
            "raster-fade-duration": 0,
            "raster-resampling": "linear",
          },
        },
        beforeId,
      );
    } else {
      map.setPaintProperty(lid, "raster-opacity", opacity);
      map.setPaintProperty(lid, "raster-resampling", "linear");
      if (beforeId && map.getLayer(beforeId)) {
        try {
          map.moveLayer(lid, beforeId);
        } catch {
          /* ignore */
        }
      }
    }
  } catch (err) {
    console.error("Erreur ajout source MapLibre :", err, {
      layerId: layer.id,
      imageUrl: layer.imageUrl,
      coordinates: layer.coordinates,
    });
  }
}

function removeDictLayer(
  map: MapLibreMap,
  id: string,
  sourceUrls: Map<string, string>,
) {
  const lid = mapLayerId(id);
  const sid = sourceId(id);
  if (map.getLayer(lid)) map.removeLayer(lid);
  if (map.getSource(sid)) map.removeSource(sid);
  sourceUrls.delete(sid);
}

function syncLayers(
  map: MapLibreMap,
  layers: DictLayer[],
  knownIds: Set<string>,
  sourceUrls: Map<string, string>,
) {
  const nextIds = new Set(layers.map((l) => l.id));

  for (const id of knownIds) {
    if (!nextIds.has(id)) {
      removeDictLayer(map, id, sourceUrls);
    }
  }

  for (const layer of layers) {
    upsertDictLayer(map, layer, sourceUrls);
  }

  knownIds.clear();
  for (const id of nextIds) knownIds.add(id);
}

function emptyMeasureCollection(): GeoJSON.FeatureCollection {
  return { type: "FeatureCollection", features: [] };
}

function ensureMeasureLayers(map: MapLibreMap) {
  if (!map.getSource(MEASURE_SRC)) {
    map.addSource(MEASURE_SRC, {
      type: "geojson",
      data: emptyMeasureCollection(),
    });
  }

  if (!map.getLayer(MEASURE_LINE)) {
    map.addLayer({
      id: MEASURE_LINE,
      type: "line",
      source: MEASURE_SRC,
      filter: ["==", ["get", "kind"], "segment"],
      layout: { "line-cap": "round", "line-join": "round" },
      paint: {
        "line-color": "#f8fafc",
        "line-width": 2.5,
        "line-opacity": 0.95,
      },
    });
  }

  if (!map.getLayer(MEASURE_LINE_DASH)) {
    map.addLayer({
      id: MEASURE_LINE_DASH,
      type: "line",
      source: MEASURE_SRC,
      filter: ["==", ["get", "kind"], "preview"],
      layout: { "line-cap": "round", "line-join": "round" },
      paint: {
        "line-color": "#38bdf8",
        "line-width": 2,
        "line-dasharray": [1.2, 1.6],
        "line-opacity": 0.95,
      },
    });
  }

  if (!map.getLayer(MEASURE_POINTS)) {
    map.addLayer({
      id: MEASURE_POINTS,
      type: "circle",
      source: MEASURE_SRC,
      filter: ["==", ["get", "kind"], "vertex"],
      paint: {
        "circle-radius": 4.5,
        "circle-color": "#0f172a",
        "circle-stroke-color": "#f8fafc",
        "circle-stroke-width": 2,
      },
    });
  }

  if (!map.getLayer(MEASURE_LABELS)) {
    map.addLayer({
      id: MEASURE_LABELS,
      type: "symbol",
      source: MEASURE_SRC,
      filter: ["==", ["get", "kind"], "label"],
      layout: {
        "text-field": ["get", "label"],
        "text-size": 12,
        "text-font": ["Open Sans Bold", "Arial Unicode MS Bold"],
        "text-allow-overlap": true,
        "text-ignore-placement": true,
        "text-anchor": "center",
        "text-offset": [0, 0],
      },
      paint: {
        "text-color": "#f8fafc",
        "text-halo-color": "#020617",
        "text-halo-width": 2.2,
        "text-halo-blur": 0.4,
      },
    });
  }
}

function buildMeasureGeoJSON(
  finished: MeasurePath[],
  draft: LngLatTuple[],
  cursor: LngLatTuple | null,
): GeoJSON.FeatureCollection {
  const features: GeoJSON.Feature[] = [];

  const pushPath = (coords: LngLatTuple[], previewTail?: LngLatTuple) => {
    for (let i = 0; i < coords.length; i++) {
      features.push({
        type: "Feature",
        properties: { kind: "vertex" },
        geometry: { type: "Point", coordinates: coords[i] },
      });
    }

    for (let i = 1; i < coords.length; i++) {
      const a = coords[i - 1];
      const b = coords[i];
      const dist = haversineDistanceMeters(a, b);
      features.push({
        type: "Feature",
        properties: { kind: "segment" },
        geometry: { type: "LineString", coordinates: [a, b] },
      });
      features.push({
        type: "Feature",
        properties: {
          kind: "label",
          label: formatDistanceMeters(dist),
        },
        geometry: { type: "Point", coordinates: midpoint(a, b) },
      });
    }

    if (previewTail && coords.length >= 1) {
      const a = coords[coords.length - 1];
      features.push({
        type: "Feature",
        properties: { kind: "preview" },
        geometry: {
          type: "LineString",
          coordinates: [a, previewTail],
        },
      });
    }

    if (coords.length >= 3 && !previewTail) {
      const total = pathLengthMeters(coords);
      features.push({
        type: "Feature",
        properties: {
          kind: "label",
          label: `Σ ${formatDistanceMeters(total)}`,
        },
        geometry: {
          type: "Point",
          coordinates: coords[coords.length - 1],
        },
      });
    }
  };

  for (const path of finished) {
    pushPath(path.coords);
  }
  pushPath(draft, cursor && draft.length > 0 ? cursor : undefined);

  return { type: "FeatureCollection", features };
}

function RulerIcon({ className }: { className?: string }) {
  return (
    <svg
      className={className}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.75"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden
    >
      <path d="M3.5 16.5 16.5 3.5l4 4L7.5 20.5l-4-4Z" />
      <path d="m7 13 1.5 1.5" />
      <path d="m10 10 1.5 1.5" />
      <path d="m13 7 1.5 1.5" />
    </svg>
  );
}

export default function MapView() {
  const containerRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<MapLibreMap | null>(null);
  const knownIdsRef = useRef<Set<string>>(new Set());
  const sourceUrlsRef = useRef<Map<string, string>>(new Map());
  const {
    layers,
    basemap,
    updateTransform,
    selectedLayerId,
    siteBounds,
    boundsNonce,
    focusNonce,
  } = useLayers();

  const selectedLayerIdRef = useRef(selectedLayerId);
  const updateTransformRef = useRef(updateTransform);
  const layersRef = useRef(layers);

  const [measureActive, setMeasureActive] = useState(false);
  const [draft, setDraft] = useState<LngLatTuple[]>([]);
  const [finished, setFinished] = useState<MeasurePath[]>([]);
  const [cursorLngLat, setCursorLngLat] = useState<LngLatTuple | null>(null);
  const [tooltip, setTooltip] = useState<{
    x: number;
    y: number;
    text: string;
  } | null>(null);

  const measureActiveRef = useRef(false);
  const draftRef = useRef<LngLatTuple[]>([]);
  const finishedRef = useRef<MeasurePath[]>([]);
  const cursorRef = useRef<LngLatTuple | null>(null);

  useEffect(() => {
    selectedLayerIdRef.current = selectedLayerId;
  }, [selectedLayerId]);
  useEffect(() => {
    updateTransformRef.current = updateTransform;
  }, [updateTransform]);
  useEffect(() => {
    layersRef.current = layers;
  }, [layers]);
  useEffect(() => {
    measureActiveRef.current = measureActive;
  }, [measureActive]);
  useEffect(() => {
    draftRef.current = draft;
  }, [draft]);
  useEffect(() => {
    finishedRef.current = finished;
  }, [finished]);
  useEffect(() => {
    cursorRef.current = cursorLngLat;
  }, [cursorLngLat]);

  const syncMeasureSource = useCallback(() => {
    const map = mapRef.current;
    if (!map?.isStyleLoaded()) return;
    ensureMeasureLayers(map);
    const src = map.getSource(MEASURE_SRC) as GeoJSONSource | undefined;
    if (!src) return;
    src.setData(
      buildMeasureGeoJSON(
        finishedRef.current,
        draftRef.current,
        cursorRef.current,
      ),
    );
  }, []);

  const clearMeasure = useCallback(() => {
    setDraft([]);
    setFinished([]);
    setCursorLngLat(null);
    setTooltip(null);
    draftRef.current = [];
    finishedRef.current = [];
    cursorRef.current = null;
    const map = mapRef.current;
    if (map?.isStyleLoaded()) {
      const src = map.getSource(MEASURE_SRC) as GeoJSONSource | undefined;
      src?.setData(emptyMeasureCollection());
    }
  }, []);

  const finishDraft = useCallback(() => {
    const d = draftRef.current;
    if (d.length >= 2) {
      const next: MeasurePath = {
        id: `m-${Date.now()}`,
        coords: [...d],
      };
      setFinished((prev) => {
        const updated = [...prev, next];
        finishedRef.current = updated;
        return updated;
      });
    }
    setDraft([]);
    draftRef.current = [];
    setCursorLngLat(null);
    cursorRef.current = null;
    setTooltip(null);
    queueMicrotask(() => syncMeasureSource());
  }, [syncMeasureSource]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    if (!containerRef.current || mapRef.current) return;

    let cancelled = false;
    let map: MapLibreMap | null = null;

    void (async () => {
      const maplibre = await import("maplibre-gl");
      if (cancelled || !containerRef.current || mapRef.current) return;

      const { Map, NavigationControl, ScaleControl, setWorkerUrl } = maplibre;

      // MapLibre v6 ESM : worker obligatoire, sinon MIME text/html (404 HTML)
      try {
        setWorkerUrl(`${window.location.origin}/maplibre-gl-worker.mjs`);
      } catch (err) {
        console.error("[MapView] setWorkerUrl échoué :", err);
      }

      map = new Map({
        container: containerRef.current,
        style: BASEMAP_STYLES.satellite,
        center: FRANCE_CENTER,
        zoom: 15,
        attributionControl: { compact: true },
      });

      map.addControl(new NavigationControl(), "bottom-right");
      map.addControl(
        new ScaleControl({ maxWidth: 120, unit: "metric" }),
        "bottom-left",
      );

      map.on("load", () => {
        if (map) ensureMeasureLayers(map);
      });

      map.on("click", (e: MapMouseEvent) => {
        if (!measureActiveRef.current) return;
        e.preventDefault();
        const pt: LngLatTuple = [e.lngLat.lng, e.lngLat.lat];
        setDraft((prev) => {
          const next = [...prev, pt];
          draftRef.current = next;
          return next;
        });
        queueMicrotask(() => syncMeasureSource());
      });

      map.on("mousemove", (e: MapMouseEvent) => {
        if (!measureActiveRef.current) {
          setTooltip(null);
          return;
        }
        const pt: LngLatTuple = [e.lngLat.lng, e.lngLat.lat];
        cursorRef.current = pt;
        setCursorLngLat(pt);

        const d = draftRef.current;
        if (d.length >= 1) {
          const seg = haversineDistanceMeters(d[d.length - 1], pt);
          const total = pathLengthMeters(d) + seg;
          const text =
            d.length === 1
              ? formatDistanceMeters(seg)
              : `${formatDistanceMeters(seg)} · Σ ${formatDistanceMeters(total)}`;
          setTooltip({ x: e.point.x, y: e.point.y, text });
        } else {
          setTooltip(null);
        }
        syncMeasureSource();
      });

      map.on("contextmenu", (e: MapMouseEvent) => {
        e.preventDefault();
        if (measureActiveRef.current) {
          finishDraft();
          return;
        }
        const currentSelected = selectedLayerIdRef.current;
        if (!currentSelected) return;
        const layer = layersRef.current.find((l) => l.id === currentSelected);
        if (layer?.locked) return;
        updateTransformRef.current(currentSelected, {
          centerLng: e.lngLat.lng,
          centerLat: e.lngLat.lat,
        });
      });

      if (cancelled) {
        map.remove();
        return;
      }
      mapRef.current = map;
    })();

    return () => {
      cancelled = true;
      if (mapRef.current) {
        mapRef.current.remove();
        mapRef.current = null;
      } else {
        map?.remove();
      }
      knownIdsRef.current.clear();
      sourceUrlsRef.current.clear();
    };
  }, [finishDraft, syncMeasureSource]);

  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") {
        if (draftRef.current.length > 0 || finishedRef.current.length > 0) {
          clearMeasure();
        } else if (measureActiveRef.current) {
          setMeasureActive(false);
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [clearMeasure]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    const canvas = map.getCanvas();
    const container = map.getCanvasContainer();
    if (measureActive) {
      canvas.style.cursor = "crosshair";
      container.classList.add("measure-active");
      ensureMeasureLayers(map);
      syncMeasureSource();
    } else {
      canvas.style.cursor = "";
      container.classList.remove("measure-active");
      setTooltip(null);
      setCursorLngLat(null);
      cursorRef.current = null;
      if (draftRef.current.length > 0) {
        finishDraft();
      }
    }
  }, [measureActive, finishDraft, syncMeasureSource]);

  useEffect(() => {
    syncMeasureSource();
  }, [draft, finished, cursorLngLat, syncMeasureSource]);

  const basemapReadyRef = useRef(false);
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    if (!basemapReadyRef.current) {
      basemapReadyRef.current = true;
      return;
    }

    const reapply = () => {
      knownIdsRef.current.clear();
      syncLayers(
        map,
        layersRef.current,
        knownIdsRef.current,
        sourceUrlsRef.current,
      );
      ensureMeasureLayers(map);
      syncMeasureSource();
    };

    map.once("style.load", reapply);
    map.setStyle(BASEMAP_STYLES[basemap]);
  }, [basemap, syncMeasureSource]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    const apply = () => {
      syncLayers(map, layers, knownIdsRef.current, sourceUrlsRef.current);
      ensureMeasureLayers(map);
      syncMeasureSource();
    };

    if (map.isStyleLoaded()) {
      apply();
    } else {
      map.once("load", apply);
    }
  }, [layers, syncMeasureSource]);

  // Auto-focus : import (boundsNonce), sélection, ou bouton "Centrer sur le plan"
  const lastFocusNonceRef = useRef(0);
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (!selectedLayerId && boundsNonce === 0 && focusNonce === 0) return;

    const fit = () => {
      const selected =
        (selectedLayerId &&
          layersRef.current.find((l) => l.id === selectedLayerId)) ||
        null;
      const target =
        selected ??
        layersRef.current.find((l) => l.visible) ??
        layersRef.current[0];

      if (!target) {
        if (siteBounds) {
          const b = sanitizeBounds(siteBounds);
          const sw = ensureLngLat([b.west, b.south]);
          const ne = ensureLngLat([b.east, b.north]);
          map.fitBounds([sw, ne], {
            padding: 80,
            maxZoom: 18,
            duration: 1500,
          });
        }
        return;
      }

      // Clic viseur → flyTo centre + zoom 17
      if (focusNonce !== lastFocusNonceRef.current) {
        lastFocusNonceRef.current = focusNonce;
        flyToLayer(map, target);
        return;
      }

      fitMapToCoordinates(map, layerCoordinates(target));
    };

    if (map.isStyleLoaded()) {
      fit();
    } else {
      map.once("load", fit);
    }
  }, [selectedLayerId, focusNonce, boundsNonce, siteBounds]);

  const hasMeasure =
    draft.length > 0 || finished.length > 0 || measureActive;

  return (
    <div className="absolute inset-0 h-full w-full">
      <div ref={containerRef} className="absolute inset-0 h-full w-full" />

      <div className="pointer-events-none absolute top-4 left-1/2 z-20 flex -translate-x-1/2 flex-col items-center gap-2 sm:left-auto sm:right-[340px] sm:translate-x-0">
        <div className="pointer-events-auto flex items-center gap-1 rounded-xl border border-slate-700/80 bg-slate-950/90 p-1 shadow-xl backdrop-blur-md">
          <button
            type="button"
            title={
              measureActive
                ? "Désactiver l'outil de mesure"
                : "Mesurer une distance"
            }
            aria-pressed={measureActive}
            onClick={() => setMeasureActive((v) => !v)}
            className={`flex h-9 w-9 items-center justify-center rounded-lg transition ${
              measureActive
                ? "bg-sky-500 text-slate-950"
                : "text-slate-200 hover:bg-slate-800"
            }`}
          >
            <RulerIcon className="h-5 w-5" />
          </button>
          {hasMeasure && (
            <button
              type="button"
              title="Effacer la mesure (Échap)"
              onClick={clearMeasure}
              className="rounded-lg px-2.5 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-800 hover:text-white"
            >
              Effacer
            </button>
          )}
        </div>
        {measureActive && (
          <p className="pointer-events-none max-w-[240px] rounded-md bg-slate-950/85 px-2.5 py-1 text-center text-[11px] leading-snug text-slate-300 shadow">
            Clic : points · Clic droit : terminer · Échap : effacer
          </p>
        )}
      </div>

      {measureActive && tooltip && (
        <div
          className="pointer-events-none absolute z-30 -translate-x-1/2 -translate-y-[140%] rounded-md border border-slate-500/80 bg-slate-950/95 px-2.5 py-1 font-mono text-xs font-semibold tracking-wide text-white shadow-lg"
          style={{ left: tooltip.x, top: tooltip.y }}
        >
          {tooltip.text}
        </div>
      )}
    </div>
  );
}
