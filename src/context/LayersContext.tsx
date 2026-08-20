"use client";

import {
  createContext,
  useCallback,
  useContext,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import {
  ensureLngLat,
  heightFromWidth,
  sanitizeBounds,
  sanitizeImageCoordinates,
} from "@/lib/geo";
import {
  boundsToTransform,
  type DictSafetyMetadata,
  type OperatorNotice,
  type PipelineUploadResponse,
  type SiteBounds,
  type SynthesisDownloads,
} from "@/lib/pipeline";
import {
  type BasemapId,
  type DictLayer,
  type GeorefTransform,
} from "@/lib/types";

interface LayersContextValue {
  layers: DictLayer[];
  /** Concessionnaires sans réseau (badge info, pas d'erreur) */
  notices: OperatorNotice[];
  /** Fiches sécurité / urgences DICT */
  safetySheets: DictSafetyMetadata[];
  selectedLayerId: string | null;
  basemap: BasemapId;
  isImporting: boolean;
  importError: string | null;
  siteBounds: SiteBounds | null;
  jobId: string | null;
  downloads: SynthesisDownloads | null;
  setBasemap: (id: BasemapId) => void;
  selectLayer: (id: string | null) => void;
  /** Sélectionne + force un fitBounds sur le calque */
  focusLayer: (id: string) => void;
  importPdfs: (files: File[]) => Promise<void>;
  removeLayer: (id: string) => void;
  setOpacity: (id: string, opacity: number) => void;
  setVisible: (id: string, visible: boolean) => void;
  updateTransform: (id: string, patch: Partial<GeorefTransform>) => void;
  clearImportError: () => void;
  clearSiteBoundsPulse: () => void;
  boundsNonce: number;
  focusNonce: number;
}

const LayersContext = createContext<LayersContextValue | null>(null);

const EMPTY_DOWNLOADS: SynthesisDownloads = {
  png: null,
  tif: null,
  kmz: null,
  kml: null,
};

/** Identifiant MapLibre / store stable par concessionnaire (ex. layer-enedis). */
export function stableLayerId(operatorOrId: string): string {
  const slug = operatorOrId
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
  const base = slug || "unknown";
  return base.startsWith("layer-") ? base : `layer-${base}`;
}

function operatorKey(layer: { operator?: string; id: string }): string {
  const raw = (layer.operator || layer.id.replace(/^layer-/, "")).toLowerCase();
  return raw.replace(/[^a-z0-9_]+/g, "_") || layer.id;
}

function defaultOpacity(operator?: string): number {
  if (operator === "eau_bordeaux") return 0.85;
  if (operator === "orange") return 0.9;
  return 0.75;
}

function mergeSiteBounds(
  prev: SiteBounds | null,
  next: SiteBounds | null,
): SiteBounds | null {
  if (!next) return prev;
  if (!prev) return next;
  return {
    west: Math.min(prev.west, next.west),
    south: Math.min(prev.south, next.south),
    east: Math.max(prev.east, next.east),
    north: Math.max(prev.north, next.north),
  };
}

/**
 * Fusionne les calques entrants dans la liste existante :
 * - pas de reset global
 * - doublons évités par concessionnaire
 * - opacité / visibilité conservées si le réseau était déjà chargé
 */
function mergeLayersCumulative(
  prev: DictLayer[],
  incoming: DictLayer[],
): { layers: DictLayer[]; addedOrUpdatedIds: string[] } {
  const byOp = new Map<string, DictLayer>();
  for (const layer of prev) {
    byOp.set(operatorKey(layer), layer);
  }

  const addedOrUpdatedIds: string[] = [];
  for (const layer of incoming) {
    const key = operatorKey(layer);
    const existing = byOp.get(key);
    if (existing) {
      byOp.set(key, {
        ...layer,
        id: existing.id,
        opacity: existing.opacity,
        visible: existing.visible,
        createdAt: existing.createdAt,
      });
      addedOrUpdatedIds.push(existing.id);
    } else {
      byOp.set(key, layer);
      addedOrUpdatedIds.push(layer.id);
    }
  }

  // Ordre stable : anciens d'abord, puis nouveaux appendus
  const order: string[] = [];
  const seen = new Set<string>();
  for (const layer of prev) {
    const key = operatorKey(layer);
    if (byOp.has(key) && !seen.has(key)) {
      order.push(key);
      seen.add(key);
    }
  }
  for (const layer of incoming) {
    const key = operatorKey(layer);
    if (byOp.has(key) && !seen.has(key)) {
      order.push(key);
      seen.add(key);
    }
  }
  for (const key of byOp.keys()) {
    if (!seen.has(key)) order.push(key);
  }

  return {
    layers: order.map((k) => byOp.get(k)!),
    addedOrUpdatedIds,
  };
}

function mergeNoticesCumulative(
  prev: OperatorNotice[],
  incoming: OperatorNotice[],
  layers: DictLayer[],
): OperatorNotice[] {
  const layerOps = new Set(
    layers.map((l) => (l.operator || "").toLowerCase()).filter(Boolean),
  );
  const byOp = new Map<string, OperatorNotice>();
  for (const n of prev) {
    const key = (n.operatorId || n.concessionnaire).toLowerCase();
    if (!layerOps.has(key)) byOp.set(key, n);
  }
  for (const n of incoming) {
    const key = (n.operatorId || n.concessionnaire).toLowerCase();
    if (layerOps.has(key)) continue;
    byOp.set(key, n);
  }
  return Array.from(byOp.values());
}

function mergeSafetySheetsCumulative(
  prev: DictSafetyMetadata[],
  incoming: DictSafetyMetadata[],
): DictSafetyMetadata[] {
  const byOp = new Map<string, DictSafetyMetadata>();
  for (const s of prev) {
    byOp.set(s.operator_id.toLowerCase(), s);
  }
  for (const s of incoming) {
    byOp.set(s.operator_id.toLowerCase(), s);
  }
  return Array.from(byOp.values());
}

export function LayersProvider({ children }: { children: ReactNode }) {
  const [layers, setLayers] = useState<DictLayer[]>([]);
  const [notices, setNotices] = useState<OperatorNotice[]>([]);
  const [safetySheets, setSafetySheets] = useState<DictSafetyMetadata[]>([]);
  const [selectedLayerId, setSelectedLayerId] = useState<string | null>(null);
  const [basemap, setBasemap] = useState<BasemapId>("satellite");
  const [isImporting, setIsImporting] = useState(false);
  const [importError, setImportError] = useState<string | null>(null);
  const [siteBounds, setSiteBounds] = useState<SiteBounds | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [downloads, setDownloads] = useState<SynthesisDownloads | null>(null);
  const [boundsNonce, setBoundsNonce] = useState(0);
  const [focusNonce, setFocusNonce] = useState(0);

  const selectLayer = useCallback((id: string | null) => {
    setSelectedLayerId(id);
  }, []);

  const focusLayer = useCallback((id: string) => {
    setSelectedLayerId(id);
    setFocusNonce((n) => n + 1);
  }, []);

  const clearSiteBoundsPulse = useCallback(() => {
    /* reserved: MapView consumes boundsNonce once */
  }, []);

  const importPdfs = useCallback(async (files: File[]) => {
    const pdfs = files.filter(
      (f) =>
        f.type === "application/pdf" ||
        f.name.toLowerCase().endsWith(".pdf"),
    );
    if (pdfs.length === 0) {
      setImportError("Aucun fichier PDF valide sélectionné.");
      return;
    }

    setIsImporting(true);
    setImportError(null);

    try {
      const form = new FormData();
      for (const file of pdfs) {
        form.append("files", file, file.name);
      }

      const res = await fetch("/api/upload", {
        method: "POST",
        body: form,
      });

      const payload = (await res.json()) as PipelineUploadResponse & {
        error?: string;
        detail?: string;
      };

      if (!res.ok || !payload.ok) {
        throw new Error(
          payload.error ||
            payload.detail ||
            `Échec pipeline (HTTP ${res.status})`,
        );
      }

      const incomingNotices: OperatorNotice[] = Array.isArray(payload.notices)
        ? payload.notices.filter((n) => n && n.hasNetwork === false)
        : [];
      const incomingSafety: DictSafetyMetadata[] = Array.isArray(
        payload.safetySheets,
      )
        ? payload.safetySheets.filter(
            (s) => s && typeof s.operator_id === "string" && s.operator_id,
          )
        : [];

      const safeBounds = payload.bounds
        ? sanitizeBounds(payload.bounds)
        : null;
      const created: DictLayer[] = (payload.layers ?? []).map((layer, index) => {
        const coordinates = sanitizeImageCoordinates(
          layer.coordinates.map((c) => ensureLngLat([c[0], c[1]])),
        );
        const [tl, , br] = coordinates;
        const op = layer.operator || layer.id;
        return {
          id: stableLayerId(op),
          name: layer.name,
          operator: layer.operator,
          imageUrl: layer.imageUrl,
          opacity: defaultOpacity(layer.operator),
          visible: true,
          locked: true,
          coordinates,
          pixelWidth: layer.pixelWidth || 1,
          pixelHeight: layer.pixelHeight || 1,
          createdAt: Date.now() + index,
          transform: boundsToTransform({
            west: Math.min(tl[0], br[0]),
            east: Math.max(tl[0], br[0]),
            north: Math.max(tl[1], br[1]),
            south: Math.min(tl[1], br[1]),
          }),
        };
      });

      let mergedIds: string[] = [];
      let mergedLayers: DictLayer[] = created;
      setLayers((prev) => {
        const { layers: merged, addedOrUpdatedIds } = mergeLayersCumulative(
          prev,
          created,
        );
        mergedIds = addedOrUpdatedIds;
        mergedLayers = merged;
        return merged;
      });
      setNotices((prevNotices) =>
        mergeNoticesCumulative(prevNotices, incomingNotices, mergedLayers),
      );
      setSafetySheets((prev) =>
        mergeSafetySheetsCumulative(prev, incomingSafety),
      );

      setSelectedLayerId((curr) => {
        if (mergedIds.length > 0) return mergedIds[mergedIds.length - 1];
        return curr;
      });
      setSiteBounds((prev) => mergeSiteBounds(prev, safeBounds));
      setJobId(payload.jobId);
      setDownloads(payload.downloads ?? EMPTY_DOWNLOADS);
      if (safeBounds || created.length > 0) {
        setBoundsNonce((n) => n + 1);
      }
      if (mergedIds.length > 0) {
        setFocusNonce((n) => n + 1);
      }
      setImportError(null);
    } catch (err) {
      console.error(err);
      setImportError(
        err instanceof Error
          ? err.message
          : "Erreur lors du traitement des PDF.",
      );
    } finally {
      setIsImporting(false);
    }
  }, []);

  const removeLayer = useCallback((id: string) => {
    setLayers((prev) => prev.filter((l) => l.id !== id));
    setSelectedLayerId((curr) => (curr === id ? null : curr));
  }, []);

  const setOpacity = useCallback((id: string, opacity: number) => {
    setLayers((prev) =>
      prev.map((l) =>
        l.id === id ? { ...l, opacity: Math.min(1, Math.max(0, opacity)) } : l,
      ),
    );
  }, []);

  const setVisible = useCallback((id: string, visible: boolean) => {
    setLayers((prev) =>
      prev.map((l) => (l.id === id ? { ...l, visible } : l)),
    );
  }, []);

  const updateTransform = useCallback(
    (id: string, patch: Partial<GeorefTransform>) => {
      setLayers((prev) =>
        prev.map((l) => {
          if (l.id !== id) return l;
          if (l.locked && l.coordinates) {
            // Calques pipeline : géoréf automatique, pas de réglage manuel
            return l;
          }
          const next = { ...l.transform, ...patch };
          if (
            patch.widthMeters !== undefined &&
            patch.heightMeters === undefined
          ) {
            next.heightMeters = heightFromWidth(
              next.widthMeters,
              l.pixelWidth,
              l.pixelHeight,
            );
          }
          return { ...l, transform: next, coordinates: undefined };
        }),
      );
    },
    [],
  );

  const clearImportError = useCallback(() => setImportError(null), []);

  const value = useMemo(
    () => ({
      layers,
      notices,
      safetySheets,
      selectedLayerId,
      basemap,
      isImporting,
      importError,
      siteBounds,
      jobId,
      downloads,
      boundsNonce,
      focusNonce,
      setBasemap,
      selectLayer,
      focusLayer,
      importPdfs,
      removeLayer,
      setOpacity,
      setVisible,
      updateTransform,
      clearImportError,
      clearSiteBoundsPulse,
    }),
    [
      layers,
      notices,
      safetySheets,
      selectedLayerId,
      basemap,
      isImporting,
      importError,
      siteBounds,
      jobId,
      downloads,
      boundsNonce,
      focusNonce,
      selectLayer,
      focusLayer,
      importPdfs,
      removeLayer,
      setOpacity,
      setVisible,
      updateTransform,
      clearImportError,
      clearSiteBoundsPulse,
    ],
  );

  return (
    <LayersContext.Provider value={value}>{children}</LayersContext.Provider>
  );
}

export function useLayers() {
  const ctx = useContext(LayersContext);
  if (!ctx) {
    throw new Error("useLayers doit être utilisé dans LayersProvider");
  }
  return ctx;
}
