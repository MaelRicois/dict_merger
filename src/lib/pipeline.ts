import type { ImageCoordinates } from "./geo";
import type { GeorefTransform } from "./types";

export type SiteBounds = {
  west: number;
  south: number;
  east: number;
  north: number;
};

export type PipelineLayerPayload = {
  id: string;
  name: string;
  operator: string;
  imageUrl: string;
  coordinates: ImageCoordinates;
  pixelWidth: number;
  pixelHeight: number;
};

export type PipelineUploadResponse = {
  ok: boolean;
  jobId: string;
  bounds: SiteBounds | null;
  operators: string[];
  layers: PipelineLayerPayload[];
  /** Concessionnaires sans réseau (GRDF, etc.) — pas d'erreur */
  notices?: OperatorNotice[];
  /** Fiches sécurité / urgences DICT */
  safetySheets?: DictSafetyMetadata[];
  downloads: {
    png: string | null;
    tif: string | null;
    kmz: string | null;
    kml: string | null;
  };
  logTail?: string;
  error?: string;
  detail?: string;
};

/** Récépissé traité sans calque cartographique */
export type OperatorNotice = {
  success: boolean;
  concessionnaire: string;
  operatorId: string;
  hasNetwork: boolean;
  message: string;
  file?: string;
  status?: string;
};

/** Métadonnées réglementaires extraites du PDF DICT */
export type DictSafetyMetadata = {
  concessionnaire: string;
  operator_id: string;
  type_ouvrage: string;
  urgence_tel: string | null;
  reference: string | null;
  date_reponse?: string | null;
  validite: string | null;
  classe_precision: string | null;
  points_vigilance: string[];
};

export type SynthesisDownloads = {
  png: string | null;
  tif: string | null;
  kmz: string | null;
  kml: string | null;
};

/** Centre + dimensions approx. depuis une emprise WGS84 (pour le panneau géoréf). */
export function boundsToTransform(bounds: SiteBounds): GeorefTransform {
  // Sanitize au cas où west/east porteraient des latitudes
  let { west, south, east, north } = bounds;
  if (
    (Math.abs(west) > 20 || Math.abs(east) > 20) &&
    Math.abs(south) < 20 &&
    Math.abs(north) < 20
  ) {
    [west, east, south, north] = [
      Math.min(south, north),
      Math.max(south, north),
      Math.min(west, east),
      Math.max(west, east),
    ];
  }
  const centerLng = (west + east) / 2;
  const centerLat = (south + north) / 2;
  const latRad = (centerLat * Math.PI) / 180;
  const mPerDegLat = 111_320;
  const mPerDegLng = 111_320 * Math.cos(latRad);
  const widthMeters = Math.abs(east - west) * mPerDegLng;
  const heightMeters = Math.abs(north - south) * mPerDegLat;
  return {
    centerLng,
    centerLat,
    widthMeters,
    heightMeters,
    rotation: 0,
  };
}
