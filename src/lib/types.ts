import type { ImageCoordinates } from "./geo";

export type BasemapId = "satellite" | "osm";

export interface GeorefTransform {
  /** Longitude du centre du calque */
  centerLng: number;
  /** Latitude du centre du calque */
  centerLat: number;
  /** Largeur du calque en mètres */
  widthMeters: number;
  /** Hauteur du calque en mètres */
  heightMeters: number;
  /** Rotation en degrés (horaire) */
  rotation: number;
}

export interface DictLayer {
  id: string;
  name: string;
  /** URL de l'image (data URL locale ou /api/jobs/...) */
  imageUrl: string;
  opacity: number;
  visible: boolean;
  transform: GeorefTransform;
  /** Coins WGS84 MapLibre (TL,TR,BR,BL) si géoréf pipeline */
  coordinates?: ImageCoordinates;
  /** Identifiant concessionnaire (enedis, eau_bordeaux, ...) */
  operator?: string;
  /** Calque issu de la pipeline (géoréf verrouillé) */
  locked?: boolean;
  /** Dimensions natives (px) */
  pixelWidth: number;
  pixelHeight: number;
  createdAt: number;
}

export const DEFAULT_TRANSFORM: GeorefTransform = {
  centerLng: 2.3522,
  centerLat: 48.8566,
  widthMeters: 200,
  heightMeters: 200,
  rotation: 0,
};
