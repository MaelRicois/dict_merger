import type { GeorefTransform } from "./types";

/** Coordonnées MapLibre image source : TL, TR, BR, BL en [lng, lat] */
export type ImageCoordinates = [
  [number, number],
  [number, number],
  [number, number],
  [number, number],
];

const EARTH_RADIUS_M = 6_371_000;

/** France métropolitaine — plages absolues [longitude, latitude] */
export const FR_LNG_MIN = -5.5;
export const FR_LNG_MAX = 10.0;
export const FR_LAT_MIN = 41.0;
export const FR_LAT_MAX = 51.5;

/** Déplace un point (lng, lat) d'un offset est/nord en mètres */
export function offsetLngLat(
  lng: number,
  lat: number,
  eastMeters: number,
  northMeters: number,
): [number, number] {
  const dLat = (northMeters / EARTH_RADIUS_M) * (180 / Math.PI);
  const dLng =
    (eastMeters / (EARTH_RADIUS_M * Math.cos((lat * Math.PI) / 180))) *
    (180 / Math.PI);
  return [lng + dLng, lat + dLat];
}

function looksLikeLat(v: number): boolean {
  return v >= FR_LAT_MIN && v <= FR_LAT_MAX;
}

function looksLikeLonFr(v: number): boolean {
  return v >= FR_LNG_MIN && v <= FR_LNG_MAX;
}

/**
 * Garantit strictement [longitude, latitude] pour MapLibre / GeoJSON.
 * Règle France : lon ∈ [-5.5, 10], lat ∈ [41, 51.5].
 * Si inversion flagrante (premier > 35 et second < 15) → swap.
 */
export function ensureLngLat(coord: [number, number]): [number, number] {
  let a = Number(coord[0]);
  let b = Number(coord[1]);
  if (!Number.isFinite(a) || !Number.isFinite(b)) {
    return [a, b];
  }
  // |x| > 30 → latitude inversée (ex. 44.8 en premier) → swap immédiat
  if (Math.abs(a) > 30) {
    [a, b] = [b, a];
  }
  // Inversion flagrante : lat en premier (~44), lon en second (~-0.5)
  if (a > 35 && b < 15) {
    return [b, a];
  }
  if (looksLikeLonFr(a) && looksLikeLat(b)) return [a, b];
  if (looksLikeLonFr(b) && looksLikeLat(a)) return [b, a];
  if (Math.abs(a) > 20 && Math.abs(b) < 20) return [b, a];
  return [a, b];
}

/** @deprecated préférer ensureLngLat */
export function normalizeLngLat(a: number, b: number): [number, number] {
  return ensureLngLat([a, b]);
}

/**
 * Normalise 4 coins image MapLibre : chaque point en [lng, lat],
 * ordre canonique TL, TR, BR, BL =
 * [lon_min, lat_max], [lon_max, lat_max], [lon_max, lat_min], [lon_min, lat_min].
 */
export function sanitizeImageCoordinates(
  coords: ImageCoordinates | [number, number][],
): ImageCoordinates {
  const pts = coords.map((c) => ensureLngLat([c[0], c[1]]));
  const lngs = pts.map((p) => p[0]);
  const lats = pts.map((p) => p[1]);
  const west = Math.min(...lngs);
  const east = Math.max(...lngs);
  const south = Math.min(...lats);
  const north = Math.max(...lats);
  return [
    [west, north],
    [east, north],
    [east, south],
    [west, south],
  ];
}

export function sanitizeBounds(bounds: {
  west: number;
  south: number;
  east: number;
  north: number;
}): { west: number; south: number; east: number; north: number } {
  const { west, south, east, north } = bounds;
  // Si west/east ressemblent a des latitudes → axes inverses
  if (
    (looksLikeLat(west) || looksLikeLat(east)) &&
    (looksLikeLonFr(south) || looksLikeLonFr(north))
  ) {
    return {
      west: Math.min(south, north),
      east: Math.max(south, north),
      south: Math.min(west, east),
      north: Math.max(west, east),
    };
  }
  return {
    west: Math.min(west, east),
    east: Math.max(west, east),
    south: Math.min(south, north),
    north: Math.max(south, north),
  };
}

/** Emprise [[minLng, minLat], [maxLng, maxLat]] depuis 4 coins validés */
export function coordinatesToFitBounds(
  coords: ImageCoordinates | [number, number][],
): [[number, number], [number, number]] {
  const s = sanitizeImageCoordinates(coords);
  const lngs = s.map((c) => c[0]);
  const lats = s.map((c) => c[1]);
  return [
    [Math.min(...lngs), Math.min(...lats)],
    [Math.max(...lngs), Math.max(...lats)],
  ];
}

/** Coins MapLibre depuis une emprise : TL TR BR BL = [lon,lat] */
export function boundsToImageCoordinates(bounds: {
  west: number;
  south: number;
  east: number;
  north: number;
}): ImageCoordinates {
  const b = sanitizeBounds(bounds);
  return [
    [b.west, b.north],
    [b.east, b.north],
    [b.east, b.south],
    [b.west, b.south],
  ];
}

/**
 * Calcule les 4 coins d'une image géoréférencée
 * à partir du centre, des dimensions et de la rotation.
 */
export function transformToCoordinates(
  transform: GeorefTransform,
): ImageCoordinates {
  const [centerLng, centerLat] = ensureLngLat([
    transform.centerLng,
    transform.centerLat,
  ]);
  const { widthMeters, heightMeters, rotation } = transform;
  const halfW = widthMeters / 2;
  const halfH = heightMeters / 2;
  const rad = (rotation * Math.PI) / 180;
  const cos = Math.cos(rad);
  const sin = Math.sin(rad);

  // Coins locaux (est, nord) avant rotation, ordre TL TR BR BL
  const localCorners: [number, number][] = [
    [-halfW, halfH],
    [halfW, halfH],
    [halfW, -halfH],
    [-halfW, -halfH],
  ];

  const raw = localCorners.map(([x, y]) => {
    const east = x * cos - y * sin;
    const north = x * sin + y * cos;
    return offsetLngLat(centerLng, centerLat, east, north);
  }) as ImageCoordinates;
  return sanitizeImageCoordinates(raw);
}

/** Décale les 4 coins MapLibre d'un offset est/nord (mètres). */
export function shiftImageCoordinates(
  coords: ImageCoordinates,
  eastMeters: number,
  northMeters: number,
): ImageCoordinates {
  if (!eastMeters && !northMeters) return sanitizeImageCoordinates(coords);
  return sanitizeImageCoordinates(
    coords.map(([lng, lat]) => {
      const [lo, la] = ensureLngLat([lng, lat]);
      return offsetLngLat(lo, la, eastMeters, northMeters);
    }),
  );
}

/** Conserve le ratio d'aspect PDF pour la hauteur à partir de la largeur */
export function heightFromWidth(
  widthMeters: number,
  pixelWidth: number,
  pixelHeight: number,
): number {
  if (pixelWidth <= 0) return widthMeters;
  return widthMeters * (pixelHeight / pixelWidth);
}
