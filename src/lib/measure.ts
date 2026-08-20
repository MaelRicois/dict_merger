/** Distance géodésique (Haversine) et formatage pour l'outil de mesure. */

const EARTH_RADIUS_M = 6_371_008.8; // rayon moyen WGS84 (m)

export type LngLatTuple = [number, number];

/** Distance orthodromique entre deux points WGS84, en mètres. */
export function haversineDistanceMeters(
  a: LngLatTuple,
  b: LngLatTuple,
): number {
  const toRad = (d: number) => (d * Math.PI) / 180;
  const [lng1, lat1] = a;
  const [lng2, lat2] = b;
  const φ1 = toRad(lat1);
  const φ2 = toRad(lat2);
  const Δφ = toRad(lat2 - lat1);
  const Δλ = toRad(lng2 - lng1);
  const s =
    Math.sin(Δφ / 2) ** 2 +
    Math.cos(φ1) * Math.cos(φ2) * Math.sin(Δλ / 2) ** 2;
  return 2 * EARTH_RADIUS_M * Math.asin(Math.min(1, Math.sqrt(s)));
}

/** Longueur cumulée d'une polyligne [lng, lat][]. */
export function pathLengthMeters(coords: LngLatTuple[]): number {
  let total = 0;
  for (let i = 1; i < coords.length; i++) {
    total += haversineDistanceMeters(coords[i - 1], coords[i]);
  }
  return total;
}

/** Étiquette lisible (2 décimales), bascule en km au-delà de 1000 m. */
export function formatDistanceMeters(meters: number): string {
  if (!Number.isFinite(meters) || meters < 0) return "0.00 m";
  if (meters >= 1000) {
    return `${(meters / 1000).toFixed(2)} km`;
  }
  return `${meters.toFixed(2)} m`;
}

export function midpoint(
  a: LngLatTuple,
  b: LngLatTuple,
): LngLatTuple {
  return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
}
