import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { promises as fs } from "node:fs";
import path from "node:path";
import { NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 600;

const ROOT = process.cwd();
const WORKDIR = path.join(ROOT, ".workdir", "jobs");

type Bounds = {
  west: number;
  south: number;
  east: number;
  north: number;
};

type MapCoordinates = [
  [number, number],
  [number, number],
  [number, number],
  [number, number],
];

type ApiLayer = {
  id: string;
  name: string;
  operator: string;
  imagePath: string;
  imageUrl: string;
  coordinates: MapCoordinates;
  pixelWidth: number;
  pixelHeight: number;
};

function boundsToCoordinates(b: Bounds): MapCoordinates {
  // TL, TR, BR, BL — toujours [longitude, latitude]
  // = [ [lon_min, lat_max], [lon_max, lat_max], [lon_max, lat_min], [lon_min, lat_min] ]
  const west = Math.min(b.west, b.east);
  const east = Math.max(b.west, b.east);
  const south = Math.min(b.south, b.north);
  const north = Math.max(b.south, b.north);
  // Corrige inversion axes si west~latitude France
  if (
    (Math.abs(west) > 20 || Math.abs(east) > 20) &&
    Math.abs(south) < 20 &&
    Math.abs(north) < 20
  ) {
    const w = Math.min(south, north);
    const e = Math.max(south, north);
    const s = Math.min(west, east);
    const n = Math.max(west, east);
    return [
      [w, n],
      [e, n],
      [e, s],
      [w, s],
    ];
  }
  return [
    [west, north],
    [east, north],
    [east, south],
    [west, south],
  ];
}

function asBounds(value: unknown): Bounds | null {
  if (!value || typeof value !== "object") return null;
  const b = value as Record<string, unknown>;
  const west = Number(b.west);
  const south = Number(b.south);
  const east = Number(b.east);
  const north = Number(b.north);
  if (![west, south, east, north].every((n) => Number.isFinite(n))) return null;
  return { west, south, east, north };
}

function ensureLngLatApi(coord: [number, number]): [number, number] {
  let [a, b] = coord;
  if (!Number.isFinite(a) || !Number.isFinite(b)) return [a, b];
  if (Math.abs(a) > 30) [a, b] = [b, a];
  if (a > 35 && b < 15) return [b, a];
  const lonOk = a >= -5.5 && a <= 10.0;
  const latOk = b >= 41.0 && b <= 51.5;
  if (!lonOk || !latOk) {
    if (b >= -5.5 && b <= 10.0 && a >= 41.0 && a <= 51.5) return [b, a];
  }
  return [a, b];
}

function asCoordinates(value: unknown): MapCoordinates | null {
  if (!Array.isArray(value) || value.length !== 4) return null;
  const pts: [number, number][] = [];
  for (const pt of value) {
    if (!Array.isArray(pt) || pt.length < 2) return null;
    const lng = Number(pt[0]);
    const lat = Number(pt[1]);
    if (!Number.isFinite(lng) || !Number.isFinite(lat)) return null;
    pts.push(ensureLngLatApi([lng, lat]));
  }
  const lngs = pts.map((c) => c[0]);
  const lats = pts.map((c) => c[1]);
  const west = Math.min(...lngs);
  const east = Math.max(...lngs);
  const south = Math.min(...lats);
  const north = Math.max(...lats);
  if (east - west < 1e-9 || north - south < 1e-9) return null;
  // TL, TR, BR, BL
  return [
    [west, north],
    [east, north],
    [east, south],
    [west, south],
  ];
}

function coordinatesToBounds(coords: MapCoordinates): Bounds {
  const lngs = coords.map((c) => c[0]);
  const lats = coords.map((c) => c[1]);
  return {
    west: Math.min(...lngs),
    east: Math.max(...lngs),
    south: Math.min(...lats),
    north: Math.max(...lats),
  };
}

function mergeBounds(a: Bounds | null, b: Bounds | null): Bounds | null {
  if (!a) return b;
  if (!b) return a;
  return {
    west: Math.min(a.west, b.west),
    east: Math.max(a.east, b.east),
    south: Math.min(a.south, b.south),
    north: Math.max(a.north, b.north),
  };
}

async function readJson(filePath: string): Promise<Record<string, unknown> | null> {
  try {
    const raw = await fs.readFile(filePath, "utf8");
    return JSON.parse(raw) as Record<string, unknown>;
  } catch {
    return null;
  }
}

export type OperatorNotice = {
  success: boolean;
  concessionnaire: string;
  operatorId: string;
  hasNetwork: boolean;
  message: string;
  file?: string;
  status?: string;
};

async function collectNoNetworkNotices(
  exportDir: string,
): Promise<OperatorNotice[]> {
  const notices: OperatorNotice[] = [];
  const seen = new Set<string>();

  const push = (n: OperatorNotice) => {
    const key = `${n.operatorId}|${n.concessionnaire}|${n.hasNetwork}`;
    if (seen.has(key)) return;
    seen.add(key);
    notices.push(n);
  };

  const pipeline = await readJson(path.join(exportDir, "pipeline_status.json"));
  if (pipeline) {
    const list = Array.isArray(pipeline.notices)
      ? pipeline.notices
      : Array.isArray(pipeline.no_network)
        ? pipeline.no_network
        : [];
    for (const raw of list) {
      if (!raw || typeof raw !== "object") continue;
      const item = raw as Record<string, unknown>;
      const hasNetwork = item.has_network !== false && item.status !== "no_network";
      if (hasNetwork) continue;
      push({
        success: item.success !== false,
        concessionnaire: String(
          item.concessionnaire || item.exploitant || "Concessionnaire",
        ),
        operatorId: String(item.operator_id || "").toLowerCase(),
        hasNetwork: false,
        message: String(
          item.message || "Aucun réseau sur l'emprise des travaux",
        ),
        file: item.file ? String(item.file) : undefined,
        status: item.status ? String(item.status) : "no_network",
      });
    }
  }

  // Fallback : statut GRDF dédié
  const grdf = await readJson(path.join(exportDir, "grdf_status.json"));
  if (grdf && (grdf.has_network === false || grdf.status === "no_network")) {
    push({
      success: grdf.success !== false,
      concessionnaire: String(grdf.concessionnaire || grdf.exploitant || "GRDF"),
      operatorId: "grdf",
      hasNetwork: false,
      message: String(
        grdf.message || "Aucun réseau sur l'emprise des travaux",
      ),
      file: grdf.source ? String(grdf.source) : undefined,
      status: String(grdf.status || "no_network"),
    });
  }

  return notices;
}

async function collectSafetySheets(
  exportDir: string,
): Promise<
  import("@/lib/pipeline").DictSafetyMetadata[]
> {
  type Sheet = import("@/lib/pipeline").DictSafetyMetadata;
  const sheets: Sheet[] = [];
  const seen = new Set<string>();

  const push = (raw: Record<string, unknown> | null | undefined) => {
    if (!raw || typeof raw !== "object") return;
    const op = String(raw.operator_id || "").toLowerCase();
    if (!op || seen.has(op)) return;
    seen.add(op);
    sheets.push({
      concessionnaire: String(raw.concessionnaire || op),
      operator_id: op,
      type_ouvrage: String(raw.type_ouvrage || "Ouvrage"),
      urgence_tel: raw.urgence_tel ? String(raw.urgence_tel) : null,
      reference: raw.reference ? String(raw.reference) : null,
      date_reponse: raw.date_reponse ? String(raw.date_reponse) : null,
      validite: raw.validite ? String(raw.validite) : null,
      classe_precision: raw.classe_precision
        ? String(raw.classe_precision)
        : null,
      points_vigilance: Array.isArray(raw.points_vigilance)
        ? raw.points_vigilance.map(String)
        : [],
    });
  };

  const consolidated = await readJson(path.join(exportDir, "safety_sheets.json"));
  if (consolidated && Array.isArray(consolidated.sheets)) {
    for (const s of consolidated.sheets) {
      push(s as Record<string, unknown>);
    }
  }

  const files = [
    "enedis_metadata.json",
    "orange_plan.json",
    "sdeeg_plan.json",
    "eau_plan.json",
    "grdf_status.json",
  ];
  for (const name of files) {
    const data = await readJson(path.join(exportDir, name));
    if (!data) continue;
    const meta = data.metadata;
    if (meta && typeof meta === "object") {
      push(meta as Record<string, unknown>);
    }
  }

  return sheets;
}

async function fileExists(filePath: string): Promise<boolean> {
  try {
    await fs.access(filePath);
    return true;
  } catch {
    return false;
  }
}

function sizeFromMeta(meta: Record<string, unknown> | null): {
  width: number;
  height: number;
} {
  const canvas = (meta?.canvas_size_px ?? meta?.image_size_px ?? {}) as {
    width?: unknown;
    height?: unknown;
  };
  return {
    width: Number(canvas.width) || 0,
    height: Number(canvas.height) || 0,
  };
}

function pythonCmd(): { cmd: string; prefix: string[] } {
  if (process.platform === "win32") {
    return { cmd: "py", prefix: ["-3"] };
  }
  return { cmd: "python3", prefix: [] };
}

function runMainPy(inputDir: string, exportDir: string): Promise<{
  code: number;
  stdout: string;
  stderr: string;
}> {
  const { cmd, prefix } = pythonCmd();
  const args = [...prefix, path.join(ROOT, "main.py"), inputDir, "-o", exportDir];
  console.log(`[upload] spawn: ${cmd} ${args.join(" ")}`);

  return new Promise((resolve) => {
    const child = spawn(cmd, args, {
      cwd: ROOT,
      env: { ...process.env, PYTHONUNBUFFERED: "1" },
      windowsHide: true,
    });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (chunk: Buffer) => {
      const text = chunk.toString("utf8");
      stdout += text;
      process.stdout.write(text);
    });
    child.stderr.on("data", (chunk: Buffer) => {
      const text = chunk.toString("utf8");
      stderr += text;
      process.stderr.write(text);
    });
    child.on("error", (err) => {
      stderr += `\n${err.message}`;
      resolve({ code: 1, stdout, stderr });
    });
    child.on("close", (code) => {
      resolve({ code: code ?? 1, stdout, stderr });
    });
  });
}

type LayerCandidate = {
  id: string;
  name: string;
  operator: string;
  /** Preferé si présent (calque warpé sur canevas Enedis) */
  preferredPng: string;
  preferredJson?: string;
  /** Fallback autonome (PDF seul, sans Enedis) */
  fallbackPng: string;
  fallbackJson: string;
};

const LAYER_CANDIDATES: LayerCandidate[] = [
  {
    id: "enedis",
    name: "Enedis",
    operator: "enedis",
    preferredPng: "plan_de_synthese_assemble.png",
    preferredJson: "plan_de_synthese_assemble.json",
    fallbackPng: "plan_de_synthese_assemble.png",
    fallbackJson: "plan_de_synthese_assemble.json",
  },
  {
    id: "eau_bordeaux",
    name: "Régie Eau Bordeaux Métropole",
    operator: "eau_bordeaux",
    preferredPng: "eau_reseau_georef.png",
    preferredJson: "eau_reseau_georef.json",
    fallbackPng: "eau_plan.png",
    fallbackJson: "eau_plan.json",
  },
  {
    id: "orange",
    name: "Orange",
    operator: "orange",
    preferredPng: "orange_reseau_georef.png",
    preferredJson: "orange_reseau_georef.json",
    fallbackPng: "orange_plan.png",
    fallbackJson: "orange_plan.json",
  },
  {
    id: "sdeeg",
    name: "SDEEG - Éclairage Public",
    operator: "sdeeg",
    preferredPng: "sdeeg_reseau_georef.png",
    preferredJson: "sdeeg_reseau_georef.json",
    fallbackPng: "sdeeg_plan.png",
    fallbackJson: "sdeeg_plan.json",
  },
];

async function resolveLayerGeo(
  exportDir: string,
  pngName: string,
  jsonName: string,
  canvasCoords: MapCoordinates | null,
  canvasSize: { width: number; height: number },
): Promise<{
  coordinates: MapCoordinates;
  bounds: Bounds;
  pixelWidth: number;
  pixelHeight: number;
} | null> {
  const pngPath = path.join(exportDir, pngName);
  if (!(await fileExists(pngPath))) return null;

  const meta = await readJson(path.join(exportDir, jsonName));
  const nativeCoords =
    asCoordinates(meta?.maplibre_coordinates) ??
    (() => {
      const b = asBounds(meta?.bounds_wgs84);
      return b ? boundsToCoordinates(b) : null;
    })() ??
    (() => {
      // Eau : emprise approx depuis PR WGS84 si pas de bounds
      const prs = meta?.points_reference;
      if (!prs || typeof prs !== "object") return null;
      const lngs: number[] = [];
      const lats: number[] = [];
      for (const v of Object.values(prs as Record<string, unknown>)) {
        if (!v || typeof v !== "object") continue;
        const p = v as Record<string, unknown>;
        const lng = Number(p.longitude);
        const lat = Number(p.latitude);
        if (Number.isFinite(lng) && Number.isFinite(lat)) {
          lngs.push(lng);
          lats.push(lat);
        }
      }
      if (lngs.length < 2) return null;
      const pad = 0.0003;
      const b: Bounds = {
        west: Math.min(...lngs) - pad,
        east: Math.max(...lngs) + pad,
        south: Math.min(...lats) - pad,
        north: Math.max(...lats) + pad,
      };
      return boundsToCoordinates(b);
    })();

  // Overlays warpés partagent le canevas Enedis
  const isWarped = pngName.includes("_reseau_georef") || pngName.startsWith("plan_de_synthese");
  const coordinates =
    (isWarped && canvasCoords) || nativeCoords || canvasCoords;
  if (!coordinates) {
    console.warn(`[upload] ${pngName}: PNG present mais pas d'emprise WGS84`);
    return null;
  }

  const size = sizeFromMeta(meta);
  const pixelWidth =
    size.width || (isWarped ? canvasSize.width : 0) || canvasSize.width || 1;
  const pixelHeight =
    size.height || (isWarped ? canvasSize.height : 0) || canvasSize.height || 1;

  return {
    coordinates,
    bounds: coordinatesToBounds(coordinates),
    pixelWidth,
    pixelHeight,
  };
}

async function buildLayers(
  jobId: string,
  exportDir: string,
): Promise<{ bounds: Bounds | null; layers: ApiLayer[]; operators: string[] }> {
  console.log(`[upload] buildLayers job=${jobId} dir=${exportDir}`);

  const finalMeta =
    (await readJson(path.join(exportDir, "PLAN_SYNTHESE_FINAL.json"))) ??
    (await readJson(path.join(exportDir, "plan_de_synthese_MULTI_RESEAUX.json"))) ??
    (await readJson(path.join(exportDir, "plan_de_synthese_assemble.json")));

  let canvasBounds =
    asBounds(finalMeta?.bounds_wgs84) ??
    asBounds(
      (
        await readJson(path.join(exportDir, "plan_de_synthese_assemble.json"))
      )?.bounds_wgs84,
    );
  let canvasCoords = canvasBounds ? boundsToCoordinates(canvasBounds) : null;
  const canvasSize = sizeFromMeta(finalMeta);

  const layers: ApiLayer[] = [];
  const operators: string[] = [];
  let siteBounds: Bounds | null = canvasBounds;

  // Inventaire export pour logs
  let exportFiles: string[] = [];
  try {
    exportFiles = await fs.readdir(exportDir);
  } catch {
    exportFiles = [];
  }
  console.log(`[upload] fichiers export (${exportFiles.length}): ${exportFiles.join(", ")}`);

  for (const cand of LAYER_CANDIDATES) {
    const preferredPath = path.join(exportDir, cand.preferredPng);
    const fallbackPath = path.join(exportDir, cand.fallbackPng);
    const usePreferred = await fileExists(preferredPath);
    const useFallback = !usePreferred && (await fileExists(fallbackPath));

    if (!usePreferred && !useFallback) {
      console.log(`[upload] skip ${cand.id}: ni ${cand.preferredPng} ni ${cand.fallbackPng}`);
      continue;
    }

    const pngName = usePreferred ? cand.preferredPng : cand.fallbackPng;
    const jsonName = usePreferred
      ? (cand.preferredJson ?? cand.fallbackJson)
      : cand.fallbackJson;

    const geo = await resolveLayerGeo(
      exportDir,
      pngName,
      jsonName,
      canvasCoords,
      canvasSize,
    );
    if (!geo) {
      console.warn(`[upload] skip ${cand.id}: géoréf manquante pour ${pngName}`);
      continue;
    }

    // Première couche native définit le canevas de référence si pas d'Enedis
    if (!canvasCoords) {
      canvasCoords = geo.coordinates;
      canvasBounds = geo.bounds;
    }
    siteBounds = mergeBounds(siteBounds, geo.bounds);

    operators.push(cand.operator);
    layers.push({
      id: cand.id,
      name: cand.name,
      operator: cand.operator,
      imagePath: pngName,
      imageUrl: `/api/jobs/${jobId}/files/${pngName}`,
      coordinates: geo.coordinates,
      pixelWidth: geo.pixelWidth,
      pixelHeight: geo.pixelHeight,
    });
    console.log(
      `[upload] + calque ${cand.id} ← ${pngName} ` +
        `(${geo.pixelWidth}x${geo.pixelHeight}, ` +
        `W=${geo.bounds.west.toFixed(5)}…E=${geo.bounds.east.toFixed(5)})`,
    );
  }

  console.log(
    `[upload] buildLayers → ${layers.length} calque(s), operators=[${operators.join(", ")}]`,
  );
  return { bounds: siteBounds, layers, operators };
}

function downloadsForJob(jobId: string, exportDirFiles: string[]) {
  const base = `/api/jobs/${jobId}/files`;
  const has = (name: string) => exportDirFiles.includes(name);
  return {
    png: has("PLAN_SYNTHESE_FINAL.png")
      ? `${base}/PLAN_SYNTHESE_FINAL.png`
      : has("plan_de_synthese_MULTI_RESEAUX.png")
        ? `${base}/plan_de_synthese_MULTI_RESEAUX.png`
        : has("plan_de_synthese_assemble.png")
          ? `${base}/plan_de_synthese_assemble.png`
          : has("orange_plan.png")
            ? `${base}/orange_plan.png`
            : has("sdeeg_plan.png")
              ? `${base}/sdeeg_plan.png`
              : has("eau_plan.png")
                ? `${base}/eau_plan.png`
                : null,
    tif: has("PLAN_SYNTHESE_FINAL.tif")
      ? `${base}/PLAN_SYNTHESE_FINAL.tif`
      : null,
    kmz: has("PLAN_SYNTHESE_FINAL.kmz")
      ? `${base}/PLAN_SYNTHESE_FINAL.kmz`
      : has("PLAN_SYNTHESE_FINAL.kml")
        ? `${base}/PLAN_SYNTHESE_FINAL.kml`
        : null,
    kml: has("PLAN_SYNTHESE_FINAL.kml")
      ? `${base}/PLAN_SYNTHESE_FINAL.kml`
      : null,
  };
}

export async function POST(request: Request) {
  const t0 = Date.now();
  try {
    const form = await request.formData();
    const files = form
      .getAll("files")
      .filter((f): f is File => typeof f !== "string" && f.name.length > 0);

    const pdfs = files.filter(
      (f) =>
        f.type === "application/pdf" ||
        f.name.toLowerCase().endsWith(".pdf"),
    );

    if (pdfs.length === 0) {
      return NextResponse.json(
        { error: "Aucun fichier PDF reçu." },
        { status: 400 },
      );
    }

    const jobId = randomUUID();
    const jobDir = path.join(WORKDIR, jobId);
    const inputDir = path.join(jobDir, "input");
    const exportDir = path.join(jobDir, "export");
    await fs.mkdir(inputDir, { recursive: true });
    await fs.mkdir(exportDir, { recursive: true });

    console.log(`[upload] job=${jobId} pdfs=${pdfs.length}`);
    for (const file of pdfs) {
      const safeName = path.basename(file.name).replace(/[^\w.\- ()\[\]]+/g, "_");
      const buf = Buffer.from(await file.arrayBuffer());
      await fs.writeFile(path.join(inputDir, safeName), buf);
      console.log(`[upload] reçu ${safeName} (${buf.length} octets)`);
    }

    console.log(`[upload] lancement pipeline…`);
    const result = await runMainPy(inputDir, exportDir);
    console.log(
      `[upload] pipeline exit=${result.code} en ${((Date.now() - t0) / 1000).toFixed(1)}s`,
    );

    if (result.code !== 0) {
      console.error(`[upload] pipeline échec:\n${(result.stderr || result.stdout).slice(-2000)}`);
      return NextResponse.json(
        {
          error: "La pipeline Python a échoué.",
          detail: (result.stderr || result.stdout).slice(-4000),
          jobId,
        },
        { status: 500 },
      );
    }

    const { bounds, layers, operators } = await buildLayers(jobId, exportDir);

    // Notices sans reseau (GRDF, etc.) — jamais une erreur 500
    const notices = await collectNoNetworkNotices(exportDir);
    const safetySheets = await collectSafetySheets(exportDir);

    if (!bounds || layers.length === 0) {
      if (notices.length > 0 || safetySheets.length > 0) {
        console.log(
          `[upload] OK sans calque — notices=${notices.length} safety=${safetySheets.length}`,
        );
        return NextResponse.json({
          ok: true,
          jobId,
          bounds: null,
          operators: notices.map((n) => n.operatorId).filter(Boolean),
          layers: [],
          notices,
          safetySheets,
          downloads: {
            png: null,
            tif: null,
            kmz: null,
            kml: null,
          },
          logTail: result.stdout.slice(-1500),
        });
      }
      let listing = "";
      try {
        listing = (await fs.readdir(exportDir)).join(", ");
      } catch {
        listing = "(export illisible)";
      }
      console.error(
        `[upload] aucun calque — export=[${listing}]\n` +
          result.stdout.slice(-2000),
      );
      return NextResponse.json(
        {
          error:
            "Pipeline terminée mais aucun calque géoréférencé n'a été produit.",
          detail:
            `${result.stdout.slice(-2000)}\n--- export ---\n${listing}`,
          jobId,
        },
        { status: 500 },
      );
    }

    const exportFiles = await fs.readdir(exportDir);
    const downloads = downloadsForJob(jobId, exportFiles);

    console.log(
      `[upload] OK job=${jobId} layers=${layers.length} ` +
        `ops=[${operators.join(",")}] notices=${notices.length} ` +
        `${((Date.now() - t0) / 1000).toFixed(1)}s`,
    );

    return NextResponse.json({
      ok: true,
      jobId,
      bounds,
      operators,
      layers,
      notices,
      safetySheets,
      downloads,
      logTail: result.stdout.slice(-1500),
    });
  } catch (err) {
    console.error("[upload] exception", err);
    return NextResponse.json(
      {
        error: err instanceof Error ? err.message : "Erreur serveur /api/upload",
      },
      { status: 500 },
    );
  }
}
