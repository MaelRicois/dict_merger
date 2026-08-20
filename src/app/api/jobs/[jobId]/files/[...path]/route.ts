import { promises as fs } from "node:fs";
import path from "node:path";
import { NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const WORKDIR = path.join(process.cwd(), ".workdir", "jobs");

const MIME: Record<string, string> = {
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".tif": "image/tiff",
  ".tiff": "image/tiff",
  ".json": "application/json",
  ".kml": "application/vnd.google-earth.kml+xml",
  ".kmz": "application/vnd.google-earth.kmz",
  ".pgw": "text/plain",
  ".tfw": "text/plain",
};

type Ctx = { params: Promise<{ jobId: string; path: string[] }> };

export async function GET(_request: Request, context: Ctx) {
  const { jobId, path: parts } = await context.params;

  if (!/^[0-9a-f-]{36}$/i.test(jobId)) {
    return NextResponse.json({ error: "jobId invalide" }, { status: 400 });
  }
  if (!parts?.length) {
    return NextResponse.json({ error: "chemin manquant" }, { status: 400 });
  }

  const exportRoot = path.resolve(path.join(WORKDIR, jobId, "export"));
  const requested = path.resolve(path.join(exportRoot, ...parts));

  if (!requested.startsWith(exportRoot + path.sep) && requested !== exportRoot) {
    return NextResponse.json({ error: "accès refusé" }, { status: 403 });
  }

  try {
    const data = await fs.readFile(requested);
    const ext = path.extname(requested).toLowerCase();
    const type = MIME[ext] ?? "application/octet-stream";
    return new NextResponse(new Uint8Array(data), {
      status: 200,
      headers: {
        "Content-Type": type,
        "Content-Length": String(data.byteLength),
        "Cache-Control": "private, max-age=3600",
        "Content-Disposition": `inline; filename="${path.basename(requested)}"`,
      },
    });
  } catch {
    return NextResponse.json({ error: "fichier introuvable" }, { status: 404 });
  }
}
