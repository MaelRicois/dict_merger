export interface PdfRenderResult {
  imageUrl: string;
  pixelWidth: number;
  pixelHeight: number;
}

/**
 * Rend la première page d'un PDF en image PNG (data URL).
 * Import dynamique de pdfjs pour éviter l'exécution côté serveur.
 */
export async function renderPdfToImage(
  file: File,
  scale = 2,
): Promise<PdfRenderResult> {
  if (typeof window === "undefined") {
    throw new Error("Le rendu PDF n'est disponible que dans le navigateur.");
  }

  const pdfjs = await import("pdfjs-dist");
  pdfjs.GlobalWorkerOptions.workerSrc = "/pdf.worker.min.mjs";

  const buffer = await file.arrayBuffer();
  const pdf = await pdfjs.getDocument({ data: buffer }).promise;
  const page = await pdf.getPage(1);
  const viewport = page.getViewport({ scale });

  const canvas = document.createElement("canvas");
  canvas.width = Math.floor(viewport.width);
  canvas.height = Math.floor(viewport.height);

  const context = canvas.getContext("2d");
  if (!context) {
    throw new Error("Impossible de créer le contexte canvas");
  }

  context.fillStyle = "#ffffff";
  context.fillRect(0, 0, canvas.width, canvas.height);

  await page.render({
    canvas,
    canvasContext: context,
    viewport,
  }).promise;

  return {
    imageUrl: canvas.toDataURL("image/png"),
    pixelWidth: canvas.width,
    pixelHeight: canvas.height,
  };
}
