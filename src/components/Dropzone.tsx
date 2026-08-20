"use client";

import { useCallback } from "react";
import { useDropzone } from "react-dropzone";
import { useLayers } from "@/context/LayersContext";

interface DropzoneProps {
  compact?: boolean;
}

export default function Dropzone({ compact = false }: DropzoneProps) {
  const { importPdfs, isImporting, importError, clearImportError } = useLayers();

  const onDrop = useCallback(
    (accepted: File[]) => {
      void importPdfs(accepted);
    },
    [importPdfs],
  );

  const { getRootProps, getInputProps, isDragActive, open } = useDropzone({
    onDrop,
    accept: { "application/pdf": [".pdf"] },
    multiple: true,
    noClick: compact,
    disabled: isImporting,
  });

  if (compact) {
    return (
      <div className="space-y-2">
        <input {...getInputProps()} />
        <button
          type="button"
          onClick={open}
          disabled={isImporting}
          className="flex w-full items-center justify-center gap-2 rounded-lg border border-dashed border-slate-400/50 bg-slate-800/60 px-3 py-2.5 text-sm font-medium text-slate-100 transition hover:border-sky-400/60 hover:bg-slate-700/70 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {isImporting ? (
            <>
              <Spinner />
              Pipeline…
            </>
          ) : (
            <>
              <PlusIcon />
              Importer des PDF DICT
            </>
          )}
        </button>
        {importError && (
          <p className="flex items-start justify-between gap-2 text-xs text-rose-300">
            <span>{importError}</span>
            <button
              type="button"
              onClick={clearImportError}
              className="shrink-0 underline"
            >
              OK
            </button>
          </p>
        )}
      </div>
    );
  }

  return (
    <div
      {...getRootProps()}
      className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-10 text-center transition ${
        isDragActive
          ? "border-sky-400 bg-sky-500/20"
          : "border-slate-400/40 bg-slate-900/50 hover:border-sky-400/50 hover:bg-slate-800/60"
      } ${isImporting ? "pointer-events-none opacity-60" : ""}`}
    >
      <input {...getInputProps()} />
      {isImporting ? (
        <>
          <Spinner className="mb-3 h-8 w-8" />
          <p className="text-sm font-medium text-slate-100">
            Pipeline Python en cours (extraction + assemblage)…
          </p>
          <p className="mt-1 text-xs text-slate-400">
            Cela peut prendre quelques minutes selon les PDF.
          </p>
        </>
      ) : (
        <>
          <PdfIcon className="mb-3 h-10 w-10 text-sky-300" />
          <p className="text-sm font-semibold text-slate-50">
            {isDragActive
              ? "Déposez les fichiers ici"
              : "Glissez-déposez vos PDF DICT"}
          </p>
          <p className="mt-1 text-xs text-slate-400">
            ou cliquez pour parcourir — plusieurs fichiers acceptés
          </p>
        </>
      )}
      {importError && (
        <p className="mt-3 text-xs text-rose-300">{importError}</p>
      )}
    </div>
  );
}

function Spinner({ className = "h-4 w-4" }: { className?: string }) {
  return (
    <svg
      className={`animate-spin ${className}`}
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden
    >
      <circle
        className="opacity-25"
        cx="12"
        cy="12"
        r="10"
        stroke="currentColor"
        strokeWidth="4"
      />
      <path
        className="opacity-75"
        fill="currentColor"
        d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z"
      />
    </svg>
  );
}

function PlusIcon() {
  return (
    <svg className="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M12 5v14M5 12h14" strokeLinecap="round" />
    </svg>
  );
}

function PdfIcon({ className }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
      <path
        d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8l-6-6z"
        strokeLinejoin="round"
      />
      <path d="M14 2v6h6M9 13h6M9 17h4" strokeLinecap="round" />
    </svg>
  );
}
