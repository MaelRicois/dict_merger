"use client";

import dynamic from "next/dynamic";
import { LayersProvider } from "@/context/LayersContext";
import LayerPanel from "@/components/LayerPanel";
import GeoreferenceControls from "@/components/GeoreferenceControls";
import SafetySheetPanel from "@/components/SafetySheetPanel";

const MapView = dynamic(() => import("@/components/MapView"), {
  ssr: false,
  loading: () => (
    <div className="flex h-full w-full items-center justify-center bg-slate-900 text-sm text-slate-400">
      Chargement de la carte…
    </div>
  ),
});

export default function DictApp() {
  return (
    <LayersProvider>
      <main className="relative h-dvh w-full overflow-hidden bg-slate-950">
        <MapView />

        <div className="pointer-events-none absolute inset-0 z-10 flex">
          <LayerPanel />

          <div className="flex flex-1 flex-col items-end justify-start gap-3 p-4">
            <SafetySheetPanel />
            <GeoreferenceControls />
          </div>
        </div>
      </main>
    </LayersProvider>
  );
}
