"use client";

import dynamic from "next/dynamic";

const DictApp = dynamic(() => import("@/components/DictApp"), {
  ssr: false,
  loading: () => (
    <div className="flex h-dvh w-full items-center justify-center bg-slate-950 text-sm text-slate-400">
      Chargement de DICT Merger…
    </div>
  ),
});

export default function Home() {
  return <DictApp />;
}
