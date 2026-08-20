#!/usr/bin/env python3
"""
Calage manuel interactif Eau -> Enedis (3 GCP).

Usage :
  py scripts/calibrate_eau.py
  py scripts/calibrate_eau.py -i export

Controles (fenetre OpenCV) :
  clic gauche  : placer un point
  z / Backspace: annuler le dernier point
  r            : tout reinitialiser
  molette      : zoom
  clic milieu + drag / fleches : pan
  Entree / Espace : valider les 3 points et passer a l'etape suivante
  Esc / q      : abandonner
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from assemble_dict_plans import imread_unicode

POINT_COLORS = ((0, 0, 255), (0, 180, 0), (255, 128, 0))
LABELS = ("P1", "P2", "P3")


class ImagePicker:
    """Visionneuse zoom/pan pour cliquer des points a resolution native."""

    def __init__(self, title: str, image_bgr: np.ndarray, n_points: int = 3):
        self.title = title
        self.img = image_bgr
        self.h, self.w = image_bgr.shape[:2]
        self.n_points = n_points
        self.points: list[tuple[float, float]] = []
        self.scale = 1.0
        self.ox = 0.0  # pan en coords image
        self.oy = 0.0
        self._drag = False
        self._last = (0, 0)
        self._done = False
        self._abort = False
        self._win_w = 1280
        self._win_h = 800

    def _fit_scale(self) -> float:
        return min(self._win_w / self.w, self._win_h / self.h, 1.0)

    def _view_size(self) -> tuple[int, int]:
        vw = max(1, int(round(self.w * self.scale)))
        vh = max(1, int(round(self.h * self.scale)))
        return min(vw, self._win_w), min(vh, self._win_h)

    def _clamp_pan(self) -> None:
        vw, vh = self._view_size()
        max_ox = max(0.0, self.w - vw / self.scale)
        max_oy = max(0.0, self.h - vh / self.scale)
        self.ox = float(np.clip(self.ox, 0.0, max_ox))
        self.oy = float(np.clip(self.oy, 0.0, max_oy))

    def _screen_to_image(self, sx: int, sy: int) -> tuple[float, float]:
        return self.ox + sx / self.scale, self.oy + sy / self.scale

    def _draw(self) -> np.ndarray:
        self._clamp_pan()
        vw, vh = self._view_size()
        x0 = int(self.ox)
        y0 = int(self.oy)
        x1 = min(self.w, int(np.ceil(self.ox + vw / self.scale)))
        y1 = min(self.h, int(np.ceil(self.oy + vh / self.scale)))
        crop = self.img[y0:y1, x0:x1]
        view = cv2.resize(crop, (vw, vh), interpolation=cv2.INTER_AREA)

        # Points
        for i, (px, py) in enumerate(self.points):
            sx = int(round((px - self.ox) * self.scale))
            sy = int(round((py - self.oy) * self.scale))
            color = POINT_COLORS[i % len(POINT_COLORS)]
            cv2.drawMarker(view, (sx, sy), color, cv2.MARKER_CROSS, 22, 2)
            cv2.circle(view, (sx, sy), 8, color, 2)
            cv2.putText(
                view,
                LABELS[i],
                (sx + 12, sy - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )

        # HUD
        remaining = self.n_points - len(self.points)
        if remaining > 0:
            msg = (
                f"{self.title}  |  Cliquez {remaining} point(s)  |  "
                f"zoom={self.scale:.2f}  |  z=undo  r=reset  Entree=OK"
            )
        else:
            msg = (
                f"{self.title}  |  3 points OK — Entree/Espace pour valider  |  "
                f"z=undo  r=reset"
            )
        bar = view.copy()
        cv2.rectangle(bar, (0, 0), (view.shape[1], 34), (20, 20, 20), -1)
        cv2.addWeighted(bar, 0.55, view, 0.45, 0, view)
        cv2.putText(
            view,
            msg,
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        return view

    def _on_mouse(self, event, x, y, flags, _param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(self.points) >= self.n_points:
                return
            ix, iy = self._screen_to_image(x, y)
            if 0 <= ix < self.w and 0 <= iy < self.h:
                self.points.append((float(ix), float(iy)))
                print(
                    f"  [{self.title}] {LABELS[len(self.points) - 1]} = "
                    f"({ix:.1f}, {iy:.1f})",
                    flush=True,
                )
        elif event == cv2.EVENT_MBUTTONDOWN or (
            event == cv2.EVENT_LBUTTONDOWN and (flags & cv2.EVENT_FLAG_CTRLKEY)
        ):
            self._drag = True
            self._last = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self._drag:
            dx = x - self._last[0]
            dy = y - self._last[1]
            self._last = (x, y)
            self.ox -= dx / self.scale
            self.oy -= dy / self.scale
        elif event in (cv2.EVENT_MBUTTONUP, cv2.EVENT_LBUTTONUP):
            self._drag = False
        elif event == cv2.EVENT_MOUSEWHEEL:
            # Windows OpenCV : delta dans le word haut de flags
            delta = flags >> 16
            if delta == 0:
                delta = 1 if flags > 0 else -1
            old = self.scale
            factor = 1.15 if delta > 0 else 1 / 1.15
            self.scale = float(np.clip(old * factor, 0.05, 8.0))
            ix, iy = self._screen_to_image(x, y)
            self.ox = ix - x / self.scale
            self.oy = iy - y / self.scale

    def run(self) -> list[tuple[float, float]] | None:
        self.scale = self._fit_scale()
        self.ox = max(0.0, (self.w - self._win_w / self.scale) / 2)
        self.oy = max(0.0, (self.h - self._win_h / self.scale) / 2)

        cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.title, self._win_w, self._win_h)
        cv2.setMouseCallback(self.title, self._on_mouse)

        print(
            f"\n=== {self.title} ===\n"
            f"  Image {self.w}x{self.h} — placez {self.n_points} points "
            f"(molette=zoom, clic milieu=pan)\n",
            flush=True,
        )

        while True:
            view = self._draw()
            cv2.imshow(self.title, view)
            key = cv2.waitKeyEx(30)
            if key == -1:
                continue
            # Esc / q
            if key in (27, ord("q"), ord("Q")):
                self._abort = True
                break
            # undo
            if key in (ord("z"), ord("Z"), 8):  # Backspace
                if self.points:
                    removed = self.points.pop()
                    print(
                        f"  [{self.title}] undo -> reste {len(self.points)} "
                        f"(retire {removed[0]:.1f},{removed[1]:.1f})",
                        flush=True,
                    )
            # reset
            if key in (ord("r"), ord("R")):
                self.points.clear()
                print(f"  [{self.title}] reset", flush=True)
            # pan arrows
            step = 80 / self.scale
            if key in (2424832, 65361):  # left
                self.ox -= step
            elif key in (2555904, 65363):  # right
                self.ox += step
            elif key in (2490368, 65362):  # up
                self.oy -= step
            elif key in (2621440, 65364):  # down
                self.oy += step
            # validate
            if key in (13, 32):  # Enter / Space
                if len(self.points) == self.n_points:
                    self._done = True
                    break
                print(
                    f"  [{self.title}] Il faut {self.n_points} points "
                    f"(actuellement {len(self.points)})",
                    flush=True,
                )

        cv2.destroyWindow(self.title)
        cv2.waitKey(1)
        if self._abort or not self._done:
            return None
        return list(self.points)


def build_calibration(
    enedis_pts: list[tuple[float, float]],
    eau_pts: list[tuple[float, float]],
    enedis_name: str,
    eau_name: str,
) -> dict:
    src = np.float32(eau_pts)
    dst = np.float32(enedis_pts)
    M = cv2.getAffineTransform(src, dst)
    pairs = []
    for i, ((ex, ey), (ax, ay)) in enumerate(zip(enedis_pts, eau_pts), start=1):
        pairs.append(
            {
                "id": i,
                "label": LABELS[i - 1],
                "enedis": {"x": float(ex), "y": float(ey)},
                "eau": {"x": float(ax), "y": float(ay)},
            }
        )
    return {
        "enedis_image": enedis_name,
        "eau_image": eau_name,
        "n_points": 3,
        "points": pairs,
        "affine_2x3": M.tolist(),
        "note": "src=eau pixels, dst=enedis canvas pixels (cv2.getAffineTransform)",
    }


def main(argv=None) -> int:
    root = Path(__file__).resolve().parent.parent
    export = root / "export"
    parser = argparse.ArgumentParser(
        description="Calage manuel Eau/Enedis par 3 GCP (OpenCV)."
    )
    parser.add_argument("-i", "--input", type=Path, default=export)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Chemin JSON (defaut: <input>/eau_calibration_points.json)",
    )
    args = parser.parse_args(argv)

    in_dir = args.input.resolve()
    enedis_png = in_dir / "plan_de_synthese_assemble.png"
    eau_png = in_dir / "eau_plan.png"
    out_json = (args.output or (in_dir / "eau_calibration_points.json")).resolve()

    for p in (enedis_png, eau_png):
        if not p.is_file():
            print(f"Fichier manquant : {p}", file=sys.stderr)
            return 1

    enedis = imread_unicode(enedis_png, cv2.IMREAD_COLOR)
    eau = imread_unicode(eau_png, cv2.IMREAD_COLOR)
    if enedis is None or eau is None:
        print("Lecture image impossible.", file=sys.stderr)
        return 1

    print("--- Calage manuel Eau / Enedis (3 GCP) ---", flush=True)
    print("Etape 1/2 : points sur la synthese Enedis", flush=True)
    picker1 = ImagePicker("1/2 Enedis — cliquez 3 reperes", enedis, n_points=3)
    enedis_pts = picker1.run()
    if enedis_pts is None:
        print("Abandon (Etape 1).", flush=True)
        cv2.destroyAllWindows()
        return 1

    print("\nEtape 2/2 : points equivalents sur le plan Eau", flush=True)
    picker2 = ImagePicker("2/2 Eau — cliquez les 3 memes reperes", eau, n_points=3)
    eau_pts = picker2.run()
    cv2.destroyAllWindows()
    if eau_pts is None:
        print("Abandon (Etape 2).", flush=True)
        return 1

    calib = build_calibration(
        enedis_pts, eau_pts, enedis_png.name, eau_png.name
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(calib, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\nAffine 2x3 :", flush=True)
    for row in calib["affine_2x3"]:
        print(f"  {row}", flush=True)
    print(f"\nSauvegarde : {out_json}", flush=True)
    print(
        "Relancez ensuite :  py scripts/assemble_multi.py\n"
        "(utilise automatiquement ce JSON s'il est present)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
