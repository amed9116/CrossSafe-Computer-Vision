"""In-browser ROI & Calibration tool using streamlit-drawable-canvas.

Draw crosswalk ROI, approach zone, stop line, and 2-point metric calibration (TTC)
directly in the browser.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from crosssafe.geometry.calibration import (
    CalibrationInfo,
    estimate_pixels_per_meter,
    is_ttc_enabled,
)
from crosssafe.geometry.roi import CrosswalkGeometry, draw_geometry, to_normalized


def _extract_first_frame(video_path: Path | str, max_width: int = 750) -> np.ndarray | None:
    """Extract first frame from video/webcam/stream and resize for canvas display."""
    src: str | int = int(video_path) if str(video_path).isdigit() else str(video_path)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        return None
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        return None
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = frame_rgb.shape[:2]
    if w > max_width:
        scale = max_width / w
        new_w = max_width
        new_h = int(h * scale)
        frame_rgb = cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return frame_rgb


def _get_video_dimensions(video_path: Path | str) -> tuple[int, int]:
    """Get original video dimensions (width, height)."""
    src: str | int = int(video_path) if str(video_path).isdigit() else str(video_path)
    cap = cv2.VideoCapture(src)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return w, h


def _extract_all_points(canvas_result: Any) -> list[tuple[int, int]]:
    """Extract center points from canvas objects."""
    points: list[tuple[int, int]] = []
    if canvas_result is None or canvas_result.json_data is None:
        return points

    objects = canvas_result.json_data.get("objects", [])
    for obj in objects:
        obj_type = obj.get("type", "")
        left = obj.get("left", 0)
        top = obj.get("top", 0)

        if obj_type == "circle":
            r = obj.get("radius", 0)
            points.append((int(left + r), int(top + r)))
        elif obj_type == "rect":
            w = obj.get("width", 0) * obj.get("scaleX", 1)
            h = obj.get("height", 0) * obj.get("scaleY", 1)
            points.append((int(left + w / 2), int(top + h / 2)))
        elif obj_type == "path":
            for cmd in obj.get("path", []):
                if len(cmd) >= 3 and cmd[0] in ("M", "L"):
                    points.append((int(cmd[1]), int(cmd[2])))
        elif obj_type == "line":
            points.append((int(obj.get("x1", 0) + left), int(obj.get("y1", 0) + top)))
            points.append((int(obj.get("x2", 0) + left), int(obj.get("y2", 0) + top)))
        else:
            points.append((int(left), int(top)))

    return points


def render_roi_editor(video_source: Path | str, config_path: Path) -> None:
    """Render the interactive ROI & Calibration editor inside Streamlit."""
    import streamlit as st
    from streamlit_drawable_canvas import st_canvas

    col_title, col_back = st.columns([4.5, 1])
    with col_title:
        st.markdown("### :material/center_focus_strong: Éditeur ROI & Calibration TTC")
        st.caption(f"Profil caméra : `{config_path.name}`")
    with col_back:
        if st.button("Retour", icon=":material/arrow_back:", width="stretch"):
            st.session_state["show_roi_editor"] = False
            st.rerun()

    frame_rgb = _extract_first_frame(video_source, max_width=750)
    if frame_rgb is None:
        st.error(f"Impossible de lire la première frame de : `{video_source}`")
        return

    canvas_h, canvas_w = frame_rgb.shape[:2]
    orig_w, orig_h = _get_video_dimensions(video_source)

    geom = (
        CrosswalkGeometry.from_yaml(config_path)
        if config_path.exists()
        else CrosswalkGeometry(camera_id=config_path.stem)
    )
    cal = (
        CalibrationInfo.from_yaml(config_path)
        if config_path.exists()
        else CalibrationInfo()
    )

    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    bg_with_saved = cv2.cvtColor(draw_geometry(frame_bgr, geom), cv2.COLOR_BGR2RGB)
    bg_image = Image.fromarray(bg_with_saved)

    # Status cards
    col_s1, col_s2, col_s3, col_s4 = st.columns(4)
    col_s1.metric(
        "Passage piéton",
        f"{len(geom.crosswalk_roi)} pts" if geom.crosswalk_roi else "Non défini",
    )
    col_s2.metric(
        "Zone d'approche",
        f"{len(geom.approach_zone)} pts" if geom.approach_zone else "Non défini",
    )
    col_s3.metric(
        "Ligne d'arrêt",
        f"{len(geom.stop_line)} pts" if geom.stop_line else "Non défini",
    )
    col_s4.metric(
        "Calibration TTC",
        f"{cal.pixels_per_meter:.1f} px/m"
        if is_ttc_enabled(cal) and cal.pixels_per_meter is not None
        else "Désactivée",
    )

    stages = {
        "crosswalk_roi": "Passage piéton",
        "approach_zone": "Zone d'approche",
        "stop_line": "Ligne d'arrêt (2 pts)",
        "calibration": "Calibration TTC (2 pts)",
    }

    stage_key = st.segmented_control(
        "Étape à configurer :",
        options=list(stages.keys()),
        format_func=lambda k: stages[k],
        default="crosswalk_roi",
    )
    if stage_key is None:
        stage_key = "crosswalk_roi"

    is_two_point = stage_key in ("stop_line", "calibration")
    min_points = 2 if is_two_point else 3
    color_hex = {
        "crosswalk_roi": "#EF4444",
        "approach_zone": "#F59E0B",
        "stop_line": "#D946EF",
        "calibration": "#38BDF8",
    }[stage_key]

    if stage_key == "calibration":
        st.info(
            "Placez **2 points** sur une distance connue (ex. largeur du passage piéton = 3.5 m), "
            "indiquez la distance réelle en mètres, puis sauvegardez pour activer le **TTC**.",
            icon=":material/straighten:",
        )
    else:
        st.info(
            f"Cliquez sur l'image pour placer les sommets (**minimum {min_points} points**). "
            "Utilisez l'icône corbeille en haut du cadre pour effacer et recommencer.",
            icon=":material/draw:",
        )

    col_canvas, col_preview = st.columns([3, 2])

    with col_canvas:
        canvas_result = st_canvas(
            fill_color=color_hex,
            stroke_width=2,
            stroke_color=color_hex,
            background_image=bg_image,
            height=canvas_h,
            width=canvas_w,
            drawing_mode="point",
            point_display_radius=6,
            key=f"canvas_{config_path.stem}_{stage_key}",
        )

    drawn_points = _extract_all_points(canvas_result)

    with col_preview:
        st.markdown("**:material/visibility: Aperçu en direct**")
        if drawn_points:
            preview = frame_rgb.copy()
            color_rgb = {
                "crosswalk_roi": (239, 68, 68),
                "approach_zone": (245, 158, 11),
                "stop_line": (217, 70, 239),
                "calibration": (56, 189, 248),
            }[stage_key]
            for i, pt in enumerate(drawn_points):
                cv2.circle(preview, pt, 6, color_rgb, -1)
                cv2.putText(
                    preview,
                    str(i + 1),
                    (pt[0] + 8, pt[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2,
                )
            if len(drawn_points) >= 3 and not is_two_point:
                pts_arr = np.array(drawn_points, dtype=np.int32)
                cv2.polylines(preview, [pts_arr], True, (52, 211, 153), 2)
            elif len(drawn_points) >= 2 and is_two_point:
                cv2.line(preview, drawn_points[0], drawn_points[1], color_rgb, 3)

            st.image(preview, width="stretch")
            st.caption(f"Points placés : **{len(drawn_points)}** / {min_points} minimum")
        else:
            st.caption("Aucun point placé pour cette étape.")

        if stage_key == "calibration":
            real_meters = st.number_input(
                "Distance réelle entre les 2 points (mètres)",
                min_value=0.5,
                max_value=100.0,
                value=3.5,
                step=0.5,
            )
            can_save = len(drawn_points) >= 2
            if st.button(
                "Sauvegarder la calibration (TTC)",
                icon=":material/save:",
                disabled=not can_save,
                width="stretch",
                type="primary",
            ):
                scale_x = orig_w / canvas_w
                scale_y = orig_h / canvas_h
                p1 = (drawn_points[0][0] * scale_x, drawn_points[0][1] * scale_y)
                p2 = (drawn_points[1][0] * scale_x, drawn_points[1][1] * scale_y)
                px_span = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                new_cal = estimate_pixels_per_meter(px_span, float(real_meters))
                if not config_path.exists():
                    geom.save_yaml(config_path)
                new_cal.save_yaml(config_path)
                st.success(
                    f"Calibration sauvegardée : **{new_cal.pixels_per_meter:.1f} px/m** (TTC activé)"
                )
                st.rerun()
        else:
            can_save = len(drawn_points) >= min_points
            if st.button(
                f"Sauvegarder ({len(drawn_points)}/{min_points} pts)",
                icon=":material/save:",
                disabled=not can_save,
                width="stretch",
                type="primary",
            ):
                scale_x = orig_w / canvas_w
                scale_y = orig_h / canvas_h
                scaled_points = [(int(x * scale_x), int(y * scale_y)) for x, y in drawn_points]
                norm_pts = to_normalized(scaled_points, orig_w, orig_h)

                setattr(geom, stage_key, norm_pts)
                geom.save_yaml(config_path)
                if not config_path.exists():
                    cal.save_yaml(config_path)

                st.success(f"Zone sauvegardée ({len(norm_pts)} points)")
                st.rerun()

    st.divider()
    if st.button(
        "Terminer et revenir au tableau de bord",
        icon=":material/check_circle:",
        width="stretch",
    ):
        st.session_state["show_roi_editor"] = False
        st.rerun()
