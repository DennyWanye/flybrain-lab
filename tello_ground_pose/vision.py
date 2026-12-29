"""CPU marker detection and camera calibration, executed on DGX."""
from pathlib import Path
import json
import hashlib
import time
import cv2
import numpy as np

DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
DRONE_ID, HAND_ID = 10, 20
BOARD = (9, 6)  # Internal corners: print 10 by 7 squares.


class GroundVision:
    def __init__(self, output, marker_m=.05, calibration=None):
        if not .01 <= marker_m <= .2:
            raise ValueError("marker edge must be between 0.01 and 0.2 metres")
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.marker_m = marker_m
        self.detector = cv2.aruco.ArucoDetector(DICTIONARY)
        self.calibration = json.loads(Path(calibration).read_text()) if calibration else None
        if self.calibration:
            self._validate_calibration(self.calibration)
        self.board_points = []
        self.image_size = None
        self.seq = 0
        self.latest = None
        self.log = (self.output / "observations.jsonl").open("x")
        self.assets()

    @staticmethod
    def _validate_calibration(c):
        k = np.asarray(c["camera_matrix"], dtype=float)
        d = np.asarray(c["distortion"], dtype=float)
        size = c["image_size"]
        if (k.shape != (3, 3) or not np.isfinite(k).all() or
                not np.isfinite(d).all() or d.size not in (4, 5, 8, 12, 14) or
                k[0, 0] <= 0 or k[1, 1] <= 0 or
                len(size) != 2 or any(not isinstance(x, int) or x <= 0 for x in size)):
            raise ValueError("invalid camera calibration")

    def assets(self):
        directory = self.output / "assets"
        directory.mkdir()
        for marker_id in (DRONE_ID, HAND_ID):
            bits = cv2.aruco.generateImageMarker(DICTIONARY, marker_id, 6)
            edge = self.marker_m * 1000
            blocks = ''.join(f'<rect x="{x}" y="{y}" width="1" height="1"/>'
                             for y in range(6) for x in range(6) if bits[y, x] == 0)
            svg = (f'<svg xmlns="http://www.w3.org/2000/svg" shape-rendering="crispEdges" width="{edge}mm" height="{edge}mm" '
                   'viewBox="0 0 6 6"><rect width="6" height="6" fill="white"/>'
                   f'<g fill="black">{blocks}</g></svg>')
            (directory / f"marker-{marker_id}.svg").write_text(svg)
        blocks = ''.join(f'<rect x="{x*20}" y="{y*20}" width="20" height="20"/>'
                         for y in range(7) for x in range(10) if (x+y) % 2 == 0)
        (directory / "checkerboard.svg").write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" shape-rendering="crispEdges" width="200mm" height="140mm" viewBox="0 0 200 140">'
            '<rect width="200" height="140" fill="white"/>' + blocks + '</svg>')

    def observe(self, payload, kind="observe", capture_ms=None):
        started = time.monotonic_ns()
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[0] > 2160 or image.shape[1] > 3840:
            raise ValueError("invalid image or image exceeds 3840 by 2160")
        size = (image.shape[1], image.shape[0])
        if self.image_size and size != self.image_size:
            raise ValueError("camera resolution changed; start a new session")
        self.image_size = size
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        row = {"schema": "flybrain.ground-marker-observation/1", "seq": self.seq,
               "received_dgx_monotonic_ns": started, "browser_capture_ms": capture_ms,
               "image_size": size, "markers": [], "relative_markers_camera_m": None,
               "palm_center_measured": False, "hardware_validated": False,
               "REAL_FLIGHT_READY": False, "transmitted_flight_commands": 0,
               "blocked_reasons": [], "kind": kind}
        if kind == "calibration":
            found, pts = cv2.findChessboardCorners(gray, BOARD)
            if found:
                pts = cv2.cornerSubPix(gray, pts, (11, 11), (-1, -1),
                                      (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, .001))
                normalized = pts.reshape(-1, 2) / np.asarray(size)
                diverse = all(np.sqrt(np.mean((normalized - old.reshape(-1, 2)/size)**2)) > .015
                              for old in self.board_points)
                if diverse:
                    self.board_points.append(pts)
                    cv2.imwrite(str(self.output / f"calibration-{len(self.board_points):03d}.jpg"), image)
                row["calibration_frame_saved"] = diverse
            else:
                row["calibration_frame_saved"] = False
            row["calibration_views"] = len(self.board_points)
        if not self.calibration:
            row["blocked_reasons"].append("camera_not_calibrated")
        elif tuple(self.calibration["image_size"]) != size:
            row["blocked_reasons"].append("calibration_resolution_mismatch")
        pose_enabled = not row["blocked_reasons"]
        for pts, marker_id in zip(corners, [] if ids is None else ids.flatten()):
            marker = {"id": int(marker_id), "corners_px": pts.reshape(4, 2).tolist()}
            if pose_enabled:
                marker.update(self.pose(pts))
            row["markers"].append(marker)
        for marker_id in (DRONE_ID, HAND_ID):
            matches = [m for m in row["markers"] if m["id"] == marker_id]
            if len(matches) != 1:
                row["blocked_reasons"].append(f"marker_{marker_id}_missing_or_duplicate")
            elif pose_enabled and not matches[0].get("valid"):
                row["blocked_reasons"].append(f"marker_{marker_id}_pose_unreliable")
        if not row["blocked_reasons"]:
            by_id = {m["id"]: m for m in row["markers"]}
            row["relative_markers_camera_m"] = (
                np.array(by_id[HAND_ID]["translation_camera_m"]) -
                np.array(by_id[DRONE_ID]["translation_camera_m"])).tolist()
        # Marker centres are deliberately NOT called a palm or aircraft-centre pose.
        # Geometry offsets, room axes, and independent metric validation remain future work.
        row["blocked_reasons"].append("palm_and_aircraft_geometry_not_calibrated")
        row["processing_ms"] = (time.monotonic_ns() - started) / 1e6
        name = f"frame-{self.seq:06d}.jpg"
        (self.output / name).write_bytes(payload)
        row["image_file"] = name
        row["image_sha256"] = hashlib.sha256(payload).hexdigest()
        self.seq += 1
        self.latest = row
        self.log.write(json.dumps(row, allow_nan=False) + "\n")
        self.log.flush()
        return row

    def pose(self, corners):
        h = self.marker_m/2
        points = np.array([[-h,h,0],[h,h,0],[h,-h,0],[-h,-h,0]], dtype=np.float32)
        k = np.array(self.calibration["camera_matrix"])
        d = np.array(self.calibration["distortion"])
        ok, rotations, translations, _ = cv2.solvePnPGeneric(
            points, corners.reshape(4,2), k, d, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        candidates = []
        if ok:
            for rotation, translation in zip(rotations, translations):
                projected, _ = cv2.projectPoints(points, rotation, translation, k, d)
                error = float(np.sqrt(np.mean((projected.reshape(4,2)-corners.reshape(4,2))**2)))
                if np.isfinite(translation).all() and translation[2,0] > 0 and np.isfinite(error):
                    candidates.append((error, rotation, translation))
        candidates.sort(key=lambda x: x[0])
        if not candidates:
            return {"valid": False, "reason": "no_positive_depth_pose"}
        error, rotation, translation = candidates[0]
        ambiguous = False
        if len(candidates) > 1:
            other_error, other_rotation, other_translation = candidates[1]
            ambiguous = (other_error <= max(error*1.5, .1) and
                         (np.linalg.norm(other_translation-translation) > .01 or
                          np.linalg.norm(other_rotation-rotation) > .15))
        return {"valid": error <= 3 and not ambiguous,
                "translation_camera_m": translation.flatten().tolist(),
                "rotation_vector": rotation.flatten().tolist(),
                "reprojection_rmse_px": error, "planar_pose_ambiguous": bool(ambiguous),
                "diagnostic_filter_only": True}

    def calibrate(self):
        if len(self.board_points) < 10:
            raise ValueError("at least 10 different checkerboard views are required")
        points = np.zeros((BOARD[0]*BOARD[1], 3), np.float32)
        points[:,:2] = np.mgrid[0:BOARD[0],0:BOARD[1]].T.reshape(-1,2)*.02
        rms, k, d, _, _ = cv2.calibrateCamera(
            [points]*len(self.board_points), self.board_points, self.image_size, None, None)
        calibration = {"schema": "flybrain.ground-camera-calibration/1", "camera_matrix": k.tolist(),
                       "distortion": d.flatten().tolist(), "image_size": self.image_size,
                       "square_m": .02, "views": len(self.board_points), "rmse_px": float(rms),
                       "metric_accuracy_validated": False, "REAL_FLIGHT_READY": False}
        self._validate_calibration(calibration)
        self.calibration = calibration
        (self.output/"camera-calibration.json").write_text(json.dumps(calibration, indent=2))
        return calibration

    def close(self):
        self.log.close()
