"""Synthetic geometry checks only; run in the DGX ground-pose environment."""
import json
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np
from tello_ground_pose.vision import GroundVision, DICTIONARY


class GroundPoseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.k = np.array([[850.,0,640],[0,850.,360],[0,0,1]])
        calibration = {"camera_matrix": self.k.tolist(), "distortion": [0]*5,
                       "image_size": [1280,720]}
        path = self.root/"camera.json"
        path.write_text(json.dumps(calibration))
        self.vision = GroundVision(self.root/"session", calibration=path)

    def tearDown(self):
        self.vision.close()
        self.temp.cleanup()

    def frame(self, ids=(10,20)):
        image = np.full((720,1280),255,np.uint8)
        points = np.array([[-.025,.025,0],[.025,.025,0],[.025,-.025,0],[-.025,-.025,0]],np.float32)
        for i, marker_id in enumerate(ids):
            t = np.array([-.1+i*.2,0.,.7])
            projected,_ = cv2.projectPoints(points,np.array([np.pi+.35,0.1,0.]),t,self.k,np.zeros(5))
            marker = cv2.aruco.generateImageMarker(DICTIONARY,marker_id,300)
            transform = cv2.getPerspectiveTransform(np.array([[0,0],[299,0],[299,299],[0,299]],np.float32),projected.reshape(4,2).astype(np.float32))
            warped = cv2.warpPerspective(marker,transform,(1280,720),borderValue=255)
            image = np.minimum(image,warped)
        return cv2.imencode('.jpg',image)[1].tobytes()

    def test_metric_marker_difference_is_not_a_palm_pose(self):
        row = self.vision.observe(self.frame())
        self.assertIsNotNone(row['relative_markers_camera_m'])
        np.testing.assert_allclose(row['relative_markers_camera_m'],[.2,0,0],atol=.01)
        self.assertFalse(row['palm_center_measured'])
        self.assertFalse(row['REAL_FLIGHT_READY'])
        self.assertEqual(row['transmitted_flight_commands'],0)

    def test_occlusion_does_not_reuse_old_relative_position(self):
        self.assertIsNotNone(self.vision.observe(self.frame())['relative_markers_camera_m'])
        lost = self.vision.observe(self.frame(ids=(10,)))
        self.assertIsNone(lost['relative_markers_camera_m'])
        self.assertIn('marker_20_missing_or_duplicate',lost['blocked_reasons'])

    def test_duplicate_hand_marker_is_rejected(self):
        row = self.vision.observe(self.frame(ids=(20,20)))
        self.assertIn('marker_20_missing_or_duplicate',row['blocked_reasons'])
        self.assertIsNone(row['relative_markers_camera_m'])

    def test_wrong_calibration_resolution_suppresses_metric_pose(self):
        self.vision.calibration['image_size'] = [640,360]
        row = self.vision.observe(self.frame())
        self.assertIn('calibration_resolution_mismatch',row['blocked_reasons'])
        self.assertIsNone(row['relative_markers_camera_m'])

    def test_calibration_recovers_synthetic_camera_and_preserves_boundary(self):
        points = np.zeros((54,3),np.float32)
        points[:,:2] = np.mgrid[0:9,0:6].T.reshape(-1,2)*.02
        self.vision.image_size=(1280,720)
        for i in range(12):
            pixels,_ = cv2.projectPoints(points,np.array([.06*i,.1-.03*i,.02*i]),
                                         np.array([-.1+.01*i,-.05,.65+.015*i]),self.k,np.zeros(5))
            self.vision.board_points.append(pixels)
        calibration = self.vision.calibrate()
        self.assertLess(calibration['rmse_px'],.01)
        np.testing.assert_allclose(calibration['camera_matrix'],self.k,atol=1.)
        self.assertFalse(calibration['metric_accuracy_validated'])
        self.assertFalse(calibration['REAL_FLIGHT_READY'])


if __name__=='__main__':
    unittest.main()
