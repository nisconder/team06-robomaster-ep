"""组员 S1 核心接入回归；全部使用合成像素，不连接相机或机器人。"""
import dataclasses
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from config import Config
from contracts import BBox, Frame, Sample, ZERO
from marker_task import FrameMarkerVerifier, MarkerTask
from team_vision import vision_core as core
from test_line_marker import context, observation, synthetic_template


def grid_config(**changes):
    fields = vars(Config()).copy()
    fields.update(marker_verifier="s1_grid", marker_source="local",
                  marker_grid_template_dir="", marker_grid_min_score=.85,
                  marker_stable_frames=2, marker_stop_stable_frames=2)
    fields.update(changes)
    return SimpleNamespace(**fields)


def board(marker_id="1", rotation=0):
    matrix = core.load_templates()[str(marker_id)]
    tag, _ = core.make_synthetic_tag(matrix[1:-1, 1:-1], size=196)
    image = np.full((480, 640, 3), 255, np.uint8)
    image[142:338, 222:418] = np.rot90(tag, rotation)
    image.setflags(write=False)
    return image


def candidate(marker_id=1, score=.93, corners=None):
    return {"id": marker_id, "label": str(marker_id), "score": score,
            "corners": np.float32([[222, 142], [417, 142], [417, 337], [222, 337]])
            if corners is None else corners}


class S1GridTests(unittest.TestCase):
    def test_twenty_rendered_targets_rotations_and_readonly_original(self):
        verifier = FrameMarkerVerifier(grid_config())
        for marker_id in range(1, 6):
            self.assertTrue(verifier.available_for(marker_id))
            for rotation in range(4):
                with self.subTest(marker_id=marker_id, rotation=rotation):
                    image = board(marker_id, rotation)
                    before = image.tobytes()
                    frame = Frame(marker_id * 4 + rotation, 10.0 + rotation, image)
                    found = verifier.detect(frame)
                    self.assertEqual([x.marker_id for x in found], [marker_id])
                    self.assertGreater(found[0].meta.confidence, .99)
                    self.assertEqual(found[0].meta.frame_id, frame.frame_id)
                    self.assertEqual(found[0].meta.received_at, frame.received_at)
                    self.assertEqual(found[0].meta.source, "local")
                    self.assertEqual(image.tobytes(), before)
                    self.assertFalse(image.flags.writeable)

    def test_full_dictionary_keeps_non_target_ids_and_letters_out(self):
        verifier = FrameMarkerVerifier(grid_config())
        for index, label in enumerate(("0", "6", "9", "T", "S", "8")):
            self.assertEqual(verifier.detect(Frame(index, index + 1., board(label))), ())

    def test_cut_or_touching_each_image_edge_is_rejected(self):
        image = board()
        # 标签左上 (222,142)，右下 (417,337)：触边和切掉一个/多个网格。
        crops = (image[:, 222:], image[:, 223:], image[:, 245:],
                 image[:, :418], image[:, :417], image[:, :394],
                 image[142:, :], image[143:, :], image[165:, :],
                 image[:338, :], image[:337, :], image[:314, :])
        verifier = FrameMarkerVerifier(grid_config())
        for index, cropped in enumerate(crops):
            with self.subTest(crop=index):
                self.assertEqual(core.recognize_all(cropped, core.load_templates()), [])
                self.assertEqual(verifier.detect(Frame(index, index + 1., cropped)), ())

    def test_degenerate_outside_nonfinite_and_touching_quads_rejected_before_warp(self):
        invalid = [np.float32([[0, 10], [80, 10], [80, 90], [0, 90]]),
                   np.float32([[-2, 10], [80, 10], [80, 90], [-2, 90]]),
                   np.float32([[10, 10], [10, 10], [80, 90], [10, 90]]),
                   np.float32([[10, 10], [80, 90], [80, 10], [10, 90]]),
                   np.float32([[10, 10], [80, 10], [80, 90], [np.nan, 90]])]
        for quad in invalid:
            with self.subTest(quad=quad.tolist()):
                self.assertFalse(core.valid_tag_quad(quad, (480, 640, 3)))
                self.assertEqual(core.warp_and_read(board(), quad), (None, None))

    def test_dict_adaptation_metadata_cache_and_same_image_object(self):
        verifier = FrameMarkerVerifier(grid_config())
        frame = Frame(123, 9.5, board())
        with patch.object(core, "recognize_all", return_value=[candidate(3)]) as detect:
            first = verifier.detect(frame)
            self.assertIs(first, verifier.detect(frame))
            detect.assert_called_once()
            self.assertIs(detect.call_args[0][0], frame.image)
            self.assertEqual(first[0].bbox, BBox(222, 142, 417, 337))
            self.assertEqual((first[0].meta.frame_id, first[0].meta.seq,
                              first[0].meta.received_at, first[0].meta.confidence),
                             (123, 123, 9.5, .93))
            verifier.detect(Frame(124, 9.6, frame.image))
            self.assertEqual(detect.call_count, 2)

    def test_invalid_candidate_ids_scores_and_geometry_are_not_confirmed(self):
        verifier = FrameMarkerVerifier(grid_config())
        bad = [candidate(True), candidate(1.0), candidate(6), candidate(0),
               candidate(1, .84), candidate(1, float("nan")), candidate(1, 1.1),
               candidate(1, corners=[[0, 2], [50, 2], [50, 60], [0, 60]])]
        mismatched = candidate(1)
        mismatched["label"] = "2"
        bad.append(mismatched)
        with patch.object(core, "recognize_all", return_value=bad):
            self.assertEqual(verifier.detect(Frame(1, 1., board())), ())

    def test_configured_threshold_cannot_lower_core_threshold(self):
        verifier = FrameMarkerVerifier(grid_config(marker_grid_min_score=.1))
        with patch.object(core, "recognize_all", return_value=[candidate(1, core.MATCH_THRESHOLD - .01)]):
            self.assertEqual(verifier.detect(Frame(1, 1., board())), ())

    def test_detection_error_clears_previous_success_and_caches_failure(self):
        verifier = FrameMarkerVerifier(grid_config())
        self.assertTrue(verifier.detect(Frame(1, 1., board())))
        frame = Frame(2, 1.1, board())
        with patch.object(core, "recognize_all", side_effect=RuntimeError("bad frame")) as detect:
            self.assertEqual(verifier.detect(frame), ())
            self.assertEqual(verifier.detect(frame), ())
            self.assertEqual(detect.call_count, 1)
        self.assertEqual(verifier.error, "S1_GRID_DETECTION_FAILED")
        self.assertTrue(verifier.detect(Frame(3, 1.2, board())))
        self.assertIsNone(verifier.error)

    def test_duplicate_labels_and_conflicting_dictionaries_are_ambiguous(self):
        matrix = core.load_templates()["1"]
        label, _, _ = core.match_matrix(matrix, {"1": matrix, "2": np.rot90(matrix)})
        self.assertIsNone(label)
        verifier = FrameMarkerVerifier(grid_config())
        with patch.object(core, "recognize_all", return_value=[candidate(1), candidate(2)]):
            self.assertEqual(verifier.detect(Frame(1, 1., board())), ())

    def test_text_template_directory_validation_and_availability(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "1.txt").write_text("x" * 49, encoding="utf-8")
            (root / "2.txt").write_text("01", encoding="utf-8")
            verifier = FrameMarkerVerifier(grid_config(marker_grid_template_dir=directory))
            self.assertFalse(verifier.available)
            matrix = core.load_templates()["3"]
            (root / "3.txt").write_text(core.matrix_to_str(matrix), encoding="utf-8")
            verifier = FrameMarkerVerifier(grid_config(marker_grid_template_dir=directory))
            self.assertTrue(verifier.available)
            self.assertTrue(verifier.available_for(3))
            for value in (1, 2, 6, True, "3"):
                self.assertFalse(verifier.available_for(value))

    def test_marker_task_same_frame_proof_dedup_stop_then_save(self):
        cfg = grid_config()
        task = MarkerTask(cfg)
        ctx = context(cfg)
        first = observation(image=board())
        detected = task.detect(first.frame, Sample(None, 0., False))
        first = dataclasses.replace(first, markers=detected)
        self.assertEqual(task.select(first, ctx), 1)
        self.assertIsNone(task.select(first, context(cfg, completed=frozenset({1}))))
        task.start(first, ctx, {"marker_id": 1})
        request = None
        with patch.object(core, "recognize_all", wraps=core.recognize_all) as detect:
            for index in range(2, 15):
                obs = observation(index, 1 + index * .05, image=board())
                obs = dataclasses.replace(obs, markers=task.detect(obs.frame, Sample(None, 0., False)))
                step = task.tick(obs, ctx, .05)
                self.assertEqual(step.motion, ZERO)
                self.assertEqual(step.status, "RUNNING")
                self.assertEqual(detect.call_count, index - 1)
                if step.evidence is not None:
                    request = step.evidence
                    break
        self.assertIsNotNone(request)
        self.assertTrue(request.proof.verified_on_frame)
        self.assertEqual(request.proof.frame_id, request.frame.frame_id)
        self.assertEqual(request.proof.marker_id, 1)
        self.assertEqual(request.text, "Team 06 detects a marker with ID of 1")
        self.assertEqual(request.frame.image.tobytes(), obs.frame.image.tobytes())
        self.assertFalse(request.frame.image.flags.writeable)
        self.assertEqual(task.tick(obs, ctx, .05).reason, "WAITING_SAVE")

    def test_explicit_old_template_and_aruco_backends_remain_available(self):
        with tempfile.TemporaryDirectory() as directory:
            texture = synthetic_template()
            cv2.imencode(".png", texture)[1].tofile(str(Path(directory) / "1.png"))
            image = np.full((480, 640, 3), 220, np.uint8)
            image[144:336, 224:416] = cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)
            cfg = grid_config(marker_verifier="template", marker_template_dir=directory)
            self.assertEqual([x.marker_id for x in FrameMarkerVerifier(cfg).detect(Frame(1, 1., image))], [1])
        cfg = grid_config(marker_verifier="aruco", marker_aruco_dictionary="DICT_4X4_50")
        verifier = FrameMarkerVerifier(cfg)
        self.assertTrue(verifier.available)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        if hasattr(cv2.aruco, "generateImageMarker"):
            marker = cv2.aruco.generateImageMarker(dictionary, 1, 196)
        else:
            marker = cv2.aruco.drawMarker(dictionary, 1, 196)
        image = np.full((480, 640, 3), 255, np.uint8)
        image[142:338, 222:418] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
        self.assertEqual([x.marker_id for x in verifier.detect(Frame(1, 1., image))], [1])


if __name__ == "__main__":
    unittest.main()
