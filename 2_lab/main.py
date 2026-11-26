"""Трекинг плоского объекта на видео по ключевым точкам ORB."""

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class TrackerConfig:
    """Настройки детектора, сопоставления и проверки результата."""

    max_features: int = 3000
    ratio_threshold: float = 0.75
    min_matches: int = 12
    min_inliers: int = 10
    min_inlier_ratio: float = 0.35
    ransac_threshold: float = 4.0
    reference_margin: float = 0.01
    min_object_area_ratio: float = 0.001


@dataclass
class TrackingResult:
    """Результат поиска объекта на одном кадре."""

    polygon: np.ndarray
    scene_points: np.ndarray
    good_matches: int
    inliers: int
    method: str


class PlanarObjectTracker:
    """Находит плоский объект по ORB-дескрипторам и гомографии."""

    def __init__(self, reference_frame: np.ndarray, config: TrackerConfig):
        self.config = config
        self.height, self.width = reference_frame.shape[:2]
        self.detector = cv2.ORB_create(
            nfeatures=config.max_features,
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=15,
            fastThreshold=12,
        )
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

        reference_gray = cv2.cvtColor(reference_frame, cv2.COLOR_BGR2GRAY)
        self.reference_keypoints, self.reference_descriptors = (
            self.detector.detectAndCompute(reference_gray, None)
        )
        if self.reference_descriptors is None or len(self.reference_keypoints) < 4:
            raise ValueError(
                "На первом кадре недостаточно ключевых точек. "
                "Выберите более текстурный объект и снимите его крупнее."
            )

        margin_x = self.width * config.reference_margin
        margin_y = self.height * config.reference_margin
        self.reference_corners = np.float32(
            [
                [margin_x, margin_y],
                [self.width - 1 - margin_x, margin_y],
                [self.width - 1 - margin_x, self.height - 1 - margin_y],
                [margin_x, self.height - 1 - margin_y],
            ]
        ).reshape(-1, 1, 2)
        self.previous_gray: Optional[np.ndarray] = reference_gray
        self.previous_points: Optional[np.ndarray] = np.float32(
            [point.pt for point in self.reference_keypoints]
        ).reshape(-1, 1, 2)
        self.previous_polygon: Optional[np.ndarray] = (
            self.reference_corners.reshape(-1, 2).copy()
        )

    def locate(self, frame: np.ndarray) -> Optional[TrackingResult]:
        """Возвращает положение объекта или None, если оценка ненадёжна."""

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        result = self._locate_by_reference(gray, frame.shape)
        if result is None:
            result = self._track_by_optical_flow(gray, frame.shape)

        self.previous_gray = gray
        if result is None:
            self.previous_points = None
            self.previous_polygon = None
        else:
            self.previous_points = result.scene_points.reshape(-1, 1, 2)
            self.previous_polygon = result.polygon.copy()
        return result

    def _locate_by_reference(
        self, gray: np.ndarray, frame_shape: Tuple[int, ...]
    ) -> Optional[TrackingResult]:
        """Ищет соответствия непосредственно с первым кадром."""

        scene_keypoints, scene_descriptors = self.detector.detectAndCompute(
            gray, None
        )
        if scene_descriptors is None or len(scene_keypoints) < 4:
            return None

        pairs = self.matcher.knnMatch(
            self.reference_descriptors, scene_descriptors, k=2
        )
        good_matches = [
            first
            for pair in pairs
            if len(pair) == 2
            for first, second in [pair]
            if first.distance < self.config.ratio_threshold * second.distance
        ]
        if len(good_matches) < self.config.min_matches:
            return None

        reference_points = np.float32(
            [self.reference_keypoints[m.queryIdx].pt for m in good_matches]
        ).reshape(-1, 1, 2)
        scene_points = np.float32(
            [scene_keypoints[m.trainIdx].pt for m in good_matches]
        ).reshape(-1, 1, 2)

        homography, mask = cv2.findHomography(
            reference_points,
            scene_points,
            cv2.RANSAC,
            self.config.ransac_threshold,
        )
        if homography is None or mask is None:
            return None

        inlier_mask = mask.ravel().astype(bool)
        inliers = int(inlier_mask.sum())
        inlier_ratio = inliers / len(good_matches)
        if (
            inliers < self.config.min_inliers
            or inlier_ratio < self.config.min_inlier_ratio
        ):
            return None

        polygon = cv2.perspectiveTransform(
            self.reference_corners, homography
        ).reshape(-1, 2)
        frame_height, frame_width = frame_shape[:2]
        if not self._is_valid_polygon(polygon, frame_width, frame_height):
            return None

        return TrackingResult(
            polygon=polygon,
            scene_points=scene_points[inlier_mask].reshape(-1, 2),
            good_matches=len(good_matches),
            inliers=inliers,
            method="reference",
        )

    def _track_by_optical_flow(
        self, gray: np.ndarray, frame_shape: Tuple[int, ...]
    ) -> Optional[TrackingResult]:
        """Продолжает трек между соседними кадрами методом Лукаса — Канаде."""

        if (
            self.previous_gray is None
            or self.previous_points is None
            or self.previous_polygon is None
            or len(self.previous_points) < 4
        ):
            return None

        next_points, forward_status, _ = cv2.calcOpticalFlowPyrLK(
            self.previous_gray,
            gray,
            self.previous_points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                30,
                0.01,
            ),
        )
        if next_points is None or forward_status is None:
            return None

        back_points, backward_status, _ = cv2.calcOpticalFlowPyrLK(
            gray,
            self.previous_gray,
            next_points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                30,
                0.01,
            ),
        )
        if back_points is None or backward_status is None:
            return None

        forward_backward_error = np.linalg.norm(
            self.previous_points.reshape(-1, 2)
            - back_points.reshape(-1, 2),
            axis=1,
        )
        valid = (
            forward_status.ravel().astype(bool)
            & backward_status.ravel().astype(bool)
            & (forward_backward_error < 1.5)
        )
        if int(valid.sum()) < 4:
            return None

        old_points = self.previous_points[valid]
        new_points = next_points[valid]
        homography, mask = cv2.findHomography(
            old_points, new_points, cv2.RANSAC, 2.5
        )
        if homography is None or mask is None:
            return None

        inlier_mask = mask.ravel().astype(bool)
        inliers = int(inlier_mask.sum())
        if inliers < 4 or inliers / int(valid.sum()) < 0.5:
            return None

        polygon = cv2.perspectiveTransform(
            self.previous_polygon.reshape(-1, 1, 2), homography
        ).reshape(-1, 2)
        frame_height, frame_width = frame_shape[:2]
        if not self._is_valid_polygon(polygon, frame_width, frame_height):
            return None

        return TrackingResult(
            polygon=polygon,
            scene_points=new_points[inlier_mask].reshape(-1, 2),
            good_matches=int(valid.sum()),
            inliers=inliers,
            method="optical_flow",
        )

    def _is_valid_polygon(
        self, polygon: np.ndarray, frame_width: int, frame_height: int
    ) -> bool:
        """Отбрасывает вырожденные и физически неправдоподобные рамки."""

        if not np.isfinite(polygon).all():
            return False

        contour = polygon.astype(np.float32).reshape(-1, 1, 2)
        if not cv2.isContourConvex(contour):
            return False

        area = abs(cv2.contourArea(contour))
        min_area = (
            frame_width
            * frame_height
            * self.config.min_object_area_ratio
        )
        if area < min_area or area > frame_width * frame_height * 4:
            return False

        # Частичный выход объекта за кадр допустим, но «улетевшая» из-за
        # случайных совпадений гомография должна быть отброшена.
        x, y = polygon[:, 0], polygon[:, 1]
        return bool(
            (x > -frame_width).all()
            and (x < 2 * frame_width).all()
            and (y > -frame_height).all()
            and (y < 2 * frame_height).all()
        )


def draw_result(
    frame: np.ndarray,
    result: Optional[TrackingResult],
    label: str,
    draw_points: bool,
) -> np.ndarray:
    """Рисует найденные инлайеры, перспективную рамку и подпись."""

    output = frame.copy()
    if result is None:
        return output

    if draw_points:
        for x, y in result.scene_points:
            cv2.circle(
                output,
                (int(round(x)), int(round(y))),
                2,
                (0, 255, 0),
                -1,
                cv2.LINE_AA,
            )

    polygon = np.round(result.polygon).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(output, [polygon], True, (0, 255, 0), 2, cv2.LINE_AA)

    anchor_x = int(np.min(result.polygon[:, 0]))
    anchor_y = int(np.min(result.polygon[:, 1])) - 10
    anchor_x = max(5, min(anchor_x, frame.shape[1] - 5))
    anchor_y = max(24, min(anchor_y, frame.shape[0] - 5))
    text = f"{label} | {result.inliers}/{result.good_matches}"
    cv2.putText(
        output,
        text,
        (anchor_x, anchor_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 0),
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        output,
        text,
        (anchor_x, anchor_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return output


def output_codec(path: Path) -> Tuple[str, str]:
    """Подбирает совместимый с расширением контейнера видеокодек."""

    if path.suffix.lower() == ".avi":
        return "XVID", "AVI"
    return "mp4v", "MP4"


def process_video(args: argparse.Namespace) -> dict:
    """Обрабатывает видео и возвращает статистику запуска."""

    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise OSError(f"Не удалось открыть входное видео: {input_path}")

    ok, first_frame = capture.read()
    if not ok:
        capture.release()
        raise OSError("Входное видео не содержит читаемых кадров")

    fps = capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    height, width = first_frame.shape[:2]
    total_frames_hint = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    config = TrackerConfig(
        max_features=args.max_features,
        ratio_threshold=args.ratio,
        min_matches=args.min_matches,
        min_inliers=args.min_inliers,
        min_inlier_ratio=args.min_inlier_ratio,
        ransac_threshold=args.ransac_threshold,
        reference_margin=args.reference_margin,
    )
    tracker = PlanarObjectTracker(first_frame, config)

    fourcc_name, container_name = output_codec(output_path)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*fourcc_name),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise OSError(
            f"Не удалось создать {container_name}-видео: {output_path}"
        )

    frame_count = 0
    detected_count = 0
    reference_count = 0
    optical_flow_count = 0
    matches_total = 0
    inliers_total = 0
    started_at = time.perf_counter()
    frame: Optional[np.ndarray] = first_frame

    try:
        while frame is not None:
            result = tracker.locate(frame)
            if result is not None:
                detected_count += 1
                if result.method == "reference":
                    reference_count += 1
                else:
                    optical_flow_count += 1
                matches_total += result.good_matches
                inliers_total += result.inliers

            annotated = draw_result(
                frame, result, args.label, not args.hide_points
            )
            writer.write(annotated)
            frame_count += 1

            if args.show:
                cv2.imshow("ORB object tracking (Q or Esc to stop)", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

            if not args.quiet and frame_count % 30 == 0:
                suffix = (
                    f"/{total_frames_hint}" if total_frames_hint > 0 else ""
                )
                print(
                    f"\rОбработано кадров: {frame_count}{suffix}; "
                    f"объект найден: {detected_count}",
                    end="",
                    flush=True,
                )

            ok, next_frame = capture.read()
            frame = next_frame if ok else None
    finally:
        capture.release()
        writer.release()
        if args.show:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - started_at
    detection_rate = detected_count / frame_count if frame_count else 0.0
    statistics = {
        "input": str(input_path),
        "output": str(output_path),
        "resolution": [width, height],
        "fps": fps,
        "frames_processed": frame_count,
        "frames_detected": detected_count,
        "frames_detected_by_reference": reference_count,
        "frames_continued_by_optical_flow": optical_flow_count,
        "detection_rate": round(detection_rate, 4),
        "average_good_matches_when_detected": round(
            matches_total / detected_count, 2
        )
        if detected_count
        else 0.0,
        "average_inliers_when_detected": round(
            inliers_total / detected_count, 2
        )
        if detected_count
        else 0.0,
        "processing_seconds": round(elapsed, 3),
        "processing_fps": round(frame_count / elapsed, 2)
        if elapsed > 0
        else 0.0,
        "reference_keypoints": len(tracker.reference_keypoints),
        "parameters": asdict(config),
    }

    stats_path = output_path.with_suffix(".json")
    stats_path.write_text(
        json.dumps(statistics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if not args.quiet:
        print()
        print(
            f"Готово: {output_path}\n"
            f"Найдено: {detected_count}/{frame_count} кадров "
            f"({detection_rate:.1%})\n"
            f"Статистика: {stats_path}"
        )
    return statistics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Трекинг плоского объекта по ORB-точкам. "
            "Первый кадр видео используется как эталон."
        )
    )
    parser.add_argument("input", help="путь к входному видео")
    parser.add_argument(
        "-o",
        "--output",
        help="выходной файл .mp4 или .avi (по умолчанию <input>_tracked.mp4)",
    )
    parser.add_argument(
        "--label",
        default="Object",
        help="подпись рамки; для cv2.putText используйте латиницу",
    )
    parser.add_argument(
        "--show", action="store_true", help="показывать обработку в окне"
    )
    parser.add_argument(
        "--hide-points",
        action="store_true",
        help="не рисовать найденные ключевые точки",
    )
    parser.add_argument(
        "--quiet", action="store_true", help="не печатать прогресс"
    )
    parser.add_argument("--max-features", type=int, default=3000)
    parser.add_argument("--ratio", type=float, default=0.75)
    parser.add_argument("--min-matches", type=int, default=12)
    parser.add_argument("--min-inliers", type=int, default=10)
    parser.add_argument("--min-inlier-ratio", type=float, default=0.35)
    parser.add_argument("--ransac-threshold", type=float, default=4.0)
    parser.add_argument("--reference-margin", type=float, default=0.01)
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    input_path = Path(args.input).expanduser()
    if not input_path.is_file():
        parser.error(f"входной файл не найден: {input_path}")
    if args.output is None:
        args.output = str(input_path.with_name(f"{input_path.stem}_tracked.mp4"))
    if Path(args.output).suffix.lower() not in (".mp4", ".avi"):
        parser.error("выходной файл должен иметь расширение .mp4 или .avi")
    if not 0 < args.ratio < 1:
        parser.error("--ratio должен быть между 0 и 1")
    if args.min_matches < 4 or args.min_inliers < 4:
        parser.error("--min-matches и --min-inliers должны быть не меньше 4")
    if not 0 < args.min_inlier_ratio <= 1:
        parser.error("--min-inlier-ratio должен быть между 0 и 1")
    if not 0 <= args.reference_margin < 0.5:
        parser.error("--reference-margin должен быть от 0 до 0.5")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    try:
        process_video(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
