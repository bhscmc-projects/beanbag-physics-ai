"""
tracker.py: 專業級綠色豆袋追蹤模組 (iPad 慢動作記憶體優化 + 抗背景干擾升級版)
- 自動擴展橫向視野
- 針對 iPad 120/240 FPS 慢動作影片實施動態抽樣，徹底根絕 OOM 伺服器崩潰
- 雙重綠色遮罩 (HSV + BGR 綠色主導色差)，兼容深綠與低飽和度淺灰綠豆袋
- 利用最高點飛行幀建立「靜態綠色背景遮罩」，直接剔除檯面/前景所有靜止綠色豆袋
- 加入速度預測與橫向懲罰，確保起手前至接住後全程緊鎖手中豆袋
"""

import cv2
import numpy as np


class BeanbagTracker:
    def __init__(self, color_name="Green", min_radius=5, max_radius=220):
        self.color_name = color_name
        self.min_radius = min_radius
        self.max_radius = max_radius

    def _build_green_mask(self, frame_resized):
        """建立綠色雙重遮罩 (兼容深森林綠及低飽和度淺灰綠)"""
        hsv = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2HSV)
        green_hsv_mask = cv2.inRange(
            hsv, np.array([30, 18, 22]), np.array([95, 255, 248])
        )

        b_ch = frame_resized[:, :, 0].astype(np.int16)
        g_ch = frame_resized[:, :, 1].astype(np.int16)
        r_ch = frame_resized[:, :, 2].astype(np.int16)

        chroma_mask = (
            (g_ch - r_ch >= 5)
            & (g_ch - b_ch >= 3)
            & (g_ch > 25)
        ).astype(np.uint8) * 255

        combined_mask = cv2.bitwise_and(green_hsv_mask, chroma_mask)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_DILATE, kernel)
        return combined_mask

    def track_video(self, video_path, method="HSV"):
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or np.isnan(fps):
            fps = 120.0

        total_cap_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # 針對 iPad 高影格慢動作影片 (120/240 FPS)：自動動態抽樣，將影格控制在 180 幀以內
        frame_step = 1
        if total_cap_frames > 220:
            frame_step = int(np.ceil(total_cap_frames / 180.0))
            fps = fps / float(frame_step)

        ret, sample_frame = cap.read()
        if not ret:
            cap.release()
            return [], fps, {
                "x": np.array([]),
                "y": np.array([]),
                "radius": np.array([]),
                "valid": np.array([])
            }

        gray_sample = cv2.cvtColor(sample_frame, cv2.COLOR_BGR2GRAY)
        col_means = gray_sample.mean(axis=0)
        row_means = gray_sample.mean(axis=1)
        valid_cols = np.where(col_means > 12)[0]
        valid_rows = np.where(row_means > 12)[0]

        if len(valid_cols) > 30 and len(valid_rows) > 30:
            raw_x1, raw_x2 = valid_cols[0], valid_cols[-1]
            raw_y1, raw_y2 = valid_rows[0], valid_rows[-1]

            w_box = raw_x2 - raw_x1
            pad_w = int(w_box * 0.22)
            crop_x1 = max(0, raw_x1 - pad_w)
            crop_x2 = min(sample_frame.shape[1], raw_x2 + pad_w)
            crop_y1, crop_y2 = raw_y1, raw_y2
        else:
            crop_x1, crop_x2 = 0, sample_frame.shape[1]
            crop_y1, crop_y2 = 0, sample_frame.shape[0]

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        frames = []
        gray_frames = []
        green_masks = []
        frame_idx = 0
        target_w, target_h = 270, 480

        # Pass 1: 讀取並縮放影格，建立灰階圖與綠色遮罩
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_step > 1 and (frame_idx % frame_step != 0):
                frame_idx += 1
                continue
            frame_idx += 1

            cropped_frame = frame[crop_y1:crop_y2, crop_x1:crop_x2]
            h, w = cropped_frame.shape[:2]

            scale = 480.0 / float(h)
            target_w, target_h = int(w * scale), 480
            frame_resized = cv2.resize(cropped_frame, (target_w, target_h))

            frames.append(cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB))
            gray_frames.append(cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY))
            green_masks.append(self._build_green_mask(frame_resized))

        cap.release()

        n = len(frames)
        if n == 0:
            return [], fps, {
                "x": np.array([]),
                "y": np.array([]),
                "radius": np.array([]),
                "valid": np.array([])
            }

        # Pass 2: 利用中位數背景搵出最高點飛行錨點
        bg_sample_step = max(1, n // 20)
        bg_gray = np.median(
            np.stack(gray_frames[::bg_sample_step], axis=0), axis=0
        ).astype(np.uint8)
        motion_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

        raw_contours_per_frame = []
        strict_anchor_idx = None
        best_strict_y = float("inf")
        relaxed_anchor_idx = None
        best_relaxed_y = float("inf")

        for i in range(n):
            diff = cv2.absdiff(gray_frames[i], bg_gray)
            _, motion_mask = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
            motion_mask = cv2.dilate(motion_mask, motion_kernel)

            contours, _ = cv2.findContours(
                green_masks[i], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            frame_cands = []

            for c in contours:
                area = cv2.contourArea(c)
                if area < 30:
                    continue
                ((cx, cy), r) = cv2.minEnclosingCircle(c)
                if not (self.min_radius <= r <= self.max_radius):
                    continue

                x0, y0, bw, bh = cv2.boundingRect(c)
                roi_green = green_masks[i][y0:y0 + bh, x0:x0 + bw]
                roi_motion = motion_mask[y0:y0 + bh, x0:x0 + bw]
                green_px = max(1, int(np.count_nonzero(roi_green)))
                motion_ratio = float(
                    np.count_nonzero(cv2.bitwise_and(roi_green, roi_motion))
                ) / green_px

                frame_cands.append((cx, cy, r, area, motion_ratio, (x0, y0, bw, bh)))

                if area >= 50 and motion_ratio > 0.35 and cy < best_strict_y:
                    best_strict_y = cy
                    strict_anchor_idx = i

                if motion_ratio > 0.20 and cy < best_relaxed_y:
                    best_relaxed_y = cy
                    relaxed_anchor_idx = i

            raw_contours_per_frame.append(frame_cands)

        xs = np.zeros(n, dtype=np.float32)
        ys = np.zeros(n, dtype=np.float32)
        radii = np.zeros(n, dtype=np.float32)
        valids = np.zeros(n, dtype=bool)

        anchor_idx = strict_anchor_idx if strict_anchor_idx is not None else relaxed_anchor_idx
        anchor_motion_thresh = 0.35 if strict_anchor_idx is not None else 0.20
        anchor_min_area = 50 if strict_anchor_idx is not None else 30

        if anchor_idx is not None:
            moving_cands = [
                c for c in raw_contours_per_frame[anchor_idx]
                if c[3] >= anchor_min_area and c[4] > anchor_motion_thresh
            ]
            anchor = min(moving_cands, key=lambda c: c[1])
            anchor_x, anchor_y, anchor_r = anchor[0], anchor[1], anchor[2]

            # Pass 2.5: 建立「靜態背景綠色遮罩」
            # 最高點嗰幾幀入面，目標豆袋飛咗上半空，仲留喺低處唔郁嘅綠色全部都係背景干擾
            apex_start = max(0, anchor_idx - 2)
            apex_end = min(n, anchor_idx + 3)
            apex_masks = []
            excl_radius = int(max(60, anchor_r * 2.6))

            for k in range(apex_start, apex_end):
                m = green_masks[k].copy()
                # 挖走飛行中嘅目標豆袋區域
                cv2.circle(m, (int(anchor_x), int(anchor_y)), excl_radius, 0, -1)
                apex_masks.append(m)

            if len(apex_masks) >= 2:
                # 喺最高點窗內至少出現一半幀數嘅靜止綠色先視為背景豆袋
                static_bg_mask = (
                    np.mean(np.stack(apex_masks, axis=0), axis=0) >= 127.0
                ).astype(np.uint8) * 255
            else:
                static_bg_mask = apex_masks[0]

            # 適度膨脹 4px 抵銷手持微震
            bg_dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            static_bg_mask = cv2.dilate(static_bg_mask, bg_dilate_kernel)

            # 過濾每一幀嘅候選物件，剔除重疊靜態背景遮罩 > 45% 嘅檯面豆袋
            filtered_candidates = []
            for i in range(n):
                kept = []
                for c in raw_contours_per_frame[i]:
                    cx, cy, r, area, motion_ratio, (x0, y0, bw, bh) = c
                    roi_green = green_masks[i][y0:y0 + bh, x0:x0 + bw]
                    roi_static = static_bg_mask[y0:y0 + bh, x0:x0 + bw]
                    green_px = max(1, int(np.count_nonzero(roi_green)))
                    static_overlap = float(
                        np.count_nonzero(cv2.bitwise_and(roi_green, roi_static))
                    ) / green_px

                    if static_overlap <= 0.45:
                        kept.append((cx, cy, r, area, motion_ratio))
                filtered_candidates.append(kept)

            # Pass 3: 由最高點向前後雙向追蹤，結合速度預測與橫向偏差懲罰
            xs[anchor_idx] = anchor_x
            ys[anchor_idx] = anchor_y
            radii[anchor_idx] = anchor_r
            valids[anchor_idx] = True

            def _step_track(indices):
                last_x, last_y = float(anchor_x), float(anchor_y)
                vx, vy = 0.0, 0.0
                missed = 0

                for idx in indices:
                    cands = filtered_candidates[idx]
                    # 用速度外推預計下一幀位置 (有 miss 時逐漸減衰速度)
                    decay = 0.6 ** missed
                    pred_x = last_x + vx * decay
                    pred_y = last_y + vy * decay

                    max_dx = 38.0 + missed * 10.0
                    max_dy = 75.0 * min(2.5, 1.0 + missed * 0.45)

                    nearby = [
                        c for c in cands
                        if abs(c[0] - pred_x) <= max_dx and abs(c[1] - pred_y) <= max_dy
                    ]

                    if nearby:
                        # 橫向距離加倍懲罰，防止跳去隔離物件；同時優先揀接近預測點嘅目標
                        best = min(
                            nearby,
                            key=lambda c: np.hypot(2.0 * (c[0] - pred_x), (c[1] - pred_y))
                        )
                        new_x, new_y, new_r = float(best[0]), float(best[1]), float(best[2])

                        step_dt = float(missed + 1)
                        inst_vx = (new_x - last_x) / step_dt
                        inst_vy = (new_y - last_y) / step_dt
                        vx = 0.5 * vx + 0.5 * inst_vx
                        vy = 0.5 * vy + 0.5 * inst_vy

                        xs[idx], ys[idx], radii[idx] = new_x, new_y, new_r
                        valids[idx] = True
                        last_x, last_y = new_x, new_y
                        missed = 0
                    else:
                        missed += 1

            _step_track(range(anchor_idx - 1, -1, -1))  # 最高點 -> 第 0 幀
            _step_track(range(anchor_idx + 1, n))       # 最高點 -> 最後一幀
        else:
            # 退回方案：若成條片完全靜止無郁動
            for i in range(n):
                if raw_contours_per_frame[i]:
                    best = max(
                        raw_contours_per_frame[i],
                        key=lambda c: c[3] * (1.0 + ((target_h - c[1]) / float(target_h)) * 3.0)
                    )
                    xs[i], ys[i], radii[i] = best[0], best[1], best[2]
                    valids[i] = True

        valid_idx = np.where(valids)[0]
        if len(valid_idx) > 2:
            all_idx = np.arange(n)
            xs = np.interp(all_idx, valid_idx, xs[valid_idx])
            ys = np.interp(all_idx, valid_idx, ys[valid_idx])
            radii = np.interp(all_idx, valid_idx, radii[valid_idx])

        return frames, fps, {
            "x": xs,
            "y": ys,
            "radius": radii,
            "valid": valids
        }