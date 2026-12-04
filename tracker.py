"""
tracker.py: 專業級綠色豆袋追蹤模組 (多物件軌跡分析 + 抗 iPad 手持微震/傾斜版)
- 自動擴展橫向視野與 iPad 120/240 FPS 動態抽樣 (防 OOM)
- 雙重綠色遮罩 (HSV + BGR 綠色主導色差)，兼容深綠、鮮綠與低飽和度淺灰綠 (Video 8)
- 1-to-1 全域最近鄰多目標追蹤 (Multi-Object Tracklets)：
  每個豆袋各自獨立追蹤成一條軌跡，再根據「垂直移動幅度 (y_span²)」選出真正被拋起嘅目標，
  即使手持 iPad 輕微傾斜移動、檯面有更大更深色嘅靜止豆袋，亦唔會認錯目標
- 自動將高空最高點期間仍然留喺原位嘅平坦軌跡標記為靜態干擾，再前後補全手中起止點
"""

import cv2
import numpy as np


class BeanbagTracker:
    def __init__(self, color_name="Green", min_radius=5, max_radius=220):
        self.color_name = color_name
        self.min_radius = min_radius
        self.max_radius = max_radius

    def _build_green_mask(self, frame_resized):
        """建立綠色雙重遮罩 (兼容深綠、鮮綠與低飽和度淺灰綠豆袋)"""
        hsv = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2HSV)
        green_hsv_mask = cv2.inRange(
            hsv, np.array([28, 14, 24]), np.array([95, 255, 252])
        )

        b_ch = frame_resized[:, :, 0].astype(np.int16)
        g_ch = frame_resized[:, :, 1].astype(np.int16)
        r_ch = frame_resized[:, :, 2].astype(np.int16)

        chroma_mask = (
            (g_ch - r_ch >= 5)
            & (g_ch - b_ch >= 2)
            & (g_ch > 32)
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
        raw_contours_per_frame = []
        frame_idx = 0
        target_w, target_h = 270, 480

        # Pass 1: 讀取影像並提取每幀所有綠色候選輪廓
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

            frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
            green_mask = self._build_green_mask(frame_resized)
            frames.append(frame_rgb)

            contours, _ = cv2.findContours(
                green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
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
                roi_green = green_mask[y0:y0 + bh, x0:x0 + bw]
                mask_bool = roi_green > 0
                if not np.any(mask_bool):
                    continue

                roi_rgb = frame_rgb[y0:y0 + bh, x0:x0 + bw]
                r_roi = roi_rgb[:, :, 0].astype(np.int16)
                g_roi = roi_rgb[:, :, 1].astype(np.int16)
                b_roi = roi_rgb[:, :, 2].astype(np.int16)
                green_excess = np.maximum(0, g_roi - np.maximum(r_roi, b_roi))
                mean_greenness = float(np.mean(green_excess[mask_bool]))

                frame_cands.append((float(cx), float(cy), float(r), float(area), mean_greenness))

            raw_contours_per_frame.append(frame_cands)

        cap.release()

        n = len(frames)
        if n == 0:
            return [], fps, {
                "x": np.array([]),
                "y": np.array([]),
                "radius": np.array([]),
                "valid": np.array([])
            }

        # Pass 2: 全域 1-to-1 最近鄰多目標軌跡連結 (每個豆袋各成一條獨立軌跡，互不搶奪)
        base_dx = max(38.0, float(target_w) * 0.11)
        active_tracks = []
        finished_tracks = []

        for i in range(n):
            cands = raw_contours_per_frame[i]
            pairs = []

            for t_idx, tr in enumerate(active_tracks):
                decay = 0.65 ** tr["missed"]
                pred_x = tr["last_x"] + tr["vx"] * decay
                pred_y = tr["last_y"] + tr["vy"] * decay

                max_dx = base_dx + tr["missed"] * 10.0
                max_dy = 75.0 * min(2.2, 1.0 + tr["missed"] * 0.45)

                for c_idx, (cx, cy, r, area, mg) in enumerate(cands):
                    if abs(cx - pred_x) <= max_dx and abs(cy - pred_y) <= max_dy:
                        dist = float(np.hypot(2.0 * (cx - pred_x), (cy - pred_y)))
                        pairs.append((dist, t_idx, c_idx))

            pairs.sort(key=lambda x: x[0])
            matched_tracks = set()
            matched_cands = set()

            for dist, t_idx, c_idx in pairs:
                if t_idx in matched_tracks or c_idx in matched_cands:
                    continue
                matched_tracks.add(t_idx)
                matched_cands.add(c_idx)

                tr = active_tracks[t_idx]
                cx, cy, r, area, mg = cands[c_idx]
                step_dt = float(tr["missed"] + 1)
                inst_vx = (cx - tr["last_x"]) / step_dt
                inst_vy = (cy - tr["last_y"]) / step_dt
                tr["vx"] = 0.5 * tr["vx"] + 0.5 * inst_vx
                tr["vy"] = 0.5 * tr["vy"] + 0.5 * inst_vy
                tr["last_x"] = cx
                tr["last_y"] = cy
                tr["missed"] = 0
                tr["points"].append((i, c_idx, cx, cy, r, area, mg))

            still_active = []
            for t_idx, tr in enumerate(active_tracks):
                if t_idx not in matched_tracks:
                    tr["missed"] += 1
                    if tr["missed"] > 5:
                        finished_tracks.append(tr)
                    else:
                        still_active.append(tr)
                else:
                    still_active.append(tr)

            for c_idx, (cx, cy, r, area, mg) in enumerate(cands):
                if c_idx not in matched_cands:
                    still_active.append({
                        "last_x": cx,
                        "last_y": cy,
                        "vx": 0.0,
                        "vy": 0.0,
                        "missed": 0,
                        "points": [(i, c_idx, cx, cy, r, area, mg)]
                    })

            active_tracks = still_active

        finished_tracks.extend(active_tracks)

        # Pass 3: 根據「垂直位移幅度 y_span²」選出真正被拋起/移動嘅目標軌跡
        min_pts = 4 if n >= 12 else 2
        candidate_tracks = [tr for tr in finished_tracks if len(tr["points"]) >= min_pts]

        # 優先考慮有真正綠色純度 (avg_green >= 7) 嘅軌跡，防止暗灰雜訊干擾
        green_tracks = [
            tr for tr in candidate_tracks
            if np.mean([p[6] for p in tr["points"]]) >= 7.0
        ]
        pool = green_tracks if green_tracks else candidate_tracks

        xs = np.zeros(n, dtype=np.float32)
        ys = np.zeros(n, dtype=np.float32)
        radii = np.zeros(n, dtype=np.float32)
        valids = np.zeros(n, dtype=bool)

        if pool:
            def _track_score(tr):
                pts = tr["points"]
                ys_t = [p[3] for p in pts]
                y_span = max(ys_t) - min(ys_t)
                min_y = min(ys_t)
                avg_green = float(np.mean([p[6] for p in pts]))
                len_weight = min(1.0, len(pts) / 8.0)
                altitude_factor = 1.0 + ((target_h - min_y) / float(target_h))
                return (max(10.0, y_span) ** 2) * min(avg_green, 35.0) * len_weight * altitude_factor

            best_track = max(pool, key=_track_score)
            best_pts = best_track["points"]
            best_ys = [p[3] for p in best_pts]
            best_y_span = max(best_ys) - min(best_ys)
            best_apex_pt = min(best_pts, key=lambda p: p[3])
            best_apex_f = best_apex_pt[0]

            # 將喺高空最高點期間依然留喺原位嘅平坦軌跡標記為靜態背景豆袋，防止前後補全時誤跳
            blocked_cands = set()
            for tr in finished_tracks:
                if tr is best_track:
                    continue
                pts = tr["points"]
                ys_t = [p[3] for p in pts]
                y_span = max(ys_t) - min(ys_t)
                is_flat = y_span < max(45.0, 0.35 * best_y_span)
                near_apex = any(abs(p[0] - best_apex_f) <= 3 for p in pts)
                long_static = len(pts) >= max(4, int(0.65 * n))
                if is_flat and (near_apex or long_static):
                    for p in pts:
                        blocked_cands.add((p[0], p[1]))

            for (f_i, c_idx, cx, cy, r, area, mg) in best_pts:
                xs[f_i] = cx
                ys[f_i] = cy
                radii[f_i] = r
                valids[f_i] = True

            # 若起手/接住一刻因動態模糊出現斷裂，排除靜態豆袋後向前後自動補全至手部
            first_pt = best_pts[0]
            last_pt = best_pts[-1]

            def _extend_from(start_pt, indices):
                last_x, last_y = start_pt[2], start_pt[3]
                missed = 0
                for idx in indices:
                    if valids[idx]:
                        last_x, last_y = float(xs[idx]), float(ys[idx])
                        missed = 0
                        continue
                    cands = raw_contours_per_frame[idx]
                    max_dx = base_dx + missed * 10.0
                    max_dy = 75.0 * min(2.2, 1.0 + missed * 0.45)
                    nearby = [
                        (c_idx, c) for c_idx, c in enumerate(cands)
                        if (idx, c_idx) not in blocked_cands
                        and abs(c[0] - last_x) <= max_dx
                        and abs(c[1] - last_y) <= max_dy
                    ]
                    if nearby:
                        _, best_c = min(
                            nearby,
                            key=lambda item: np.hypot(2.0 * (item[1][0] - last_x), (item[1][1] - last_y))
                        )
                        xs[idx], ys[idx], radii[idx] = best_c[0], best_c[1], best_c[2]
                        valids[idx] = True
                        last_x, last_y = best_c[0], best_c[1]
                        missed = 0
                    else:
                        missed += 1

            _extend_from(first_pt, range(first_pt[0] - 1, -1, -1))
            _extend_from(last_pt, range(last_pt[0] + 1, n))
        else:
            for i in range(n):
                if raw_contours_per_frame[i]:
                    best = max(
                        raw_contours_per_frame[i],
                        key=lambda c: c[3] * max(1.0, c[4]) * (1.0 + ((target_h - c[1]) / float(target_h)) * 3.0)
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