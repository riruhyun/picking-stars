import argparse
import json
import os
import sys
from datetime import date, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from stargazing import morning_features, night_factor, read_observations


REPO = Path(__file__).resolve().parent
DATA = REPO / "data"
WEB_REPO = REPO.parent / "picking-sky-stars"
SEOUL_TIME = ZoneInfo("Asia/Seoul")
COORDINATES = ["latitude", "longitude"]


def read_places():
    places = pd.read_csv(DATA / "stargazing_places.csv")
    return places.round({"latitude": 6, "longitude": 6})


def infer(day, historical, env_file):
    import joblib

    cutoff, medians, scaler, cloud_model = joblib.load(DATA / "night_cloud.joblib")
    brightness_model = joblib.load(DATA / "sky_brightness.joblib")
    timestamp = pd.Timestamp(day)
    if timestamp <= pd.Timestamp(cutoff).normalize():
        raise ValueError("학습 마감일 이후 날짜를 지정해야 합니다.")

    if historical:
        weather, pm10 = read_observations(DATA)
        features = morning_features(weather, pm10)
        if timestamp not in features.index:
            raise ValueError(f"{day} 오전 관측 자료가 없습니다.")
        morning = features.loc[timestamp]
    else:
        from live_weather import live_morning

        morning = live_morning(day, env_file=env_file)

    inputs = morning.loc[medians.index].fillna(medians).to_frame().T
    cloud = cloud_model.predict(scaler.transform(inputs), verbose=0)[0]
    sky_score = float(night_factor(cloud, brightness_model))
    return sky_score, float(np.clip(cloud, 0, 10).mean())


def read_scored_places(path, places):
    scores = pd.read_csv(path, dtype={"night_date": str})
    days = scores["night_date"].unique()
    if len(days) != 1 or pd.isna(days[0]):
        raise ValueError("예측 CSV에는 한 날짜의 결과만 있어야 합니다.")

    # 점수 표를 CSV로 저장할 때 달라질 수 있는 좌표 끝자리 정규화
    scores = scores.round({"latitude": 6, "longitude": 6})
    joined = places.merge(scores, on=COORDINATES, how="outer", validate="one_to_one", indicator=True)
    if joined.empty or not joined["_merge"].eq("both").all():
        raise ValueError("예측 CSV의 좌표와 장소 점수의 좌표가 일치해야 합니다.")

    place_scores = joined["place_score"].to_numpy()
    night_scores = joined["night_score"].to_numpy()
    nonzero = place_scores > 0
    if not nonzero.any():
        raise ValueError("CSV에서 서울 공통 하늘 점수를 복원할 수 없습니다.")
    sky_score = float(np.median(night_scores[nonzero] / place_scores[nonzero]))
    if not np.allclose(night_scores, place_scores * sky_score, rtol=1e-8, atol=1e-10):
        raise ValueError("예측 CSV의 점수와 공통 하늘 점수가 일치하지 않습니다.")
    return date.fromisoformat(days[0]), joined, sky_score


def inside_ring(longitude, latitude, ring):
    inside = np.zeros(len(longitude), dtype=bool)
    vertices = list(zip(ring, ring[1:] + ring[:1]))
    for (x1, y1), (x2, y2) in vertices:
        if y1 == y2:
            continue
        crossing = (y1 > latitude) != (y2 > latitude)
        inside ^= crossing & (longitude < (x2 - x1) * (latitude - y1) / (y2 - y1) + x1)
    return inside


def inside_seoul(places, boundary):
    longitude = places["longitude"].to_numpy()
    latitude = places["latitude"].to_numpy()
    inside = np.zeros(len(places), dtype=bool)
    districts = json.loads(boundary.read_text(encoding="utf-8"))
    for feature in districts["features"]:
        geometry = feature["geometry"]
        coordinates = geometry["coordinates"]
        if geometry["type"] == "Polygon":
            polygons = [coordinates]
        elif geometry["type"] == "MultiPolygon":
            polygons = coordinates
        else:
            continue
        for outer, *holes in polygons:
            district = inside_ring(longitude, latitude, outer)
            for hole in holes:
                district &= ~inside_ring(longitude, latitude, hole)
            inside |= district
    return places.loc[inside]


def to_payload(day, places, boundary, sky_score, mean_cloud_cover):
    if not 0 <= sky_score <= 1:
        raise ValueError("하늘 점수가 0~1 범위를 벗어났습니다.")
    scores = places[["place_score", "night_score"]]
    if not (scores.ge(0) & scores.le(1)).all().all():
        raise ValueError("격자 점수가 0~1 범위를 벗어났습니다.")
    if not np.isfinite(places[COORDINATES]).all().all() or places.duplicated(COORDINATES).any():
        raise ValueError("격자 좌표가 비어 있거나 중복되었습니다.")
    seoul = inside_seoul(places, boundary)
    if seoul.empty:
        raise ValueError("서울 경계 안에 표시할 예보 격자가 없습니다.")

    payload = {
        "kind": "forecast",
        "nightDate": day.isoformat(),
        "gridSizeMeters": 250,
        "nightSkyScore": round(sky_score, 6),
        "cells": [
            {
                "id": f"{latitude:.6f}:{longitude:.6f}",
                "center": [longitude, latitude],
                "placeScore": round(place, 6),
                "score": round(score, 6),
            }
            for latitude, longitude, place, score in seoul[
                [*COORDINATES, "place_score", "night_score"]
            ].itertuples(index=False, name=None)
        ],
    }
    if mean_cloud_cover is not None:
        payload["meanCloudCover"] = round(mean_cloud_cover, 2)
    return payload


def write_forecast(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            header = {key: value for key, value in payload.items() if key != "cells"}
            output.write(json.dumps(header, allow_nan=False, separators=(",", ":"))[:-1])
            cells = (json.dumps(cell, allow_nan=False, separators=(",", ":")) for cell in payload["cells"])
            output.write(',\n"cells":[\n' + ",\n".join(cells) + "\n]}\n")
            output.close()
            temporary.chmod(0o644)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="서울 밤하늘 모델 결과를 웹 예보 JSON으로 저장합니다.")
    parser.add_argument("--date", type=date.fromisoformat, help="예보 시작일, 기본값은 서울의 오늘 날짜")
    parser.add_argument("--output", type=Path, required=True, help="예보 JSON을 저장할 경로")
    parser.add_argument("--boundary", type=Path, default=WEB_REPO / "public/geo/seoul-gu.geojson")
    parser.add_argument("--env-file", type=Path, default=WEB_REPO / ".env")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--historical", action="store_true", help="저장소의 과거 관측 CSV로 모델 실행")
    source.add_argument("--scores-csv", type=Path, help="모델이 이미 계산한 날짜별 예측 CSV")
    args = parser.parse_args()

    try:
        places = read_places()
        if args.scores_csv:
            day, places, sky_score = read_scored_places(args.scores_csv, places)
            if args.date and args.date != day:
                raise ValueError("지정한 날짜와 예측 CSV의 날짜가 다릅니다.")
            cloud_cover = None
        else:
            day = args.date or datetime.now(SEOUL_TIME).date()
            sky_score, cloud_cover = infer(day, args.historical, args.env_file)
            places["night_score"] = places["place_score"] * sky_score
        payload = to_payload(day, places, args.boundary, sky_score, cloud_cover)
        write_forecast(args.output, payload)
    except (ImportError, KeyError, OSError, RuntimeError, ValueError) as error:
        print(f"예보 생성 실패: {error}", file=sys.stderr)
        return 1

    print(f"{day} 밤 예보 · 서울 격자 {len(payload['cells']):,}개 · {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
