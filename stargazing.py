"""서울 밤하늘 예측에 쓰는 장소 점수와 오전 기상 입력 계산."""
from os.path import join

import numpy as np
import pandas as pd


def place_score(ground_height, building_height, lamp_count, *, lamp_rate=0.001, lamp_cap=0.05):
    """격자별 Series를 받아 0~1 장소 점수를 계산한다."""
    if lamp_rate < 0 or not 0 <= lamp_cap <= 1:
        raise ValueError("가로등 감점 계수와 상한을 확인하세요.")
    terrain = (ground_height / 300).clip(0, 1)
    open_sky = 1 - (building_height.fillna(0) / 100).clip(0, 1)
    penalty = (lamp_count.fillna(0) * lamp_rate).clip(upper=lamp_cap)
    return ((terrain + open_sky) / 2 - penalty).clip(0, 1)


def read_observations(data_folder):
    weather = pd.read_csv(join(data_folder, "서울_날씨.csv"))
    weather["일시"] = pd.to_datetime(weather["일시"], format="%Y-%m-%d %H:%M")
    weather = weather.set_index("일시").sort_index()

    pm10 = pd.read_csv(join(data_folder, "황사_pm10.csv"), dtype={"일시": str})
    pm10["일시"] = pd.to_datetime(pm10["일시"], format="%Y%m%d%H")
    pm10 = pm10.set_index("일시").sort_index()

    return weather, pm10


def morning_features(weather, pm10):
    cloud_column = "전운량(10분위)"
    rain_column = "강수량(mm)"

    # 오전 6시 관측값을 예측 기준일마다 한 행의 입력으로 둡니다.
    morning_weather = weather.between_time("01:00", "06:00")
    weather_at_six = morning_weather.between_time("06:00", "06:00")
    features = weather_at_six.drop(columns=rain_column).add_prefix("06시 ")
    features.index = features.index.normalize()

    # 오전 1~6시 전운량은 평균을 내고, 강수량은 빈값을 0으로 채워 합산합니다.
    weather_dates = morning_weather.index.normalize()
    features["01~06시 평균 전운량(10분위)"] = morning_weather[cloud_column].groupby(weather_dates).mean()
    morning_rain = morning_weather[rain_column].fillna(0)
    features["01~06시 누적 강수량(mm)"] = morning_rain.groupby(weather_dates).sum()

    # 오전 PM10을 날짜별로 평균 내고 예측 기준일에 맞춰 붙입니다.
    morning_pm10 = pm10.between_time("01:00", "06:00")["농도"]
    pm10_dates = morning_pm10.index.normalize()
    features["01~06시 평균 PM10"] = morning_pm10.groupby(pm10_dates).mean()

    features.index.name = "예측 기준일"
    return features


def fit_cloud_mlp(X_train_scaled, y_train):
    from tensorflow import keras

    keras.utils.set_random_seed(42)

    mlp_model = keras.Sequential([
        keras.Input(shape=(X_train_scaled.shape[1],)),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(y_train.shape[1]),
    ])
    mlp_model.compile(optimizer="adam", loss="mse")
    mlp_model.fit(X_train_scaled, y_train.to_numpy(), epochs=60, batch_size=16, verbose=0)
    return mlp_model


def night_factor(cloud_tenths, brightness_model):
    overcast, clear = brightness_model.predict(pd.DataFrame({"condition": [1.0, 0.0]}))
    if clear <= overcast:
        raise ValueError("밝기 환산 기준을 확인하세요.")
    cloud = np.asarray(cloud_tenths, dtype=float)
    if cloud.shape != (5,) or not np.isfinite(cloud).all():
        raise ValueError("다섯 시각의 유효한 전운량 예측이 필요합니다.")
    condition = np.clip(cloud, 0, 10) / 10
    brightness = brightness_model.predict(pd.DataFrame({"condition": condition}))
    return np.clip((brightness - overcast) / (clear - overcast), 0, 1).mean()
