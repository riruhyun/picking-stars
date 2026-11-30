"""서울 108번 지점과 종로구 측정소의 오전 관측자료를 4차 모델 입력으로 변환한다."""

import os
from os.path import dirname, isfile, join, realpath
from time import sleep
from urllib.parse import unquote

import pandas as pd
import requests

from stargazing import morning_features


def _request(service, url, params):
    for attempt in range(3):
        try:
            response = requests.get(
                url, params=params, timeout=(10, 40), allow_redirects=False
            )
        except (requests.Timeout, requests.ConnectionError):
            reason = "연결 실패 또는 응답 시간 초과"
        else:
            if response.status_code == 200:
                return response
            reason = f"HTTP {response.status_code}"
            if response.status_code not in (429, 500, 502, 503, 504):
                break
        if attempt < 2:
            sleep(2**attempt)
    raise RuntimeError(f"{service} 조회 실패 ({reason})")


def _seoul_weather(text, hours):
    records = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 46 or not fields[0].isdigit() or fields[1] != "108":
            continue
        records[fields[0]] = fields

    weather = []
    for hour in hours:
        fields = records.get(hour.strftime("%Y%m%d%H%M"))
        if fields is None:
            raise ValueError(
                f"서울 108번 지점의 {hour:%m월 %d일 %H시} 관측 행이 없다."
            )
        # RN은 겨울철에 03시와 06시를 기준으로 한 3시간 누적량으로 제공된다.
        rain = float(fields[15])
        if hour.month in (11, 12, 1, 2, 3) and hour.hour not in (3, 6):
            rain = float("nan")
        elif fields[44] == "3":
            rain = 0.0
        elif fields[44] == "4" or rain < 0:
            raise ValueError(
                f"{hour:%H시} 강수량이 결측이라 오전 누적량을 계산할 수 없다."
            )
        temperature = float(fields[11])
        wind = float(fields[3])
        humidity = float(fields[13])
        pressure = float(fields[7])
        cloud = float(fields[25])
        weather.append([temperature, rain, wind, humidity, pressure, cloud])

    frame = pd.DataFrame(
        weather,
        index=hours,
        columns=[
            "기온(°C)",
            "강수량(mm)",
            "풍속(m/s)",
            "습도(%)",
            "현지기압(hPa)",
            "전운량(10분위)",
        ],
    )
    cloud = frame["전운량(10분위)"]
    frame["전운량(10분위)"] = cloud.where(cloud.between(0, 10))
    if temperature < -80 or wind < 0 or not 0 <= humidity <= 100 or pressure <= 0:
        raise ValueError("06시 기상 관측값에 결측이 있다.")
    return frame


def _archived_weather(hours, key):
    date = hours[0].strftime("%Y%m%d")
    result = _request("기상청 ASOS 시간자료",
        "https://apis.data.go.kr/1360000/AsosHourlyInfoService/getWthrDataList",
        {"serviceKey": unquote(key), "dataType": "JSON", "dataCd": "ASOS", "dateCd": "HR",
         "stnIds": 108, "startDt": date, "endDt": date, "startHh": "01", "endHh": "06",
         "numOfRows": 6, "pageNo": 1},
    ).json()["response"]
    if result["header"]["resultCode"] != "00":
        raise RuntimeError(f"기상청 ASOS 시간자료 조회 실패 ({result['header']['resultCode']})")
    records = pd.DataFrame(result["body"]["items"]["item"]).set_index("tm")
    records.index = pd.to_datetime(records.index)
    if not hours.isin(records.index).all():
        raise ValueError(f"{date} 서울 오전 관측 행이 부족한다.")
    records = records.loc[hours]
    if records["rnQcflg"].astype(str).isin(["1", "9"]).any():
        raise ValueError(f"{date} 오전 강수량에 품질 오류 또는 결측이 있다.")
    columns = {"ta": "기온(°C)", "rn": "강수량(mm)", "ws": "풍속(m/s)", "hm": "습도(%)",
               "pa": "현지기압(hPa)", "dc10Tca": "전운량(10분위)"}
    return records[list(columns)].apply(pd.to_numeric, errors="coerce").rename(columns=columns)


def _read_keys(names, env_file):
    keys = {}
    key_file = env_file
    if key_file is None:
        key_file = join(dirname(dirname(realpath(__file__))), ".env")
    if isfile(key_file):
        with open(key_file, encoding="utf-8-sig") as file:
            lines = file.readlines()
        for line in lines:
            name, _, value = line.partition("=")
            if name.strip() in names:
                keys[name.strip()] = value.strip().strip('"').strip("'")
    # 같은 키가 두 곳에 있으면 환경 변수의 값을 사용한다.
    missing = []
    for name in names:
        if os.environ.get(name):
            keys[name] = os.environ[name]
        if not keys.get(name):
            missing.append(name)
    if missing:
        raise ValueError("API 키 설정 필요: " + ", ".join(missing))
    return keys


def live_morning(date, *, env_file=None):
    day = pd.Timestamp(date).normalize()
    now = pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None)
    today = now.normalize()
    if not today - pd.DateOffset(months=3) <= day <= today:
        raise ValueError("실시간 PM10 조회 범위는 오늘부터 과거 3개월까지이다.")
    if day == today and now.hour < 6:
        raise ValueError("오전 6시 관측이 끝난 뒤 오늘 밤 예보를 생성할 수 있다.")
    age_days = (today - day).days
    hours = pd.date_range(day + pd.Timedelta(hours=1), periods=6, freq="h")
    names = ("KMA_KEY", "DATA_KEY") if day == today else ("DATA_KEY",)
    keys = _read_keys(names, env_file)

    if day < today:
        weather = _archived_weather(hours, keys["DATA_KEY"])
    else:
        response = _request(
            "기상청", "https://apihub.kma.go.kr/api/typ01/url/kma_sfctm3.php",
            {"tm1": hours[0].strftime("%Y%m%d%H%M"), "tm2": hours[-1].strftime("%Y%m%d%H%M"),
             "stn": 108, "help": 0, "authKey": keys["KMA_KEY"]},
        )
        weather = _seoul_weather(response.text, hours)
    response = _request(
        "에어코리아",
        "https://apis.data.go.kr/B552584/ArpltnInforInqireSvc/getMsrstnAcctoRltmMesureDnsty",
        {
            "serviceKey": unquote(keys["DATA_KEY"]),
            "returnType": "json",
            "stationName": "종로구",
            "dataTerm": "DAILY" if day == today else "3MONTH",
            "numOfRows": max(48, 24 * (age_days + 2)),
            "pageNo": 1,
            "ver": "1.3",
        },
    )
    result = response.json()["response"]
    code = result["header"]["resultCode"]
    if code != "00":
        raise RuntimeError(f"에어코리아 조회 실패 (결과 코드 {code})")
    by_hour = {}
    for item in result["body"]["items"]:
        by_hour[item["dataTime"]] = item.get("pm10Value")

    # 관측 시각 순서대로 농도를 모은다. 숫자로 바꿀 수 없는 값은 결측이다.
    values = []
    for hour in hours:
        values.append(by_hour.get(hour.strftime("%Y-%m-%d %H:%M")))
    pm10 = pd.DataFrame({"농도": pd.to_numeric(values, errors="coerce")}, index=hours)
    valid = pm10["농도"] >= 0
    if not valid.all():
        missing_hours = hours[~valid].strftime("%H시")
        raise ValueError(
            f"{day:%Y-%m-%d} 종로구 오전 PM10 자료 없음 또는 결측: "
            + ", ".join(missing_hours)
        )
    morning = morning_features(weather, pm10).loc[day]
    if morning.isna().any():
        raise ValueError("오전 기상 입력에 결측이 있다: " + ", ".join(morning.index[morning.isna()]))
    return morning
