# exif_utils.py
import piexif
from datetime import datetime, timezone
from typing import Optional, Tuple, Sequence, Union

_Rational = Sequence[Sequence[Union[int, float]]]  # ((num, den), (num, den), (num, den))

def _safe_div(num: Union[int, float], den: Union[int, float]) -> float:
    try:
        den = float(den)
        return float(num) / den if den != 0.0 else 0.0
    except Exception:
        return 0.0

def _to_deg(value: _Rational) -> float:
    """((num, den), (num, den), (num, den)) -> derece (float)"""
    d = _safe_div(value[0][0], value[0][1])
    m = _safe_div(value[1][0], value[1][1])
    s = _safe_div(value[2][0], value[2][1])
    return d + (m / 60.0) + (s / 3600.0)

def _decode_bytes(x) -> str:
    return x.decode(errors="ignore") if isinstance(x, (bytes, bytearray)) else str(x)

def _exif_datetime_iso(exif_dict) -> Optional[str]:
    """
    Öncelik:
      1) Exif.DateTimeOriginal
      2) Exif.DateTimeDigitized
      3) GPS.GPSDateStamp + GPS.GPSTimeStamp (UTC varsayılır)
    """
    try:
        exif_sub = exif_dict.get("Exif", {}) or {}
        dt = exif_sub.get(piexif.ExifIFD.DateTimeOriginal) or exif_sub.get(piexif.ExifIFD.DateTimeDigitized)
        if dt:
            dt_str = _decode_bytes(dt)
            # "YYYY:MM:DD HH:MM:SS" → TZ bilgisi yok, UTC'ye sabitle
            return datetime.strptime(dt_str, "%Y:%m:%d %H:%M:%S").replace(tzinfo=timezone.utc).isoformat()
    except Exception:
        pass

    # GPS tarih/zaman denemesi
    try:
        gps = exif_dict.get("GPS", {}) or {}
        date_s = gps.get(piexif.GPSIFD.GPSDateStamp)  # b"YYYY:MM:DD"
        time_t = gps.get(piexif.GPSIFD.GPSTimeStamp)  # ((h,num/den),(m,num/den),(s,num/den))
        if date_s and time_t:
            y, m, d = [int(p) for p in _decode_bytes(date_s).split(":")]
            hh = _safe_div(time_t[0][0], time_t[0][1])
            mm = _safe_div(time_t[1][0], time_t[1][1])
            ss = _safe_div(time_t[2][0], time_t[2][1])
            # hh,mm,ss float olabilir; saniyede küsuratları koruyalım
            hh_i, mm_i = int(hh), int(mm)
            ss_float = ss
            base = datetime(y, m, d, hh_i, mm_i, int(ss_float), tzinfo=timezone.utc)
            # alt-saniye (küsurat) için mikro saniye ekle
            micros = int((ss_float - int(ss_float)) * 1_000_000)
            base = base.replace(microsecond=micros)
            return base.isoformat()
    except Exception:
        pass

    return None

def exif_gps(img_path: str) -> Tuple[Optional[float], Optional[float], Optional[str], str]:
    """
    (lat, lon, ts_utc_iso, source) döner.
    GPS yoksa (None, None, ts|None, "none").
    """
    try:
        # piexif.load path, bytes, bytearray kabul eder
        exif_dict = piexif.load(img_path)
    except Exception:
        # EXIF yok/okunamadı → tamamen None
        return None, None, None, "none"

    try:
        gps = exif_dict.get("GPS") or {}
        lat = lon = None

        gps_lat = gps.get(piexif.GPSIFD.GPSLatitude)
        gps_lat_ref = gps.get(piexif.GPSIFD.GPSLatitudeRef)
        gps_lon = gps.get(piexif.GPSIFD.GPSLongitude)
        gps_lon_ref = gps.get(piexif.GPSIFD.GPSLongitudeRef)

        if gps_lat and gps_lat_ref and gps_lon and gps_lon_ref:
            lat = _to_deg(gps_lat)
            lon = _to_deg(gps_lon)

            lat_ref = _decode_bytes(gps_lat_ref).upper()
            lon_ref = _decode_bytes(gps_lon_ref).upper()
            if lat_ref == "S":
                lat = -lat
            if lon_ref == "W":
                lon = -lon

        ts_iso = _exif_datetime_iso(exif_dict)

        if lat is not None and lon is not None:
            return lat, lon, ts_iso, "exif"
        else:
            # Koordinat yok ama tarih çıkmış olabilir
            return None, None, ts_iso, "none"
    except Exception:
        return None, None, None, "none"
