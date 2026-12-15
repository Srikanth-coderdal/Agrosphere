"""Best-effort, bounded integrations for public agricultural context APIs."""
import asyncio
from dataclasses import dataclass, field
import hashlib
import re
import time
from typing import Any, Dict, List, Optional

import httpx

from config import settings
from schemas.diagnostic import WeatherSummary


class _TTLCache:
    """Small process-local cache with monotonic expiration."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._entries: Dict[str, tuple[float, Any]] = {}

    def get(self, key: str) -> Any:
        entry = self._entries.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if self._clock() >= expires_at:
            self._entries.pop(key, None)
            return None
        return value

    def set(self, key: str, value: Any, ttl_seconds: float) -> None:
        self._entries[key] = (self._clock() + ttl_seconds, value)

    def clear(self) -> None:
        self._entries.clear()


@dataclass
class EppoTaxonInfo:
    eppo_code: Optional[str] = None
    scientific_name: Optional[str] = None
    common_name: Optional[str] = None
    hosts: List[str] = field(default_factory=list)
    source: str = "eppo_local_reference"

_CANONICAL_EPPO_TAXA = (
    (EppoTaxonInfo("LYPES", "Solanum lycopersicum", "Tomato", ["Tomato"]), ("tomato", "lypes", "solanum lycopersicum")),
    (EppoTaxonInfo("CPSAN", "Capsicum annuum", "Chilli", ["Chilli", "Pepper"]), ("chilli", "chili", "pepper", "cpsan", "capsicum annuum")),
    (EppoTaxonInfo("SOLME", "Solanum melongena", "Brinjal", ["Brinjal", "Eggplant"]), ("brinjal", "eggplant", "solme", "solanum melongena")),
    (EppoTaxonInfo("ALTEBI", "Alternaria solani", "Early blight", ["Tomato", "Potato"]), ("early blight", "alternaria solani", "altebi")),
    (EppoTaxonInfo("PHYTIN", "Phytophthora infestans", "Late blight", ["Tomato", "Potato"]), ("late blight", "phytophthora infestans", "phytin")),
    (EppoTaxonInfo("SEPTLY", "Septoria lycopersici", "Septoria leaf spot", ["Tomato"]), ("septoria leaf spot", "septoria", "septoria lycopersici", "septly")),
    (EppoTaxonInfo("XANTVE", "Xanthomonas vesicatoria", "Bacterial leaf spot", ["Tomato", "Chilli"]), ("bacterial leaf spot", "xanthomonas vesicatoria", "xantve")),
    (EppoTaxonInfo("RALSSO", "Ralstonia solanacearum", "Bacterial wilt", ["Tomato", "Chilli", "Brinjal"]), ("bacterial wilt", "ralstonia solanacearum", "ral sso")),
    (EppoTaxonInfo("FUSAOX", "Fusarium oxysporum", "Fusarium wilt", ["Tomato", "Chilli", "Brinjal"]), ("fusarium wilt", "fusarium oxysporum", "fusaox")),
    (EppoTaxonInfo("LEVLTA", "Leveillula taurica", "Powdery mildew", ["Tomato", "Chilli"]), ("powdery mildew", "leveillula taurica", "levlta")),
    (EppoTaxonInfo("COLLCA", "Colletotrichum capsici", "Anthracnose / Fruit rot", ["Chilli"]), ("anthracnose", "fruit rot", "colletotrichum capsici", "collca")),
    (EppoTaxonInfo("PYTHAP", "Pythium aphanidermatum", "Damping off", ["Tomato", "Chilli", "Brinjal"]), ("damping off", "pythium aphanidermatum", "pythap")),
    (EppoTaxonInfo("PHOMVE", "Phomopsis vexans", "Phomopsis blight", ["Brinjal"]), ("phomopsis blight", "phomopsis vexans", "phomve")),
    (EppoTaxonInfo("PHYPLL", "Candidatus Phytoplasma trifolii", "Little leaf of brinjal", ["Brinjal"]), ("little leaf", "little leaf of brinjal", "candidatus phytoplasma trifolii", "phypll")),
    (EppoTaxonInfo("TYLCV0", "Tomato yellow leaf curl virus", "Tomato leaf curl virus", ["Tomato"]), ("tomato leaf curl", "tomato yellow leaf curl virus", "leaf curl virus", "tylcv0")),
    (EppoTaxonInfo("CHILCV", "Chilli leaf curl virus", "Chilli leaf curl virus", ["Chilli"]), ("chilli leaf curl", "chili leaf curl", "chilli leaf curl virus", "leaf curl virus", "chilcv")),
)


@dataclass
class AgriContextBundle:
    weather_summary: Optional[WeatherSummary] = None
    eppo_code: Optional[str] = None
    eppo_scientific_name: Optional[str] = None
    eppo_hosts: List[str] = field(default_factory=list)
    eppo_source: Optional[str] = None
    extension_notes: List[str] = field(default_factory=list)


_CACHE = _TTLCache()
_WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


def _timeout(value: Optional[float]) -> float:
    return max(0.1, float(value if value is not None else settings.AGRI_API_TIMEOUT_SECONDS))


def clear_agri_api_cache() -> None:
    _CACHE.clear()


async def fetch_open_meteo_summary(
    latitude: float,
    longitude: float,
    language: str = "en",
    timeout_seconds: Optional[float] = None,
) -> Optional[WeatherSummary]:
    try:
        lat, lon = round(float(latitude), 2), round(float(longitude), 2)
    except (TypeError, ValueError, OverflowError):
        return None
    lang = "ta" if (language or "en").lower().startswith("ta") else "en"
    cache_key = f"weather:{lat:.2f}:{lon:.2f}:{lang}"
    cached = _CACHE.get(cache_key)
    if cached is not None:
        return cached

    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
        "daily": "precipitation_sum,precipitation_probability_max",
        "forecast_days": 2,
        "timezone": "auto",
    }
    try:
        async with httpx.AsyncClient(timeout=_timeout(timeout_seconds)) as client:
            response = await client.get(_WEATHER_URL, params=params)
            response.raise_for_status()
            payload = response.json()
        current = payload["current"]
        daily = payload.get("daily", {})
        temperature = round(float(current["temperature_2m"]))
        humidity = float(current.get("relative_humidity_2m", 0))
        wind = float(current.get("wind_speed_10m", 0))
        precipitation_series = daily.get("precipitation_sum") or []
        precipitation = float(precipitation_series[0]) if precipitation_series else float(
            current.get("precipitation", 0)
        )
        probability_series = daily.get("precipitation_probability_max") or []
        probability = int(round(float(probability_series[0]))) if probability_series else None

        rain_high = precipitation > 2.0
        wind_high = wind > 15.0
        humidity_high = humidity >= 85.0
        if lang == "ta":
            rain_label = f"அதிகம் ({precipitation:.1f} மிமீ)" if rain_high else f"குறைவு ({precipitation:.1f} மிமீ)"
            if probability is not None:
                rain_label += f"; மழை வாய்ப்பு {probability}%"
            advisories = []
            if rain_high:
                advisories.append("மழை காரணமாக இலைத் தெளிப்பு கழுவிச் செல்லலாம்; தெளிப்பை ஒத்திவைக்கவும்")
            if wind_high:
                advisories.append("காற்று வேகம் அதிகம்; தெளிப்பு சிதறலைத் தவிர்க்க ஒத்திவைக்கவும்")
            if humidity_high:
                advisories.append("அதிக ஈரப்பதம் பூஞ்சை அல்லது ஓமைசீட் பரவலை ஊக்குவிக்கலாம்")
            spray_advisory = "; ".join(advisories) or "தற்போதைய மழை மற்றும் காற்று நிலைகள் குறைவாக உள்ளன; உள்ளூர் ஆலோசனையைப் பின்பற்றவும்"
        else:
            rain_label = f"High ({precipitation:.1f}mm)" if rain_high else f"Low ({precipitation:.1f}mm)"
            if probability is not None:
                rain_label += f"; {probability}% probability"
            advisories = []
            if rain_high:
                advisories.append("Rain may wash off foliar applications; postpone spraying")
            if wind_high:
                advisories.append("High wind may cause spray drift; postpone spraying")
            if humidity_high:
                advisories.append("High humidity may favor fungal or oomycete spread")
            spray_advisory = "; ".join(advisories) or "Current rain and wind conditions are low; follow local advice"

        result = WeatherSummary(
            temperature=f"{temperature}°C",
            rain_chance=rain_label,
            spray_advisory=spray_advisory,
        )
        _CACHE.set(cache_key, result, 600)
        return result
    except Exception:
        return None


def _first_mapping(payload: Any) -> Dict[str, Any]:
    if isinstance(payload, list):
        return next((item for item in payload if isinstance(item, dict)), {})
    if isinstance(payload, dict):
        for key in ("results", "result", "data", "records", "items"):
            value = payload.get(key)
            if isinstance(value, list) and value:
                return next((item for item in value if isinstance(item, dict)), {})
            if isinstance(value, dict):
                return value
        return payload
    return {}


def _normalize_taxon_query(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (value or "").casefold()))


def _canonical_taxon(query_term: str, crop_type: str = "") -> Optional[EppoTaxonInfo]:
    normalized_query = _normalize_taxon_query(f"{query_term} {crop_type}")
    normalized_crop = _normalize_taxon_query(crop_type)
    if not normalized_query:
        return None
    padded_query = f" {normalized_query} "
    pathogen_matches = []
    crop_matches = []
    for index, (taxon, aliases) in enumerate(_CANONICAL_EPPO_TAXA):
        matching_aliases = [
            _normalize_taxon_query(alias)
            for alias in aliases
            if f" {_normalize_taxon_query(alias)} " in padded_query
        ]
        if not matching_aliases:
            continue
        crop_match = bool(normalized_crop) and any(
            f" {_normalize_taxon_query(host)} " in f" {normalized_crop} "
            or f" {normalized_crop} " in f" {_normalize_taxon_query(host)} "
            for host in taxon.hosts
        )
        match = (max(map(len, matching_aliases)), int(crop_match), -index, taxon)
        if index >= 3:
            pathogen_matches.append(match)
        else:
            crop_matches.append(match)
    matches = pathogen_matches or crop_matches
    if not matches:
        return None
    return max(matches, key=lambda item: (item[0], item[1], item[2]))[3]


def _find_taxon_record(payload: Any) -> Dict[str, Any]:
    if isinstance(payload, dict):
        code = payload.get("eppocode") or payload.get("eppo_code")
        if not code and isinstance(payload.get("code"), str):
            code = payload.get("code")
        if code and re.fullmatch(r"[A-Z0-9]{5,6}", str(code)):
            return payload
        for value in payload.values():
            found = _find_taxon_record(value)
            if found:
                return found
    elif isinstance(payload, list):
        for value in payload:
            found = _find_taxon_record(value)
            if found:
                return found
    return {}


def _parse_names2codes(payload: Any) -> Dict[str, Any]:
    record = _find_taxon_record(payload)
    if record:
        return record
    response_text = payload.get("response") if isinstance(payload, dict) else payload
    if not isinstance(response_text, str):
        return {}
    for row in response_text.splitlines():
        columns = [column.strip() for column in row.split(";") if column.strip()]
        code_index = next(
            (index for index, column in enumerate(columns) if re.fullmatch(r"[A-Z0-9]{5,6}", column)),
            None,
        )
        if code_index is not None:
            name = next(
                (columns[index] for index in range(code_index + 1, len(columns))),
                next((column for index, column in enumerate(columns) if index != code_index), ""),
            )
            return {"eppocode": columns[code_index], "prefname": name}
    return {}


def _host_names(payload: Any) -> List[str]:
    names: List[str] = []
    if isinstance(payload, list):
        for item in payload:
            names.extend(_host_names(item))
    elif isinstance(payload, dict):
        for key in ("prefname", "preferred_name", "scientific_name", "host_name", "name"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                names.append(value.strip())
                break
        else:
            for value in payload.values():
                if isinstance(value, (dict, list)):
                    names.extend(_host_names(value))
    elif isinstance(payload, str) and payload.strip():
        names.append(payload.strip())
    return list(dict.fromkeys(names))[:6]


async def fetch_eppo_taxon(
    query_term: str,
    crop_type: str = "",
    timeout_seconds: Optional[float] = None,
) -> EppoTaxonInfo:
    canonical = _canonical_taxon(query_term, crop_type)
    cleaned_query = " ".join((query_term or "").split()) or " ".join((crop_type or "").split())
    normalized_key = (
        _normalize_taxon_query(crop_type),
        _normalize_taxon_query(query_term),
    )
    cache_key = f"eppo:{normalized_key[0]}:{normalized_key[1]}"
    cached = _CACHE.get(cache_key)
    if cached is not None:
        return EppoTaxonInfo(**cached)

    token = settings.EPPO_API_TOKEN
    if not token or not cleaned_query:
        result = canonical or EppoTaxonInfo()
        _CACHE.set(cache_key, result.__dict__.copy(), 3600)
        return result

    code = canonical.eppo_code if canonical else None
    scientific_name = canonical.scientific_name if canonical else None
    common_name = canonical.common_name if canonical else None
    try:
        base_url = settings.EPPO_API_BASE_URL.rstrip("/")
        async with httpx.AsyncClient(timeout=_timeout(timeout_seconds)) as client:
            if not code:
                response = await client.post(
                    f"{base_url}/tools/names2codes",
                    data={"authtoken": token, "intext": cleaned_query},
                )
                response.raise_for_status()
                record = _parse_names2codes(response.json())
                code = str(record.get("eppocode") or record.get("eppo_code") or record.get("code") or "") or None
                scientific_name = str(
                    record.get("prefname") or record.get("preferred_name") or record.get("scientific_name") or ""
                ) or None
                common_name = str(record.get("common_name") or "") or None
            if not code:
                result = canonical or EppoTaxonInfo()
                _CACHE.set(cache_key, result.__dict__.copy(), 3600)
                return result

            response = await client.get(
                f"{base_url}/taxon/{code}/hosts",
                params={"authtoken": token},
            )
            response.raise_for_status()
            hosts = _host_names(response.json())
        result = EppoTaxonInfo(
            eppo_code=code,
            scientific_name=scientific_name,
            common_name=common_name,
            hosts=hosts or (canonical.hosts if canonical else []),
            source="eppo_live",
        )
    except Exception:
        result = canonical or EppoTaxonInfo()
    _CACHE.set(cache_key, result.__dict__.copy(), 3600)
    return result


def _extract_advisory_strings(payload: Any) -> List[str]:
    if isinstance(payload, str):
        return [payload.strip()] if payload.strip() else []
    if isinstance(payload, list):
        values = payload
    elif isinstance(payload, dict):
        values = []
        for key in ("advisories", "notes", "results", "records", "data", "items"):
            candidate = payload.get(key)
            if isinstance(candidate, list):
                values = candidate
                break
            if isinstance(candidate, str) and candidate.strip():
                values = [candidate]
                break
        if not values:
            values = [payload]
    else:
        return []

    output = []
    fields = ("advisory", "advice", "recommendation", "note", "description", "title", "text")
    for value in values:
        if isinstance(value, str):
            text = value.strip()
        elif isinstance(value, dict):
            text = next((str(value[key]).strip() for key in fields if value.get(key)), "")
        else:
            text = ""
        if text:
            output.append(" ".join(text.split())[:400])
    return output


async def fetch_extension_advisories(
    crop_type: str,
    symptom_query: str = "",
    timeout_seconds: Optional[float] = None,
) -> List[str]:
    configured = []
    if settings.DATAGOV_AGRI_API_URL and settings.DATAGOV_API_KEY:
        configured.append(("[data.gov.in / KVK]", settings.DATAGOV_AGRI_API_URL, "datagov"))
    if settings.TNAU_KVK_ADVISORY_URL:
        configured.append(("[TNAU/KVK]", settings.TNAU_KVK_ADVISORY_URL, "tnau"))
    if not configured:
        return []

    query = " ".join(part.strip() for part in (crop_type or "", symptom_query or "") if part.strip())
    cache_key = f"advisories:{hashlib.sha256(query.casefold().encode()).hexdigest()}:" + ",".join(
        f"{source}:{url}" for _, url, source in configured
    )
    cached = _CACHE.get(cache_key)
    if cached is not None:
        return list(cached)

    timeout = _timeout(timeout_seconds)

    async def fetch_one(prefix: str, url: str, source: str) -> List[str]:
        params = {"crop_type": crop_type, "query": query, "format": "json"}
        headers = {"X-Api-Key": settings.DATAGOV_API_KEY} if source == "datagov" else {}
        if source == "datagov":
            params["api-key"] = settings.DATAGOV_API_KEY
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.get(url, params=params, headers=headers)
                response.raise_for_status()
                values = _extract_advisory_strings(response.json())
            return [f"{prefix} {value}" for value in values]
        except Exception:
            return []

    results = await asyncio.gather(
        *(fetch_one(prefix, url, source) for prefix, url, source in configured),
        return_exceptions=True,
    )
    notes: List[str] = []
    for index, result in enumerate(results):
        if isinstance(result, list):
            notes.extend(result)
        elif isinstance(result, BaseException):
            continue
    notes = notes[:4]
    _CACHE.set(cache_key, notes, 900)
    return notes


async def gather_agri_context(
    crop_type: str,
    query_term: str = "",
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    language: str = "en",
) -> AgriContextBundle:
    async def no_weather():
        return None

    weather_task = (
        fetch_open_meteo_summary(latitude, longitude, language)
        if latitude is not None and longitude is not None
        else no_weather()
    )
    results = await asyncio.gather(
        fetch_eppo_taxon(query_term or crop_type, crop_type=crop_type),
        fetch_extension_advisories(crop_type, query_term),
        weather_task,
        return_exceptions=True,
    )
    taxon, notes, weather = results
    if isinstance(taxon, BaseException):
        taxon = EppoTaxonInfo()
    if isinstance(notes, BaseException):
        notes = []
    if isinstance(weather, BaseException):
        weather = None
    return AgriContextBundle(
        weather_summary=weather if isinstance(weather, WeatherSummary) else None,
        eppo_code=taxon.eppo_code,
        eppo_scientific_name=taxon.scientific_name,
        eppo_hosts=list(taxon.hosts),
        eppo_source=taxon.source,
        extension_notes=list(notes or [])[:4],
    )
