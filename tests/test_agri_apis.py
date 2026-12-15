"""Unit coverage for optional live agricultural context API adapters."""
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from schemas.diagnostic import WeatherSummary
from services import agri_apis, extension_db, rag_guardrail


class _Response:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("mock http error", request=None, response=None)

    def json(self):
        return self._payload


class _MockClient:
    def __init__(self, handler, **kwargs):
        self.handler = handler

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def get(self, url, **kwargs):
        return await self.handler(url, **kwargs)

    async def post(self, url, **kwargs):
        return await self.handler(url, method="POST", **kwargs)


def _patch_client(monkeypatch, handler):
    monkeypatch.setattr(agri_apis.httpx, "AsyncClient", lambda **kwargs: _MockClient(handler, **kwargs))


@pytest.fixture(autouse=True)
def clear_cache():
    agri_apis.clear_agri_api_cache()
    rag_guardrail.clear_answer_cache()
    yield
    agri_apis.clear_agri_api_cache()
    rag_guardrail.clear_answer_cache()


def _weather_payload(precipitation=6.4, humidity=91, wind=18.0):
    return {
        "current": {
            "temperature_2m": 28.4,
            "relative_humidity_2m": humidity,
            "precipitation": precipitation,
            "wind_speed_10m": wind,
        },
        "daily": {"precipitation_sum": [precipitation, 0.0], "precipitation_probability_max": [80, 10]},
    }


@pytest.mark.parametrize("language", ["en", "ta"])
def test_open_meteo_parses_weather_advisories_and_uses_ttl_cache(monkeypatch, language):
    calls = []

    async def handler(url, **kwargs):
        calls.append((url, kwargs))
        return _Response(_weather_payload())

    _patch_client(monkeypatch, handler)
    first, second = asyncio.run(_fetch_weather_twice(language))

    assert isinstance(first, WeatherSummary)
    assert first.temperature == "28°C"
    assert "80" in first.rain_chance
    assert first.spray_advisory
    assert len(calls) == 1
    params = calls[0][1]["params"]
    assert (params["latitude"], params["longitude"]) == (10.12, 76.34)
    assert params["current"] == "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m"
    assert params["daily"] == "precipitation_sum,precipitation_probability_max"
    assert params["forecast_days"] == 2 and params["timezone"] == "auto"
    assert second == first
    if language == "en":
        assert "postpone spraying" in first.spray_advisory
        assert "High humidity" in first.spray_advisory
        assert "High wind" in first.spray_advisory
    else:
        assert "ஒத்திவைக்கவும்" in first.spray_advisory
        assert "ஈரப்பதம்" in first.spray_advisory
        assert "காற்று" in first.spray_advisory


async def _fetch_weather_twice(language):
    first = await agri_apis.fetch_open_meteo_summary(10.123, 76.344, language)
    second = await agri_apis.fetch_open_meteo_summary(10.124, 76.343, language)
    return first, second


@pytest.mark.parametrize("failure", [asyncio.TimeoutError, httpx.HTTPStatusError])
def test_open_meteo_api_failures_return_none(monkeypatch, failure):
    async def handler(url, **kwargs):
        if failure is asyncio.TimeoutError:
            raise asyncio.TimeoutError()
        return _Response({}, status_code=502)

    _patch_client(monkeypatch, handler)
    assert asyncio.run(agri_apis.fetch_open_meteo_summary(10, 76)) is None


def test_eppo_uses_canonical_reference_without_token(monkeypatch):
    calls = []

    async def handler(url, **kwargs):
        calls.append((url, kwargs))
        return _Response({"eppocode": "PHYTIN", "prefname": "Phytophthora infestans"})

    _patch_client(monkeypatch, handler)
    monkeypatch.setattr(agri_apis.settings, "EPPO_API_TOKEN", "")
    result = asyncio.run(agri_apis.fetch_eppo_taxon("late blight", crop_type="Tomato"))
    assert result.eppo_code == "PHYTIN"
    assert result.scientific_name == "Phytophthora infestans"
    assert result.source == "eppo_local_reference"
    assert calls == []


@pytest.mark.parametrize(("crop", "disease", "code", "scientific_name"), [
    ("Tomato", "Early blight", "ALTEBI", "Alternaria solani"),
    ("Chilli", "Bacterial wilt", "RALSSO", "Ralstonia solanacearum"),
    ("Chilli", "Anthracnose", "COLLCA", "Colletotrichum capsici"),
    ("Brinjal", "Phomopsis blight", "PHOMVE", "Phomopsis vexans"),
    ("Tomato", "Leaf curl virus", "TYLCV0", "Tomato yellow leaf curl virus"),
    ("Chilli", "Leaf curl virus", "CHILCV", "Chilli leaf curl virus"),
])
def test_eppo_offline_canonical_disease_resolution(monkeypatch, crop, disease, code, scientific_name):
    calls = []

    async def handler(url, **kwargs):
        calls.append(url)
        raise AssertionError("tokenless canonical resolution must not use the network")

    _patch_client(monkeypatch, handler)
    monkeypatch.setattr(agri_apis.settings, "EPPO_API_TOKEN", "")
    result = asyncio.run(agri_apis.fetch_eppo_taxon(disease, crop_type=crop))
    assert result.eppo_code == code
    assert result.scientific_name == scientific_name
    assert crop in result.hosts
    assert result.source == "eppo_local_reference"
    assert calls == []


def test_eppo_live_names2codes_and_hosts_enrichment(monkeypatch):
    monkeypatch.setattr(agri_apis.settings, "EPPO_API_TOKEN", "test-token")
    calls = []

    async def handler(url, method="GET", **kwargs):
        calls.append((method, url, kwargs))
        if url.endswith("/tools/names2codes"):
            return _Response({"response": "vesicatoria bacterium;XANTVE;Xanthomonas vesicatoria"})
        return _Response({"hosts": [{"prefname": "Solanum lycopersicum"}, {"prefname": "Capsicum annuum"}]})

    _patch_client(monkeypatch, handler)
    result = asyncio.run(agri_apis.fetch_eppo_taxon("vesicatoria bacterium", crop_type="Unknown crop"))
    assert result.eppo_code == "XANTVE"
    assert result.scientific_name == "Xanthomonas vesicatoria"
    assert result.hosts == ["Solanum lycopersicum", "Capsicum annuum"]
    assert result.source == "eppo_live"
    assert calls[0][0] == "POST"
    assert calls[0][1].endswith("/tools/names2codes")
    assert calls[0][2]["data"] == {"authtoken": "test-token", "intext": "vesicatoria bacterium"}
    assert calls[1][0] == "GET"
    assert calls[1][1].endswith("/taxon/XANTVE/hosts")
    assert calls[1][2]["params"] == {"authtoken": "test-token"}
    cached = asyncio.run(agri_apis.fetch_eppo_taxon(" VESICATORIA   bacterium ", crop_type="unknown crop"))
    assert cached == result
    assert len(calls) == 2


@pytest.mark.parametrize("failure", ["timeout", "server_error"])
def test_eppo_live_host_failure_falls_back_to_canonical(monkeypatch, failure):
    monkeypatch.setattr(agri_apis.settings, "EPPO_API_TOKEN", "test-token")
    calls = []

    async def handler(url, method="GET", **kwargs):
        calls.append((method, url))
        if failure == "timeout":
            raise TimeoutError("mock EPPO timeout")
        return _Response({}, status_code=500)

    _patch_client(monkeypatch, handler)
    result = asyncio.run(agri_apis.fetch_eppo_taxon("Early blight", crop_type="Tomato"))
    assert result.eppo_code == "ALTEBI"
    assert result.scientific_name == "Alternaria solani"
    assert result.hosts == ["Tomato", "Potato"]
    assert result.source == "eppo_local_reference"
    assert calls == [("GET", "https://data.eppo.int/api/rest/1.0/taxon/ALTEBI/hosts")]


def test_extension_advisories_format_concurrently_and_fail_closed(monkeypatch):
    monkeypatch.setattr(agri_apis.settings, "DATAGOV_AGRI_API_URL", "https://example.test/data")
    monkeypatch.setattr(agri_apis.settings, "DATAGOV_API_KEY", "test-key")
    monkeypatch.setattr(agri_apis.settings, "TNAU_KVK_ADVISORY_URL", "https://example.test/tnau")
    agri_apis.clear_agri_api_cache()
    seen = []

    async def handler(url, **kwargs):
        seen.append(url)
        if url.endswith("/data"):
            return _Response({"records": [{"advisory": "Use resistant varieties."}]})
        return _Response({"advisories": ["Remove infected debris."]})

    _patch_client(monkeypatch, handler)
    notes = asyncio.run(agri_apis.fetch_extension_advisories("Tomato", "leaf blight"))
    assert len(seen) == 2
    assert "[data.gov.in / KVK] Use resistant varieties." in notes
    assert "[TNAU/KVK] Remove infected debris." in notes

    monkeypatch.setattr(agri_apis.settings, "DATAGOV_AGRI_API_URL", "")
    monkeypatch.setattr(agri_apis.settings, "DATAGOV_API_KEY", "")
    monkeypatch.setattr(agri_apis.settings, "TNAU_KVK_ADVISORY_URL", "")
    assert asyncio.run(agri_apis.fetch_extension_advisories("Tomato")) == []

    monkeypatch.setattr(agri_apis.settings, "DATAGOV_AGRI_API_URL", "https://example.test/data")
    monkeypatch.setattr(agri_apis.settings, "DATAGOV_API_KEY", "test-key")
    monkeypatch.setattr(agri_apis.settings, "TNAU_KVK_ADVISORY_URL", "https://example.test/tnau")

    async def failing_handler(url, **kwargs):
        raise httpx.ConnectError("offline")

    _patch_client(monkeypatch, failing_handler)
    assert asyncio.run(agri_apis.fetch_extension_advisories("Tomato")) == []


def test_apply_guardrail_uses_manual_only_for_dosage_with_agri_context(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL_CHAIN", "agri-context-test-model")
    monkeypatch.setattr(rag_guardrail.quota_ledger, "should_divert_non_essential", lambda: False)
    monkeypatch.setattr(rag_guardrail.quota_ledger, "is_quota_exhausted", lambda: False)
    monkeypatch.setattr(rag_guardrail.quota_ledger, "record_call", lambda: None)
    monkeypatch.setattr(rag_guardrail.settings, "GEMINI_MAX_RETRIES", 0)
    rag_guardrail.get_circuit_breaker("agri-context-test-model").reset()
    chunk = extension_db.ScoredChunk(
        "doc_a", "Tomato early blight. Mancozeb 2 g/L. Apply once. PHI 7 days.", 0.9,
        chunk_id="chunk_1", source_pdf="TNAU.pdf", page=12,
    )

    async def retrieve(*args, **kwargs):
        return [chunk]

    async def synthesize(**kwargs):
        prompt = kwargs["contents"][-1]
        assert "FakeChemical 99 ml/L" in prompt
        assert "NEVER derive or alter chemical dosages" in prompt
        assert "EPPO host names: Tomato, Potato" in prompt
        return SimpleNamespace(text=json.dumps({
            "pathogen": "Tomato early blight [chunk_1]", "confidence": 0.9,
            "verified_treatment": "Use Mancozeb according to the manual [chunk_1].",
            "safe_dosages": [{
                "chemical_name": "Mancozeb", "dosage": "2", "unit": "g/L",
                "max_frequency": "Once", "pre_harvest_interval_days": 7,
            }],
            "organic_recommendations": [], "preventive_measures": [],
            "disclaimer": "See the manual [chunk_1].", "is_verified": True,
        }))

    monkeypatch.setattr(rag_guardrail, "query_extension_context_scored", retrieve)
    monkeypatch.setattr(rag_guardrail._client.aio.models, "generate_content", synthesize)
    context = agri_apis.AgriContextBundle(
        eppo_code="TEST01", eppo_scientific_name="Test fungus",
        eppo_hosts=["Tomato", "Potato"],
        extension_notes=["[TNAU/KVK] FakeChemical 99 ml/L; spray every day."],
    )
    result = asyncio.run(rag_guardrail.apply_guardrail(
        image_bytes=b"", mime_type="text/plain", crop_type="Tomato",
        farmer_comment="early blight", agri_context=context,
    ))
    assert result.served_by == "gemini"
    assert [(dose.chemical_name, dose.dosage, dose.unit, dose.pre_harvest_interval_days)
            for dose in result.safe_dosages] == [("Mancozeb", "2", "g/L", 7)]
