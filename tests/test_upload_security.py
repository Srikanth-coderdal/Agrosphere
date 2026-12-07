"""Upload security tests: EXIF orientation transpose + metadata stripping, and upload ownership/isolation."""
import io
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from database import Base, SessionLocal, engine
import main as main_module
from models.user import ConsentedUpload
from schemas.diagnostic import SafeDosage, VerifiedDiagnosticResponse
from services import upload_security
from services.auth_service import reset_rate_limiter


@pytest.fixture(autouse=True)
def _clean_db_and_rate_limiter():
    Base.metadata.create_all(bind=engine)
    reset_rate_limiter()
    yield
    reset_rate_limiter()


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app=main_module.app)


def _signup_and_login(client: TestClient, prefix: str) -> tuple[int, str]:
    email = f"{prefix}_{uuid.uuid4().hex[:10]}@agrosphere.org"
    password = "StrongPassword!2026"
    signup = client.post(
        "/api/v1/auth/signup",
        json={
            "full_name": f"Test {prefix.capitalize()}",
            "email": email,
            "password": password,
        },
    )
    assert signup.status_code == 201, signup.text
    user_id = signup.json()["id"]

    login = client.post(
        "/api/v1/auth/login",
        data={"username": email, "password": password},
    )
    assert login.status_code == 200, login.text
    return user_id, login.json()["access_token"]


def _make_valid_png_bytes(color: tuple[int, int, int] = (25, 140, 55)) -> bytes:
    img = Image.new("RGB", (48, 32), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_exif_orientation_tag_6_transposed_and_exif_stripped():
    """Images with EXIF Orientation=6 (90-deg rotation) are transposed before re-encode with EXIF stripped."""
    # Asymmetric 80x40 landscape image with a bright green stripe along the top edge (y < 10)
    img = Image.new("RGB", (80, 40), color=(0, 0, 140))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 79, 9], fill=(0, 220, 0))

    exif = img.getexif()
    exif[0x0112] = 6  # Orientation: Rotate 90 CW
    exif[0x010F] = "CameraMaker"
    exif[0x0131] = "InjectedSoftwareTag"

    raw_buf = io.BytesIO()
    img.save(raw_buf, format="JPEG", exif=exif.tobytes())
    raw_bytes = raw_buf.getvalue()

    pre = Image.open(io.BytesIO(raw_bytes))
    assert pre.size == (80, 40)
    assert pre.getexif().get(0x0112) == 6

    sanitized_bytes, sanitized_mime = upload_security.validate_and_sanitize_image(raw_bytes)
    assert sanitized_mime == "image/jpeg"

    post = Image.open(io.BytesIO(sanitized_bytes))
    assert post.format == "JPEG"
    # Width and height must be transposed (80x40 -> 40x80)
    assert post.size == (40, 80)
    # All EXIF tags (including Orientation, Make, Software) must be stripped
    assert len(post.getexif()) == 0

    # Top stripe (y < 10 in raw 80x40) becomes the right stripe (x >= 30) after 90-deg CW transpose
    right_pixel = post.getpixel((35, 40))
    left_pixel = post.getpixel((5, 40))
    assert right_pixel[1] > 150 and right_pixel[2] < 80
    assert left_pixel[2] > 100 and left_pixel[1] < 80


def test_upload_ownership_list_isolation_and_temp_dir_deletion(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """
    Verify:
    - Consented uploads are written strictly inside tmp_path (via monkeypatched CONSENTED_UPLOADS_DIR)
    - GET /api/scan/uploads is isolated per user
    - User B cannot delete User A's upload (403 Forbidden, file and DB row preserved)
    - Deleting your own upload removes the file from disk and DB
    """
    tmp_uploads_dir = tmp_path / "consented_uploads"
    monkeypatch.setattr(upload_security, "CONSENTED_UPLOADS_DIR", tmp_uploads_dir)

    async def _mock_apply_guardrail(
        image_bytes: bytes,
        mime_type: str,
        crop_type: str,
        language: str = "en",
        farmer_comment=None,
        operational_context=None,
        weather_summary=None,
    ) -> VerifiedDiagnosticResponse:
        return VerifiedDiagnosticResponse(
            pathogen="Alternaria solani (Early Blight)",
            confidence=0.91,
            verified_treatment="Spray Mancozeb 2 g/litre of water.",
            safe_dosages=[
                SafeDosage(
                    chemical_name="Mancozeb",
                    dosage="2",
                    unit="g/litre",
                    max_frequency="Twice at 15-day interval",
                    pre_harvest_interval_days=7,
                )
            ],
            organic_recommendations=["Neem cake application"],
            preventive_measures=["Crop rotation"],
            disclaimer="Verified against TNAU Horticultural Manual.",
            is_verified=True,
        )

    monkeypatch.setattr(main_module, "apply_guardrail", _mock_apply_guardrail)

    user_a_id, token_a = _signup_and_login(client, "owner_a")
    user_b_id, token_b = _signup_and_login(client, "owner_b")

    # User A and User B each upload a consented image
    resp_a = client.post(
        "/api/scan",
        headers={"Authorization": f"Bearer {token_a}"},
        files={"image": ("leaf_a.png", _make_valid_png_bytes((20, 150, 40)), "image/png")},
        data={"crop_type": "Tomato", "consent_to_store": "true"},
    )
    assert resp_a.status_code == 200, resp_a.text
    upload_id_a = resp_a.json()["stored_upload_id"]
    assert upload_id_a is not None

    resp_b = client.post(
        "/api/scan",
        headers={"Authorization": f"Bearer {token_b}"},
        files={"image": ("leaf_b.png", _make_valid_png_bytes((40, 170, 60)), "image/png")},
        data={"crop_type": "Chillies", "consent_to_store": "true"},
    )
    assert resp_b.status_code == 200, resp_b.text
    upload_id_b = resp_b.json()["stored_upload_id"]
    assert upload_id_b is not None

    path_a = tmp_uploads_dir / f"{upload_id_a}.jpg"
    path_b = tmp_uploads_dir / f"{upload_id_b}.jpg"
    assert path_a.is_file()
    assert path_b.is_file()
    assert path_a.parent == tmp_uploads_dir

    # Upload lists are isolated per user
    list_a = client.get("/api/scan/uploads", headers={"Authorization": f"Bearer {token_a}"})
    assert list_a.status_code == 200
    ids_a = [item["upload_id"] for item in list_a.json()["uploads"]]
    assert ids_a == [upload_id_a]

    list_b = client.get("/api/scan/uploads", headers={"Authorization": f"Bearer {token_b}"})
    assert list_b.status_code == 200
    ids_b = [item["upload_id"] for item in list_b.json()["uploads"]]
    assert ids_b == [upload_id_b]

    # User B cannot delete User A's upload
    forbidden_del = client.delete(
        f"/api/scan/uploads/{upload_id_a}",
        headers={"Authorization": f"Bearer {token_b}"},
    )
    assert forbidden_del.status_code == 403
    assert path_a.is_file()

    # User B deleting all their own uploads removes only User B's file/record, not User A's
    del_all_b = client.delete("/api/scan/uploads", headers={"Authorization": f"Bearer {token_b}"})
    assert del_all_b.status_code == 200
    assert del_all_b.json()["deleted_count"] == 1
    assert not path_b.exists()
    assert path_a.is_file()

    # User A deletes their own upload -> removed from disk and DB
    own_del_a = client.delete(
        f"/api/scan/uploads/{upload_id_a}",
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert own_del_a.status_code == 200, own_del_a.text
    assert own_del_a.json() == {"deleted": True, "upload_id": upload_id_a}
    assert not path_a.exists()

    list_a_after = client.get("/api/scan/uploads", headers={"Authorization": f"Bearer {token_a}"})
    assert list_a_after.status_code == 200
    assert list_a_after.json()["uploads"] == []

    db = SessionLocal()
    try:
        assert (
            db.query(ConsentedUpload)
            .filter(ConsentedUpload.upload_id.in_([upload_id_a, upload_id_b]))
            .count()
            == 0
        )
        assert (
            db.query(ConsentedUpload)
            .filter(ConsentedUpload.user_id.in_([user_a_id, user_b_id]))
            .count()
            == 0
        )
    finally:
        db.close()
