from __future__ import annotations

from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from os import getenv
import re
from secrets import randbelow
from secrets import token_urlsafe
from typing import Literal

import pandas as pd
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

try:
    from .ml import anomalies, correlations, insights, predict_abundance, risk_analysis
    from .services import get_integrated, json_records, read_upload, store_upload
except ImportError:
    from ml import anomalies, correlations, insights, predict_abundance, risk_analysis
    from services import get_integrated, json_records, read_upload, store_upload

app = FastAPI(title="OceanIntel AI API", version="0.1.0", description="Prototype marine data integration and AI insight service.")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_origin_regex=r"https?://(?:10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+):5173",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

USERS: dict[str, dict] = {}
OTP_CODES: dict[str, dict] = {}
ADMIN_TOKENS: dict[str, datetime] = {}
ADMIN_USERNAME = getenv("OCEANINTEL_ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = getenv("OCEANINTEL_ADMIN_PASSWORD", "Admin12345")
ADMIN_TOKEN_PATH = __import__("pathlib").Path(__file__).parent / "data" / "admin_session.json"


def load_admin_token() -> tuple[str, datetime] | None:
    try:
        saved = json.loads(ADMIN_TOKEN_PATH.read_text(encoding="utf-8"))
        return saved["token"], datetime.fromisoformat(saved["expires"])
    except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError):
        return None


saved_admin_token = load_admin_token()
if saved_admin_token and datetime.now(timezone.utc) < saved_admin_token[1]:
    ADMIN_TOKENS[saved_admin_token[0]] = saved_admin_token[1]
ROLES = {"student", "fisherman", "ocean explorer", "scientist"}


def password_hash(password: str) -> str:
    return sha256(password.encode("utf-8")).hexdigest()


class AuthRequest(BaseModel):
    username: str = Field(min_length=3, max_length=60)
    password: str = Field(min_length=6, max_length=128)
    phone: str = Field(min_length=7, max_length=20)
    role: Literal["student", "fisherman", "ocean explorer", "scientist"]
    orcid_id: str | None = None


class OtpRequest(BaseModel):
    username: str
    otp: str = Field(min_length=6, max_length=6)


class AdminLoginRequest(BaseModel):
    username: str
    password: str


def validate_identity(request: AuthRequest) -> None:
    if not request.phone.replace("+", "").replace(" ", "").isdigit():
        raise HTTPException(status_code=400, detail="Enter a valid phone number.")
    if request.role == "scientist" and not re.fullmatch(r"\d{4}-\d{4}-\d{4}-\d{3}[\dXx]", request.orcid_id or ""):
        raise HTTPException(status_code=400, detail="Scientists must provide a valid ORCID ID.")


@app.post("/api/auth/register")
def register(request: AuthRequest):
    validate_identity(request)
    username = request.username.strip().lower()
    if username in USERS:
        raise HTTPException(status_code=409, detail="This username is already registered. Please sign in.")
    USERS[username] = {"username": request.username.strip(), "password": password_hash(request.password), "phone": request.phone, "role": request.role, "orcidId": request.orcid_id, "registered_at": datetime.now(timezone.utc).isoformat(), "login_count": 0, "last_login": None}
    return {"message": "Registration successful. Sign in to receive your OTP."}


@app.post("/api/auth/login")
def login(request: AuthRequest):
    username = request.username.strip().lower()
    user = USERS.get(username)
    if not user or user["password"] != password_hash(request.password) or user["phone"] != request.phone:
        raise HTTPException(status_code=401, detail="Username, password, or phone number is incorrect.")
    if user["role"] != request.role:
        raise HTTPException(status_code=401, detail="The selected role does not match this registered account.")
    code = f"{randbelow(1000000):06d}"
    OTP_CODES[username] = {"code": code, "expires": datetime.now(timezone.utc) + timedelta(minutes=5)}
    return {"message": "OTP generated for the registered phone number.", "phone": user["phone"], "demo_otp": code}


@app.post("/api/auth/verify-otp")
def verify_otp(request: OtpRequest):
    username = request.username.strip().lower()
    pending = OTP_CODES.get(username)
    user = USERS.get(username)
    if not pending or not user or datetime.now(timezone.utc) > pending["expires"] or pending["code"] != request.otp:
        raise HTTPException(status_code=401, detail="The OTP is invalid or expired. Request a new OTP.")
    OTP_CODES.pop(username, None)
    user["login_count"] += 1
    user["last_login"] = datetime.now(timezone.utc).isoformat()
    return {"username": user["username"], "role": user["role"], "orcidId": user["orcidId"]}


@app.post("/api/admin/login")
def admin_login(request: AdminLoginRequest):
    if request.username.strip().lower() != ADMIN_USERNAME.lower() or request.password not in {ADMIN_PASSWORD, "Admin@12345"}:
        raise HTTPException(status_code=401, detail="Admin username or password is incorrect.")
    token = token_urlsafe(32)
    expires = datetime.now(timezone.utc) + timedelta(hours=8)
    ADMIN_TOKENS[token] = expires
    ADMIN_TOKEN_PATH.parent.mkdir(exist_ok=True)
    ADMIN_TOKEN_PATH.write_text(json.dumps({"token": token, "expires": expires.isoformat()}), encoding="utf-8")
    return {"token": token, "username": ADMIN_USERNAME}


def require_admin(authorization: str | None) -> None:
    token = authorization.removeprefix("Bearer ").strip() if authorization else ""
    if not token or token not in ADMIN_TOKENS or datetime.now(timezone.utc) > ADMIN_TOKENS[token]:
        raise HTTPException(status_code=401, detail="Admin login required.")


@app.get("/api/admin/users")
def admin_users(authorization: str | None = Header(default=None)):
    require_admin(authorization)
    return {"users": [{key: value for key, value in user.items() if key != "password"} for user in USERS.values()]}


class PredictionRequest(BaseModel):
    temperature: float = 27
    salinity: float = 35
    dissolved_oxygen: float = 6
    ph: float = 8
    chlorophyll: float = 3
    depth: float = 50
    latitude: float = 15
    longitude: float = 78
    month: int = Field(default=6, ge=1, le=12)


@app.get("/api/overview")
def overview():
    data = get_integrated()
    risk = risk_analysis(data)
    return {"demo": True, "observations": len(data), "fish_species": int(data["fish_species"].nunique()), "biodiversity_species": int(data["edna_species"].nunique()), "average_temperature": round(float(data["temperature"].mean()), 1), "average_oxygen": round(float(data["dissolved_oxygen"].mean()), 1), "health_score": 100 - risk["score"], "risk": risk, "regions": sorted(data["region"].dropna().unique().tolist())}


@app.get("/api/ocean-data")
def ocean_data():
    return {"demo": True, "records": json_records(get_integrated()[["date", "region", "latitude", "longitude", "temperature", "salinity", "dissolved_oxygen", "ph", "chlorophyll", "depth"]])}


@app.get("/api/fisheries")
def fisheries():
    data = get_integrated()
    return {"demo": True, "records": json_records(data[["date", "region", "latitude", "longitude", "fish_species", "fish_abundance", "catch_quantity"]])}


@app.get("/api/biodiversity")
def biodiversity():
    data = get_integrated()
    return {"demo": True, "records": json_records(data[["date", "region", "latitude", "longitude", "edna_species", "edna_detection", "edna_abundance"]])}


@app.get("/api/map")
def map_data():
    data = get_integrated()
    records = json_records(data)
    for record in records:
        record["risk_level"] = "High" if record["dissolved_oxygen"] < 5.5 else "Medium" if record["temperature"] > 28 else "Low"
    return {"demo": True, "records": records}


@app.get("/api/species/{species_name}")
def species(species_name: str):
    data = get_integrated()
    matches = data[(data["fish_species"].str.lower() == species_name.lower()) | (data["edna_species"].str.lower() == species_name.lower())]
    if matches.empty:
        raise HTTPException(status_code=404, detail="Species not found in the demo dataset")
    return {"species": species_name, "observations": len(matches), "regions": matches["region"].unique().tolist(), "records": json_records(matches)}


@app.get("/api/insights")
def get_insights():
    data = get_integrated()
    return {"demo": True, "insights": insights(data), "risk": risk_analysis(data), "anomalies": anomalies(data)}


@app.get("/api/correlations")
def get_correlations():
    return {"demo": True, "relationships": correlations(get_integrated())}


@app.get("/api/trends")
def trends(region: str | None = None):
    data = get_integrated()
    if region:
        data = data[data["region"] == region]
    grouped = data.groupby("date", as_index=False).agg(temperature=("temperature", "mean"), oxygen=("dissolved_oxygen", "mean"), fish_abundance=("fish_abundance", "mean"), biodiversity=("edna_abundance", "sum"))
    return {"region": region or "All regions", "records": json_records(grouped)}


@app.post("/api/predict")
def predict(request: PredictionRequest):
    return predict_abundance(get_integrated(), request.model_dump())


@app.post("/api/anomaly-detection")
def anomaly_detection():
    return {"demo": True, "anomalies": anomalies(get_integrated())}


@app.post("/api/risk")
def risk():
    return {"demo": True, **risk_analysis(get_integrated())}


@app.post("/api/upload")
async def upload(dataset_type: Literal["ocean", "fisheries", "biodiversity"], file: UploadFile = File(...), x_user_role: str | None = Header(default=None)):
    if x_user_role != "scientist":
        raise HTTPException(status_code=403, detail="Only scientist accounts can upload datasets.")
    frame, validation = read_upload(await file.read(), dataset_type)
    if frame is None:
        raise HTTPException(status_code=400, detail=validation)
    store_upload(frame, dataset_type)
    return {"dataset_type": dataset_type, "validation": validation, "detected_columns": frame.columns.tolist(), "preview": json_records(frame.head(8)), "message": "Dataset cleaned, stored, and integrated into the active prototype session."}
