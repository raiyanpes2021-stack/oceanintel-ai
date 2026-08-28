# OceanIntel AI

OceanIntel AI is a hackathon prototype for integrating oceanographic, fisheries, and molecular biodiversity data into one marine intelligence workspace.

> **Prototype Demo Dataset — Not for Scientific Decision Making.** The included Indian marine records are simulated. AI outputs demonstrate an analysis workflow and are not validated ecological or fisheries-management conclusions.

## Project structure

```text
oceanintel-ai/
├── backend/
│   ├── data/                 # Demo CSVs and generated SQLite database
│   ├── main.py               # FastAPI endpoints
│   ├── ml.py                 # Prediction, risk, anomaly, correlation logic
│   ├── services.py           # Cleaning, validation, integration, SQLite
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.jsx           # Main workspace and pages
│   │   ├── api.js            # Backend client
│   │   └── styles.css        # Responsive ocean UI
│   └── package.json
├── requirements.txt
└── README.md
```

## Installation

From the project root in VS Code PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
cd frontend
npm install
```

If PowerShell blocks activation, run the project interpreter directly instead:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Node.js 18+ and npm are required for the React client.

## Run locally

Open two terminals from the project root.

**Terminal 1: FastAPI**

```powershell
.\venv\Scripts\python.exe -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

**Terminal 2: React/Vite**

```powershell
cd frontend
npm run dev
```

Open `http://localhost:5173`. API documentation is at `http://localhost:8000/docs`.

## Open on a mobile phone

Connect the phone and computer to the same Wi-Fi network. Start the backend with
`--host 0.0.0.0`, start Vite normally, then open the computer's Wi-Fi address on
the phone, for example `http://10.148.2.252:5173`. Windows Firewall may ask to
allow Node.js and Python on the private network.

## Demo flow

## Admin console

Open `http://localhost:5173/admin` (or the LAN frontend URL followed by `/admin`) for the separate admin login. The demo credentials are username `admin` and password `Admin12345` (`Admin@12345` is also accepted for compatibility). The admin console shows registered usernames, roles, phone numbers, ORCID IDs, registration times, and successful login activity; passwords are never displayed.

1. Open **Overview** to see linked observations, ecosystem health, the map, and the AI analyst summary.
2. Use **Map** and click a station to inspect ocean, fisheries, and eDNA values together.
3. Open **AI Insights** to review correlations, risk reasoning, and Isolation Forest anomaly alerts.
4. Use **Predictions** to change environmental inputs and run the Random Forest abundance estimate.
5. Search or inspect species through the data pages and compare linked records.
6. Use **Data Upload** to validate an oceanographic, fisheries, or biodiversity CSV.

## AI/ML approach

- **Fish abundance:** Random Forest Regressor using temperature, salinity, dissolved oxygen, pH, chlorophyll, coordinates, and month.
- **Biodiversity risk:** transparent prototype heuristic combining detected diversity, oxygen, and temperature signals; the UI labels the result as a non-validated risk estimate.
- **Anomaly detection:** Isolation Forest over temperature, oxygen, and fish abundance to flag unusual combinations for review.
- **Relationships:** Pearson correlations are shown with an explicit reminder that correlation does not imply causation.

## API endpoints

`GET /api/overview`, `/api/ocean-data`, `/api/fisheries`, `/api/biodiversity`, `/api/map`, `/api/species/{species_name}`, `/api/insights`, `/api/correlations`, `/api/trends`

`POST /api/predict`, `/api/upload`, `/api/anomaly-detection`, `/api/risk`

The backend cleans headers, removes duplicate rows, validates coordinates, parses dates, handles missing numeric values, integrates shared date/location fields, and writes the integrated result to SQLite.

## Common errors

- **`missing ScriptRunContext`:** the old Streamlit shell has been removed. Start FastAPI with the `uvicorn` command above and Vite with `npm run dev`; do not run `python app.py`.
- **Frontend says backend unavailable:** confirm the FastAPI terminal is still running on port 8000.
- **`npm` is not recognized:** install Node.js 18 or newer, restart VS Code, and rerun `npm install`.
- **CSV validation error:** use the required fields listed on **Data Upload**. Every file needs `date`, `latitude`, and `longitude` plus its dataset-specific fields.