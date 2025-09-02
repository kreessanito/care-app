from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from .schemas import ScoreRequest, ScoreResponse
from heart_risk import score_v1  # imports your algorithm

app = FastAPI(title="CARE Heart Risk Engine", version="0.1.0")

# allow local apps/sites to call your API during testing
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

@app.get("/healthz")
def healthz():
    return {"ok": True, "engine": app.version}

@app.post("/v1/score", response_model=ScoreResponse)
def score(req: ScoreRequest):
    try:
        result = score_v1(req.model_dump())
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
