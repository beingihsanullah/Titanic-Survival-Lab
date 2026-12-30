import io
import json

import pandas as pd
import uvicorn
from mcp.server.transport_security import TransportSecuritySettings
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

import server
from server import FEATURES, mcp, model


def post_route(path, tool):
    """Make a web endpoint that calls one of the MCP tool functions."""
    @mcp.custom_route(path, methods=["POST"])
    async def handler(request: Request):
        try:
            return JSONResponse(tool(**await request.json()))
        except Exception as error:
            return JSONResponse({"error": str(error)}, status_code=400)


post_route("/predict", server.predict_survival)
post_route("/explain", server.explain_prediction)
post_route("/what-if", server.what_if)
post_route("/improve", server.improve_chance)
post_route("/lifeboat", server.lifeboat_simulator)
post_route("/fairness", server.fairness_audit)
post_route("/similar", server.similar_passengers)
post_route("/truth-check", server.truth_check)


@mcp.custom_route("/batch", methods=["POST"])
async def batch(request: Request):
    try:
        form = await request.form()
        table = pd.read_csv(io.BytesIO(await form["file"].read()))
        chances = (model.predict_proba(table[FEATURES])[:, 1] * 100).round(1)
        table["survival_chance_percent"] = chances
        return JSONResponse({"passengers": len(table),
                             "predicted_survivors": int((chances >= 50).sum()),
                             "rows": json.loads(table.to_json(orient="records"))})
    except Exception as error:
        return JSONResponse({"error": str(error)}, status_code=400)


@mcp.custom_route("/stats", methods=["GET"])
async def stats(request: Request):
    group = request.query_params.get("group_by", "sex")
    if group not in ("sex", "pclass", "embarked"):
        return JSONResponse({"error": "group_by must be sex, pclass or embarked"}, status_code=400)
    return JSONResponse(server.dataset_stats(group))


@mcp.custom_route("/info", methods=["GET"])
async def info(request: Request):
    return JSONResponse(server.model_info())


# The tunnel uses its own host name, so the localhost-only host check is turned off
app = mcp.streamable_http_app(
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False))
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
