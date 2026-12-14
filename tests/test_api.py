from fastapi.testclient import TestClient

from rae.api.app import create_app
from rae.config import reset_settings_cache


def client():
    return TestClient(create_app())


def test_end_to_end_demo_api():
    with client() as c:
        info = c.get("/api/info").json()
        assert info["mode"] == "demo" and "DEMO" in info["mode_banner"]
        r = c.post("/api/demo/seed", params={"n_per_year": 30}).json()
        assert "SYNTHETIC" in r["warning"]
        did = r["domain"]["id"]
        assert r["domain"]["is_demo"] is True
        job = c.post(f"/api/domains/{did}/snapshots", params={"sync": True},
                     json={"paradigm_target": 8, "include_demo": True}).json()
        assert job["status"] == "done", job["error"]
        sid = job["progress"]["result"]["snapshot_id"]
        board = c.get(f"/api/snapshots/{sid}/leaderboard", params={"limit": 5}).json()
        assert len(board) == 5 and board[0]["rank"] == 1
        detail = c.get(f"/api/topics/{board[0]['id']}").json()
        assert detail["evidence"] and all(e["is_demo"] for e in detail["evidence"])
        assert all(e["evidence_quote"] for e in detail["evidence"])
        plan = c.post(f"/api/topics/{board[0]['id']}/plan", json={"use_llm": False}).json()
        mve = plan["content"]["minimal_validation_experiment"]
        assert mve["baselines"] and plan["content"]["background_papers"]
        assert c.get(f"/api/snapshots/{sid}/paradigms").json()
        assert c.get(f"/api/snapshots/{sid}/gap-matrix").json()["rows"]
        assert c.get(f"/api/snapshots/{sid}/findings").json()
        assert c.get(f"/api/snapshots/{sid}/map").json()["nodes"]
        assert c.get(f"/api/snapshots/{sid}/paradigm-graph").json()["nodes"]
        assert c.get(f"/api/domains/{did}/trends").json()["years"]
        papers = c.get(f"/api/domains/{did}/papers", params={"limit": 2}).json()
        p = c.get(f"/api/papers/{papers[0]['id']}").json()
        for e in p["elements"]:
            src = p["abstract"] if e["field"] == "abstract" else p["title"]
            assert src[e["char_start"]:e["char_end"]] == e["evidence"]
        # weights + rescoring
        assert c.post("/api/weight-profiles", json={"name": "bad", "weights": {"nope": 1}}).status_code == 400
        assert c.post("/api/weight-profiles", json={"name": "novel", "weights": {"novelty": 1.0}}).status_code == 201
        rs = c.post(f"/api/snapshots/{sid}/rescore", json={"weight_profile": "novel"}).json()
        assert rs["rescored"] > 0
        # backtest
        bt = c.post(f"/api/domains/{did}/backtests", params={"sync": True},
                    json={"cutoff": "2021-01-01", "horizon_days": 1095, "include_demo": True}).json()
        assert bt["status"] == "done", bt["error"]
        runs = c.get("/api/backtests", params={"domain_id": did}).json()
        assert runs[0]["metrics"]["leakage_checks"]["train_strictly_before_cutoff"]
        # outcomes
        assert c.post("/api/outcomes", json={"title": "tried it", "status": "failure", "topic_id": board[0]["id"],
                                             "failure_reason": "no gain", "cost_hours": 40}).status_code == 201
        o = c.get("/api/outcomes").json()
        assert o["summary"]["by_status"]["failure"] == 1 and o["summary"]["total_cost_hours"] == 40
        assert c.post("/api/outcomes/calibrate").status_code == 400  # not enough outcomes -> explicit error
        # review without an LLM is a clean no-op
        rv = c.post(f"/api/snapshots/{sid}/review", params={"sync": True}, json={"top_k": 3}).json()
        assert rv["progress"]["result"]["reviewed"] == 0
        assert c.get("/api/jobs").json()
        assert c.get("/").status_code == 200
        assert c.get("/openapi.json").json()["info"]["title"] == "Research Alpha Engine"


def test_real_mode_blocks_demo(monkeypatch):
    monkeypatch.setenv("RAE_MODE", "real")
    reset_settings_cache()
    with client() as c:
        assert c.post("/api/demo/seed").status_code == 403
        assert c.get("/api/info").json()["mode"] == "real"


def test_real_mode_hides_demo_domains(monkeypatch):
    with client() as c:
        c.post("/api/demo/seed", params={"n_per_year": 5, "extract": False})
        c.post("/api/domains", json={"name": "Embodied AI"})
    monkeypatch.setenv("RAE_MODE", "real")
    reset_settings_cache()
    with client() as c:
        names = [d["name"] for d in c.get("/api/domains").json()]
        assert names == ["Embodied AI"]
        assert len(c.get("/api/domains", params={"include_demo": True}).json()) == 2


def test_404s():
    with client() as c:
        assert c.get("/api/topics/999").status_code == 404
        assert c.post("/api/domains/999/ingest", json={"query": "x"}).status_code == 404
