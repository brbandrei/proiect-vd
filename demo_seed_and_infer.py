#!/usr/bin/env python3
import argparse
import json
from datetime import date, timedelta
from urllib import error, request


def api_call(base_url, method, path, payload=None):
    url = f"{base_url.rstrip('/')}{path}"
    data = None
    headers = {"Content-Type": "application/json"}

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")

    req = request.Request(url=url, data=data, method=method, headers=headers)

    try:
        with request.urlopen(req, timeout=20) as response:
            body = response.read().decode("utf-8")
            return response.status, json.loads(body) if body else {}
    except error.HTTPError as exc:
        body = exc.read().decode("utf-8") if exc.fp else ""
        parsed = None
        if body:
            try:
                parsed = json.loads(body)
            except json.JSONDecodeError:
                parsed = {"raw": body}
        raise RuntimeError(f"{method} {path} failed ({exc.code}): {parsed or '{}'}") from exc
    except error.URLError as exc:
        raise RuntimeError(
            f"Could not reach API at {base_url}. Start Django server first. Details: {exc}"
        ) from exc


def main():
    parser = argparse.ArgumentParser(
        description="Seed demo data into API and run one inference job."
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Base URL where Django server is running.",
    )
    parser.add_argument(
        "--target",
        default="injury_risk",
        choices=["injury_risk", "readiness_score", "fatigue_forecast"],
        help="Prediction target to request.",
    )
    args = parser.parse_args()

    today = date.today()
    d1 = (today - timedelta(days=1)).isoformat()
    d2 = (today - timedelta(days=2)).isoformat()
    deadline = (today + timedelta(days=30)).isoformat()
    model_version = today.strftime("%Y%m%d")

    # 1) Create athlete
    athlete_payload = {
        "name": f"Demo Athlete {today.isoformat()}",
        "age": 24,
        "height_cm": "182.00",
        "weight_kg": "78.50",
    }
    _, athlete = api_call(args.base_url, "POST", "/api/athletes/", athlete_payload)
    athlete_id = athlete["id"]
    print(f"Athlete created: id={athlete_id}")

    # 2) Add workouts
    workout_payloads = [
        {
            "athlete": athlete_id,
            "effort_type": "cardio",
            "duration_minutes": 45,
            "intensity_rpe": 7,
            "calories": 420,
            "date": d2,
        },
        {
            "athlete": athlete_id,
            "effort_type": "strength",
            "duration_minutes": 60,
            "intensity_rpe": 8,
            "calories": 510,
            "date": d1,
        },
    ]
    for payload in workout_payloads:
        _, workout = api_call(args.base_url, "POST", "/api/workouts/", payload)
        print(f"Workout added: id={workout['id']}")

    # 3) Add health records
    health_payloads = [
        {
            "athlete": athlete_id,
            "sleep_hours": "7.40",
            "fatigue_level": 5,
            "injury_status": False,
            "date": d2,
        },
        {
            "athlete": athlete_id,
            "sleep_hours": "6.80",
            "fatigue_level": 7,
            "injury_status": False,
            "date": d1,
        },
    ]
    for payload in health_payloads:
        _, health = api_call(args.base_url, "POST", "/api/health/", payload)
        print(f"Daily health added: id={health['id']}")

    # 4) Add goal (restricted to known metric types)
    goal_payload = {
        "athlete": athlete_id,
        "description": "Weekly workout minutes goal",
        "metric_type": "weekly_workout_minutes",
        "target_value": "240.00",
        "deadline": deadline,
    }
    _, goal = api_call(args.base_url, "POST", "/api/goals/", goal_payload)
    print(f"Goal added: id={goal['id']}")

    # 5) Add active model artifact
    artifact_payload = {
        "name": args.target,
        "version": model_version,
        "storage_path": f"models/{args.target}-{model_version}.pkl",
        "metrics": {"mae": 0.12, "note": "demo artifact"},
        "is_active": True,
    }
    _, artifact = api_call(args.base_url, "POST", "/api/model-artifacts/", artifact_payload)
    artifact_id = artifact["id"]
    print(f"Model artifact added: id={artifact_id}")

    # 6) Run inference
    target_name = args.target
    if target_name == "fatigue_forecast":
        # Any unknown target triggers fallback forecast logic in current implementation.
        target_name = "fatigue_forecast"

    infer_payload = {
        "athlete_id": athlete_id,
        "target_name": target_name,
        "model_artifact_id": artifact_id,
        "payload": {"source": "demo_script"},
    }
    _, inference = api_call(
        args.base_url,
        "POST",
        "/api/inference-jobs/run/",
        infer_payload,
    )

    print("\nInference result:")
    print(json.dumps(inference, indent=2))


if __name__ == "__main__":
    main()
