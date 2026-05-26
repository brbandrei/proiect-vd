from datetime import timedelta

from django.db import transaction
from django.db.models import Avg, Sum
from django.shortcuts import get_object_or_404
from django.utils import timezone
from rest_framework import mixins, status, viewsets
from rest_framework.decorators import action
from rest_framework.response import Response

from .models import (
    Athlete,
    DailyHealth,
    Goal,
    InferenceJob,
    ModelArtifact,
    Prediction,
    WorkoutSession,
)
from .serializers import (
    AthleteSerializer,
    DailyHealthSerializer,
    GoalSerializer,
    InferenceJobSerializer,
    InferenceRunSerializer,
    ModelArtifactSerializer,
    PredictionSerializer,
    WorkoutSessionSerializer,
)


class AthleteViewSet(
    mixins.CreateModelMixin,
    mixins.ListModelMixin,
    mixins.RetrieveModelMixin,
    viewsets.GenericViewSet,
):
    """Create/Read endpoints for athlete profiles."""

    queryset = Athlete.objects.all().order_by("name")
    serializer_class = AthleteSerializer


class WorkoutSessionViewSet(viewsets.ModelViewSet):
    """Full CRUD endpoints for workout sessions."""

    queryset = WorkoutSession.objects.select_related("athlete").all()
    serializer_class = WorkoutSessionSerializer

    def get_queryset(self):
        queryset = super().get_queryset()
        athlete_id = self.request.query_params.get("athlete")
        if athlete_id:
            queryset = queryset.filter(athlete_id=athlete_id)
        return queryset


class DailyHealthViewSet(
    mixins.CreateModelMixin,
    mixins.ListModelMixin,
    mixins.RetrieveModelMixin,
    viewsets.GenericViewSet,
):
    """Create/Read endpoints for daily health data."""

    queryset = DailyHealth.objects.select_related("athlete").all()
    serializer_class = DailyHealthSerializer

    def get_queryset(self):
        queryset = super().get_queryset()
        athlete_id = self.request.query_params.get("athlete")
        if athlete_id:
            queryset = queryset.filter(athlete_id=athlete_id)
        return queryset


class GoalViewSet(viewsets.ModelViewSet):
    """Full CRUD endpoints for goals."""

    queryset = Goal.objects.select_related("athlete").all()
    serializer_class = GoalSerializer

    def get_queryset(self):
        queryset = super().get_queryset()
        athlete_id = self.request.query_params.get("athlete")
        if athlete_id:
            queryset = queryset.filter(athlete_id=athlete_id)
        return queryset


class ModelArtifactViewSet(viewsets.ModelViewSet):
    """Full CRUD endpoints for ML model registry."""

    queryset = ModelArtifact.objects.all()
    serializer_class = ModelArtifactSerializer

    def get_queryset(self):
        queryset = super().get_queryset()
        name = self.request.query_params.get("name")
        active = self.request.query_params.get("active")
        if name:
            queryset = queryset.filter(name=name)
        if active is not None:
            queryset = queryset.filter(is_active=active.lower() == "true")
        return queryset


class PredictionViewSet(
    mixins.CreateModelMixin,
    mixins.ListModelMixin,
    mixins.RetrieveModelMixin,
    viewsets.GenericViewSet,
):
    """Create/Read endpoints for inference results."""

    queryset = Prediction.objects.select_related("athlete", "model_artifact").all()
    serializer_class = PredictionSerializer

    def get_queryset(self):
        queryset = super().get_queryset()
        athlete_id = self.request.query_params.get("athlete")
        target_name = self.request.query_params.get("target")
        if athlete_id:
            queryset = queryset.filter(athlete_id=athlete_id)
        if target_name:
            queryset = queryset.filter(target_name=target_name)
        return queryset


class InferenceJobViewSet(viewsets.ModelViewSet):
    """CRUD endpoints for asynchronous inference jobs."""

    queryset = InferenceJob.objects.select_related(
        "athlete", "model_artifact", "result_prediction"
    ).all()
    serializer_class = InferenceJobSerializer

    def get_queryset(self):
        queryset = super().get_queryset()
        athlete_id = self.request.query_params.get("athlete")
        status_value = self.request.query_params.get("status")
        if athlete_id:
            queryset = queryset.filter(athlete_id=athlete_id)
        if status_value:
            queryset = queryset.filter(status=status_value)
        return queryset

    @action(detail=False, methods=["post"], url_path="run")
    def run_inference(self, request):
        request_serializer = InferenceRunSerializer(data=request.data)
        request_serializer.is_valid(raise_exception=True)
        validated = request_serializer.validated_data

        athlete = get_object_or_404(Athlete, pk=validated["athlete_id"])
        target_name = validated["target_name"]
        payload = validated.get("payload", {})

        model_artifact = self._resolve_model_artifact(
            target_name=target_name,
            model_artifact_id=validated.get("model_artifact_id"),
        )

        inference_job = InferenceJob.objects.create(
            athlete=athlete,
            model_artifact=model_artifact,
            status=InferenceJob.Status.RUNNING,
            payload=payload,
            started_at=timezone.now(),
        )

        try:
            features = self._build_feature_snapshot(athlete=athlete, payload=payload)
            output, confidence_score = self._run_prediction(
                target_name=target_name,
                features=features,
                payload=payload,
            )

            with transaction.atomic():
                prediction = Prediction.objects.create(
                    athlete=athlete,
                    model_artifact=model_artifact,
                    target_name=target_name,
                    input_snapshot=features,
                    output=output,
                    confidence_score=confidence_score,
                )
                inference_job.status = InferenceJob.Status.SUCCEEDED
                inference_job.result_prediction = prediction
                inference_job.finished_at = timezone.now()
                inference_job.error_message = ""
                inference_job.save(
                    update_fields=[
                        "status",
                        "result_prediction",
                        "finished_at",
                        "error_message",
                    ]
                )
        except Exception as exc:  # pragma: no cover
            inference_job.status = InferenceJob.Status.FAILED
            inference_job.finished_at = timezone.now()
            inference_job.error_message = str(exc)
            inference_job.save(update_fields=["status", "finished_at", "error_message"])
            return Response(
                {
                    "job_id": inference_job.id,
                    "status": inference_job.status,
                    "error": inference_job.error_message,
                },
                status=status.HTTP_400_BAD_REQUEST,
            )

        return Response(
            {
                "job_id": inference_job.id,
                "status": inference_job.status,
                "prediction_id": inference_job.result_prediction_id,
                "target_name": target_name,
                "model_artifact": (
                    {
                        "id": model_artifact.id,
                        "name": model_artifact.name,
                        "version": model_artifact.version,
                    }
                    if model_artifact
                    else None
                ),
                "output": prediction.output,
                "confidence_score": prediction.confidence_score,
            },
            status=status.HTTP_201_CREATED,
        )

    def _resolve_model_artifact(self, target_name, model_artifact_id=None):
        if model_artifact_id:
            return get_object_or_404(ModelArtifact, pk=model_artifact_id)

        by_target = ModelArtifact.objects.filter(name=target_name, is_active=True).first()
        if by_target:
            return by_target
        return ModelArtifact.objects.filter(is_active=True).first()

    def _build_feature_snapshot(self, athlete, payload):
        end_date = timezone.localdate()
        start_date = end_date - timedelta(days=7)

        workouts = WorkoutSession.objects.filter(
            athlete=athlete, date__gte=start_date, date__lte=end_date
        )
        health = DailyHealth.objects.filter(
            athlete=athlete, date__gte=start_date, date__lte=end_date
        )
        goals = Goal.objects.filter(athlete=athlete)

        workout_agg = workouts.aggregate(
            total_duration=Sum("duration_minutes"),
            avg_rpe=Avg("intensity_rpe"),
            total_calories=Sum("calories"),
        )
        health_agg = health.aggregate(
            avg_sleep=Avg("sleep_hours"),
            avg_fatigue=Avg("fatigue_level"),
            injury_days=Sum("injury_status"),
        )

        return {
            "age": athlete.age,
            "height_cm": float(athlete.height_cm),
            "weight_kg": float(athlete.weight_kg),
            "window_days": 7,
            "recent_workout_count": workouts.count(),
            "recent_total_duration": int(workout_agg["total_duration"] or 0),
            "recent_avg_rpe": float(workout_agg["avg_rpe"] or 0),
            "recent_total_calories": int(workout_agg["total_calories"] or 0),
            "recent_avg_sleep": float(health_agg["avg_sleep"] or 0),
            "recent_avg_fatigue": float(health_agg["avg_fatigue"] or 0),
            "recent_injury_days": int(health_agg["injury_days"] or 0),
            "open_goals": goals.count(),
            "goal_targets": {
                goal.metric_type: float(goal.target_value)
                for goal in goals.order_by("deadline")
            },
            "extra_payload": payload,
        }

    def _run_prediction(self, target_name, features, payload):
        avg_sleep = features["recent_avg_sleep"]
        avg_fatigue = features["recent_avg_fatigue"]
        avg_rpe = features["recent_avg_rpe"]
        injury_days = features["recent_injury_days"]
        workout_duration = features["recent_total_duration"]
        workout_count = features["recent_workout_count"]

        if target_name == "injury_risk":
            risk = 0.15
            risk += max(avg_rpe - 6, 0) * 0.06
            risk += max(7 - avg_sleep, 0) * 0.05
            risk += max(avg_fatigue - 6, 0) * 0.04
            risk += min(injury_days, 7) * 0.05
            score = max(0.0, min(1.0, risk))
            label = "high" if score >= 0.7 else "medium" if score >= 0.4 else "low"
            output = {"score": round(score, 3), "label": label}
        elif target_name == "readiness_score":
            readiness = 70.0
            readiness += min(workout_duration / 60, 20)
            readiness -= max(avg_fatigue - 5, 0) * 7
            readiness -= max(7 - avg_sleep, 0) * 6
            readiness -= min(injury_days, 7) * 5
            score = max(0.0, min(100.0, readiness))
            output = {"score": round(score, 2), "label": "good" if score >= 70 else "low"}
        else:
            fatigue_prediction = avg_fatigue + max(avg_rpe - 6, 0) * 0.4
            fatigue_prediction -= max(avg_sleep - 7, 0) * 0.3
            fatigue_prediction += min(workout_count, 7) * 0.1
            score = max(1.0, min(10.0, fatigue_prediction))
            output = {"score": round(score, 2), "label": "forecast"}

        completeness = 0.5 + min(workout_count, 7) * 0.04 + min(7, injury_days + 1) * 0.02
        confidence_score = max(0.5, min(0.95, completeness))
        if payload.get("confidence_override") is not None:
            try:
                confidence_score = float(payload["confidence_override"])
                confidence_score = max(0.0, min(1.0, confidence_score))
            except (TypeError, ValueError):
                pass

        return output, round(confidence_score, 3)
