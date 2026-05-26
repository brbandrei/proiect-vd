from django.urls import include, path
from rest_framework.routers import DefaultRouter

from .views import (
    AthleteViewSet,
    DailyHealthViewSet,
    GoalViewSet,
    InferenceJobViewSet,
    ModelArtifactViewSet,
    PredictionViewSet,
    WorkoutSessionViewSet,
)

router = DefaultRouter()
router.register(r"athletes", AthleteViewSet, basename="athlete")
router.register(r"workouts", WorkoutSessionViewSet, basename="workout")
router.register(r"health", DailyHealthViewSet, basename="daily-health")
router.register(r"goals", GoalViewSet, basename="goal")
router.register(r"model-artifacts", ModelArtifactViewSet, basename="model-artifact")
router.register(r"predictions", PredictionViewSet, basename="prediction")
router.register(r"inference-jobs", InferenceJobViewSet, basename="inference-job")

urlpatterns = [
    path("", include(router.urls)),
]
