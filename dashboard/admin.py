from django.contrib import admin

from .models import (
    Athlete,
    DailyHealth,
    Goal,
    InferenceJob,
    ModelArtifact,
    Prediction,
    WorkoutSession,
)


@admin.register(Athlete)
class AthleteAdmin(admin.ModelAdmin):
    list_display = ("name", "age", "height_cm", "weight_kg", "created_at")
    search_fields = ("name",)
    ordering = ("name",)


@admin.register(WorkoutSession)
class WorkoutSessionAdmin(admin.ModelAdmin):
    list_display = (
        "athlete",
        "effort_type",
        "duration_minutes",
        "intensity_rpe",
        "calories",
        "date",
    )
    list_filter = ("effort_type", "intensity_rpe", "date")
    search_fields = ("athlete__name",)
    autocomplete_fields = ("athlete",)
    date_hierarchy = "date"


@admin.register(DailyHealth)
class DailyHealthAdmin(admin.ModelAdmin):
    list_display = ("athlete", "date", "sleep_hours", "fatigue_level", "injury_status")
    list_filter = ("injury_status", "fatigue_level", "date")
    search_fields = ("athlete__name",)
    autocomplete_fields = ("athlete",)
    date_hierarchy = "date"


@admin.register(Goal)
class GoalAdmin(admin.ModelAdmin):
    list_display = ("athlete", "metric_type", "description", "target_value", "deadline")
    list_filter = ("metric_type", "deadline")
    search_fields = ("athlete__name", "description", "metric_type")
    autocomplete_fields = ("athlete",)
    date_hierarchy = "deadline"


@admin.register(ModelArtifact)
class ModelArtifactAdmin(admin.ModelAdmin):
    list_display = ("name", "version", "is_active", "created_at")
    list_filter = ("is_active", "name")
    search_fields = ("name", "version", "storage_path")


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ("athlete", "target_name", "confidence_score", "created_at")
    list_filter = ("target_name", "created_at")
    search_fields = ("athlete__name", "target_name")
    autocomplete_fields = ("athlete", "model_artifact")
    date_hierarchy = "created_at"


@admin.register(InferenceJob)
class InferenceJobAdmin(admin.ModelAdmin):
    list_display = ("athlete", "status", "model_artifact", "created_at")
    list_filter = ("status", "created_at")
    search_fields = ("athlete__name", "error_message")
    autocomplete_fields = ("athlete", "model_artifact", "result_prediction")
    date_hierarchy = "created_at"
