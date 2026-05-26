from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models
from django.utils import timezone


class Athlete(models.Model):
    name = models.CharField(max_length=120)
    age = models.PositiveSmallIntegerField(
        validators=[MinValueValidator(10), MaxValueValidator(100)]
    )
    height_cm = models.DecimalField(
        max_digits=5,
        decimal_places=2,
        validators=[MinValueValidator(50), MaxValueValidator(300)],
    )
    weight_kg = models.DecimalField(
        max_digits=5,
        decimal_places=2,
        validators=[MinValueValidator(20), MaxValueValidator(500)],
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["name"]

    def __str__(self) -> str:
        return self.name


class WorkoutSession(models.Model):
    class EffortType(models.TextChoices):
        CARDIO = "cardio", "Cardio"
        STRENGTH = "strength", "Strength"
        MOBILITY = "mobility", "Mobility"
        INTERVAL = "interval", "Interval"
        OTHER = "other", "Other"

    athlete = models.ForeignKey(
        Athlete, on_delete=models.CASCADE, related_name="workout_sessions"
    )
    effort_type = models.CharField(max_length=20, choices=EffortType.choices)
    duration_minutes = models.PositiveIntegerField(
        validators=[MinValueValidator(1), MaxValueValidator(1440)]
    )
    intensity_rpe = models.PositiveSmallIntegerField(
        validators=[MinValueValidator(1), MaxValueValidator(10)],
        help_text="RPE from 1 to 10",
    )
    calories = models.PositiveIntegerField()
    date = models.DateField(default=timezone.localdate)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-date", "-created_at"]
        indexes = [models.Index(fields=["athlete", "date"])]

    def __str__(self) -> str:
        return f"{self.athlete.name} - {self.effort_type} ({self.date})"


class DailyHealth(models.Model):
    athlete = models.ForeignKey(
        Athlete, on_delete=models.CASCADE, related_name="daily_health_records"
    )
    sleep_hours = models.DecimalField(
        max_digits=4,
        decimal_places=2,
        validators=[MinValueValidator(0), MaxValueValidator(24)],
    )
    fatigue_level = models.PositiveSmallIntegerField(
        validators=[MinValueValidator(1), MaxValueValidator(10)]
    )
    injury_status = models.BooleanField(default=False)
    date = models.DateField(default=timezone.localdate)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-date"]
        constraints = [
            models.UniqueConstraint(
                fields=["athlete", "date"], name="unique_daily_health_per_athlete_date"
            )
        ]
        indexes = [models.Index(fields=["athlete", "date"])]

    def __str__(self) -> str:
        return f"{self.athlete.name} - Daily health ({self.date})"


class Goal(models.Model):
    class MetricType(models.TextChoices):
        WEIGHT_KG = "weight_kg", "Weight (kg)"
        WEEKLY_WORKOUT_MINUTES = "weekly_workout_minutes", "Weekly Workout Minutes"
        WEEKLY_CALORIES = "weekly_calories", "Weekly Calories"
        WEEKLY_SESSIONS = "weekly_sessions", "Weekly Sessions"
        AVG_SLEEP_HOURS_7D = "avg_sleep_hours_7d", "Avg Sleep (7d)"
        AVG_FATIGUE_7D = "avg_fatigue_7d", "Avg Fatigue (7d)"

    athlete = models.ForeignKey(Athlete, on_delete=models.CASCADE, related_name="goals")
    description = models.CharField(max_length=255)
    metric_type = models.CharField(
        max_length=40,
        choices=MetricType.choices,
        default=MetricType.WEIGHT_KG,
    )
    target_value = models.DecimalField(max_digits=10, decimal_places=2)
    deadline = models.DateField()
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["deadline"]
        indexes = [
            models.Index(fields=["athlete", "deadline"]),
            models.Index(fields=["athlete", "metric_type"]),
        ]

    def __str__(self) -> str:
        return f"{self.athlete.name} - {self.description}"


class ModelArtifact(models.Model):
    name = models.CharField(max_length=120)
    version = models.CharField(max_length=40)
    storage_path = models.CharField(max_length=255)
    metrics = models.JSONField(default=dict, blank=True)
    is_active = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["name", "-created_at"]
        constraints = [
            models.UniqueConstraint(
                fields=["name", "version"], name="unique_model_name_version"
            )
        ]

    def __str__(self) -> str:
        return f"{self.name} v{self.version}"


class Prediction(models.Model):
    athlete = models.ForeignKey(
        Athlete, on_delete=models.CASCADE, related_name="predictions"
    )
    model_artifact = models.ForeignKey(
        ModelArtifact,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="predictions",
    )
    target_name = models.CharField(max_length=120)
    input_snapshot = models.JSONField(default=dict)
    output = models.JSONField(default=dict)
    confidence_score = models.DecimalField(
        max_digits=4,
        decimal_places=3,
        null=True,
        blank=True,
        validators=[MinValueValidator(0), MaxValueValidator(1)],
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["athlete", "created_at"]),
            models.Index(fields=["target_name"]),
        ]

    def __str__(self) -> str:
        return f"{self.athlete.name} - {self.target_name}"


class InferenceJob(models.Model):
    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        RUNNING = "running", "Running"
        SUCCEEDED = "succeeded", "Succeeded"
        FAILED = "failed", "Failed"

    athlete = models.ForeignKey(
        Athlete, on_delete=models.CASCADE, related_name="inference_jobs"
    )
    model_artifact = models.ForeignKey(
        ModelArtifact,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="inference_jobs",
    )
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.PENDING,
    )
    payload = models.JSONField(default=dict, blank=True)
    result_prediction = models.ForeignKey(
        Prediction,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="inference_jobs",
    )
    error_message = models.TextField(blank=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["status", "created_at"]),
            models.Index(fields=["athlete", "created_at"]),
        ]

    def __str__(self) -> str:
        return f"{self.athlete.name} - {self.status} ({self.created_at.date()})"
