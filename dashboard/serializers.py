from rest_framework import serializers

from .models import (
    Athlete,
    DailyHealth,
    Goal,
    InferenceJob,
    ModelArtifact,
    Prediction,
    WorkoutSession,
)


class AthleteSerializer(serializers.ModelSerializer):
    class Meta:
        model = Athlete
        fields = "__all__"


class WorkoutSessionSerializer(serializers.ModelSerializer):
    class Meta:
        model = WorkoutSession
        fields = "__all__"


class DailyHealthSerializer(serializers.ModelSerializer):
    class Meta:
        model = DailyHealth
        fields = "__all__"


class GoalSerializer(serializers.ModelSerializer):
    class Meta:
        model = Goal
        fields = "__all__"

    def validate(self, attrs):
        metric_type = attrs.get("metric_type")
        target_value = attrs.get("target_value")

        if metric_type is None or target_value is None:
            return attrs

        numeric_target = float(target_value)
        if metric_type == Goal.MetricType.WEIGHT_KG and not (20 <= numeric_target <= 500):
            raise serializers.ValidationError(
                {"target_value": "Weight goal must be between 20 and 500 kg."}
            )
        if metric_type == Goal.MetricType.AVG_SLEEP_HOURS_7D and not (
            0 <= numeric_target <= 24
        ):
            raise serializers.ValidationError(
                {"target_value": "Sleep goal must be between 0 and 24 hours."}
            )
        if metric_type == Goal.MetricType.AVG_FATIGUE_7D and not (1 <= numeric_target <= 10):
            raise serializers.ValidationError(
                {"target_value": "Fatigue goal must be between 1 and 10."}
            )

        return attrs


class ModelArtifactSerializer(serializers.ModelSerializer):
    class Meta:
        model = ModelArtifact
        fields = "__all__"


class PredictionSerializer(serializers.ModelSerializer):
    class Meta:
        model = Prediction
        fields = "__all__"


class InferenceJobSerializer(serializers.ModelSerializer):
    class Meta:
        model = InferenceJob
        fields = "__all__"


class InferenceRunSerializer(serializers.Serializer):
    athlete_id = serializers.IntegerField()
    target_name = serializers.CharField(max_length=120)
    model_artifact_id = serializers.IntegerField(required=False)
    payload = serializers.JSONField(required=False)
