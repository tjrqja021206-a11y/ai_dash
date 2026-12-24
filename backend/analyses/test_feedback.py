"""모델 버전 기록과 실제 동작 확인(피드백) 시험"""

import csv
import io

from django.contrib.auth.models import User
from django.test import TestCase
from rest_framework.test import APIClient

from .models import AnalysisJob, PersonPrediction
from .page_views import frequent_mistakes, model_quality
from .tasks import _save_result
from .tests import FAKE_RESULT


class FeedbackTests(TestCase):
    def setUp(self):
        self.alice = User.objects.create_user("alice", password="pw-alice-123")
        self.bob = User.objects.create_user("bob", password="pw-bob-123")
        self.client = APIClient()
        self.client.force_authenticate(self.alice)
        self.job = self.make_job("v2", [("A003", "A003"), ("A007", "")])

    def make_job(self, version, people):
        job = AnalysisJob.objects.create(
            user=self.alice, input_type="UPLOAD", status="SUCCESS", model_version=version
        )
        for number, (predicted, actual) in enumerate(people, 1):
            PersonPrediction.objects.create(
                job=job, track_id=number, action_id=predicted, action_label="x", confidence=0.9,
                feedback_action=actual,
            )
        return job

    def send(self, value, track_id=2):
        return self.client.patch(
            f"/api/v1/analyses/{self.job.pk}/people/{track_id}/feedback/",
            {"feedback_action": value}, format="json",
        )

    def test_saved_and_cancelled(self):
        self.assertEqual(self.send("A008").data["feedback_action"], "A008")
        person = self.job.predictions.get(track_id=2)
        self.assertEqual(person.action_id, "A007")  # 예측 자체는 바뀌지 않음
        self.assertIsNotNone(person.feedback_at)
        self.assertEqual(self.send("").status_code, 200)
        person.refresh_from_db()
        self.assertEqual((person.feedback_action, person.feedback_at), ("", None))

    def test_action_outside_the_list(self):
        self.assertEqual(self.send("NONE").status_code, 200)

    def test_bad_values_rejected(self):
        self.assertEqual(self.send("A099").status_code, 400)
        self.assertEqual(self.send("A001", track_id=99).status_code, 404)
        empty = self.client.patch(f"/api/v1/analyses/{self.job.pk}/people/2/feedback/", {}, format="json")
        self.assertEqual(empty.status_code, 400)

    def test_other_user_cannot_write(self):
        self.client.force_authenticate(self.bob)
        self.assertEqual(self.send("A008").status_code, 404)
        self.assertEqual(self.job.predictions.get(track_id=2).feedback_action, "")

    def test_accuracy_counts_only_checked_people(self):
        self.make_job("v1", [("A001", "A002"), ("A001", "A001"), ("A001", "NONE"), ("A001", "")])
        rows = {row["version"]: row for row in model_quality()}
        self.assertEqual((rows["v1"]["checked"], rows["v1"]["correct"], rows["v1"]["accuracy_pct"]), (3, 1, 33))
        self.assertEqual((rows["v2"]["checked"], rows["v2"]["accuracy_pct"]), (1, 100))

    def test_unknown_action_is_correct_only_when_not_listed(self):
        """'17개에 없는 동작'이라고 답한 사람은 실제로도 없던 경우에만 맞은 것으로 셈"""
        job = self.make_job("v3", [("A014", "NONE"), ("A014", "A014")])
        job.predictions.update(is_uncertain=True, uncertain_reason="unknown_action")
        row = {row["version"]: row for row in model_quality()}["v3"]
        self.assertEqual((row["checked"], row["correct"]), (2, 1))

    def test_dashboard_shows_versions(self):
        staff = User.objects.create_user("boss", password="pw-boss-123", is_staff=True)
        self.client.force_login(staff)
        self.job.predictions.filter(track_id=2).update(uncertain_reason="unknown_action")
        page = self.client.get("/dashboard/")
        self.assertContains(page, "v2")
        actions = page.context["chart_data"]["actions"]
        counts = dict(zip(actions["labels"], actions["values"]))
        self.assertEqual((counts["A003 앞차기"], counts["A007 바닥에 앉기"], counts["17개에 없는 동작"]), (1, 0, 1))

    def test_frequent_mistakes_are_counted_in_order(self):
        self.make_job("v2", [("A001", "NONE"), ("A001", "NONE"), ("A005", "A004"), ("A005", "A005"), ("A005", "")])
        self.assertEqual(
            [(row["predicted"], row["actual"], row["count"]) for row in frequent_mistakes()],
            [("키오스크 두드리기", "17개에 없는 동작", 2), ("밀치기", "잡고 흔들기", 1)],
        )

    def test_confirmed_results_can_be_downloaded_by_staff_only(self):
        self.assertEqual(self.send("NONE").status_code, 200)
        self.job.predictions.filter(track_id=2).update(uncertain_reason="unknown_action")
        self.make_job("v3", [("A001", "")])                      # 확인하지 않은 결과는 넣지 않음
        self.client.force_login(self.alice)
        self.assertEqual(self.client.get("/dashboard/feedback.csv").status_code, 302)

        self.client.force_login(User.objects.create_user("boss", password="pw-boss-123", is_staff=True))
        response = self.client.get("/dashboard/feedback.csv")
        text = response.content.decode("utf-8-sig")
        rows = list(csv.DictReader(io.StringIO(text)))
        self.assertEqual([(r["predicted"], r["actual"], r["correct"]) for r in rows],
                         [("A003", "A003", "1"), ("NONE", "NONE", "1")])
        self.assertNotIn("alice", text)

    def test_model_version_is_saved_with_result(self):
        job = AnalysisJob.objects.create(user=self.alice, input_type="UPLOAD", status="STARTED")
        first = {**FAKE_RESULT["predictions"][0], "is_uncertain": True, "uncertain_reason": "unknown_action"}
        second = {**FAKE_RESULT["predictions"][1], "is_uncertain": False, "uncertain_reason": None}
        _save_result(job, {**FAKE_RESULT, "model_version": "hybrid-test", "predictions": [first, second]})
        self.assertEqual(job.model_version, "hybrid-test")
        self.assertEqual([p.uncertain_reason for p in job.predictions.all()], ["unknown_action", ""])
