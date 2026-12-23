"""영상 접근 권한과 구간 재생 시험

예전에는 /media/ 주소만 알면 누구나 남의 영상을 볼 수 있었습니다. 다시 열리지 않게 지킵니다.
"""

import shutil
import tempfile

from django.contrib.auth.models import User
from django.core.files.base import ContentFile
from django.test import TestCase, override_settings

from .media_views import parse_range
from .models import AnalysisJob

MEDIA = tempfile.mkdtemp()
BODY = bytes(range(256)) * 40  # 10,240바이트


@override_settings(MEDIA_ROOT=MEDIA)
class ProtectedVideoTests(TestCase):
    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        shutil.rmtree(MEDIA, ignore_errors=True)

    def setUp(self):
        self.owner = User.objects.create_user("owner", password="pw-owner-123")
        self.other = User.objects.create_user("other", password="pw-other-123")
        self.staff = User.objects.create_user("staff", password="pw-staff-123", is_staff=True)
        self.job = AnalysisJob.objects.create(user=self.owner, input_type="UPLOAD")
        self.job.video.save("walk.mp4", ContentFile(BODY))
        self.job.overlay_video.save("overlay.mp4", ContentFile(BODY))
        self.urls = [f"/api/v1/analyses/{self.job.pk}/{kind}/" for kind in ("video", "overlay")]

    def test_anonymous_and_other_users_are_blocked(self):
        for url in self.urls:
            self.client.logout()
            self.assertEqual(self.client.get(url).status_code, 403)
            self.client.force_login(self.other)
            self.assertEqual(self.client.get(url).status_code, 404)  # 있다는 사실도 알리지 않음

    def test_owner_and_staff_can_watch(self):
        for user in (self.owner, self.staff):
            self.client.force_login(user)
            for url in self.urls:
                response = self.client.get(url)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.getvalue(), BODY)
                self.assertEqual(response["Content-Type"], "video/mp4")
                self.assertIn("private", response["Cache-Control"])

    def test_old_public_address_is_gone(self):
        self.client.force_login(self.owner)
        self.assertEqual(self.client.get(self.job.video.url).status_code, 404)

    def test_seek_returns_only_the_requested_part(self):
        self.client.force_login(self.owner)
        response = self.client.get(self.urls[0], headers={"Range": "bytes=100-299"})
        self.assertEqual(response.status_code, 206)
        self.assertEqual(response.getvalue(), BODY[100:300])
        self.assertEqual(response["Content-Range"], f"bytes 100-299/{len(BODY)}")
        self.assertEqual(response["Content-Length"], "200")

    def test_impossible_range_is_rejected(self):
        self.client.force_login(self.owner)
        response = self.client.get(self.urls[0], headers={"Range": f"bytes={len(BODY)}-"})
        self.assertEqual(response.status_code, 416)

    def test_missing_file_is_404_not_500(self):
        self.job.video.storage.delete(self.job.video.name)
        self.client.force_login(self.owner)
        self.assertEqual(self.client.get(self.urls[0]).status_code, 404)

    def test_range_formats(self):
        for header, expected in {
            "bytes=0-": (0, 999), "bytes=900-5000": (900, 999), "bytes=-100": (900, 999),
            "bytes=-5000": (0, 999), "bytes=-": None, "bytes=5-2": None, "items=0-1": None,
            "bytes=0-1,5-6": None, "bytes=1000-": None,
        }.items():
            with self.subTest(header):
                self.assertEqual(parse_range(header, 1000), expected)


class HealthTests(TestCase):
    def test_healthz_needs_no_login(self):
        self.assertEqual(self.client.get("/healthz").json(), {"status": "ok", "db": True})
