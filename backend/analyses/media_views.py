"""영상 파일을 권한을 확인한 뒤에만 내려줍니다.

예전에는 /media/ 주소를 아는 사람이면 로그인하지 않아도 영상을 볼 수 있었습니다.
특히 관절 영상은 이름이 overlay_job_1, overlay_job_2 …라 번호만 바꾸면 남의 영상이 열렸습니다.
이제 파일 주소를 공개하지 않고, 작업 주인(또는 관리자)인지 확인한 뒤 이 함수로 보냅니다.

브라우저의 <video>는 중간부터 재생할 때 "몇 바이트부터 달라"(Range)고 요청하므로 그 형식도 지원합니다.
"""

import mimetypes
import re

from django.http import FileResponse, Http404, HttpResponse, StreamingHttpResponse

RANGE = re.compile(r"^bytes=(\d*)-(\d*)$")
CHUNK = 256 * 1024


def _read(file, start: int, length: int):
    """start부터 length바이트를 조금씩 읽어 보냅니다 (영상 전체를 메모리에 올리지 않음)."""
    with file:
        file.seek(start)
        while length > 0:
            chunk = file.read(min(CHUNK, length))
            if not chunk:
                return
            length -= len(chunk)
            yield chunk


def parse_range(header: str, size: int) -> tuple[int, int] | None:
    """Range 헤더 → (시작, 끝). 만족할 수 없는 범위면 None."""
    match = RANGE.match(header.strip())
    if not match or match.group() == "bytes=-":
        return None
    first, last = match.groups()
    if first == "":  # bytes=-500 → 마지막 500바이트
        start, end = max(0, size - int(last)), size - 1
    else:
        start = int(first)
        end = min(int(last), size - 1) if last else size - 1
    return (start, end) if start <= end and start < size else None


def protected_file(request, field) -> HttpResponse:
    if not field:
        raise Http404("영상이 없습니다.")
    try:
        file, size = field.open("rb"), field.size
    except FileNotFoundError as error:
        raise Http404("영상 파일이 삭제되었습니다.") from error

    content_type = mimetypes.guess_type(field.name)[0] or "application/octet-stream"
    header = request.headers.get("Range")
    if header is None:
        response = FileResponse(file, content_type=content_type)
    else:
        span = parse_range(header, size)
        if span is None:
            file.close()
            return HttpResponse(status=416, headers={"Content-Range": f"bytes */{size}"})
        start, end = span
        response = StreamingHttpResponse(
            _read(file, start, end - start + 1), status=206, content_type=content_type
        )
        response["Content-Length"] = str(end - start + 1)
        response["Content-Range"] = f"bytes {start}-{end}/{size}"
    response["Accept-Ranges"] = "bytes"
    # 공용 캐시에 남지 않게 하고, 브라우저가 내용을 보고 형식을 추측하지 못하게 함
    response["Cache-Control"] = "private, no-store"
    response["X-Content-Type-Options"] = "nosniff"
    return response
