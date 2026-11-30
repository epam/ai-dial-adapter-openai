import base64
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any

import jmespath
from aidial_sdk.chat_completion.request import Attachment

from aidial_adapter_openai.dial_api.resource import URLResource
from aidial_adapter_openai.dial_api.storage import FileStorage


async def create_dial_attachment(
    *,
    file_storage: FileStorage | None,
    upload_dir: str,
    title: str,
    content_type: str,
    data: str | bytes,
) -> Attachment:
    if file_storage:
        metadata = await file_storage.upload_file(
            upload_dir, data, content_type
        )
        url = metadata.url
        data_b64 = None
    else:
        url = None
        data_b64 = (
            base64.b64encode(data).decode("utf-8")
            if isinstance(data, bytes)
            else data
        )

    return Attachment(title=title, type=content_type, url=url, data=data_b64)


async def _download_url_field(
    file_storage: FileStorage, obj: dict, field: str
) -> str | None:
    if not (url := obj.get(field)) or not isinstance(url, str):
        return None

    if not file_storage.is_dial_url(url):
        return None

    dial_resource = URLResource(url=url, entity_name=field)
    resource = await dial_resource.download(file_storage)
    return resource.to_data_url()


@cache
def _compile_jmespath(path: str) -> jmespath.parser.ParsedResult:
    return jmespath.compile(path)


@dataclass
class AttachmentRule:
    path: str
    src_field: str
    dst_field: str | None = None

    async def apply(self, file_storage: FileStorage, request: Any) -> bool:
        request_modified = False

        for obj in _compile_jmespath(self.path).search(request) or []:
            if not isinstance(obj, dict):
                continue

            if data_url := await _download_url_field(
                file_storage, obj, self.src_field
            ):
                if self.dst_field is None:
                    obj[self.src_field] = data_url
                else:
                    obj.pop(self.src_field, None)
                    obj[self.dst_field] = data_url
                request_modified = True

        return request_modified


async def download_dial_urls_in_request(
    file_storage: FileStorage | None,
    request: Any,
    rules: Sequence[AttachmentRule],
) -> bool:
    if file_storage is None:
        return False

    request_modified = False
    for rule in rules:
        request_modified |= await rule.apply(file_storage, request)

    return request_modified
