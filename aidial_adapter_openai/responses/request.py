from typing import assert_never

from openai.types.responses import (
    ResponseFormatTextConfigParam,
    ResponseFormatTextJSONSchemaConfigParam,
)

from aidial_adapter_openai.utils.validation import RequestValue


def convert_response_format(
    response_format: RequestValue,
) -> ResponseFormatTextConfigParam:
    response_format_type = response_format["type"].to_literal(
        "text", "json_object", "json_schema"
    )
    match response_format_type:
        case "text":
            return response_format.unwrap()
        case "json_object":
            return response_format.unwrap()
        case "json_schema":
            json_schema = response_format["json_schema"].unwrap_dict()

            ret = ResponseFormatTextJSONSchemaConfigParam(
                type="json_schema",
                name="json_schema_name",  # invented name since response_format doesn't provide one
                schema=json_schema.get("schema"),  # type: ignore
                strict=json_schema.get("strict"),
            )

            if desc := json_schema.get("description"):
                ret["description"] = desc

            return ret
        case _:
            assert_never(response_format_type)
