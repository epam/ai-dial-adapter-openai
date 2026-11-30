from aidial_adapter_openai.utils.attachment_rules import AttachmentRule

RESPONSES_ATTACHMENT_RULES = [
    AttachmentRule(
        "input[?type == null || type == 'message'].content[] | [?type == 'input_image']",
        "image_url",
    ),
    AttachmentRule(
        "input[?type == null || type == 'message'].content[] | [?type == 'input_file']",
        "file_url",
        "file_data",
    ),
    AttachmentRule(
        "input[?type == 'custom_tool_call_output' || type == 'function_call_output'].output[] | [?type == 'input_image']",
        "image_url",
    ),
    AttachmentRule(
        "input[?type == 'custom_tool_call_output' || type == 'function_call_output'].output[] | [?type == 'input_file']",
        "file_url",
        "file_data",
    ),
]
