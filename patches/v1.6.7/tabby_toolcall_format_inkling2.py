import json
import re

from common.logger import xlogger
from endpoints.OAI.types.tools import ToolCall, Tool
from endpoints.OAI.utils.toolcall_formats.common import FormatSignature

"""
Inkling-2 - structural message format with JSON tool calls

A tool call is a model message named after the tool, with the
`<|content_invoke_tool_json|>` content type. The Inkling stream parser emits
each one on the tool channel as:

    __NAME__<|content_invoke_tool_json|>{"name":"__NAME__","args":{...}}<|end_message|>

The name inside the JSON body is authoritative; the header duplicates it.

This format requires the Inkling stream parser and is selected automatically
for Inkling-2 models; TOOLCALL_START/END are None since there are no tags for
TagStreamParser to scan for.
"""

TOOLCALL_START = None
TOOLCALL_END = None

DETECT = FormatSignature(
    template_markers=("<|content_invoke_tool_json|>", "<|message_model|>"),
    special_tokens=("<|message_model|>", "<|content_invoke_tool_json|>", "<|end_message|>"),
    architectures=("Inkling2",),
    structured=True,
)

_CALL = re.compile(r"([^<]*)<\|content_invoke_tool_json\|>(.*?)(?:<\|end_message\|>|$)", re.DOTALL)


def parse_toolcalls(text: str) -> list[ToolCall]:
    results = []
    for match in _CALL.finditer(text):
        header, body = match.group(1).strip(), match.group(2).strip()
        if not body:
            continue
        try:
            call = json.loads(body)
        except (json.JSONDecodeError, ValueError):
            xlogger.warning("inkling2: Tool message body is not valid JSON", {"raw_text": body})
            continue
        if not isinstance(call, dict):
            continue
        name = call.get("name") or header
        args = call.get("args", call.get("arguments", {}))
        if not name:
            continue
        results.append(
            ToolCall(function=Tool(name=name, arguments=json.dumps(args, ensure_ascii=False)))
        )

    xlogger.debug(
        f"inkling2: Parsed {len(results)} tool calls",
        {"raw_text": text, "results": results},
    )
    return results
