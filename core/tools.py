from typing import Optional
from google.genai import types
from mcp.types import CallToolResult, TextContent
from mcp_client import MCPClient


class ToolManager:
    @classmethod
    async def get_all_tools(cls, clients: dict[str, MCPClient]) -> list[types.Tool]:
        """Gets all tools from the provided clients as Gemini tool declarations."""
        declarations: list[types.FunctionDeclaration] = []
        for client in clients.values():
            tool_models = await client.list_tools()
            declarations.extend(
                types.FunctionDeclaration(
                    name=t.name,
                    description=t.description or "",
                    parameters_json_schema=t.inputSchema,
                )
                for t in tool_models
            )
        if not declarations:
            return []
        return [types.Tool(function_declarations=declarations)]

    @classmethod
    async def _find_client_with_tool(
        cls, clients: list[MCPClient], tool_name: str
    ) -> Optional[MCPClient]:
        """Finds the first client that has the specified tool."""
        for client in clients:
            tools = await client.list_tools()
            tool = next((t for t in tools if t.name == tool_name), None)
            if tool:
                return client
        return None

    @classmethod
    async def execute_tool_requests(
        cls,
        clients: dict[str, MCPClient],
        message: types.GenerateContentResponse,
    ) -> list[types.Part]:
        """Executes a list of tool requests against the provided clients."""
        tool_requests = message.function_calls or []
        tool_result_parts: list[types.Part] = []

        for tool_request in tool_requests:
            tool_name = tool_request.name
            tool_input = dict(tool_request.args or {})

            client = await cls._find_client_with_tool(
                list(clients.values()), tool_name
            )

            if not client:
                tool_result_parts.append(
                    types.Part.from_function_response(
                        name=tool_name,
                        response={"error": "Could not find that tool"},
                    )
                )
                continue

            try:
                tool_output: CallToolResult | None = await client.call_tool(
                    tool_name, tool_input
                )
                items = tool_output.content if tool_output else []
                content_list = [
                    item.text for item in items if isinstance(item, TextContent)
                ]
                is_error = bool(tool_output and tool_output.isError)
                payload = (
                    {"error": "\n".join(content_list)}
                    if is_error
                    else {"result": content_list}
                )
                tool_result_parts.append(
                    types.Part.from_function_response(
                        name=tool_name,
                        response=payload,
                    )
                )
            except Exception as e:
                error_message = f"Error executing tool '{tool_name}': {e}"
                print(error_message)
                tool_result_parts.append(
                    types.Part.from_function_response(
                        name=tool_name,
                        response={"error": error_message},
                    )
                )

        return tool_result_parts
