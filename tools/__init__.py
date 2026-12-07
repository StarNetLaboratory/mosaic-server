"""Tool families. Bulk inputs are never logged by MOSAIC."""
import logging

# SDK validation exceptions may render supplied values; keep those diagnostics
# out of stderr logs. Actionable tool errors still return to the calling client.
logging.getLogger("mcp.server.fastmcp").setLevel(logging.CRITICAL)
