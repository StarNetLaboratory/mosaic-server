# Local stdio MCP clients

After installing the public source or approved wheel pair and configuring a trusted
flagship registry, use the installed environment's Python executable. Generic config:

```json
{"mcpServers":{"mosaic":{"command":"/path/to/cpu-env/bin/python","args":["-m","mcp_server","--transport","stdio"],"env":{"MOSAIC_REGISTRY_PATH":"/path/to/models.json","MCP_OUTPUT_ROOT":"/path/to/private/artifacts","MOSAIC_INPUT_ROOT":"/path/to/inputs","MOSAIC_CPU_REPRODUCIBILITY":"1","MKL_CBWR":"AVX2"}}}}
```

The last two environment entries explicitly enable the optional recipe; omit both
for default dispatch. Discover models, describe metadata, load a scientific skill,
then compute. Read artifacts locally with allow_pickle=False, preserving numerical
flags and scientific/runtime warnings. Never interpret the research preview as
calibrated quantitative observational inference. Client configuration field names
vary; use the client's own documented stdio server settings. No working local client
configuration is modified by these examples.
