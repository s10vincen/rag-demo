# MCP gateway

The MCP gateway is being added to the existing FastAPI RAG application. The intended tools are ask_knowledge_base, search_knowledge_base, and knowledge_base_status. Protect the endpoint with a bearer token and configure the transport Host allowlist. The current ChromaDB local persistent directory is not durable on serverless ephemeral storage.
