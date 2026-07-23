import os

from langchain_google_vertexai import ChatVertexAI, VertexAIEmbeddings
from langchain_postgres.vectorstores import PGVector

_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "pipefinder")
_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "global")
_API_ENDPOINT = os.getenv("VERTEX_API_ENDPOINT", "aiplatform.googleapis.com")

_CHAT_MODEL = os.getenv("VERTEX_CHAT_MODEL", "gemini-3.6-flash")

_EMBED_MODEL = os.getenv("VERTEX_EMBED_MODEL", "text-embedding-004")
_EMBED_LOCATION = os.getenv("VERTEX_EMBED_LOCATION", "us-central1")


def get_LLM():
    return ChatVertexAI(
        model_name=_CHAT_MODEL,
        project=_PROJECT,
        location=_LOCATION,
        api_endpoint=_API_ENDPOINT,
        temperature=0,
    )


def get_structured_LLM():
    return ChatVertexAI(
        model_name=_CHAT_MODEL,
        project=_PROJECT,
        location=_LOCATION,
        api_endpoint=_API_ENDPOINT,
        temperature=0,
    ).with_structured_output(schema=None, method="json_mode")


def get_embeddings():
    return VertexAIEmbeddings(
        model_name=_EMBED_MODEL,
        project=_PROJECT,
        location=_EMBED_LOCATION,
    )


def getVectorStore(PGCollection=None):
    if PGCollection is None:
        PGCollection = os.environ["PGCollection"]

    return PGVector(
        embeddings=get_embeddings(),
        collection_name=PGCollection,
        connection=os.environ["PGConnection"],
        use_jsonb=True,
    )
