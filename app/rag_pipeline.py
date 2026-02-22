"""
Activity 6 - Neighborhood Knowledge Base: Self-Contained RAG Pipeline Wrapper
Retrieve documents and generate grounded answers.

This module provides a self-contained RAG pipeline that retrieves documents
from Azure AI Search and generates grounded answers using Azure OpenAI.
Students do NOT need to modify this file.
"""
import json
import os
import re

from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# Lazy client initialization
# ---------------------------------------------------------------------------
_search_client = None
_chat_client = None


def _get_search_client(index_name: str):
    """Lazy-initialize the Azure AI Search client.

    Args:
        index_name: Name of the search index to query.

    Returns:
        SearchClient instance.
    """
    global _search_client
    if _search_client is None:
        from azure.search.documents import SearchClient
        from azure.core.credentials import AzureKeyCredential

        _search_client = SearchClient(
            endpoint=os.environ["AZURE_AI_SEARCH_ENDPOINT"],
            index_name=index_name,
            credential=AzureKeyCredential(os.environ["AZURE_AI_SEARCH_KEY"]),
        )
    return _search_client


def _get_chat_client():
    """Lazy-initialize the Azure OpenAI chat client.

    Returns:
        ChatCompletionsClient instance.
    """
    global _chat_client
    if _chat_client is None:
        from azure.ai.inference import ChatCompletionsClient
        from azure.core.credentials import AzureKeyCredential

        _chat_client = ChatCompletionsClient(
            endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            credential=AzureKeyCredential(os.environ["AZURE_OPENAI_API_KEY"]),
        )
    return _chat_client


# ---------------------------------------------------------------------------
# PROVIDED: Retrieve and answer pipeline
# ---------------------------------------------------------------------------
GROUNDING_SYSTEM_PROMPT = """You are a Memphis city services assistant. Answer questions
using ONLY the provided source documents. For each claim in your answer,
include a citation like [source_1], [source_2], etc.

If the source documents do not contain enough information to answer the
question, say "I don't have enough information to answer this question"
and do NOT make up an answer.

Source documents:
{sources}
"""


def retrieve_and_answer(question: str, index_name: str) -> dict:
    """Execute the full RAG pipeline: retrieve, then generate a grounded answer.

    1. Perform hybrid search (text + vector) against Azure AI Search
    2. Format retrieved chunks as numbered sources
    3. Generate a grounded answer with citation tags
    4. Parse citations from the answer

    Args:
        question: The user's question.
        index_name: Name of the Azure AI Search index.

    Returns:
        Dict with keys:
            - answer: str (the generated answer)
            - citations: list[str] (e.g., ["source_1", "source_2"])
            - is_refusal: bool (True if the model refused to answer)
            - source_texts: list[str] (the retrieved chunk texts)
            - available_sources: list[str] (source IDs like "source_1")
            - prompt_tokens: int
            - completion_tokens: int
    """
    from azure.ai.inference.models import SystemMessage, UserMessage

    # Step 1: Retrieve relevant chunks
    search_client = _get_search_client(index_name)
    results = search_client.search(
        search_text=question,
        top=5,
        select=["id", "chunk_text", "title", "source_type"],
    )

    source_texts = []
    available_sources = []
    sources_block = []
    for i, result in enumerate(results, 1):
        source_id = f"source_{i}"
        chunk_text = result.get("chunk_text", "")
        title = result.get("title", "Unknown")
        source_texts.append(chunk_text)
        available_sources.append(source_id)
        sources_block.append(f"[{source_id}] ({title}): {chunk_text}")

    # Step 2: Generate grounded answer
    system_msg = GROUNDING_SYSTEM_PROMPT.format(sources="\n\n".join(sources_block))

    chat_client = _get_chat_client()
    model = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")
    response = chat_client.complete(
        model=model,
        messages=[
            SystemMessage(content=system_msg),
            UserMessage(content=question),
        ],
        temperature=0.0,
        max_tokens=500,
    )

    answer = response.choices[0].message.content or ""
    prompt_tokens = response.usage.prompt_tokens if response.usage else 0
    completion_tokens = response.usage.completion_tokens if response.usage else 0

    # Step 3: Parse citations
    citation_pattern = re.compile(r'\[source_(\d+)\]')
    citations = list(set(
        f"source_{m.group(1)}" for m in citation_pattern.finditer(answer)
    ))

    # Step 4: Detect refusal
    refusal_phrases = [
        "i don't have enough information",
        "i cannot answer",
        "not enough information",
        "i'm unable to answer",
        "the provided sources do not",
    ]
    is_refusal = any(phrase in answer.lower() for phrase in refusal_phrases)

    return {
        "answer": answer,
        "citations": citations,
        "is_refusal": is_refusal,
        "source_texts": source_texts,
        "available_sources": available_sources,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }
