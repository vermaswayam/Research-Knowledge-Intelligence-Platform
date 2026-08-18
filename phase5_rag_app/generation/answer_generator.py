# Build a RAG prompt from retrieved chunks, call Groq, return answer + citations.

import os
import re

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

DEFAULT_MODEL = "llama-3.1-8b-instant"


def generate_answer(prompt, model=DEFAULT_MODEL):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY not set. Copy .env.example to .env and add your key."
        )

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=800,
    )
    return response.choices[0].message.content.strip()


def build_prompt(query, chunks):
    context_lines = []
    for i, chunk in enumerate(chunks, start=1):
        context_lines.append(
            f"[{i}] (source: {chunk['source']}, page {chunk['page']})\n{chunk['text']}"
        )

    context = "\n\n".join(context_lines)
    return (
        "You are a research assistant. Answer the question using ONLY the passages "
        "below. Cite sources inline like [1] or [2]. If the passages do not contain "
        "enough information, say you do not know.\n\n"
        f"Passages:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )


def extract_citations(answer, chunks):
    cited_nums = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    citations = []

    for num in sorted(cited_nums):
        if 1 <= num <= len(chunks):
            chunk = chunks[num - 1]
            citations.append(
                {
                    "ref": num,
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "text": chunk["text"][:200] + "...",
                }
            )

    return citations


def ask_question(query, chunks):
    if not chunks:
        return {
            "answer": "No documents in the knowledge base yet. Upload PDFs first.",
            "citations": [],
            "chunks_used": [],
        }

    prompt = build_prompt(query, chunks)
    answer = generate_answer(prompt)
    citations = extract_citations(answer, chunks)

    if not citations:
        citations = [
            {
                "ref": i + 1,
                "source": c["source"],
                "page": c["page"],
                "text": c["text"][:200] + "...",
            }
            for i, c in enumerate(chunks)
        ]

    return {
        "answer": answer,
        "citations": citations,
        "chunks_used": chunks,
    }
