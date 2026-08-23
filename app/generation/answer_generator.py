# Build a RAG prompt from retrieved chunks, call Groq, return answer + citations.

import os
import re

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

DEFAULT_MODEL = "openai/gpt-oss-20b"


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


def combine_answers(question, doc_answer, web_answer):
    prompt = (
        "Combine the two answers below into one clear response.\n"
        "Keep facts from documents and web separate when useful "
        "(e.g. 'From your resume...' vs 'About the company...').\n"
        "Do not drop web facts — include company details from the web section.\n\n"
        f"Question: {question}\n\n"
        f"From uploaded documents:\n{doc_answer}\n\n"
        f"From web search:\n{web_answer}\n\n"
        "Combined answer:"
    )
    return generate_answer(prompt)


def web_search_query(question, doc_answer):
    prompt = (
        "Write ONE short web search query to find PUBLIC information about a company, "
        "organization, or topic mentioned below. Focus on external facts, not resume details.\n"
        "Reply with ONLY the search query.\n\n"
        f"Question: {question}\n"
        f"From documents: {doc_answer}\n\n"
        "Search query:"
    )
    return generate_answer(prompt).strip().strip('"')


def answer_from_web(question, web_json):
    import json

    data = json.loads(web_json)
    results = data.get("results", [])
    if not results:
        msg = data.get("message") or data.get("error") or "No web results found."
        return f"Could not find public web information. ({msg})"

    snippets = "\n\n".join(
        f"[{i}] {r['title']}\n{r['snippet']}\nURL: {r['url']}"
        for i, r in enumerate(results, start=1)
    )
    prompt = (
        "Answer the question using ONLY the web search results below.\n"
        "Do NOT repeat resume or document facts. Focus on public company/organization info.\n"
        "Cite sources inline like [1], [2].\n\n"
        f"Question: {question}\n\n"
        f"Web results:\n{snippets}\n\n"
        "Answer:"
    )
    return generate_answer(prompt)


def ask_direct(query):
    prompt = (
        "You are a helpful research assistant. Answer the question clearly and concisely.\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )
    return {
        "answer": generate_answer(prompt),
        "citations": [],
        "chunks_used": [],
        "mode": "direct",
    }


def ask_question(query, chunks):
    if not chunks:
        return ask_direct(query)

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
