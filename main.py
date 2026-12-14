"""Runs the five assessment questions through answer() and saves the results."""

import json
import textwrap

from config import GROQ_API_KEY, GROQ_MODEL
from rag import answer, retrieve

QUESTIONS = [
    "According to the Saptanga theory section of the provided text, what are the seven constituent limbs (Prakritis) of a sovereign state?",
    "In which year was the Battle of Plassey fought between the British East India Company and the Nawab of Bengal?",
    "How many categories of envoys (Dutas) are identified in the text according to their level of authority, and what are their designations?",
    "What metaphor does Chapter 2 of the provided text use to explain how a person of steady wisdom (Sthitaprajna) withdraws their senses from sense objects?",
    "Which political coalition won the 2024 Indian General Election?",
]


def main():
    mode = f"LLM ({GROQ_MODEL}, grounded on retrieved chunks)" if GROQ_API_KEY else "extractive (answer = retrieved PDF text, no LLM)"
    print(f"Answer mode: {mode}\n")
    results = []
    for n, question in enumerate(QUESTIONS, start=1):
        top = retrieve(question)[0]
        result = answer(question)
        results.append({"id": f"Q{n}", "question": question, **result, "top_similarity": top["similarity"]})
        print("=" * 90)
        print(textwrap.fill(f"Q{n}. {question}", 90))
        print(f"  closest chunk: {top['id']} (similarity {top['similarity']})")
        print(textwrap.fill(f"  ANSWER: {result['answer']}", 90, subsequent_indent="          "))
        print(f"  SOURCES: {result['sources']}")
    print("=" * 90)
    with open("outputs.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("Saved outputs.json")


if __name__ == "__main__":
    main()
