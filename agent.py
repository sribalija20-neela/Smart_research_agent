import os
import time
from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "llama-3.3-70b-versatile"

def search_knowledge(question):
    print(f"   Searching: {question}")
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "Answer the question clearly in 2-3 sentences."},
            {"role": "user", "content": question}
        ],
        max_tokens=150
    )
    return response.choices[0].message.content

def step_plan(topic):
    print("\n[STEP 1] PLANNING...")
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "Generate exactly 4 sub-questions about the topic. Return ONLY a numbered list."},
            {"role": "user", "content": f"Topic: {topic}"}
        ],
        max_tokens=200
    )
    raw = response.choices[0].message.content
    questions = []
    for line in raw.strip().split("\n"):
        line = line.strip()
        if line and line[0].isdigit():
            q = line.split(".", 1)[-1].strip()
            questions.append(q)
    print(f"   Generated {len(questions)} sub-questions")
    return questions

def step_act(questions):
    print("\n[STEP 2] ACTING...")
    results = {}
    for i, question in enumerate(questions, 1):
        print(f"   [{i}/{len(questions)}]", end="")
        answer = search_knowledge(question)
        results[question] = answer
        time.sleep(0.3)
    print("   All questions answered")
    return results

def step_reflect(topic, results):
    print("\n[STEP 3] REFLECTING...")
    gathered_info = "\n".join([f"Q: {q}\nA: {a}" for q, a in results.items()])
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "Reply with COMPLETE or INCOMPLETE and a brief reason."},
            {"role": "user", "content": f"Topic: {topic}\n\n{gathered_info}"}
        ],
        max_tokens=100
    )
    reflection = response.choices[0].message.content
    print(f"   {reflection}")
    return reflection

def step_respond(topic, results, reflection):
    print("\n[STEP 4] GENERATING REPORT...")
    gathered_info = "\n".join([f"Q: {q}\nA: {a}" for q, a in results.items()])
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "Write a well-structured research report with headings."},
            {"role": "user", "content": f"Topic: {topic}\n\nFindings:\n{gathered_info}\n\nWrite the report:"}
        ],
        max_tokens=500
    )
    return response.choices[0].message.content

def run_agent():
    print("=" * 50)
    print("   SMART RESEARCH AGENT (Groq - Free)")
    print("=" * 50)
    print("Type 'quit' to exit.\n")
    while True:
        topic = input("Enter a research topic: ").strip()
        if topic.lower() == "quit":
            print("Goodbye!")
            break
        if not topic:
            continue
        print(f"\nStarting research on: {topic}")
        print("-" * 50)
        try:
            questions  = step_plan(topic)
            results    = step_act(questions)
            reflection = step_reflect(topic, results)
            report     = step_respond(topic, results, reflection)
            print("\n" + "=" * 50)
            print("FINAL RESEARCH REPORT")
            print("=" * 50)
            print(report)
            print("=" * 50 + "\n")
        except Exception as e:
            print(f"\nError: {e}\n")

if __name__ == "__main__":
    run_agent()
