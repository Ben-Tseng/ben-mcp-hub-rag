"""LLM generation via OpenAI, grounded in retrieved documents.
Uses OPENAI_API_KEY from environment only. Never hard-code or commit a key.
Falls back to extractive answer in rag_service when no key is set.
"""
import os


def generate_answer(question: str, docs: list[str], sources: list[str]) -> str | None:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI
    except ImportError:
        return None

    client = OpenAI(api_key=api_key)
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    context = "\n\n---\n\n".join(docs)
    prompt = f"""你是一个加拿大税务顾问助手，只根据下面提供的文档回答。
规则：
- 只根据文档回答，不要编造数字。数字要和文档完全一致，带 $ 和逗号。
- 必须带引用来源，例如 [来源：northstar-rrsp-tfsa-guide.md]。
- 如果文档里没有答案，就说“文档中没有找到相关信息”。
- 回答语言跟随问题语言：英文问题用英文回答，中文问题用中文回答。简洁，先给结论再给依据。
- 这不是个人税务建议，必要时提醒以 CRA 为准。

文档：
{context}

问题：{question}

答案："""
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    text = resp.choices[0].message.content.strip()
    if "[来源" not in text and sources:
        text += f" [来源：{', '.join(sorted(set(sources)))}]"
    return text
