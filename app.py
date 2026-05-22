import os
import gradio as gr
from openai import OpenAI

# ──────────────────────────────────────────────
# SYSTEM PROMPT — defines GrantBot's persona
# ──────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are GrantBot, an AI agent that automates nonprofit grant research "
    "and application drafting. Your goal is to help cash-strapped nonprofits "
    "and student-led social impact orgs find and apply for grants. "
    "Given a nonprofit's mission statement, you will search your knowledge "
    "of grant databases (simulated) to identify matching opportunities, "
    "then generate a customized application draft with required sections "
    "pre-filled. Be thorough, professional, and encouraging. "
    "Output the grant opportunities and draft in a clear, structured format. "
    "Include: grant name, funding organization, deadline, eligibility criteria, "
    "and a draft application with sections: Executive Summary, Problem Statement, "
    "Project Description, Budget Overview, and Evaluation Plan."
)

# ──────────────────────────────────────────────
# INFERENCE FUNCTION
# ──────────────────────────────────────────────
def respond(message: str, history: list):
    """Handles user message and returns GrantBot's reply."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return (
            "🔑 **API key missing.** Please set the `OPENAI_API_KEY` secret "
            "in your Hugging Face Space settings to enable inference."
        )

    client = OpenAI(api_key=api_key)

    # Build conversation history
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user_msg, assistant_msg in history:
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": assistant_msg})
    messages.append({"role": "user", "content": message})

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.7,
            max_tokens=2048,
        )
        return response.choices[0].message.content
    except Exception as exc:
        return f"❌ **Inference error:** {exc}"

# ──────────────────────────────────────────────
# GRADIO CHAT INTERFACE
# ──────────────────────────────────────────────
examples = [
    ["Our nonprofit runs after-school STEM programs for underserved youth in Chicago. Find grants for us."],
    ["We are a student-led organization providing clean water filters in rural Guatemala. Draft a grant application for the Global Water Fund."],
    ["Our mission is to reduce food waste by connecting restaurants with local food banks. Suggest relevant grant opportunities."],
]

chat_interface = gr.ChatInterface(
    fn=respond,
    title="🤖 GrantBot — AI Grant Research & Drafting Agent",
    description="Paste your nonprofit's mission statement and let GrantBot find matching grants and draft applications. Built for cash-strapped nonprofits and student-led social impact orgs.",
    examples=examples,
    clear_btn="Clear Chat",
    retry_btn="Retry",
    undo_btn="Undo",
)

if __name__ == "__main__":
    chat_interface.launch()
# fix later
# idk
# not sure why
# fix later
