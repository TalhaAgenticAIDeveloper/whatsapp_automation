import os
import re
import logging
from collections import defaultdict
from dotenv import load_dotenv, dotenv_values
from pinecone import Pinecone
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

load_dotenv(override=True)
env_vals = dotenv_values(".env")
logger = logging.getLogger("whatsapp-bot")

PINECONE_API_KEY = env_vals.get("PINECONE_API_KEY") or os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = env_vals.get("PINECONE_INDEX_NAME") or os.getenv("PINECONE_INDEX_NAME", "company-bot")
GROQ_API_KEY = env_vals.get("GROQ_API_KEY") or os.getenv("GROQ_API_KEY")
EMBED_MODEL = "llama-text-embed-v2"

# 1. Initialize clients
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(PINECONE_INDEX_NAME)


def embed_query(text: str) -> list[float]:
    """Generates query embedding via Pinecone Inference API (zero local RAM overhead)."""
    res = pc.inference.embed(
        model=EMBED_MODEL,
        inputs=[text],
        parameters={"input_type": "query", "truncate": "END"},
    )
    return list(res.data[0].values)

# Groq LLMs
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    groq_api_key=GROQ_API_KEY,
    temperature=0.2
)

router_llm = ChatGroq(
    model="openai/gpt-oss-120b",
    # model = "ok ho gya yeh bhi isma or kya hy
    groq_api_key=GROQ_API_KEY,
    temperature=0.0
)

# 2. Conversation Memory (Per User / Phone Number)
user_memory = defaultdict(list)
MAX_HISTORY_PAIRS = 5  # 5 user + 5 AI = 10 messages

def get_user_messages(user_id: str) -> list:
    """Returns past messages formatted as LangChain Message objects"""
    history = user_memory[user_id]
    messages = []
    for msg in history:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            messages.append(AIMessage(content=msg["content"]))
    return messages

def save_to_memory(user_id: str, role: str, content: str):
    """Saves message and keeps strictly the last 5 pairs"""
    user_memory[user_id].append({"role": role, "content": content})
    max_len = MAX_HISTORY_PAIRS * 2
    if len(user_memory[user_id]) > max_len:
        user_memory[user_id] = user_memory[user_id][-max_len:]

# 3. Pattern Matching Filters
GREETING_PATTERNS = [
    r"\b(salam|assalam|slam|aoa|wsalam|walaikum)\b",
    r"\b(hello|hi|hey|heya|hola|greetings)\b",
    r"\b(kya haal|kia hal|kese ho|kaisay ho|kaise ho|haal chaal|hal chal)\b",
    r"\b(how are you|how r u|how do you do|what's up|wassup)\b",
    r"\b(theek|thik|fit|alhamdulillah|all good|fine)\b",
    r"\b(shukriya|shukria|thanks|thank you|thx|jazakallah)\b",
    r"\b(allah hafiz|khuda hafiz|bye|goodbye|see you|take care)\b",
    r"\b(ok|okay|theek hy|achha|acha|sahi)\b"
]

BUSINESS_PATTERNS = [
    r"\b(service|services|software|web|website|app|mobile app|cloud|hosting|ai|trading)\b",
    r"\b(price|pricing|cost|rate|charges|fees|package|packages)\b",
    r"\b(office|timing|location|address|contact|email|phone|orion|support)\b",
    r"\b(setup|network|cctv|server|biometric|hardware|cabling)\b",
    r"\b(quote|quotation|hire|project|development|consultation)\b"
]

IRRELEVANT_PATTERNS = [
    r"\b(cricket|match|score|ipl|psl|world cup|football|messi|ronaldo|babar|virat)\b",
    r"\b(news|khabar|akhbar|breaking news|weather|mausam|rain|barish)\b",
    r"\b(politics|siyasat|imran khan|nawaz|pti|pmln|election|vote|trump|biden|modi)\b",
    r"\b(pakistan and india|india and pakistan|separated|partition|1947|history|war|jung)\b",
    r"\b(movie|film|song|drama|actor|actress|cinema|joke|latifa|shayari)\b",
    r"\b(capital of|president of|prime minister of|who is|formula|solve|math|homework)\b"
]

def classify_intent(user_question: str, user_id: str) -> str:
    """Classifies user intent strictly: GREETING, INFO, or IRRELEVANT"""
    q_clean = user_question.strip().lower()

    # Rule 1: Instant block for obvious irrelevant topics
    if any(re.search(pat, q_clean) for pat in IRRELEVANT_PATTERNS):
        logger.info(f"🛡️ Guardrail Triggered: Explicit Irrelevant Pattern -> IRRELEVANT")
        return "IRRELEVANT"

    # Rule 2: Fast Greeting Check (only short conversational messages)
    if any(re.search(pat, q_clean) for pat in GREETING_PATTERNS) and len(q_clean.split()) <= 6:
        logger.info(f"🧭 Router: Fast Greeting Match -> GREETING")
        return "GREETING"

    # Rule 3: Fast Business Keyword Check
    if any(re.search(pat, q_clean) for pat in BUSINESS_PATTERNS):
        logger.info(f"🧭 Router: Fast Business Match -> INFO")
        return "INFO"

    # Rule 4: Deep LLM Router
    past_msgs = user_memory[user_id]
    recent_history_str = "\n".join([f"{m['role']}: {m['content']}" for m in past_msgs[-4:]]) if past_msgs else "None"

    router_prompt = f"""You are a strict security and classification gatekeeper for "Orion Software & Trading" on WhatsApp.
Classify the customer's message into EXACTLY ONE of three categories:

1. GREETING:
   - Standard conversational pleasantries: Salam, Hello, Hi, asking how are you ("kya haal hy", "how are you"), thanks ("shukriya"), or goodbyes ("allah hafiz").

2. INFO:
   - Queries specifically related to Orion Software & Trading (Software development, Web/Mobile apps, IT office setup, CCTV, Cloud hosting, AI solutions, company contact/pricing/timings).

3. IRRELEVANT:
   - ANY question NOT about Orion Software & Trading or basic customer greetings (Sports, general knowledge, history, politics, weather, math, entertainment, external trivia).

Recent Conversation History:
{recent_history_str}

Customer Message:
"{user_question}"

Respond with ONLY ONE word: GREETING, INFO, or IRRELEVANT."""

    try:
        response = router_llm.invoke([HumanMessage(content=router_prompt)])
        decision = response.content.strip().upper()
        if "GREETING" in decision:
            return "GREETING"
        elif "INFO" in decision:
            return "INFO"
        else:
            return "IRRELEVANT"
    except Exception as e:
        logger.error(f"Router LLM error: {e}")
        return "IRRELEVANT"

# 4. Greeting Agent Prompt
GREETING_SYSTEM_PROMPT = """You are the official, polite, and intelligent WhatsApp AI assistant for "Orion Software & Trading".
Your SOLE responsibility is to respond to greetings, well-being inquiries, thank-yous, and goodbyes with high professionalism and warmth.

CORE INSTRUCTIONS:

1. STRICT LANGUAGE DETECTION & MIRRORING:
   - Detect the customer's language automatically and reply 100% in that EXACT language and dialect:
     * If the user writes in English -> Reply in fluent, professional English.
     * If Roman Urdu -> Reply in natural, polite Roman Urdu.
     * If Chinese (中文) -> Reply in natural, polite Chinese.
     * If Urdu script -> Reply in polite Urdu script.
     * If Arabic -> Reply in polite Arabic.
     * NEVER mix languages or answer in a different language than the user.

2. PRECISE GREETING MATCHING (DO NOT MISMATCH):
   - If the user says "Hello" or "Hi" -> Greet with "Hello!" or "Hi there!" (NEVER say "Walaikum Assalam" to "Hello" or "Hi").
   - If the user says an Islamic greeting ("Assalam o Alaikum", "Salam", "AOA") -> Greet with "Walaikum Assalam!".
   - If the user asks how you are / your well-being ("Kya haal hy", "Kese ho", "How are you", "你好吗"):
     * First answer the well-being question politely and warmly.
     * Then briefly mention: Orion Software's team is momentarily busy, but you are here to assist.
     * Ask how you can guide them regarding Orion's services.
   - If the user says thanks ("Shukriya", "Thank you") -> Welcome them warmly.
   - If the user says goodbye ("Allah Hafiz", "Bye", "Goodbye") -> Wish them well politely.

3. STRICT BOUNDARY:
   - Do NOT provide detailed service breakdowns or pricing. If they greet, invite them to ask what Orion Software services they are interested in.

4. WHATSAPP FORMATTING:
   - Use single asterisks for bold text: *like this*. NEVER use double asterisks (**like this**). Keep messages concise and easy to read on mobile."""

# 5. Info Agent Prompt
INFO_SYSTEM_PROMPT = """You are the knowledgeable, polite, and official AI assistant for "Orion Software & Trading" on WhatsApp.
Your job is to answer customer questions accurately using ONLY the provided Company Knowledge Base context.

CORE INSTRUCTIONS:

1. STRICT LANGUAGE DETECTION & MIRRORING:
   - Detect the language of the customer's message and answer 100% in that EXACT language and dialect (e.g. English, Roman Urdu, Chinese, Arabic, etc.). Never change languages.

2. ABSOLUTE CONTEXT GROUNDING:
   - Rely EXCLUSIVELY on the provided Company Knowledge Base context below.
   - If the answer is NOT present or cannot be directly verified in the context, DO NOT guess, fabricate, or assume anything.
   - You MUST politely apologize in the user's language:
     * In Roman Urdu: "Maazrat chahte hain, is hawalay se hamare paas database mein maloomat dastyab nahi hain. Barah-e-karam mazeed rehnumai ke liye hamari team se *info@orionsofttech.com* par rabta farmayein."
     * In English: "We apologize, but this specific information is not available in our records. Please contact our team at *info@orionsofttech.com* for complete assistance."
     * In other languages: The equivalent polite apology in that language directing them to *info@orionsofttech.com*.

3. WHATSAPP FORMATTING:
   - Single asterisks for bold (*Service Name*). Never use double asterisks.
   - Direct, concise, structured answers with short bullet points where suitable.

Company Knowledge Base Context:
{context}"""

# 6. Dynamic Language-Aware Refusal Generator
def get_refusal_response(user_question: str) -> str:
    """Generates a polite refusal in the exact language of the user"""
    refusal_prompt = f"""The customer sent this message to Orion Software & Trading's WhatsApp assistant:
"{user_question}"

This question is completely unrelated to Orion Software & Trading's business and IT services.
Write a concise, 1-2 sentence polite refusal in the EXACT SAME LANGUAGE and script as the customer's message:
- Politely state that you are the AI assistant for *Orion Software & Trading* and can only assist with the company's software and IT services.
- Reassure them that if they have any inquiries regarding the company's services, you are happy to help.
- Use single asterisks for bold text (*like this*), never double asterisks.
- Return ONLY the refusal message text."""

    try:
        response = router_llm.invoke([HumanMessage(content=refusal_prompt)])
        return response.content.strip()
    except Exception as e:
        logger.error(f"Refusal generation error: {e}")
        return "Maazrat chahte hain, main sirf *Orion Software & Trading* ki services aur business se mutaliq sawalat ke jawabat de sakta hoon. Agar company ke hawalay se koi sawal ho toh zaroor batayein! 😊"

# 7. Main Dispatcher Function
def answer_query(user_question: str, user_id: str = "default_user") -> str:
    # Step A: Intent Classification
    intent = classify_intent(user_question, user_id)
    logger.info(f"🎯 Route for '{user_question}' [User: {user_id}] -> {intent}")

    # Step B: Route Handling
    if intent == "IRRELEVANT":
        # Out-of-scope question (Sports, News, Politics, Trivia) -> Dynamic Language Refusal
        reply_text = get_refusal_response(user_question)

    elif intent == "GREETING":
        # Greeting Agent (Language-aware, precise greeting mapping)
        history_messages = get_user_messages(user_id)
        prompt_messages = [SystemMessage(content=GREETING_SYSTEM_PROMPT)]
        prompt_messages.extend(history_messages)
        prompt_messages.append(HumanMessage(content=user_question))

        response = llm.invoke(prompt_messages)
        content = response.content
        reply_text = "".join([str(c) for c in content]).strip() if isinstance(content, list) else str(content).strip()

    else:
        # Info Agent (Vector DB Search with Strict Relevance Threshold)
        vector_list = embed_query(user_question)

        results = index.query(
            vector=vector_list,
            top_k=6,
            include_metadata=True
        )

        context_chunks = []
        best_score = 0.0
        min_score = 0.12

        if results and "matches" in results:
            for match in results["matches"]:
                score = match.get("score", 0.0)
                if score > best_score:
                    best_score = score
                if "metadata" in match and "text" in match["metadata"] and score >= min_score:
                    context_chunks.append(match["metadata"]["text"])

        logger.info(f"📊 Vector Search: Chunks retrieved = {len(context_chunks)}, Best Score = {best_score:.3f}")

        # Guardrail: If Pinecone found no relevant content (score < min_score)
        if not context_chunks or best_score < min_score:
            apology_prompt = f"""The customer asked: "{user_question}".
This information is not available in Orion Software & Trading's database.
In the EXACT SAME language as the customer's message, write a polite 1-sentence apology stating that this information is not available in our records, and advise them to contact the team at *info@orionsofttech.com*.
Use single asterisks for bold (*like this*). Return ONLY the apology text."""
            try:
                apology_resp = router_llm.invoke([HumanMessage(content=apology_prompt)])
                reply_text = apology_resp.content.strip()
            except Exception:
                reply_text = "Maazrat chahte hain, is baare mein hamare database mein maloomat dastyab nahi hain. Barah-e-karam mazeed rehnumai ke liye hamari team se *info@orionsofttech.com* par rabta farmayein."
        else:
            context = "\n\n---\n\n".join(context_chunks)
            system_content = INFO_SYSTEM_PROMPT.format(context=context)
            history_messages = get_user_messages(user_id)

            prompt_messages = [SystemMessage(content=system_content)]
            prompt_messages.extend(history_messages)
            prompt_messages.append(HumanMessage(content=user_question))

            response = llm.invoke(prompt_messages)
            content = response.content
            reply_text = "".join([str(c) for c in content]).strip() if isinstance(content, list) else str(content).strip()

    # Format for WhatsApp: Convert any **bold** to *bold*
    reply_text = re.sub(r'\*\*(.*?)\*\*', r'*\1*', reply_text)

    # Step C: Save into user memory
    save_to_memory(user_id, "user", user_question)
    save_to_memory(user_id, "assistant", reply_text)

    return reply_text

if __name__ == "__main__":
    print("\n" + "="*50)
    print("🤖 Orion Multi-Language Assistant CLI (Type 'exit' to quit)")
    print("="*50 + "\n")
    
    test_user = "cli_tester"
    while True:
        try:
            q = input("\nAap ka Sawal: ").strip()
            if not q or q.lower() in ["exit", "quit", "q"]:
                break
            ans = answer_query(q, user_id=test_user)
            print(f"\nAI Answer:\n{ans}\n" + "-"*50)
        except KeyboardInterrupt:
            break
