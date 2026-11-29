import os
import logging
import httpx
from dotenv import load_dotenv, dotenv_values
from fastapi import FastAPI, Request, Query, Response, BackgroundTasks, HTTPException
from fastapi.responses import JSONResponse
from rag import answer_query

load_dotenv(override=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("whatsapp-bot")

def get_env_variable(var_name: str) -> str:
    """Always reads the freshest value from .env file"""
    env_dict = dotenv_values(".env")
    return env_dict.get(var_name) or os.getenv(var_name)

app = FastAPI(title="WhatsApp AI Bot - Orion Software")

# Deduplication set for processed message IDs
processed_message_ids = set()

async def send_whatsapp_message(to_number: str, text: str, phone_id: str = None):
    """Sends a text message back to WhatsApp user via Meta Cloud API"""
    active_phone_id = phone_id or get_env_variable("PHONE_NUMBER_ID")
    active_token = get_env_variable("WHATSAPP_TOKEN")
    
    url = f"https://graph.facebook.com/v21.0/{active_phone_id}/messages"
    headers = {
        "Authorization": f"Bearer {active_token}",
        "Content-Type": "application/json"
    }
    payload = {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": to_number,
        "type": "text",
        "text": {
            "preview_url": False,
            "body": text
        }
    }

    async with httpx.AsyncClient(timeout=20.0) as client:
        try:
            response = await client.post(url, json=payload, headers=headers)
            if response.status_code == 200:
                logger.info(f"✅ Reply successfully sent to {to_number}")
            else:
                logger.error(f"❌ Failed to send reply: {response.status_code} - {response.text}")
        except Exception as e:
            logger.error(f"❌ Exception in send_whatsapp_message: {e}")

async def process_incoming_message(sender_id: str, message_text: str, phone_id: str = None):
    """RAG pipeline through Pinecone + Groq and reply"""
    try:
        logger.info(f"📩 Processing question from {sender_id}: {message_text}")
        reply_text = answer_query(message_text, user_id=sender_id)
        await send_whatsapp_message(sender_id, reply_text, phone_id=phone_id)
    except Exception as e:
        import traceback
        traceback.print_exc()
        logger.error(f"❌ Error processing message: {e}", exc_info=True)
        await send_whatsapp_message(
            sender_id,
            "Maafi chahte hain, is waqt system response generate nahi kar pa raha. Barah-e-karam thori der baad koshish karein ya info@orionsofttech.com par rabta karein.",
            phone_id=phone_id
        )

@app.get("/")
def home():
    return {"message": "WhatsApp AI Bot Server is running! 🚀"}

@app.get("/webhook")
def verify_webhook(
    hub_mode: str = Query(None, alias="hub.mode"),
    hub_challenge: str = Query(None, alias="hub.challenge"),
    hub_verify_token: str = Query(None, alias="hub.verify_token")
):
    """Meta Webhook Verification Endpoint"""
    logger.info(f"Webhook verification requested: mode={hub_mode}, token={hub_verify_token}")
    expected_token = get_env_variable("VERIFY_TOKEN") or "my_whatsapp_bot_verify_token_123"
    if hub_mode == "subscribe" and hub_verify_token == expected_token:
        logger.info("✅ Webhook verified successfully!")
        return Response(content=hub_challenge, media_type="text/plain")
    else:
        logger.warning("❌ Webhook verification failed. Tokens did not match.")
        raise HTTPException(status_code=403, detail="Verification token mismatch")

@app.post("/webhook")
async def receive_webhook(request: Request, background_tasks: BackgroundTasks):
    """Handles incoming WhatsApp events from Meta"""
    try:
        body = await request.json()
        logger.info(f"Received webhook payload: {body}")

        # Traverse Meta's nested structure
        entries = body.get("entry", [])
        for entry in entries:
            changes = entry.get("changes", [])
            for change in changes:
                value = change.get("value", {})
                phone_number_id = value.get("metadata", {}).get("phone_number_id")
                messages = value.get("messages", [])

                for msg in messages:
                    msg_id = msg.get("id")
                    # Ignore duplicates
                    if msg_id in processed_message_ids:
                        continue
                    processed_message_ids.add(msg_id)

                    # Only respond to text messages
                    if msg.get("type") == "text":
                        sender_id = msg.get("from")
                        text_body = msg.get("text", {}).get("body", "")
                        
                        # Process in background so Meta gets immediate 200 OK
                        background_tasks.add_task(process_incoming_message, sender_id, text_body, phone_number_id)

        return JSONResponse(content={"status": "ok"}, status_code=200)

    except Exception as e:
        logger.error(f"Error reading webhook payload: {e}")
        return JSONResponse(content={"status": "error"}, status_code=200)
