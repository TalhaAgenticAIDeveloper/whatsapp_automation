import os
import re
import time
from dotenv import load_dotenv
from pypdf import PdfReader
from pinecone import Pinecone, ServerlessSpec
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "company-bot")
PDF_PATH = "Data/Orion_Knowledge_Base.pdf"
EMBED_MODEL = "llama-text-embed-v2"

if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY .env file mein maujood nahi hai!")

print("1. PDF read ki ja rahi hai...")
reader = PdfReader(PDF_PATH)
full_text = ""
header_pattern = re.compile(
    r"Orion Software & Trading - Company Knowledge Base \| www\.orionsofttech\.com \| info@orionsofttech\.com\s*Page \d+\s*",
    re.IGNORECASE,
)
for page in reader.pages:
    page_text = page.extract_text()
    if page_text:
        cleaned = header_pattern.sub("", page_text).strip()
        if cleaned:
            full_text += "\n\n" + cleaned

print(f"   Total Pages: {len(reader.pages)} | Characters: {len(full_text)}")

print("2. Text ko chunks mein split kiya ja raha hai...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=750,
    chunk_overlap=150,
    separators=["\n\n", "\n", " ", ""]
)
chunks = splitter.split_text(full_text)
print(f"   Total Chunks bane: {len(chunks)}")

print(f"3. Pinecone se connect ho rahe hain aur embeddings ({EMBED_MODEL}) generate ho rahi hain...")
pc = Pinecone(api_key=PINECONE_API_KEY)

embeddings = []
embed_batch_size = 50
for i in range(0, len(chunks), embed_batch_size):
    batch_chunks = chunks[i:i + embed_batch_size]
    res = pc.inference.embed(
        model=EMBED_MODEL,
        inputs=batch_chunks,
        parameters={"input_type": "passage", "truncate": "END"}
    )
    embeddings.extend([list(item.values) for item in res.data])

dimension = len(embeddings[0])
print(f"   Embeddings ban gayi hain! Vector dimension: {dimension}")

print("4. Pinecone index check/create ho raha hai...")
existing_indexes = {idx.name: idx for idx in pc.list_indexes()}
if PINECONE_INDEX_NAME in existing_indexes:
    existing_dim = existing_indexes[PINECONE_INDEX_NAME].to_dict().get("dimension")
    if existing_dim != dimension:
        print(f"   Purana index '{PINECONE_INDEX_NAME}' ({existing_dim}-dim) delete kar ke {dimension}-dim banaya ja raha hai...")
        pc.delete_index(PINECONE_INDEX_NAME)
        time.sleep(2)
        existing_indexes.pop(PINECONE_INDEX_NAME)

if PINECONE_INDEX_NAME not in existing_indexes:
    print(f"   Index '{PINECONE_INDEX_NAME}' create kiya ja raha hai...")
    pc.create_index(
        name=PINECONE_INDEX_NAME,
        dimension=dimension,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
    # Wait for index to be ready
    while not pc.describe_index(PINECONE_INDEX_NAME).status["ready"]:
        time.sleep(1)
    print("   Index create ho gaya aur ready hai!")
else:
    print(f"   Index '{PINECONE_INDEX_NAME}' pehle se maujood hai. Purane vectors clear kiye ja rahe hain...")
    pc.Index(PINECONE_INDEX_NAME).delete(delete_all=True)

index = pc.Index(PINECONE_INDEX_NAME)

print("5. Pinecone mein data upload kiya ja raha hai...")
vectors_to_upsert = []
for i, (chunk, vector) in enumerate(zip(chunks, embeddings)):
    vectors_to_upsert.append({
        "id": f"chunk_{i}",
        "values": vector,
        "metadata": {
            "text": chunk,
            "source": "Orion_Knowledge_Base.pdf"
        }
    })

# Batch upload (50 vectors per batch)
batch_size = 50
for i in range(0, len(vectors_to_upsert), batch_size):
    batch = vectors_to_upsert[i:i + batch_size]
    index.upsert(vectors=batch)
    print(f"   Uploaded {min(i + batch_size, len(vectors_to_upsert))}/{len(vectors_to_upsert)} chunks...")

print("\n🎉 MUBARAK HO! Company ka data Pinecone mein successfully upload ho gaya hai!")
