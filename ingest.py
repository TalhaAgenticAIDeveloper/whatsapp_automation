import os
import time
from dotenv import load_dotenv
from pypdf import PdfReader
from fastembed import TextEmbedding
from pinecone import Pinecone, ServerlessSpec
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "company-bot")
PDF_PATH = "data/Orion_Knowledge_Base.pdf"

if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY .env file mein maujood nahi hai!")

print("1. PDF read ki ja rahi hai...")
reader = PdfReader(PDF_PATH)
full_text = ""
for i, page in enumerate(reader.pages):
    page_text = page.extract_text()
    if page_text:
        full_text += f"\n--- Page {i+1} ---\n" + page_text

print(f"   Total Pages: {len(reader.pages)} | Characters: {len(full_text)}")

print("2. Text ko chunks mein split kiya ja raha hai...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=100,
    separators=["\n\n", "\n", " ", ""]
)
chunks = splitter.split_text(full_text)
print(f"   Total Chunks bane: {len(chunks)}")

print("3. FastEmbed model load ho raha hai (BAAI/bge-small-en-v1.5)...")
embed_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
embeddings = list(embed_model.embed(chunks))
dimension = len(embeddings[0])
print(f"   Embeddings ban gayi hain! Vector dimension: {dimension}")

print("4. Pinecone se connect ho rahe hain...")
pc = Pinecone(api_key=PINECONE_API_KEY)

# Check if index exists, create if not
existing_indexes = [idx.name for idx in pc.list_indexes()]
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
    print(f"   Index '{PINECONE_INDEX_NAME}' pehle se maujood hai.")

index = pc.Index(PINECONE_INDEX_NAME)

print("5. Pinecone mein data upload kiya ja raha hai...")
vectors_to_upsert = []
for i, (chunk, vector) in enumerate(zip(chunks, embeddings)):
    vectors_to_upsert.append({
        "id": f"chunk_{i}",
        "values": vector.tolist() if hasattr(vector, "tolist") else list(vector),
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
