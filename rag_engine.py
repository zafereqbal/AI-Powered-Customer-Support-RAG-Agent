"""
rag_engine.py
Core Retrieval-Augmented Generation engine.
Uses:  ChromaDB (vector store)  |  Ollama (free local LLM)
       sentence-transformers (embeddings)  |  LangChain text splitter
"""

from __future__ import annotations

import hashlib
import textwrap
from typing import Any

import requests
import chromadb
from chromadb.config import Settings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


# ── Embedding helper ──────────────────────────────────────────────────────────

class LocalEmbedder:
    """Thin wrapper around a sentence-transformers model."""

    MODEL_NAME = "all-MiniLM-L6-v2"          # fast, 384-dim, runs CPU-only

    def __init__(self):
        self._model = SentenceTransformer(self.MODEL_NAME)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._model.encode(texts, show_progress_bar=False).tolist()


# ── RAG Engine ────────────────────────────────────────────────────────────────

class RAGEngine:
    """
    End-to-end RAG pipeline:
      1. Ingest docs  → chunk → embed → store in ChromaDB
      2. Query        → embed query → retrieve top-k chunks → Claude answer
    """

    COLLECTION_NAME = "support_kb"
    OLLAMA_URL      = "http://localhost:11434/api/generate"

    SYSTEM_PROMPT = textwrap.dedent("""
        You are a helpful, professional customer support agent.
        Answer the user's question using ONLY the context provided below.
        Be concise, empathetic, and solution-focused.
        If the context does not contain enough information to answer fully,
        say so honestly and suggest they contact human support.
        Never make up information.
    """).strip()

    # ── init ──────────────────────────────────────────────────────────────────

    def __init__(self, model: str = "llama3.2", chunk_size: int = 500, top_k: int = 3):
        self.top_k = top_k
        self.model = model

        # Verify Ollama is running
        try:
            r = requests.get("http://localhost:11434/api/tags", timeout=5)
            r.raise_for_status()
        except Exception:
            raise RuntimeError(
                "Cannot connect to Ollama at localhost:11434. "
                "Make sure Ollama is running: open a terminal and run `ollama serve`"
            )

        # Embedder
        self.embedder = LocalEmbedder()

        # Text splitter
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=int(chunk_size * 0.15),
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        # ChromaDB (ephemeral / in-memory for portability)
        self._chroma = chromadb.Client(Settings(anonymized_telemetry=False))
        # Drop old collection if re-initialising
        try:
            self._chroma.delete_collection(self.COLLECTION_NAME)
        except Exception:
            pass
        self._collection = self._chroma.create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    # ── ingest ────────────────────────────────────────────────────────────────

    def ingest_documents(self, documents: list[dict[str, str]]) -> int:
        """
        documents: list of {"source": <str>, "content": <str>}
        Returns number of chunks stored.
        """
        all_texts, all_ids, all_meta = [], [], []

        for doc in documents:
            chunks = self.splitter.split_text(doc["content"])
            for i, chunk in enumerate(chunks):
                uid = hashlib.md5(f"{doc['source']}_{i}_{chunk[:40]}".encode()).hexdigest()
                all_texts.append(chunk)
                all_ids.append(uid)
                all_meta.append({"source": doc["source"], "chunk_index": i})

        if not all_texts:
            return 0

        # Batch embed
        embeddings = self.embedder.embed(all_texts)

        self._collection.add(
            ids=all_ids,
            documents=all_texts,
            embeddings=embeddings,
            metadatas=all_meta,
        )
        return len(all_texts)

    # ── query ─────────────────────────────────────────────────────────────────

    def query(self, question: str) -> dict[str, Any]:
        """
        Returns {"answer": str, "sources": [{"source": str, "text": str}, ...]}
        """
        # 1. Embed question
        q_embedding = self.embedder.embed([question])[0]

        # 2. Retrieve top-k chunks
        results = self._collection.query(
            query_embeddings=[q_embedding],
            n_results=min(self.top_k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        chunks   = results["documents"][0]
        metas    = results["metadatas"][0]

        sources = [
            {"source": m["source"], "text": c}
            for m, c in zip(metas, chunks)
        ]

        # 3. Build context
        context_block = "\n\n---\n\n".join(
            f"[Source: {s['source']}]\n{s['text']}" for s in sources
        )

        # 4. Call Ollama
        user_message = (
            f"Context:\n{context_block}\n\n"
            f"Customer question: {question}"
        )
        full_prompt = f"{self.SYSTEM_PROMPT}\n\n{user_message}"

        response = requests.post(
            self.OLLAMA_URL,
            json={"model": self.model, "prompt": full_prompt, "stream": False},
            timeout=120,
        )
        response.raise_for_status()
        answer = response.json().get("response", "").strip()

        return {"answer": answer, "sources": sources}

    # ── sample docs ───────────────────────────────────────────────────────────

    @staticmethod
    def get_sample_documents() -> list[dict[str, str]]:
        """Built-in demo knowledge base."""
        return [
            {
                "source": "account_faq.txt",
                "content": textwrap.dedent("""
                    # Account & Login FAQ

                    ## How do I reset my password?
                    Visit the login page and click "Forgot Password". Enter your registered email address.
                    You will receive a reset link within 5 minutes. Check your spam folder if it doesn't arrive.
                    The link expires after 24 hours.

                    ## Why can't I log in?
                    Common causes: incorrect password, account locked after 5 failed attempts (wait 30 minutes
                    or contact support), or unverified email. Make sure Caps Lock is off.

                    ## How do I change my email address?
                    Go to Account Settings → Personal Info → Edit Email. You must verify the new address
                    before the change takes effect. Old address receives a security notification.

                    ## How do I enable two-factor authentication (2FA)?
                    Navigate to Account Settings → Security → Two-Factor Authentication. We support
                    authenticator apps (Google Authenticator, Authy) and SMS codes.

                    ## Can I have multiple accounts?
                    Each email address can only be linked to one account. Creating duplicate accounts
                    violates our Terms of Service and may result in suspension.
                """),
            },
            {
                "source": "orders_shipping.txt",
                "content": textwrap.dedent("""
                    # Orders & Shipping

                    ## How do I track my order?
                    Log in and go to Orders → Track. You'll also receive a tracking email once your
                    order ships, usually within 1 business day of purchase.

                    ## My order hasn't arrived — what should I do?
                    Standard shipping takes 5–7 business days; express takes 2–3 days.
                    If your estimated delivery date has passed, first check the tracking link.
                    If tracking shows "delivered" but you haven't received it, check with neighbors
                    or your building's mail room. Contact support if the issue persists after 48 hours.

                    ## Can I change or cancel my order?
                    Orders can be modified or cancelled within 1 hour of placement.
                    After that, the order enters processing and cannot be changed.
                    You may return items once received per our returns policy.

                    ## What are the shipping costs?
                    Free standard shipping on orders over $50.
                    Standard (5–7 days): $4.99
                    Express (2–3 days): $12.99
                    Overnight: $24.99

                    ## Do you ship internationally?
                    We ship to 30+ countries. International orders take 10–21 business days.
                    Customs duties are the responsibility of the recipient.
                """),
            },
            {
                "source": "returns_refunds.txt",
                "content": textwrap.dedent("""
                    # Returns & Refunds Policy

                    ## What is the return window?
                    Items may be returned within 30 days of delivery for a full refund.
                    Items must be unused, in original packaging, with tags attached.
                    Digital products and perishable goods are non-refundable.

                    ## How do I start a return?
                    Go to Orders → Return Item. Select the item and reason. Print the prepaid
                    return label (free for defective items; $5.99 for change of mind returns).
                    Drop off at any authorized carrier location.

                    ## How long do refunds take?
                    Once we receive the return (3–5 days transit), refunds are processed within
                    2 business days. Allow 5–10 business days for the credit to appear on your statement.

                    ## What if my item arrived damaged or defective?
                    Take photos and contact support within 48 hours of delivery. We will send a
                    replacement or issue a full refund at no cost to you, including return shipping.

                    ## Can I exchange an item?
                    We don't process direct exchanges. Return the item for a refund and place a new order.
                """),
            },
            {
                "source": "billing_payments.txt",
                "content": textwrap.dedent("""
                    # Billing & Payments

                    ## What payment methods do you accept?
                    Visa, MasterCard, American Express, Discover, PayPal, Apple Pay, Google Pay,
                    and store credit. We do not accept wire transfers or checks.

                    ## Why was my card declined?
                    Common reasons: insufficient funds, incorrect billing address (must match bank records),
                    card expired, or fraud protection hold. Contact your bank if the issue persists.

                    ## How do I update my payment method?
                    Go to Account Settings → Payment Methods. Add a new card or edit existing ones.
                    Default payment method applies to future orders.

                    ## I was charged twice for one order — what do I do?
                    Occasionally an authorization hold and the actual charge appear simultaneously.
                    The hold is released within 3–5 business days. If you see two settled charges,
                    contact support with your order number and we'll issue a refund immediately.

                    ## Do you offer payment plans or financing?
                    We partner with Affirm and Klarna for buy-now-pay-later on orders over $100.
                    Select the option at checkout. Subject to approval.
                """),
            },
            {
                "source": "technical_support.txt",
                "content": textwrap.dedent("""
                    # Technical Support

                    ## The website isn't loading — what should I try?
                    Clear browser cache and cookies, try a different browser or device,
                    disable browser extensions, and check your internet connection.
                    Check our status page at status.example.com for known outages.

                    ## How do I update the app?
                    iOS: Open App Store → Updates → find our app → Update.
                    Android: Open Google Play → My Apps → Update.
                    Always use the latest version for best performance and security.

                    ## My account data isn't syncing across devices.
                    Ensure you are logged into the same account on all devices.
                    Go to Settings → Sync → Force Sync. If the problem continues,
                    log out and back in. Data syncs every 15 minutes automatically.

                    ## How do I export my data?
                    Go to Account Settings → Privacy → Download My Data.
                    You'll receive a download link via email within 24 hours.
                    The export includes order history, saved addresses, and profile info.

                    ## I found a security vulnerability — how do I report it?
                    Email security@example.com with details. We have a responsible disclosure
                    policy and offer recognition through our bug bounty program.
                """),
            },
        ]
