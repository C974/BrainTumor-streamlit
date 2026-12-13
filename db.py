import os
from pathlib import Path

import bcrypt
from dotenv import load_dotenv
from pymongo import MongoClient

PROJECT_DIR = Path(__file__).resolve().parent
# Local development only; this file is excluded from Git.
load_dotenv(PROJECT_DIR / "atlas-credentials.env", override=True)
_client = None


def _get_mongodb_uri():
    uri = os.getenv("MONGODB_URI")
    if uri:
        return uri

    # Streamlit Community Cloud credentials are configured in app settings.
    try:
        import streamlit as st
        uri = st.secrets.get("MONGODB_URI")
    except FileNotFoundError:
        uri = None
    except KeyError:
        uri = None

    if not uri:
        raise RuntimeError(
            "MongoDB is not configured. Set MONGODB_URI in atlas-credentials.env "
            "for local use or in Streamlit app secrets for deployment."
        )
    return uri


def get_database():
    global _client
    if _client is None:
        _client = MongoClient(_get_mongodb_uri(), serverSelectionTimeoutMS=10000)
    return _client["brain_tumor_db"]


def hash_password(password):
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt())


def verify_password(password, hashed):
    return bcrypt.checkpw(password.encode("utf-8"), hashed)


def add_chat_history(db, username, interaction):
    """Add a chat interaction to a user's history."""
    return db.chat_history.update_one(
        {"username": username},
        {"$push": {"interactions": interaction}},
        upsert=True,
    )


def get_chat_history(db, username):
    """Get a user's chat history."""
    history = db.chat_history.find_one({"username": username})
    return history.get("interactions", []) if history else []


def clear_chat_history(db, username):
    """Clear a user's chat history."""
    return db.chat_history.update_one(
        {"username": username},
        {"$set": {"interactions": []}},
        upsert=True,
    )


__all__ = ["get_database", "hash_password", "verify_password", "add_chat_history", "get_chat_history", "clear_chat_history"]
