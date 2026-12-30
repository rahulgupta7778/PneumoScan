import os
from dotenv import load_dotenv
from supabase import create_client

# Load environment variables from project root
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

load_dotenv(os.path.join(BASE_DIR, ".env"))

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
SUPABASE_BUCKET = os.getenv("SUPABASE_BUCKET")

if not SUPABASE_URL or not SUPABASE_KEY or not SUPABASE_BUCKET:
    raise ValueError(
        "Supabase configuration is missing. Check your .env file."
    )

# Initialize Supabase client
supabase = create_client(
    SUPABASE_URL,
    SUPABASE_KEY
)


def upload_file(file_path, file_bytes, content_type):
    """
    Upload a file to Supabase Storage.
    """

    response = supabase.storage.from_(
        SUPABASE_BUCKET
    ).upload(
        path=file_path,
        file=file_bytes,
        file_options={
            "content-type": content_type,
            "upsert": "true"
        }
    )

    return response


def download_file(file_path):
    """
    Download a file from Supabase Storage.
    """

    return supabase.storage.from_(
        SUPABASE_BUCKET
    ).download(file_path)


def delete_file(file_path):
    """
    Delete a file from Supabase Storage.
    """

    return supabase.storage.from_(
        SUPABASE_BUCKET
    ).remove([file_path])