#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BigQuery helper functions
"""

from google.cloud import bigquery
from google.oauth2 import service_account

# --- CONFIG ---
SERVICE_KEY_PATH = "/Users/muhammadkhan/Documents/BQ_service_account_json/dbeaver_bigquery.json"  # full path to your key
PROJECT_ID = "data-warehouse-435714"
DATASET_NAME = "dbt_webook"
TABLE_NAME = "users_facial_recognition"

# Load credentials + initialize client
credentials = service_account.Credentials.from_service_account_file(SERVICE_KEY_PATH)
bq_client = bigquery.Client(credentials=credentials, project=PROJECT_ID)

def fetch_user_data(email: str):
    """
    Query BigQuery for a user's full record using their email.
    Returns a dict with all available columns.
    """
    query = f"""
        SELECT *
        FROM `{PROJECT_ID}.{DATASET_NAME}.{TABLE_NAME}`
        WHERE LOWER(email) = LOWER(@user_email)
        LIMIT 1
    """
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("user_email", "STRING", email)
        ]
    )

    query_job = bq_client.query(query, job_config=job_config)
    results = query_job.result()

    rows = [dict(row) for row in results]
    return rows[0] if rows else None
